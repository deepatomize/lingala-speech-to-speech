#!/usr/bin/env python3
"""Évaluation comparative Brique 3 (TTS) : Simba-TTS PyTorch FP32 (GPU/CPU) vs ONNX CPU (+ MMS-TTS optionnel).

Mesures objectives automatisées :
  - Intelligibilité aller-retour (Round-Trip TTS -> ASR Sunbird : WER / CER strict & ortho-norm)
  - Santé du signal audio (RMS, peak/clipping, ratio de silence, débit car/s)
  - Performances système (latence p50/p95, RTF, RAM/VRAM)
  - Génération d'une feuille d'écoute MOS (`mos_listening_sheet.csv`) pour validation par locuteurs natifs.

Exemples :
  env/bin/python finetuning/eval/eval_tts.py
  env/bin/python finetuning/eval/eval_tts.py --variants full_pytorch_gpu full_pytorch_cpu deployed_onnx_cpu alt_mms_cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import jiwer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetuning.eval.common import (  # noqa: E402
    EVAL_RESULTS_DIR,
    ROOT_DIR,
    ensure_cuda_libs_env,
    free_memory,
    get_gpu_peak_mb,
    get_rss_mb,
    normalize_lingala_asr,
    reset_gpu_peak,
    resolve_hf_snapshot,
    sanitize_path,
    save_eval_artifacts,
)
from pipeline.asr import FasterWhisperASRAdapter  # noqa: E402
from pipeline.audio import load_wav_mono_float32  # noqa: E402
from pipeline.config import ASRConfig, TTSConfig  # noqa: E402
from pipeline.metrics import summarize_numeric  # noqa: E402
from pipeline.text_clean import verbalize_lingala_for_tts  # noqa: E402
from pipeline.tts import OnnxVitsTTSAdapter, VitsMMSTTSAdapter  # noqa: E402

EXTRA_TTS_SAMPLES: list[dict[str, str]] = [
    {
        "id": "tts_greeting_01",
        "category": "court",
        "text": "Mbote ndeko, ndenge nini nakoki kosalisa yo lelo?",
    },
    {
        "id": "tts_campaign_02",
        "category": "sante",
        "text": "Mpo na komekama na kampanye ya bokolɔngɔnɔ ya nzoto, luká liboso lopitalo to esika ya bokɔlɔngɔnɔ pene na esika ofandi.",
    },
    {
        "id": "tts_fever_03",
        "category": "sante",
        "text": "Soki moto azali na fièvre makasi, asengeli komela mai mingi mpe kopema liboso ya kokende epai ya munganga.",
    },
    {
        "id": "tts_water_04",
        "category": "quotidien",
        "text": "Mpo mai ya komela ezala pɛto na ndako, tɔkisá yango mpo na miniti moko mpe tiká yango ekita na elokó ya pɛto.",
    },
    {
        "id": "tts_math_pow_05",
        "category": "nombres_math",
        "text": "100**4 = 100,000,000.",
    },
    {
        "id": "tts_math_lin_06",
        "category": "nombres_math",
        "text": "125 * 4 + 50 = 550.",
    },
    {
        "id": "tts_temp_pct_07",
        "category": "nombres_math",
        "text": "Molunge ya nzoto ezali 38.5 mpe ntalo ekiti na 15%.",
    },
    {
        "id": "tts_date_entity_08",
        "category": "actualite",
        "text": "Judith Suminwa Tuluka azali Premier Ministre ya République Démocratique du Congo banda mokolo ya 12 juin 2024.",
    },
    {
        "id": "tts_long_chunk_09",
        "category": "long_multi",
        "text": "Mpo na kosala ekzamɛ na kampanye ya bokolɔngɔnɔ ya nzoto, kende na lopitalo ya mboka na yo. Mema mokanda ya kondimbola soki basɛngi yo, mpe landá malako nyonso ya minganga mpo na kozwa matomba na yo na ndenge ya kobombama.",
    },
    {
        "id": "tts_education_10",
        "category": "education",
        "text": "Mateya na monɔkɔ ya lingala esalisaka bana básosola malamu mpe bákóma na mayele mingi na kelasi.",
    },
]


def load_tts_prompts(limit: int = 0) -> list[dict[str, str]]:
    prompts: list[dict[str, str]] = []
    manifest = ROOT_DIR / "data" / "eval_manifest.example.jsonl"
    if manifest.exists():
        for raw_line in manifest.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            gt = (item.get("gt_output") or "").strip()
            if not gt or len(gt) < 15 or gt.startswith("Réponse actuelle"):
                continue
            prompts.append({"id": f"manifest_{item['id']}", "category": "manifest_qa", "text": gt})
    prompts.extend(EXTRA_TTS_SAMPLES)
    return prompts[:limit] if limit > 0 else prompts


def build_tts_variant(variant: str, wav_dir: Path) -> tuple[Any, dict[str, Any]]:
    simba_pt = str(ROOT_DIR / "models" / "simba-tts-lin")
    simba_onnx = str(ROOT_DIR / "models" / "simba-tts-lin-onnx")

    if variant == "full_pytorch_gpu":
        cfg = TTSConfig(backend="vits_mms", model_path=simba_pt, device="cuda", output_dir=str(wav_dir))
        return VitsMMSTTSAdapter(cfg), {
            "variant": variant,
            "precision": "fp32_pytorch_cuda",
            "model_path": simba_pt,
            "device": "cuda",
        }
    if variant == "full_pytorch_cpu":
        cfg = TTSConfig(backend="vits_mms", model_path=simba_pt, device="cpu", output_dir=str(wav_dir))
        return VitsMMSTTSAdapter(cfg), {
            "variant": variant,
            "precision": "fp32_pytorch_cpu",
            "model_path": simba_pt,
            "device": "cpu",
        }
    if variant == "deployed_onnx_cpu":
        cfg = TTSConfig(backend="onnx_vits", model_path=simba_onnx, device="cpu", cpu_threads=4, output_dir=str(wav_dir))
        return OnnxVitsTTSAdapter(cfg), {
            "variant": variant,
            "precision": "fp32_onnx_cpu",
            "model_path": simba_onnx,
            "device": "cpu",
            "cpu_threads": 4,
        }
    if variant == "alt_mms_cpu":
        mms_snap = resolve_hf_snapshot("khof312/mms-tts-lin")
        cfg = TTSConfig(backend="vits_mms", model_path=mms_snap, device="cpu", output_dir=str(wav_dir))
        return VitsMMSTTSAdapter(cfg), {
            "variant": variant,
            "precision": "fp32_pytorch_cpu",
            "model_path": mms_snap,
            "device": "cpu",
        }
    raise ValueError(f"Variante TTS inconnue : {variant}")


def analyze_waveform(wav: np.ndarray, sr: int) -> dict[str, float]:
    if wav.size == 0:
        return {"rms": 0.0, "peak": 0.0, "clipped": 0.0, "silence_ratio": 1.0}
    rms = float(np.sqrt(np.mean(wav ** 2)))
    peak = float(np.max(np.abs(wav)))
    clipped = 1.0 if peak >= 0.99 else 0.0
    silence_ratio = float(np.mean(np.abs(wav) < 0.01))
    return {
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clipped": clipped,
        "silence_ratio": round(silence_ratio, 3),
    }


def main() -> int:
    ensure_cuda_libs_env()
    parser = argparse.ArgumentParser(description="Benchmark TTS PyTorch Full vs ONNX Déployé (+ Round-Trip ASR)")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_pytorch_gpu", "full_pytorch_cpu", "deployed_onnx_cpu"],
        choices=["full_pytorch_gpu", "full_pytorch_cpu", "deployed_onnx_cpu", "alt_mms_cpu"],
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-roundtrip", action="store_true")
    parser.add_argument("--output-dir", default=str(EVAL_RESULTS_DIR / "tts"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_tts_prompts(limit=args.limit)
    print(f"[TTS] {len(prompts)} phrases Lingala chargées pour évaluation.")

    synthesized_by_variant: dict[str, tuple[dict[str, Any], list[dict[str, Any]], float, float]] = {}

    # Phase 1 : Synthèse de chaque variante isolément
    for variant in args.variants:
        print(f"\n=== [TTS] Synthèse variante : {variant} ===")
        wav_dir = out_dir / "wavs" / variant
        wav_dir.mkdir(parents=True, exist_ok=True)
        adapter, meta = build_tts_variant(variant, wav_dir)
        adapter.load()
        # Warmup
        adapter.synthesize("Mbote ndeko.", output_path=wav_dir / "_warmup.wav")
        (wav_dir / "_warmup.wav").unlink(missing_ok=True)

        reset_gpu_peak()
        records: list[dict[str, Any]] = []
        for ex in prompts:
            verbalized = verbalize_lingala_for_tts(ex["text"])[: adapter.cfg.max_chars]
            out_wav = wav_dir / f"{ex['id']}.wav"
            res = adapter.synthesize(ex["text"], output_path=out_wav)
            wav_arr, sr = load_wav_mono_float32(out_wav, expected_sr=res.sample_rate) if res.wav_path else (np.zeros(0, dtype=np.float32), 16000)
            sig = analyze_waveform(wav_arr, sr)
            cps = round(len(verbalized) / max(1e-3, res.audio_duration_s), 2) if res.audio_duration_s > 0 else 0.0
            records.append(
                {
                    "id": ex["id"],
                    "category": ex["category"],
                    "input_text": ex["text"],
                    "verbalized_text": verbalized,
                    "wav_path": str(out_wav),
                    "audio_duration_s": res.audio_duration_s,
                    "latency_ms": res.latency_ms,
                    "rtf": round(res.rtf, 4),
                    "chunks_count": res.chunks_count,
                    "chars_per_sec": cps,
                    **sig,
                }
            )
        peak_vram = get_gpu_peak_mb()
        rss = get_rss_mb()
        adapter.unload()
        free_memory()
        synthesized_by_variant[variant] = (meta, records, peak_vram, rss)
        lats = [r["latency_ms"] for r in records]
        rtfs = [r["rtf"] for r in records]
        print(
            f"  [{variant:18s}] p50={summarize_numeric(lats)['p50']:.0f}ms "
            f"p95={summarize_numeric(lats)['p95']:.0f}ms RTF_p50={summarize_numeric(rtfs)['p50']:.3f} "
            f"peak_vram={peak_vram:.0f}MB"
        )

    # Phase 2 : Intelligibilité aller-retour (TTS -> ASR Sunbird CT2 sur GPU, sans VAD pour ne rien rogner)
    asr_judge = None
    if not args.skip_roundtrip:
        print("\n=== [TTS] Évaluation intelligibilité aller-retour (TTS -> ASR Sunbird) ===")
        asr_cfg = ASRConfig(
            backend="faster_whisper",
            model_path=str(ROOT_DIR / "models" / "sunflowers-ct2-int8"),
            language="ln",
            device="cuda",
            compute_type="int8_float16",
            beam_size=3,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        asr_judge = FasterWhisperASRAdapter(asr_cfg)
        asr_judge.load()

    mos_rows: list[dict[str, Any]] = []
    for variant, (meta, records, peak_vram, rss) in synthesized_by_variant.items():
        refs_o, preds_o = [], []
        refs_s, preds_s = [], []
        for rec in records:
            if asr_judge is not None and Path(rec["wav_path"]).exists():
                wav_arr, sr = load_wav_mono_float32(rec["wav_path"], expected_sr=16000)
                asr_out = asr_judge.transcribe(wav_arr, sample_rate=sr)
                rt_pred = asr_out.text
            else:
                rt_pred = ""

            r_s = normalize_lingala_asr(rec["verbalized_text"], canonical_ortho=False)
            p_s = normalize_lingala_asr(rt_pred, canonical_ortho=False)
            r_o = normalize_lingala_asr(rec["verbalized_text"], canonical_ortho=True)
            p_o = normalize_lingala_asr(rt_pred, canonical_ortho=True)
            rec["roundtrip_asr_text"] = rt_pred
            if asr_judge is not None and r_o:
                rec["roundtrip_wer_ortho"] = round(jiwer.wer(r_o, p_o), 4)
                rec["roundtrip_cer_ortho"] = round(jiwer.cer(r_o, p_o), 4)
                refs_s.append(r_s)
                preds_s.append(p_s)
                refs_o.append(r_o)
                preds_o.append(p_o)
            mos_rows.append(
                {
                    "variant": variant,
                    "id": rec["id"],
                    "category": rec["category"],
                    "text_ln": rec["verbalized_text"],
                    "wav_path": sanitize_path(rec["wav_path"]),
                    "mos_naturalness_1_5": "",
                    "mos_intelligibility_1_5": "",
                    "notes": "",
                }
            )

        n = len(records)
        summary = {
            "brick": "tts",
            "n_samples": n,
            "model": meta,
            "metrics": {
                "roundtrip_wer_strict": round(jiwer.wer(refs_s, preds_s), 4) if refs_s else None,
                "roundtrip_cer_strict": round(jiwer.cer(refs_s, preds_s), 4) if refs_s else None,
                "roundtrip_wer_ortho": round(jiwer.wer(refs_o, preds_o), 4) if refs_o else None,
                "roundtrip_cer_ortho": round(jiwer.cer(refs_o, preds_o), 4) if refs_o else None,
                "mean_rms": round(sum(r["rms"] for r in records) / max(1, n), 4),
                "clipping_rate": round(sum(r["clipped"] for r in records) / max(1, n), 4),
                "mean_silence_ratio": round(sum(r["silence_ratio"] for r in records) / max(1, n), 3),
                "mean_chars_per_sec": round(sum(r["chars_per_sec"] for r in records) / max(1, n), 2),
                "empty_audio_rate": round(sum(1 for r in records if r["audio_duration_s"] <= 0) / max(1, n), 4),
            },
            "system": {
                "latency_ms": summarize_numeric([r["latency_ms"] for r in records]),
                "rtf": summarize_numeric([r["rtf"] for r in records]),
                "audio_duration_s": summarize_numeric([r["audio_duration_s"] for r in records]),
                "peak_vram_mb": peak_vram,
                "rss_mb": rss,
            },
        }
        records.sort(key=lambda d: d.get("roundtrip_cer_ortho", 0.0), reverse=True)
        save_eval_artifacts(out_dir, f"tts_{variant}", summary, records)
        m = summary["metrics"]
        sy = summary["system"]
        print(
            f"  [{variant:18s}] RT-WER={m['roundtrip_wer_ortho']:.2%} RT-CER={m['roundtrip_cer_ortho']:.2%} "
            f"clip={m['clipping_rate']:.1%} speed={m['mean_chars_per_sec']:.1f}ch/s "
            f"p50={sy['latency_ms']['p50']:.0f}ms RTF={sy['rtf']['p50']:.3f}"
        )

    if asr_judge is not None:
        asr_judge.unload()
        free_memory()

    mos_csv = out_dir / "mos_listening_sheet.csv"
    if mos_rows:
        with mos_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(mos_rows[0].keys()))
            writer.writeheader()
            writer.writerows(mos_rows)
        print(f"\n[TTS] Feuille d'écoute MOS prête : {mos_csv}")
    print(f"[TTS] Résultats écrits dans : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
