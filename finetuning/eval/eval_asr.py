#!/usr/bin/env python3
"""Évaluation comparative Brique 1 (ASR) : Modèle Full FP16 vs CT2 Quantifié déployé.

Exemples :
  env/bin/python finetuning/eval/eval_asr.py --datasets fleurs lingala_tts lingala_1hr --limit 100
  env/bin/python finetuning/eval/eval_asr.py --variants full_fp16 quant_ct2_gpu quant_ct2_cpu --datasets fleurs lingala_tts --limit 0
"""

from __future__ import annotations

import argparse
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
    is_start_clipped,
    normalize_lingala_asr,
    reset_gpu_peak,
    resolve_hf_snapshot,
    save_eval_artifacts,
)
from pipeline.asr import FasterWhisperASRAdapter  # noqa: E402
from pipeline.config import ASRConfig  # noqa: E402
from pipeline.metrics import summarize_numeric  # noqa: E402

DATASET_SPECS: dict[str, tuple[str, str | None, str, str]] = {
    "fleurs": ("google/fleurs", "ln_cd", "test", "transcription"),
    "lingala_tts": ("KasuleTrevor/Lingala_TTS", None, "test", "transcript"),
    "lingala_1hr": ("KasuleTrevor/lingala_1hr", None, "validation", "text"),
}


def load_audio_dataset(name: str, limit: int = 0) -> list[dict[str, Any]]:
    from datasets import Audio, Dataset, load_dataset

    repo, cfg, split, ref_col = DATASET_SPECS[name]
    ds = None
    if name == "fleurs":
        arrow_matches = sorted(
            (Path.home() / ".cache/huggingface/datasets/google___fleurs").glob(f"ln_cd/*/*/fleurs-{split}.arrow")
        )
        if arrow_matches:
            ds = Dataset.from_file(str(arrow_matches[-1]))
            ds = ds.cast_column("audio", Audio(sampling_rate=16_000))
    if ds is None:
        ds = load_dataset(repo, cfg, split=split, streaming=True)
        ds = ds.cast_column("audio", Audio(sampling_rate=16_000))
    rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(ds):
        ref = (ex.get(ref_col) or "").strip()
        if not ref:
            continue
        arr = np.asarray(ex["audio"]["array"], dtype=np.float32).squeeze()
        sr = int(ex["audio"]["sampling_rate"])
        rows.append(
            {
                "id": f"{name}_{idx}",
                "audio": arr,
                "sr": sr,
                "duration_s": round(len(arr) / float(sr), 3) if sr > 0 else 0.0,
                "ref_raw": ref,
            }
        )
        if limit > 0 and len(rows) >= limit:
            break
    return rows


class FullHFWhisperRunner:
    """Wrapper PyTorch FP16 pour Sunbird/SunflowerASR-51-african-languages (référence non quantifiée)."""

    def __init__(self, repo_id: str = "Sunbird/SunflowerASR-51-african-languages", beam_size: int = 3) -> None:
        self.repo_id = repo_id
        self.model_path = resolve_hf_snapshot(repo_id)
        self.beam_size = beam_size
        self._processor = None
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        self._model = WhisperForConditionalGeneration.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=torch.float16,
        ).to("cuda:0")
        self._model.eval()

    def unload(self) -> None:
        del self._model
        del self._processor
        self._model = None
        self._processor = None
        free_memory()

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> tuple[str, float]:
        import torch

        self.load()
        assert self._processor is not None and self._model is not None
        t0 = time.perf_counter()
        # Découpage simple en fenêtres de 29s si un audio dépasse 30s (limite Whisper).
        chunk_len = 29 * sr
        chunks = [audio[i : i + chunk_len] for i in range(0, len(audio), chunk_len)] or [audio]
        texts: list[str] = []
        with torch.inference_mode():
            for ch in chunks:
                inputs = self._processor(ch, sampling_rate=sr, return_tensors="pt")
                feats = inputs["input_features"].to("cuda:0", dtype=torch.float16)
                gen_ids = self._model.generate(
                    feats,
                    language="ln",
                    task="transcribe",
                    num_beams=self.beam_size,
                    max_new_tokens=224,
                    temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                    compression_ratio_threshold=2.4,
                    logprob_threshold=-1.0,
                    no_speech_threshold=0.6,
                    condition_on_prev_tokens=False,
                )
                txt = self._processor.batch_decode(
                    gen_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()
                if txt:
                    texts.append(txt)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return " ".join(texts).strip(), latency_ms


def build_asr_variant(variant: str) -> tuple[Any, dict[str, Any]]:
    ct2_path = str(ROOT_DIR / "models" / "sunflowers-ct2-int8")
    if variant == "full_fp16":
        runner = FullHFWhisperRunner(beam_size=3)
        meta = {
            "variant": variant,
            "precision": "fp16_pytorch",
            "model_path": runner.model_path,
            "device": "cuda",
            "beam_size": 3,
            "vad_filter": False,
        }
        return runner, meta
    if variant == "quant_ct2_gpu":
        cfg = ASRConfig(
            backend="faster_whisper",
            model_path=ct2_path,
            language="ln",
            device="cuda",
            compute_type="int8_float16",
            beam_size=3,
            vad_filter=True,
            vad_threshold=0.35,
            vad_speech_pad_ms=400,
            vad_min_silence_duration_ms=500,
            condition_on_previous_text=False,
        )
        return FasterWhisperASRAdapter(cfg), {
            "variant": variant,
            "precision": "int8_float16_ct2",
            "model_path": ct2_path,
            "device": "cuda",
            "beam_size": 3,
            "vad_filter": True,
            "without_timestamps": True,
            "leading_silence_pad_ms": 250,
        }
    if variant == "quant_ct2_gpu_novad":
        cfg = ASRConfig(
            backend="faster_whisper",
            model_path=ct2_path,
            language="ln",
            device="cuda",
            compute_type="int8_float16",
            beam_size=3,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return FasterWhisperASRAdapter(cfg), {
            "variant": variant,
            "precision": "int8_float16_ct2",
            "model_path": ct2_path,
            "device": "cuda",
            "beam_size": 3,
            "vad_filter": False,
            "without_timestamps": True,
        }
    if variant == "quant_ct2_cpu":
        cfg = ASRConfig(
            backend="faster_whisper",
            model_path=ct2_path,
            language="ln",
            device="cpu",
            compute_type="int8",
            beam_size=1,
            cpu_threads=4,
            vad_filter=True,
            vad_threshold=0.35,
            vad_speech_pad_ms=400,
            vad_min_silence_duration_ms=500,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return FasterWhisperASRAdapter(cfg), {
            "variant": variant,
            "precision": "int8_ct2_cpu",
            "model_path": ct2_path,
            "device": "cpu",
            "beam_size": 1,
            "vad_filter": True,
            "without_timestamps": True,
            "leading_silence_pad_ms": 250,
        }
    raise ValueError(f"Variante ASR inconnue : {variant}")


def evaluate_variant_on_dataset(
    runner: Any,
    meta: dict[str, Any],
    dataset_name: str,
    rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    refs_strict, preds_strict = [], []
    refs_ortho, preds_ortho = [], []
    latencies_ms: list[float] = []
    rtfs: list[float] = []
    details: list[dict[str, Any]] = []
    n_start_clipped = 0
    n_catastrophic = 0
    n_empty = 0

    reset_gpu_peak()
    for ex in rows:
        if isinstance(runner, FullHFWhisperRunner):
            pred_raw, lat_ms = runner.transcribe(ex["audio"], sr=ex["sr"])
        else:
            out = runner.transcribe(ex["audio"], sample_rate=ex["sr"])
            pred_raw, lat_ms = out.text, out.latency_ms

        dur = ex["duration_s"]
        rtf = (lat_ms / 1000.0) / dur if dur > 0 else 0.0
        latencies_ms.append(lat_ms)
        rtfs.append(rtf)

        r_strict = normalize_lingala_asr(ex["ref_raw"], canonical_ortho=False)
        p_strict = normalize_lingala_asr(pred_raw, canonical_ortho=False)
        r_ortho = normalize_lingala_asr(ex["ref_raw"], canonical_ortho=True)
        p_ortho = normalize_lingala_asr(pred_raw, canonical_ortho=True)
        if not r_strict:
            continue

        refs_strict.append(r_strict)
        preds_strict.append(p_strict)
        refs_ortho.append(r_ortho)
        preds_ortho.append(p_ortho)

        w_strict = jiwer.wer(r_strict, p_strict)
        w_ortho = jiwer.wer(r_ortho, p_ortho)
        c_ortho = jiwer.cer(r_ortho, p_ortho)
        clipped = is_start_clipped(r_ortho, p_ortho)
        if clipped:
            n_start_clipped += 1
        if not p_strict:
            n_empty += 1
        if w_ortho >= 1.0 or not p_strict:
            n_catastrophic += 1

        details.append(
            {
                "id": ex["id"],
                "duration_s": dur,
                "latency_ms": round(lat_ms, 2),
                "rtf": round(rtf, 4),
                "ref": r_strict,
                "pred": p_strict,
                "wer_strict": round(w_strict, 4),
                "wer_ortho": round(w_ortho, 4),
                "cer_ortho": round(c_ortho, 4),
                "start_clipped": clipped,
            }
        )

    m_strict = jiwer.process_words(refs_strict, preds_strict)
    m_ortho = jiwer.process_words(refs_ortho, preds_ortho)
    n = len(details)
    summary = {
        "brick": "asr",
        "dataset": dataset_name,
        "n_samples": n,
        "n_ref_words": m_strict.hits + m_strict.substitutions + m_strict.deletions,
        "model": meta,
        "metrics": {
            "wer_strict": round(m_strict.wer, 4),
            "cer_strict": round(jiwer.cer(refs_strict, preds_strict), 4),
            "wer_ortho": round(m_ortho.wer, 4),
            "cer_ortho": round(jiwer.cer(refs_ortho, preds_ortho), 4),
            "substitutions_ortho": m_ortho.substitutions,
            "deletions_ortho": m_ortho.deletions,
            "insertions_ortho": m_ortho.insertions,
            "start_clipped_rate": round(n_start_clipped / max(1, n), 4),
            "empty_rate": round(n_empty / max(1, n), 4),
            "catastrophic_rate": round(n_catastrophic / max(1, n), 4),
        },
        "system": {
            "latency_ms": summarize_numeric(latencies_ms),
            "rtf": summarize_numeric(rtfs),
            "peak_vram_mb": get_gpu_peak_mb(),
            "rss_mb": get_rss_mb(),
        },
    }
    details.sort(key=lambda d: d["wer_ortho"], reverse=True)
    save_eval_artifacts(out_dir, f"asr_{meta['variant']}_{dataset_name}", summary, details)
    return summary


def main() -> int:
    ensure_cuda_libs_env()
    parser = argparse.ArgumentParser(description="Benchmark ASR Full FP16 vs CT2 Quantifié")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_fp16", "quant_ct2_gpu", "quant_ct2_cpu"],
        choices=["full_fp16", "quant_ct2_gpu", "quant_ct2_gpu_novad", "quant_ct2_cpu"],
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["lingala_tts", "fleurs", "lingala_1hr"],
        choices=list(DATASET_SPECS.keys()),
    )
    parser.add_argument("--limit", type=int, default=60, help="Nb max d'échantillons par dataset (0 = tout)")
    parser.add_argument("--output-dir", default=str(EVAL_RESULTS_DIR / "asr"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    print(f"[ASR] Chargement des datasets {args.datasets} (limit={args.limit})...")
    loaded_datasets: dict[str, list[dict[str, Any]]] = {}
    for ds_name in args.datasets:
        t0 = time.perf_counter()
        loaded_datasets[ds_name] = load_audio_dataset(ds_name, limit=args.limit)
        print(f"  - {ds_name}: {len(loaded_datasets[ds_name])} audios chargés en {time.perf_counter() - t0:.1f}s")

    for variant in args.variants:
        print(f"\n=== [ASR] Variante : {variant} ===")
        runner, meta = build_asr_variant(variant)
        runner.load()
        # Warmup sur le 1er audio pour stabiliser les temps CUDA/CT2
        first_ds = loaded_datasets[args.datasets[0]]
        if first_ds:
            if isinstance(runner, FullHFWhisperRunner):
                runner.transcribe(first_ds[0]["audio"], sr=first_ds[0]["sr"])
            else:
                runner.transcribe(first_ds[0]["audio"], sample_rate=first_ds[0]["sr"])

        for ds_name in args.datasets:
            s = evaluate_variant_on_dataset(runner, meta, ds_name, loaded_datasets[ds_name], out_dir)
            m = s["metrics"]
            sy = s["system"]
            print(
                f"  [{variant:18s} | {ds_name:12s} | N={s['n_samples']:3d}] "
                f"WER={m['wer_strict']:.2%} (ortho={m['wer_ortho']:.2%}) "
                f"CER={m['cer_strict']:.2%} (ortho={m['cer_ortho']:.2%}) "
                f"clip={m['start_clipped_rate']:.1%} "
                f"p50={sy['latency_ms']['p50']:.0f}ms RTF={sy['rtf']['p50']:.3f}"
            )
        runner.unload()
        free_memory()

    print(f"\n[ASR] Résultats écrits dans : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
