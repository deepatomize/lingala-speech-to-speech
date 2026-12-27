#!/usr/bin/env python3
"""Benchmark reproductible du pipeline vocal Lingala.

Supporte 3 sources d'évaluation :
  1. Manifest JSONL (--manifest data/eval_manifest.example.jsonl)
     Chaque ligne : {"id": "s1", "audio_path": "...", "reference": "..."} ou {"id": "s1", "text_input": "..."}
  2. Dataset HuggingFace/FLEURS local (--hf-disk-path <dossier_arrow>)
  3. Matrice d'expériences optionnelle (--matrix <matrice.yaml>).

Génère :
  - results/<run_tag>/samples_<exp>.jsonl
  - results/<run_tag>/summary.json
  - results/<run_tag>/report.md (prêt à copier dans docs/05_journal_experiences.md)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import detect_hardware, load_config  # noqa: E402
from pipeline.metrics import summarize_numeric  # noqa: E402
from pipeline.orchestrator import LingalaPipeline, PipelineResult  # noqa: E402


def load_samples_from_manifest(manifest_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            base_id = str(item.get("id") or f"sample_{line_no:03d}")
            count = seen_ids.get(base_id, 0) + 1
            seen_ids[base_id] = count
            item["id"] = base_id if count == 1 else f"{base_id}_{count}"
            # Résout un chemin audio relatif par rapport au dossier du manifest
            if item.get("audio_path"):
                ap = Path(item["audio_path"])
                if not ap.is_absolute():
                    ap = (manifest_path.parent / ap).resolve()
                item["audio_path"] = str(ap)
            samples.append(item)
            if limit and len(samples) >= limit:
                break
    return samples


def load_samples_from_hf_disk(
    dataset_path: str,
    split: str = "train",
    limit: int = 20,
    sample_rate: int = 16000,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    import datasets

    #ds_dict = datasets.load_from_disk(dataset_path)
    #################

    ds = datasets.Dataset.from_file(f"{dataset_path}/fleurs-{split}-00000-of-00004.arrow")

    #ds = ds_dict[split] if hasattr(ds_dict, "keys") and split in ds_dict else ds_dict
    ds = ds.cast_column("audio", datasets.Audio(sampling_rate=sample_rate))

    end = min(len(ds), start_index + limit)
    samples: list[dict[str, Any]] = []
    for idx in range(start_index, end):
        row = ds[idx]
        arr = np.asarray(row["audio"]["array"], dtype=np.float32).squeeze()
        samples.append(
            {
                "id": f"fleurs_{split}_{idx}",
                "audio_array": arr,
                "sample_rate": sample_rate,
                "reference": row.get("transcription") or row.get("raw_transcription") or "",
            }
        )
    return samples


def aggregate_results(
    exp_name: str,
    mode: str,
    warmup_ms: dict[str, float],
    results: list[PipelineResult],
) -> dict[str, Any]:
    total_ms = [r.total_latency_ms for r in results]
    overhead_ms = [round(r.total_latency_ms - sum(st.latency_ms for st in r.stages), 2) for r in results]
    end_to_end_rtf = [r.end_to_end_rtf for r in results if r.end_to_end_rtf is not None]
    wers = [r.asr_wer for r in results if r.asr_wer is not None]
    cers = [r.asr_cer for r in results if r.asr_cer is not None]
    trunc_flags = [r.asr_start_truncated for r in results if r.asr_start_truncated is not None]
    leak_count = sum(1 for r in results if r.source_leaks)
    md_disp_total = sum(r.markdown_residues_display for r in results)
    md_speech_total = sum(r.markdown_residues_speech for r in results)
    react_steps_total = sum(r.react_steps for r in results)
    tool_calls_total = sum(len(r.tool_calls) for r in results)

    stage_buckets: dict[str, list[float]] = {}
    stage_rtf_buckets: dict[str, list[float]] = {}
    ttft_values: list[float] = []
    for r in results:
        for st in r.stages:
            stage_buckets.setdefault(st.stage, []).append(st.latency_ms)
            if st.rtf is not None:
                stage_rtf_buckets.setdefault(st.stage, []).append(st.rtf)
            if st.stage == "qa_llm" and st.extra.get("ttft_ms") is not None:
                ttft_values.append(float(st.extra["ttft_ms"]))

    return {
        "experiment": exp_name,
        "mode": mode,
        "samples": len(results),
        "warmup_ms": warmup_ms,
        "total_latency_ms": summarize_numeric(total_ms),
        "overhead_ms": summarize_numeric(overhead_ms),
        "end_to_end_rtf": summarize_numeric(end_to_end_rtf),
        "llm_ttft_ms": summarize_numeric(ttft_values),
        "stages_latency_ms": {k: summarize_numeric(v) for k, v in stage_buckets.items()},
        "stages_rtf": {k: summarize_numeric(v) for k, v in stage_rtf_buckets.items()},
        "asr_wer": summarize_numeric(wers),
        "asr_cer": summarize_numeric(cers),
        "asr_start_truncations": f"{sum(trunc_flags)}/{len(trunc_flags)}" if trunc_flags else "n/a",
        "source_leak_samples": f"{leak_count}/{len(results)}",
        "react_steps_total": react_steps_total,
        "tool_calls_total": tool_calls_total,
        "markdown_residues_display_total": md_disp_total,
        "markdown_residues_speech_total": md_speech_total,
    }


def render_markdown_report(run_tag: str, hw: dict[str, Any], summaries: list[dict[str, Any]]) -> str:
    lines = [
        f"# Rapport de benchmark — `{run_tag}`",
        "",
        f"- **Date** : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **CUDA disponible** : `{hw.get('cuda_available')}` ({hw.get('gpu_count')} GPU)",
    ]
    for gpu in hw.get("gpus", []):
        lines.append(f"  - GPU {gpu['index']} : {gpu['name']} ({gpu['total_vram_mb']} Mo VRAM)")
    lines.extend(
        [
            "",
            "## Comparatif global",
            "",
            "| Expérience | Mode | N | Total p50 (ms) | Total p95 (ms) | Overhead p50 | ASR p50 | TTT_fwd p50 | QA LLM p50 | Reformat p50 | TTT_bwd p50 | TTS p50 | Steps ReAct | Outils | Débuts coupés | Fuites pivot |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for s in summaries:
        st = s["stages_latency_ms"]
        ovh = s.get("overhead_ms", {}).get("p50", 0.0)

        def _p50(key: str) -> str:
            return f"{st[key]['p50']:.1f}" if key in st else "-"

        lines.append(
            f"| `{s['experiment']}` | {s['mode']} | {s['samples']} "
            f"| {s['total_latency_ms']['p50']:.1f} | {s['total_latency_ms']['p95']:.1f} "
            f"| {ovh:.1f} "
            f"| {_p50('asr')} | {_p50('ttt_fwd')} | {_p50('qa_llm')} | {_p50('speech_reformat')} "
            f"| {_p50('ttt_bwd')} | {_p50('tts')} "
            f"| {s['react_steps_total']} | {s['tool_calls_total']} "
            f"| {s['asr_start_truncations']} | {s['source_leak_samples']} |"
        )

    lines.extend(
        [
            "",
            "## Notes d'analyse",
            "- Référence notebook `sts-africa_(1).ipynb` : LLM `CodeAgent` 6 étapes = **136 730 ms** (~66 958 tokens d'entrée cumulés).",
            "- Vérifier le nombre de débuts tronqués (`asr_start_truncations`) avant de choisir `vad_filter=True` vs `False`.",
            "- Vérifier manuellement la qualité Lingala avec 2–3 locuteurs natifs (les métriques automatiques ne remplacent pas la relecture).",
            "",
        ]
    )
    return "\n".join(lines)


def run_experiment(
    base_config_path: Path,
    exp_name: str,
    overrides: dict[str, Any] | None,
    samples: list[dict[str, Any]],
    out_dir: Path,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    cfg = load_config(base_config_path, overrides=overrides)
    cfg.name = exp_name
    pipe = LingalaPipeline(cfg)

    warmup_ms: dict[str, float] = {}
    if cfg.warmup and not skip_warmup:
        warmup_ms = pipe.warmup()

    results: list[PipelineResult] = []
    samples_file = out_dir / f"samples_{exp_name}.jsonl"
    with samples_file.open("w", encoding="utf-8") as fh:
        for sample in samples:
            sid = str(sample["id"])
            ref = sample.get("reference")
            if "audio_array" in sample:
                r = pipe.run(
                    audio=sample["audio_array"],
                    sample_rate=int(sample.get("sample_rate", cfg.asr.sample_rate)),
                    sample_id=sid,
                    reference_text=ref,
                )
            elif sample.get("audio_path"):
                r = pipe.run_from_audio_file(
                    audio_path=sample["audio_path"],
                    sample_id=sid,
                    reference_text=ref,
                )
            else:
                r = pipe.run(
                    text_input=sample.get("text_input", ""),
                    sample_id=sid,
                    reference_text=ref,
                )
            results.append(r)
            fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    pipe.unload_all()
    return aggregate_results(exp_name, cfg.mode, warmup_ms, results)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark du pipeline vocal Lingala")
    parser.add_argument("--config", required=True, help="Chemin du profil YAML de base")
    parser.add_argument("--matrix", help="Optionnel : fichier YAML de matrice d'expériences")
    parser.add_argument("--manifest", help="Manifest JSONL d'échantillons")
    parser.add_argument("--hf-disk-path", default="", help="Optionnel : dossier local Arrow FLEURS (auto-détecté si omis avec --manifest vide)")
    parser.add_argument("--split", default="train", help="Split HF (défaut: train)")
    parser.add_argument("--start-index", type=int, default=50, help="Index de départ HF")
    parser.add_argument("--limit", type=int, default=10, help="Nombre max d'échantillons")
    parser.add_argument("--output-dir", default="results", help="Dossier de sortie des résultats")
    parser.add_argument("--tag", default="", help="Nom du run (défaut: horodaté)")
    parser.add_argument("--skip-warmup", action="store_true")
    args = parser.parse_args()

    if not args.manifest and not args.hf_disk_path:
        parser.error("Fournir --manifest ou --hf-disk-path.")

    base_cfg_path = Path(args.config)
    if args.manifest:
        samples = load_samples_from_manifest(Path(args.manifest), limit=args.limit)
    else:
        print(f"Chargement des échantillons depuis HF disk : {args.hf_disk_path}")
        samples = load_samples_from_hf_disk(
            args.hf_disk_path,
            split=args.split,
            limit=args.limit,
            start_index=args.start_index,
        )

    if not samples:
        print("Aucun échantillon chargé.", file=sys.stderr)
        return 1

    run_tag = args.tag or time.strftime("bench_%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments: list[dict[str, Any]]
    if args.matrix:
        with Path(args.matrix).open("r", encoding="utf-8") as fh:
            raw_matrix = yaml.safe_load(fh) or {}
        experiments = raw_matrix.get("experiments", [])
    else:
        experiments = [{"name": base_cfg_path.stem, "overrides": None}]

    hw = detect_hardware()
    summaries: list[dict[str, Any]] = []
    for exp in experiments:
        exp_name = exp["name"]
        print(f"==> Exécution : {exp_name} ({len(samples)} échantillons)")
        summary = run_experiment(
            base_config_path=base_cfg_path,
            exp_name=exp_name,
            overrides=exp.get("overrides"),
            samples=samples,
            out_dir=out_dir,
            skip_warmup=args.skip_warmup,
        )
        summaries.append(summary)
        print(
            f"    p50={summary['total_latency_ms']['p50']:.1f} ms | "
            f"p95={summary['total_latency_ms']['p95']:.1f} ms | "
            f"react_steps={summary['react_steps_total']} | "
            f"outils={summary['tool_calls_total']} | "
            f"fuites pivot={summary['source_leak_samples']}"
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps({"run_tag": run_tag, "hardware": hw, "summaries": summaries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_path = out_dir / f"report_{run_tag}.md"
    report_path.write_text(render_markdown_report(run_tag, hw, summaries), encoding="utf-8")
    print(f"\nRésultats enregistrés dans : {out_dir}")
    print(f"Rapport Markdown : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
