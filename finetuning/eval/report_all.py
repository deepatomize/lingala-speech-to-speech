#!/usr/bin/env python3
"""Consolide les résultats Full vs Quantifié des 4 briques en un rapport Markdown unique."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetuning.eval.common import EVAL_RESULTS_DIR  # noqa: E402
from pipeline.config import detect_hardware  # noqa: E402


def load_latest(brick_dir: Path) -> list[dict[str, Any]]:
    if not brick_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(brick_dir.glob("*_latest_summary.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def _fmt_pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.2f} %"


def _fmt_num(v: float | None, dec: int = 1) -> str:
    return "-" if v is None else f"{v:.{dec}f}"


def build_report(base_dir: Path) -> str:
    hw = detect_hardware()
    lines = [
        "# Rapport d'Évaluation Modulaire — Modèles Full vs Quantifiés (Déployés)",
        "",
        f"- **Date** : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Matériel** : CUDA=`{hw['cuda_available']}` ({hw['gpu_count']} GPU)"
        + (f" — {hw['gpus'][0]['name']} ({hw['gpus'][0]['total_vram_mb']} Mo VRAM)" if hw["gpus"] else ""),
        "",
    ]

    # 1. ASR
    asr_rows = load_latest(base_dir / "asr")
    lines.append("## 1. Brique ASR (Sunbird SunflowerASR — Full FP16 vs CT2 Quantifié)")
    lines.append("")
    if asr_rows:
        # Index des références full_fp16 par dataset pour calculer Delta WER
        full_by_ds = {
            r["dataset"]: r["metrics"]["wer_ortho"]
            for r in asr_rows
            if r["model"].get("variant") == "full_fp16"
        }
        lines.extend(
            [
                "| Dataset | Variante | Précision | N | WER strict | WER ortho | Δ WER ortho | CER ortho | Début rogné | Latence p50 (ms) | RTF p50 | Pic VRAM (Mo) | Verdict |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in sorted(asr_rows, key=lambda x: (x["dataset"], x["model"].get("variant", ""))):
            m = r["metrics"]
            sy = r["system"]
            var = r["model"].get("variant", "?")
            ref_w = full_by_ds.get(r["dataset"])
            if var == "full_fp16" or ref_w is None:
                delta_str = "réf."
                verdict = "REF"
            else:
                delta_pts = (m["wer_ortho"] - ref_w) * 100.0
                delta_str = f"{delta_pts:+.2f} pt"
                verdict = "PASS" if delta_pts <= 1.5 else "WARN"
            lines.append(
                f"| `{r['dataset']}` | `{var}` | `{r['model'].get('precision', '-')}` | {r['n_samples']} "
                f"| {_fmt_pct(m['wer_strict'])} | **{_fmt_pct(m['wer_ortho'])}** | {delta_str} "
                f"| {_fmt_pct(m['cer_ortho'])} | {_fmt_pct(m['start_clipped_rate'])} "
                f"| {_fmt_num(sy['latency_ms'].get('p50'), 0)} | {_fmt_num(sy['rtf'].get('p50'), 3)} "
                f"| {_fmt_num(sy.get('peak_vram_mb'), 0)} | {verdict} |"
            )
    else:
        lines.append("_Aucun résultat ASR trouvé._")
    lines.append("")

    # 2. TTT
    ttt_rows = load_latest(base_dir / "ttt")
    lines.append("## 2. Brique TTT Bidirectionnel (NLLB-200-600M — Full FP16 vs CT2 Quantifié)")
    lines.append("")
    if ttt_rows:
        full_by_key = {
            (r["dataset"], r["direction"]): r["metrics"]["chrf++"]
            for r in ttt_rows
            if r["model"].get("variant") == "full_fp16"
        }
        lines.extend(
            [
                "| Dataset | Direction | Variante | N | chrF++ | Δ chrF++ | BLEU | TER | Fuites | Boucles | Ratio long. | p50 (ms) | Verdict |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in sorted(ttt_rows, key=lambda x: (x["dataset"], x["direction"], x["model"].get("variant", ""))):
            m = r["metrics"]
            sy = r["system"]
            var = r["model"].get("variant", "?")
            ref_c = full_by_key.get((r["dataset"], r["direction"]))
            if var == "full_fp16" or ref_c is None:
                delta_str = "réf."
                verdict = "REF"
            else:
                dc = m["chrf++"] - ref_c
                delta_str = f"{dc:+.2f}"
                verdict = "PASS" if (dc >= -1.0 and m["degeneration_rate"] == 0.0) else "WARN"
            lines.append(
                f"| `{r['dataset']}` | `{r['direction']}` | `{var}` | {r['n_samples']} "
                f"| **{_fmt_num(m['chrf++'], 2)}** | {delta_str} | {_fmt_num(m['bleu'], 2)} | {_fmt_num(m['ter'], 2)} "
                f"| {_fmt_pct(m['source_leak_rate'])} | {_fmt_pct(m['degeneration_rate'])} "
                f"| {_fmt_num(m['mean_length_ratio'], 2)} | {_fmt_num(sy['latency_ms'].get('p50'), 0)} | {verdict} |"
            )
    else:
        lines.append("_Aucun résultat TTT trouvé._")
    lines.append("")

    # 3. TTS
    tts_rows = load_latest(base_dir / "tts")
    lines.append("## 3. Brique TTS (Simba-TTS-lin — PyTorch FP32 vs ONNX Déployé)")
    lines.append("")
    if tts_rows:
        ref_cer = next(
            (r["metrics"]["roundtrip_cer_ortho"] for r in tts_rows if r["model"].get("variant") == "full_pytorch_gpu"),
            None,
        )
        lines.extend(
            [
                "| Variante | Précision | N | RT-WER (ortho) | RT-CER (ortho) | Δ RT-CER | Clipping | Débit (car/s) | p50 (ms) | RTF p50 | Pic VRAM (Mo) | Verdict |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for r in sorted(tts_rows, key=lambda x: x["model"].get("variant", "")):
            m = r["metrics"]
            sy = r["system"]
            var = r["model"].get("variant", "?")
            cer_v = m.get("roundtrip_cer_ortho")
            if var == "full_pytorch_gpu" or ref_cer is None or cer_v is None:
                delta_str = "réf." if var == "full_pytorch_gpu" else "-"
                verdict = "REF" if var == "full_pytorch_gpu" else "-"
            else:
                d_pts = (cer_v - ref_cer) * 100.0
                delta_str = f"{d_pts:+.2f} pt"
                verdict = "PASS" if (d_pts <= 1.5 and m["clipping_rate"] == 0.0) else "WARN"
            lines.append(
                f"| `{var}` | `{r['model'].get('precision', '-')}` | {r['n_samples']} "
                f"| {_fmt_pct(m.get('roundtrip_wer_ortho'))} | **{_fmt_pct(cer_v)}** | {delta_str} "
                f"| {_fmt_pct(m.get('clipping_rate'))} | {_fmt_num(m.get('mean_chars_per_sec'), 1)} "
                f"| {_fmt_num(sy['latency_ms'].get('p50'), 0)} | {_fmt_num(sy['rtf'].get('p50'), 3)} "
                f"| {_fmt_num(sy.get('peak_vram_mb'), 0)} | {verdict} |"
            )
    else:
        lines.append("_Aucun résultat TTS trouvé._")
    lines.append("")

    # 4. Agent
    agent_rows = load_latest(base_dir / "agent")
    lines.append("## 4. Brique Agent (LLM + Outils — Full FP16 vs Quantifié Q4 Ollama)")
    lines.append("")
    if agent_rows:
        lines.extend(
            [
                "| Variante | Modèle | Précision | Statut | Score Global | QA générique | Calc | Web ancré | Filtre géo US | Mode Privé | Oral Ph2 | p50 (ms) | TTFT p50 |",
                "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sorted(agent_rows, key=lambda x: x["model"].get("variant", "")):
            var = r["model"].get("variant", "?")
            if r.get("status") != "ok":
                lines.append(
                    f"| `{var}` | `{r['model'].get('model', '-')}` | `{r['model'].get('precision', '-')}` "
                    f"| SKIP ({r.get('skip_reason', '')[:45]}…) | - | - | - | - | - | - | - | - | - |"
                )
                continue
            m = r["metrics"]
            sy = r["system"]
            lines.append(
                f"| `{var}` | `{r['model'].get('model', '-')}` | `{r['model'].get('precision', '-')}` | OK "
                f"| **{_fmt_pct(m.get('overall_pass_rate'))}** | {_fmt_pct(m.get('generic_qa_pass_rate'))} "
                f"| {_fmt_pct(m.get('calculator_pass_rate'))} | {_fmt_pct(m.get('grounded_web_pass_rate'))} "
                f"| {_fmt_pct(m.get('geo_bias_filter_pass_rate'))} | {_fmt_pct(m.get('private_mode_pass_rate'))} "
                f"| {_fmt_pct(m.get('speech_reformat_pass_rate'))} "
                f"| {_fmt_num(sy['latency_ms'].get('p50'), 0)} | {_fmt_num(sy['ttft_ms'].get('p50'), 0)} |"
            )
    else:
        lines.append("_Aucun résultat Agent trouvé._")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    report = build_report(EVAL_RESULTS_DIR)
    out_path = EVAL_RESULTS_DIR / "REPORT_FULL_VS_QUANT.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nRapport consolidé écrit dans : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
