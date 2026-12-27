#!/usr/bin/env python3
"""Compare objectivement NLLB baseline CT2 vs NLLB fine-tuné CT2 sur 3 jeux de test STRICTEMENT hors-entraînement.

Jeux de test (0 fuite vérifiée) :
  1. FLORES+ devtest (4 directions : lin->eng, eng->lin, lin->fra, fra->lin)
  2. Djioni RDC docs 0..19 (fra->lin, lin->fra — aligné avec le benchmark baseline)
  3. Congo Everyday Test (80 phrases officielles `Dataset-Lingala-Alpaca-LLM-inverse` test, 4 directions)
  4. Cas réels du pipeline (campagne de dépistage, fièvre, eau potable, Premier ministre RDC)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from sacrebleu.metrics import BLEU, CHRF, TER

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetuning.eval.common import EVAL_RESULTS_DIR, ROOT_DIR, ensure_cuda_libs_env, free_memory, sanitize_path  # noqa: E402
from finetuning.eval.eval_ttt import load_djioni_sentence_pairs, load_flores_pairs  # noqa: E402
from pipeline.config import TranslatorConfig  # noqa: E402
from pipeline.metrics import summarize_numeric  # noqa: E402
from pipeline.text_clean import detect_morphological_degeneration, detect_source_leaks  # noqa: E402
from pipeline.translator import NLLBCT2TranslatorAdapter  # noqa: E402

PIPELINE_PROBES: list[tuple[str, str, str]] = [
    ("lin_Latn", "eng_Latn", "Ndenge nini nakoki kokende kosala ekzamɛ ya dépistage na kampanye ya libateli ya nzoto?"),
    ("eng_Latn", "lin_Latn", "To get tested in a health campaign, check local health clinics, hospitals, or community health centers offering free or low-cost testing."),
    ("eng_Latn", "lin_Latn", "If someone has a high fever, give them plenty of clean drinking water, let them rest, and go to a clinic if the fever lasts more than two days."),
    ("eng_Latn", "lin_Latn", "To get tested for a health campaign locally, you can search for tests and vaccines near you including tests for HIV, STI, and hepatitis and vaccines for HPV and hepatitis through the CDC's Get Tested page."),
    ("fra_Latn", "lin_Latn", "Pour faire un dépistage lors d'une campagne de santé, renseignez-vous auprès du centre de santé ou de l'hôpital de votre quartier, apportez une pièce d'identité si demandée et suivez les consignes du personnel soignant."),
    ("fra_Latn", "lin_Latn", "La prévalence de la malnutrition chronique chez les enfants de moins de cinq ans a des conséquences irréversibles sur leur développement physique et intellectuel."),
]


def load_congo_test(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_ct2(model_path: str, jobs: list[tuple[str, str, str, list[dict[str, str]]]]) -> dict[str, dict[str, Any]]:
    cfg = TranslatorConfig(
        backend="nllb_ct2",
        model_path=model_path,
        device="cuda",
        compute_type="int8_float16",
        beam_size=3,
        max_decoding_length=160,
        split_sentences=True,
        fix_mistral_regex=False,
    )
    adapter = NLLBCT2TranslatorAdapter(cfg)
    adapter.load()
    adapter.translate("Mbote ndeko.", "lin_Latn", "eng_Latn")  # warmup

    chrf_m = CHRF(word_order=2)
    out: dict[str, dict[str, Any]] = {}
    for ds_name, src_l, tgt_l, rows in jobs:
        preds, refs, lats = [], [], []
        n_leaks, n_degen = 0, 0
        for r in rows:
            res = adapter.translate(r["src"], src_lang=src_l, tgt_lang=tgt_l)
            preds.append(res.text)
            refs.append(r["ref"])
            lats.append(res.latency_ms)
            if tgt_l.startswith("lin") and detect_source_leaks(res.text, pivot_lang=src_l):
                n_leaks += 1
            if detect_morphological_degeneration(res.text):
                n_degen += 1
        key = f"{ds_name}|{src_l}->{tgt_l}"
        out[key] = {
            "dataset": ds_name,
            "direction": f"{src_l}->{tgt_l}",
            "n": len(rows),
            "chrf++": round(chrf_m.corpus_score(preds, [refs]).score, 2),
            "bleu": round(BLEU().corpus_score(preds, [refs]).score, 2),
            "ter": round(TER().corpus_score(preds, [refs]).score, 2),
            "leak_rate": round(n_leaks / max(1, len(rows)), 4),
            "degen_rate": round(n_degen / max(1, len(rows)), 4),
            "p50_ms": round(summarize_numeric(lats)["p50"], 1),
        }

    # Sondes qualitatives pipeline
    probe_outs = []
    for sl, tl, txt in PIPELINE_PROBES:
        res = adapter.translate(txt, src_lang=sl, tgt_lang=tl)
        probe_outs.append({"dir": f"{sl}->{tl}", "src": txt, "pred": res.text, "ms": res.latency_ms})
    out["_probes"] = {"items": probe_outs}

    adapter.unload()
    free_memory()
    return out


def main() -> int:
    ensure_cuda_libs_env()
    parser = argparse.ArgumentParser(description="Comparaison NLLB Baseline vs Fine-tuné (CT2 int8_float16)")
    parser.add_argument("--baseline", default=str(ROOT_DIR / "models" / "nllb-ct2-int8"))
    parser.add_argument("--finetuned", default=str(ROOT_DIR / "models" / "nllb-ft-v1-ct2-int8"))
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "finetuning" / "data" / "ttt_v1"))
    parser.add_argument("--flores-limit", type=int, default=200)
    parser.add_argument("--djioni-limit", type=int, default=50)
    parser.add_argument("--out-md", default=str(EVAL_RESULTS_DIR / "ttt" / "COMPARE_BASELINE_VS_FT_V1.md"))
    args = parser.parse_args()

    jobs: list[tuple[str, str, str, list[dict[str, str]]]] = []
    print(f"[EVAL] Chargement des 3 jeux de test stricts (FLORES+ devtest N={args.flores_limit}, Djioni N={args.djioni_limit}, Congo Everyday)...")
    for sl, tl in [("lin_Latn", "eng_Latn"), ("eng_Latn", "lin_Latn"), ("lin_Latn", "fra_Latn"), ("fra_Latn", "lin_Latn")]:
        jobs.append(("flores_devtest", sl, tl, load_flores_pairs(sl, tl, split="devtest", limit=args.flores_limit)))

    dj_fr_ln = load_djioni_sentence_pairs("fr", "lin", limit=args.djioni_limit)
    dj_ln_fr = [{"id": r["id"], "src": r["ref"], "ref": r["src"]} for r in dj_fr_ln]
    jobs.append(("djioni_heldout", "fra_Latn", "lin_Latn", dj_fr_ln))
    jobs.append(("djioni_heldout", "lin_Latn", "fra_Latn", dj_ln_fr))

    congo_path = Path(args.data_dir) / "test_congo_everyday.jsonl"
    if congo_path.exists():
        congo = load_congo_test(congo_path)
        jobs.append(("congo_everyday", "fra_Latn", "lin_Latn", [{"id": r["id"], "src": r["fr"], "ref": r["lin"]} for r in congo]))
        jobs.append(("congo_everyday", "lin_Latn", "fra_Latn", [{"id": r["id"], "src": r["lin"], "ref": r["fr"]} for r in congo]))
        congo_en = [r for r in congo if r.get("en")]
        if congo_en:
            jobs.append(("congo_everyday", "eng_Latn", "lin_Latn", [{"id": r["id"], "src": r["en"], "ref": r["lin"]} for r in congo_en]))
            jobs.append(("congo_everyday", "lin_Latn", "eng_Latn", [{"id": r["id"], "src": r["lin"], "ref": r["en"]} for r in congo_en]))

    print(f"[EVAL] 1/2 — Baseline : {args.baseline}")
    base_res = eval_ct2(args.baseline, jobs)
    print(f"[EVAL] 2/2 — Fine-tuné : {args.finetuned}")
    ft_res = eval_ct2(args.finetuned, jobs)

    lines = [
        "# Comparaison TTT NLLB-200 CT2 — Baseline vs Fine-tuné LoRA (`nllb-ft-v1`)",
        "",
        f"- **Date** : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Baseline** : `{sanitize_path(args.baseline)}`",
        f"- **Fine-tuné** : `{sanitize_path(args.finetuned)}`",
        "",
        "## 1. Scores quantitatifs (jeux de test 100 % hors-entraînement)",
        "",
        "| Dataset (test pur) | Direction | N | Base chrF++ | FT chrF++ | Δ chrF++ | Base BLEU | FT BLEU | Δ BLEU | Fuites FT | Boucles FT | p50 FT (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    deltas_chrf: list[float] = []
    deltas_bleu: list[float] = []
    for key in [k for k in base_res if k != "_probes"]:
        b, f = base_res[key], ft_res[key]
        dc = f["chrf++"] - b["chrf++"]
        db = f["bleu"] - b["bleu"]
        deltas_chrf.append(dc)
        deltas_bleu.append(db)
        lines.append(
            f"| `{b['dataset']}` | `{b['direction']}` | {b['n']} "
            f"| {b['chrf++']:.2f} | **{f['chrf++']:.2f}** | **{dc:+.2f}** "
            f"| {b['bleu']:.2f} | **{f['bleu']:.2f}** | **{db:+.2f}** "
            f"| {f['leak_rate']:.1%} | {f['degen_rate']:.1%} | {f['p50_ms']:.0f} |"
        )
    lines.extend(
        [
            "",
            f"- **Gain moyen global** : **{sum(deltas_chrf)/len(deltas_chrf):+.2f} chrF++** | **{sum(deltas_bleu)/len(deltas_bleu):+.2f} BLEU**",
            "",
            "## 2. Sondes qualitatives du pipeline réel (Avant vs Après)",
            "",
        ]
    )
    for bp, fp in zip(base_res["_probes"]["items"], ft_res["_probes"]["items"]):
        lines.append(f"### `{bp['dir']}`")
        lines.append(f"- **SRC** : {bp['src']}")
        lines.append(f"- **Baseline** : {bp['pred']}")
        lines.append(f"- **Fine-tuné** : {fp['pred']}")
        lines.append("")

    report = "\n".join(lines)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report, encoding="utf-8")
    (out_md.with_suffix(".json")).write_text(
        json.dumps({"baseline": base_res, "finetuned": ft_res}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report)
    print(f"\nRapport écrit : {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
