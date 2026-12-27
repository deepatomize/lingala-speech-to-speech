#!/usr/bin/env python3
"""Évaluation comparative Brique 2 (TTT bidirectionnel) : NLLB-200 Full FP16 vs CT2 Quantifié.

Directions testées :
  - lin_Latn -> eng_Latn & eng_Latn -> lin_Latn (FLORES+ devtest)
  - lin_Latn -> fra_Latn & fra_Latn -> lin_Latn (FLORES+ devtest + Djioni RDC)

Exemples :
  env/bin/python finetuning/eval/eval_ttt.py --limit 100
  env/bin/python finetuning/eval/eval_ttt.py --variants full_fp16 quant_ct2_gpu quant_ct2_cpu --limit 150
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Any

from sacrebleu.metrics import BLEU, CHRF, TER

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetuning.eval.common import (  # noqa: E402
    EVAL_RESULTS_DIR,
    ROOT_DIR,
    ensure_cuda_libs_env,
    free_memory,
    get_gpu_peak_mb,
    get_rss_mb,
    reset_gpu_peak,
    resolve_hf_snapshot,
    save_eval_artifacts,
)
from pipeline.config import TranslatorConfig  # noqa: E402
from pipeline.metrics import summarize_numeric  # noqa: E402
from pipeline.text_clean import detect_morphological_degeneration, detect_source_leaks  # noqa: E402
from pipeline.translator import NLLBCT2TranslatorAdapter, split_text_for_nllb  # noqa: E402


def load_flores_pairs(src_lang: str, tgt_lang: str, split: str = "devtest", limit: int = 100) -> list[dict[str, str]]:
    import os
    from datasets import load_dataset

    tok = os.environ.get("HF_TOKEN") or True
    ds_src = load_dataset("openlanguagedata/flores_plus", src_lang, split=split, streaming=True, token=tok)
    ds_tgt = load_dataset("openlanguagedata/flores_plus", tgt_lang, split=split, streaming=True, token=tok)
    it = zip(ds_src, ds_tgt)
    if limit > 0:
        it = islice(it, limit)
    rows: list[dict[str, str]] = []
    for s, t in it:
        if s["id"] != t["id"]:
            raise ValueError(f"FLORES+ désaligné: {s['id']} != {t['id']}")
        rows.append({"id": f"flores_{s['id']}", "src": s["text"].strip(), "ref": t["text"].strip()})
    return rows


def load_djioni_sentence_pairs(src_col: str, tgt_col: str, limit: int = 60) -> list[dict[str, str]]:
    """Extrait des paires courtes (1-2 phrases alignées) depuis Djioni/llm-rdc-lingala-preview."""
    from datasets import load_dataset

    ds = load_dataset("Djioni/llm-rdc-lingala-preview", split="train", streaming=True)
    rows: list[dict[str, str]] = []
    sent_re = re.compile(r"(?<=[.!?])\s+")
    for item in ds:
        fr_sents = [s.strip() for s in sent_re.split((item.get("fr") or "").replace("\n", " ")) if len(s.strip()) >= 25]
        ln_sents = [s.strip() for s in sent_re.split((item.get("lin") or "").replace("\n", " ")) if len(s.strip()) >= 25]
        # Ne garde que les documents où les 1res phrases sont alignées en nombre proche (évite le bruit)
        if not fr_sents or not ln_sents:
            continue
        if abs(len(fr_sents) - len(ln_sents)) <= 1:
            for k, (fs, ls) in enumerate(zip(fr_sents, ln_sents)):
                if len(fs) > 260 or len(ls) > 260:
                    continue
                src = fs if src_col == "fr" else ls
                ref = ls if tgt_col == "lin" else fs
                rows.append({"id": f"{item.get('id', 'dj')}_s{k}", "src": src, "ref": ref})
                if limit > 0 and len(rows) >= limit:
                    return rows
    return rows


class FullHFNLLBRunner:
    """Wrapper PyTorch FP16 pour facebook/nllb-200-distilled-600M (référence non quantifiée)."""

    def __init__(self, repo_id: str = "facebook/nllb-200-distilled-600M", beam_size: int = 3) -> None:
        self.repo_id = repo_id
        self.model_path = resolve_hf_snapshot(repo_id, required_file="config.json")
        self.beam_size = beam_size
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        # Garde-fou critique : jamais fix_mistral_regex=True sur NLLB sous transformers 5.x
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=torch.float16,
        ).to("cuda:0")
        self._model.eval()

    def unload(self) -> None:
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None
        free_memory()

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> tuple[str, float]:
        import torch

        self.load()
        assert self._tokenizer is not None and self._model is not None
        t0 = time.perf_counter()
        segments, line_counts = split_text_for_nllb(text)
        if not segments:
            return "", 0.0
        self._tokenizer.src_lang = src_lang
        bos_id = self._tokenizer.convert_tokens_to_ids(tgt_lang)
        inputs = self._tokenizer(segments, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda:0")
        max_src = int(inputs["input_ids"].shape[-1])
        max_new = min(160, max(48, int(max_src * 2.5) + 20))
        with torch.inference_mode():
            gen = self._model.generate(
                **inputs,
                forced_bos_token_id=bos_id,
                num_beams=self.beam_size,
                max_new_tokens=max_new,
                no_repeat_ngram_size=3,
            )
        decoded = [s.strip() for s in self._tokenizer.batch_decode(gen, skip_special_tokens=True)]
        out_lines: list[str] = []
        cursor = 0
        for count in line_counts:
            out_lines.append(" ".join(decoded[cursor : cursor + count]).strip())
            cursor += count
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return "\n".join(out_lines).strip(), latency_ms


def build_ttt_variant(variant: str) -> tuple[Any, dict[str, Any]]:
    ct2_path = str(ROOT_DIR / "models" / "nllb-ct2-int8")
    if variant == "full_fp16":
        runner = FullHFNLLBRunner(beam_size=3)
        return runner, {
            "variant": variant,
            "precision": "fp16_pytorch",
            "model_path": runner.model_path,
            "device": "cuda",
            "beam_size": 3,
            "split_sentences": True,
        }
    if variant == "quant_ct2_gpu":
        cfg = TranslatorConfig(
            backend="nllb_ct2",
            model_path=ct2_path,
            device="cuda",
            compute_type="int8_float16",
            beam_size=3,
            max_decoding_length=160,
            split_sentences=True,
            fix_mistral_regex=False,
        )
        return NLLBCT2TranslatorAdapter(cfg), {
            "variant": variant,
            "precision": "int8_float16_ct2",
            "model_path": ct2_path,
            "device": "cuda",
            "beam_size": 3,
            "split_sentences": True,
            "anti_degeneration_guard": True,
        }
    if variant == "quant_ct2_cpu":
        cfg = TranslatorConfig(
            backend="nllb_ct2",
            model_path=ct2_path,
            device="cpu",
            compute_type="int8",
            beam_size=2,
            cpu_threads=4,
            max_decoding_length=140,
            split_sentences=True,
            fix_mistral_regex=False,
        )
        return NLLBCT2TranslatorAdapter(cfg), {
            "variant": variant,
            "precision": "int8_ct2_cpu",
            "model_path": ct2_path,
            "device": "cpu",
            "beam_size": 2,
            "split_sentences": True,
            "anti_degeneration_guard": True,
        }
    raise ValueError(f"Variante TTT inconnue : {variant}")


def evaluate_direction(
    runner: Any,
    meta: dict[str, Any],
    dataset_tag: str,
    src_lang: str,
    tgt_lang: str,
    rows: list[dict[str, str]],
    out_dir: Path,
) -> dict[str, Any]:
    preds: list[str] = []
    refs: list[str] = []
    latencies_ms: list[float] = []
    total_chars = 0
    n_leaks = 0
    n_degen = 0
    len_ratios: list[float] = []
    details: list[dict[str, Any]] = []
    chrf_metric = CHRF(word_order=2)

    reset_gpu_peak()
    for ex in rows:
        src, ref = ex["src"], ex["ref"]
        if isinstance(runner, FullHFNLLBRunner):
            pred, lat_ms = runner.translate(src, src_lang=src_lang, tgt_lang=tgt_lang)
        else:
            res = runner.translate(src, src_lang=src_lang, tgt_lang=tgt_lang)
            pred, lat_ms = res.text, res.latency_ms

        preds.append(pred)
        refs.append(ref)
        latencies_ms.append(lat_ms)
        total_chars += len(src)

        leaks = detect_source_leaks(pred, pivot_lang=src_lang) if tgt_lang.startswith("lin") else []
        degen = detect_morphological_degeneration(pred)
        if leaks:
            n_leaks += 1
        if degen:
            n_degen += 1
        ref_w = max(1, len(ref.split()))
        ratio = len(pred.split()) / ref_w
        len_ratios.append(ratio)

        s_chrf = chrf_metric.sentence_score(pred, [ref]).score
        details.append(
            {
                "id": ex["id"],
                "src": src,
                "ref": ref,
                "pred": pred,
                "chrf++": round(s_chrf, 2),
                "latency_ms": round(lat_ms, 2),
                "length_ratio": round(ratio, 3),
                "source_leaks": leaks,
                "degeneration": degen,
            }
        )

    n = len(rows)
    total_s = sum(latencies_ms) / 1000.0
    summary = {
        "brick": "ttt",
        "dataset": dataset_tag,
        "direction": f"{src_lang}->{tgt_lang}",
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "n_samples": n,
        "model": meta,
        "metrics": {
            "chrf++": round(chrf_metric.corpus_score(preds, [refs]).score, 2),
            "bleu": round(BLEU().corpus_score(preds, [refs]).score, 2),
            "ter": round(TER().corpus_score(preds, [refs]).score, 2),
            "source_leak_rate": round(n_leaks / max(1, n), 4),
            "degeneration_rate": round(n_degen / max(1, n), 4),
            "mean_length_ratio": round(sum(len_ratios) / max(1, n), 3),
        },
        "system": {
            "latency_ms": summarize_numeric(latencies_ms),
            "chars_per_sec": round(total_chars / max(1e-6, total_s), 1),
            "peak_vram_mb": get_gpu_peak_mb(),
            "rss_mb": get_rss_mb(),
        },
    }
    details.sort(key=lambda d: d["chrf++"])
    save_eval_artifacts(out_dir, f"ttt_{meta['variant']}_{dataset_tag}_{src_lang}_{tgt_lang}", summary, details)
    return summary


def main() -> int:
    ensure_cuda_libs_env()
    parser = argparse.ArgumentParser(description="Benchmark TTT bidirectionnel Full FP16 vs CT2 Quantifié")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_fp16", "quant_ct2_gpu", "quant_ct2_cpu"],
        choices=["full_fp16", "quant_ct2_gpu", "quant_ct2_cpu"],
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        default=["lin_Latn:eng_Latn", "eng_Latn:lin_Latn", "lin_Latn:fra_Latn", "fra_Latn:lin_Latn"],
    )
    parser.add_argument("--include-djioni", action="store_true", default=True)
    parser.add_argument("--no-djioni", action="store_false", dest="include_djioni")
    parser.add_argument("--limit", type=int, default=100, help="Nb de phrases FLORES+ par direction")
    parser.add_argument("--djioni-limit", type=int, default=50, help="Nb de phrases Djioni FR<->LN")
    parser.add_argument("--output-dir", default=str(EVAL_RESULTS_DIR / "ttt"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    jobs: list[tuple[str, str, str, list[dict[str, str]]]] = []

    print(f"[TTT] Chargement de FLORES+ devtest (limit={args.limit})...")
    for pair in args.directions:
        src_l, tgt_l = pair.split(":")
        rows = load_flores_pairs(src_l, tgt_l, split="devtest", limit=args.limit)
        jobs.append(("flores_plus", src_l, tgt_l, rows))
        print(f"  - flores_plus {src_l}->{tgt_l}: {len(rows)} phrases")

    if args.include_djioni:
        print(f"[TTT] Chargement de Djioni/llm-rdc-lingala-preview (limit={args.djioni_limit})...")
        rows_fr_ln = load_djioni_sentence_pairs("fr", "lin", limit=args.djioni_limit)
        rows_ln_fr = [{"id": r["id"], "src": r["ref"], "ref": r["src"]} for r in rows_fr_ln]
        if rows_fr_ln:
            jobs.append(("djioni_rdc", "fra_Latn", "lin_Latn", rows_fr_ln))
            jobs.append(("djioni_rdc", "lin_Latn", "fra_Latn", rows_ln_fr))
            print(f"  - djioni_rdc fra_Latn<->lin_Latn: {len(rows_fr_ln)} phrases alignées")

    for variant in args.variants:
        print(f"\n=== [TTT] Variante : {variant} ===")
        runner, meta = build_ttt_variant(variant)
        runner.load()
        # Warmup
        if isinstance(runner, FullHFNLLBRunner):
            runner.translate("Mbote ndeko.", "lin_Latn", "eng_Latn")
        else:
            runner.translate("Mbote ndeko.", "lin_Latn", "eng_Latn")

        for ds_tag, src_l, tgt_l, rows in jobs:
            s = evaluate_direction(runner, meta, ds_tag, src_l, tgt_l, rows, out_dir)
            m = s["metrics"]
            sy = s["system"]
            print(
                f"  [{variant:14s} | {ds_tag:11s} | {src_l}->{tgt_l} | N={s['n_samples']:3d}] "
                f"chrF++={m['chrf++']:5.2f} BLEU={m['bleu']:5.2f} TER={m['ter']:5.2f} "
                f"leaks={m['source_leak_rate']:.1%} degen={m['degeneration_rate']:.1%} "
                f"p50={sy['latency_ms']['p50']:.0f}ms"
            )
        runner.unload()
        free_memory()

    print(f"\n[TTT] Résultats écrits dans : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
