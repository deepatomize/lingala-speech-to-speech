#!/usr/bin/env python3
"""Construit un corpus parallèle Lingala 4 directions propre et sans fuite pour fine-tuner NLLB-200.

Sources propres (modernes, non religieuses) :
  1. openlanguagedata/flores_plus (split `dev` uniquement : 997 triplets humains LIN<->EN<->FR ;
     `devtest` 1012 phrases reste 100% HORS-ENTRAÎNEMENT pour le benchmark final).
  2. Congo-digital-service/Dataset-Lingala-Alpaca-LLM ([TRADUCTION], 372 paires FR<->LIN)
     + split officiel `test` (80 paires) de `Dataset-Lingala-Alpaca-LLM-inverse` gardé en test pur.
  3. amaniopia/fr-ln-processed (1948 paires quotidiennes/médicales FR<->LIN : Tatoeba + TICO-19).
  4. Djioni/llm-rdc-lingala-preview (200 articles Wikipédia RDC alignés FR<->LIN :
     docs 0..19 gardés 100% en test pur pour correspondre au benchmark eval_ttt.py, docs 20..199 en train/val).

Les paires FR<->LIN des sources 2, 3, 4 sont projetées vers EN uniquement côté haute-ressource (FR->EN)
via NLLB-200 CT2 (beam_size=4) en gardant le Lingala humain intact, produisant des triplets (LIN, FR, EN)
pour entraîner conjointement les 4 directions : lin->eng, eng->lin, lin->fra, fra->lin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetuning.eval.common import ROOT_DIR, ensure_cuda_libs_env, load_project_dotenv  # noqa: E402
from pipeline.config import TranslatorConfig  # noqa: E402
from pipeline.text_clean import detect_morphological_degeneration  # noqa: E402
from pipeline.translator import NLLBCT2TranslatorAdapter  # noqa: E402

_RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_RE_WS = re.compile(r"\s+")


def clean_sent(text: str) -> str:
    s = (text or "").replace("\u00a0", " ").replace("\r", " ").replace("\n", " ")
    return _RE_WS.sub(" ", s).strip()


def norm_hash(text: str) -> str:
    s = re.sub(r"[^\w]+", " ", clean_sent(text).lower()).strip()
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def is_valid_pair(a: str, b: str, min_chars: int = 8, max_chars: int = 320) -> bool:
    if not a or not b:
        return False
    if len(a) < min_chars or len(b) < min_chars or len(a) > max_chars or len(b) > max_chars:
        return False
    wa, wb = len(a.split()), len(b.split())
    if wa < 2 or wb < 2:
        return False
    ratio = wb / max(1, wa)
    if ratio < 0.40 or ratio > 2.40:
        return False
    if a.lower() == b.lower():
        return False
    if detect_morphological_degeneration(a) or detect_morphological_degeneration(b):
        return False
    return True


def project_fr_to_en_batch(fr_texts: list[str], batch_size: int = 32) -> list[str]:
    """Traduit uniquement le côté FR -> EN via NLLB CT2 GPU (beam_size=4) pour créer des triplets 3 langues."""
    if not fr_texts:
        return []
    ensure_cuda_libs_env()
    cfg = TranslatorConfig(
        backend="nllb_ct2",
        model_path=str(ROOT_DIR / "models" / "nllb-ct2-int8"),
        device="cuda",
        compute_type="int8_float16",
        beam_size=4,
        max_decoding_length=180,
        batch_size=batch_size,
        split_sentences=False,
        fix_mistral_regex=False,
    )
    adapter = NLLBCT2TranslatorAdapter(cfg)
    adapter.load()
    t0 = time.perf_counter()
    en_out = adapter._translate_segments_batch(
        fr_texts,
        src_lang="fra_Latn",
        tgt_lang="eng_Latn",
        beam_size=4,
        repetition_penalty=1.0,
        no_repeat_ngram_size=3,
    )
    dt = time.perf_counter() - t0
    adapter.unload()
    print(f"  [Projection FR->EN] {len(fr_texts)} phrases projetées en {dt:.1f}s ({len(fr_texts)/max(1e-3,dt):.1f} phr/s)")
    return [clean_sent(x) for x in en_out]


def expand_triplets_to_4dir(
    triplets: list[dict[str, Any]],
    upsample_map: dict[str, int] | None = None,
) -> list[dict[str, str]]:
    """Transforme chaque triplet (lin, fr, en) en 4 exemples directionnels NLLB."""
    upsample_map = upsample_map or {}
    out: list[dict[str, str]] = []
    for t in triplets:
        src_tag = t["source"]
        reps = max(1, int(upsample_map.get(src_tag, 1)))
        lin, fr, en = t["lin"], t["fr"], t["en"]
        dirs: list[tuple[str, str, str, str]] = []
        if is_valid_pair(lin, fr):
            dirs.append(("lin_Latn", "fra_Latn", lin, fr))
            dirs.append(("fra_Latn", "lin_Latn", fr, lin))
        if en and is_valid_pair(lin, en):
            dirs.append(("lin_Latn", "eng_Latn", lin, en))
            dirs.append(("eng_Latn", "lin_Latn", en, lin))
        for _ in range(reps):
            for sl, tl, st, tt in dirs:
                out.append(
                    {
                        "id": t["id"],
                        "source": src_tag,
                        "src_lang": sl,
                        "tgt_lang": tl,
                        "src_text": st,
                        "tgt_text": tt,
                    }
                )
    return out


def main() -> int:
    load_project_dotenv()
    tok = os.environ.get("HF_TOKEN") or True
    parser = argparse.ArgumentParser(description="Préparation du corpus NLLB Lingala 4 directions (sans fuite)")
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "finetuning" / "data" / "ttt_v1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Construire le set d'empreintes STRICTEMENT INTERDITES (FLORES+ devtest + manifestes locaux)
    print("[1/5] Construction du filtre anti-fuite (FLORES+ devtest 1012 phrases)...")
    forbidden_hashes: set[str] = set()
    for lang in ("lin_Latn", "eng_Latn", "fra_Latn"):
        ds_dt = load_dataset("openlanguagedata/flores_plus", lang, split="devtest", streaming=True, token=tok)
        for row in ds_dt:
            forbidden_hashes.add(norm_hash(row["text"]))
    print(f"  -> {len(forbidden_hashes)} empreintes FLORES+ devtest protégées.")

    # 1. FLORES+ dev (997 triplets humains 3 langues) -> 797 train / 200 val
    print("[2/5] Chargement FLORES+ dev (3 langues natives)...")
    f_lin = list(load_dataset("openlanguagedata/flores_plus", "lin_Latn", split="dev", streaming=True, token=tok))
    f_eng = list(load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="dev", streaming=True, token=tok))
    f_fra = list(load_dataset("openlanguagedata/flores_plus", "fra_Latn", split="dev", streaming=True, token=tok))
    flores_triplets: list[dict[str, Any]] = []
    for sl, se, sf in zip(f_lin, f_eng, f_fra):
        assert sl["id"] == se["id"] == sf["id"]
        lin, en, fr = clean_sent(sl["text"]), clean_sent(se["text"]), clean_sent(sf["text"])
        if any(norm_hash(x) in forbidden_hashes for x in (lin, en, fr)):
            continue
        flores_triplets.append({"id": f"flores_dev_{sl['id']}", "source": "flores_dev", "lin": lin, "fr": fr, "en": en})
    rng.shuffle(flores_triplets)
    flores_val = flores_triplets[:200]
    flores_train = flores_triplets[200:]
    print(f"  -> flores_dev: {len(flores_train)} train / {len(flores_val)} val")

    # 2. Congo-digital-service (quotidien congolais FR<->LIN) : split officiel train (372) / test (80)
    print("[3/5] Chargement Congo-digital-service (quotidien RDC) + amaniopia (Tatoeba/TICO-19)...")
    ds_inv_tr = load_dataset("Congo-digital-service/Dataset-Lingala-Alpaca-LLM-inverse", split="train", token=tok)
    ds_inv_te = load_dataset("Congo-digital-service/Dataset-Lingala-Alpaca-LLM-inverse", split="test", token=tok)

    congo_test_raw: list[dict[str, Any]] = []
    for idx, r in enumerate(ds_inv_te):
        lin, fr = clean_sent(r["input"]), clean_sent(r["output"])
        if is_valid_pair(lin, fr):
            congo_test_raw.append({"id": f"congo_test_{idx}", "source": "congo_everyday", "lin": lin, "fr": fr})
            forbidden_hashes.add(norm_hash(lin))
            forbidden_hashes.add(norm_hash(fr))

    congo_train_raw: list[dict[str, Any]] = []
    for idx, r in enumerate(ds_inv_tr):
        lin, fr = clean_sent(r["input"]), clean_sent(r["output"])
        if is_valid_pair(lin, fr) and norm_hash(lin) not in forbidden_hashes and norm_hash(fr) not in forbidden_hashes:
            congo_train_raw.append({"id": f"congo_tr_{idx}", "source": "congo_everyday", "lin": lin, "fr": fr})
    print(f"  -> congo_everyday: {len(congo_train_raw)} train / {len(congo_test_raw)} test pur")

    # 3. amaniopia/fr-ln-processed (Tatoeba + TICO-19 médical)
    ds_am = load_dataset("amaniopia/fr-ln-processed", split="train", token=tok)
    am_raw: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    for idx, r in enumerate(ds_am):
        fr, lin = clean_sent(r["fr"]), clean_sent(r["ln"])
        if not is_valid_pair(lin, fr):
            continue
        hl, hf = norm_hash(lin), norm_hash(fr)
        if hl in forbidden_hashes or hf in forbidden_hashes or hl in seen_local or hf in seen_local:
            continue
        seen_local.add(hl)
        seen_local.add(hf)
        am_raw.append({"id": f"amaniopia_{idx}", "source": "amaniopia_daily_med", "lin": lin, "fr": fr})
    rng.shuffle(am_raw)
    am_val_raw = am_raw[:150]
    am_train_raw = am_raw[150:]
    print(f"  -> amaniopia: {len(am_train_raw)} train / {len(am_val_raw)} val")

    # 4. Djioni/llm-rdc-lingala-preview : docs 0..19 STRICTEMENT HORS-ENTRAÎNEMENT (match eval_ttt.py), docs 20..199 en train/val
    print("[4/5] Chargement Djioni/llm-rdc-lingala-preview (split par document : docs 0..19 test pur)...")
    ds_dj = load_dataset("Djioni/llm-rdc-lingala-preview", split="train", token=tok)
    dj_heldout_docs = 20
    dj_test_hashes: set[str] = set()
    dj_pool_raw: list[dict[str, Any]] = []
    for doc_idx, item in enumerate(ds_dj):
        fr_sents = [clean_sent(s) for s in _RE_SENT_SPLIT.split((item.get("fr") or "").replace("\n", " ")) if len(s.strip()) >= 15]
        ln_sents = [clean_sent(s) for s in _RE_SENT_SPLIT.split((item.get("lin") or "").replace("\n", " ")) if len(s.strip()) >= 15]
        if doc_idx < dj_heldout_docs:
            for s in fr_sents + ln_sents:
                dj_test_hashes.add(norm_hash(s))
            continue
        if not fr_sents or not ln_sents or abs(len(fr_sents) - len(ln_sents)) > 1:
            continue
        for k, (fs, ls) in enumerate(zip(fr_sents, ln_sents)):
            if not is_valid_pair(ls, fs, min_chars=20, max_chars=280):
                continue
            hl, hf = norm_hash(ls), norm_hash(fs)
            if hl in forbidden_hashes or hf in forbidden_hashes or hl in dj_test_hashes or hf in dj_test_hashes:
                continue
            if hl in seen_local or hf in seen_local:
                continue
            seen_local.add(hl)
            seen_local.add(hf)
            dj_pool_raw.append({"id": f"{item.get('id', doc_idx)}_s{k}", "source": "djioni_rdc", "lin": ls, "fr": fs})
    rng.shuffle(dj_pool_raw)
    dj_val_raw = dj_pool_raw[:150]
    dj_train_raw = dj_pool_raw[150:]
    print(f"  -> djioni_rdc (docs 20..199): {len(dj_train_raw)} train / {len(dj_val_raw)} val ({len(dj_test_hashes)} empreintes docs 0..19 protégées)")

    # 5. Projection haute-ressource FR -> EN sur les paires FR<->LIN pour créer des triplets (LIN, FR, EN)
    print("[5/5] Projection haute-ressource FR -> EN via NLLB CT2 GPU (beam_size=4)...")
    all_fr_only = congo_train_raw + congo_test_raw + am_train_raw + am_val_raw + dj_train_raw + dj_val_raw
    fr_list = [r["fr"] for r in all_fr_only]
    en_list = project_fr_to_en_batch(fr_list, batch_size=32)
    for rec, en_txt in zip(all_fr_only, en_list):
        rec["en"] = en_txt if is_valid_pair(rec["fr"], en_txt) else ""

    # Assemblage train / val / test_congo_everyday
    train_triplets = flores_train + congo_train_raw + am_train_raw + dj_train_raw
    val_triplets = flores_val + am_val_raw + dj_val_raw

    # Douce sur-pondération x2 sur les sources les plus humaines & quotidiennes (flores_dev + congo_everyday)
    train_examples = expand_triplets_to_4dir(
        train_triplets,
        upsample_map={"flores_dev": 2, "congo_everyday": 2, "amaniopia_daily_med": 1, "djioni_rdc": 1},
    )
    val_examples = expand_triplets_to_4dir(val_triplets, upsample_map={})
    rng.shuffle(train_examples)

    # Double vérification finale anti-fuite (assertion stricte)
    all_forbidden = forbidden_hashes | dj_test_hashes
    leaked = sum(
        1
        for ex in train_examples
        if norm_hash(ex["src_text"]) in all_forbidden or norm_hash(ex["tgt_text"]) in all_forbidden
    )
    assert leaked == 0, f"FUITE DÉTECTÉE : {leaked} exemples présents dans les jeux de test !"

    def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "train.jsonl", train_examples)
    _write_jsonl(out_dir / "val.jsonl", val_examples)
    _write_jsonl(out_dir / "test_congo_everyday.jsonl", congo_test_raw)

    stats = {
        "train_triplets": len(train_triplets),
        "val_triplets": len(val_triplets),
        "test_congo_everyday_triplets": len(congo_test_raw),
        "train_examples_4dir": len(train_examples),
        "val_examples_4dir": len(val_examples),
        "train_by_source": dict(Counter(e["source"] for e in train_examples)),
        "train_by_direction": dict(Counter(f"{e['src_lang']}->{e['tgt_lang']}" for e in train_examples)),
        "val_by_source": dict(Counter(e["source"] for e in val_examples)),
        "val_by_direction": dict(Counter(f"{e['src_lang']}->{e['tgt_lang']}" for e in val_examples)),
        "protected_test_hashes": len(all_forbidden),
        "verified_leak_count": leaked,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DATASET PRÊT (0 FUITE VÉRIFIÉE) ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
