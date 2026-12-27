#!/usr/bin/env python3
"""Convertit SunflowerASR (Whisper) et NLLB-200 au format CTranslate2 quantifié.

Exemples :
  python scripts/convert_ct2.py --kind asr --src models/sunflowers-raw --dst models/sunflowers-ct2-int8 --quant int8_float16
  python scripts/convert_ct2.py --kind nllb --src models/nllb-ft-v1-hf --dst models/nllb-ft-v1-ct2-int8 --quant int8_float16
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ASR_COPY_FILES = [
    "tokenizer.json",
    "preprocessor_config.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
]

NLLB_COPY_FILES = [
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "tokenizer_config.json",
    "vocab.json",
    "special_tokens_map.json",
]


def convert_model(kind: str, src: str, dst: str, quantization: str, force: bool = True) -> None:
    import ctranslate2

    src_path = Path(src)
    dst_path = Path(dst)
    if not src_path.exists():
        raise FileNotFoundError(f"Dossier source introuvable : {src_path}")

    existing = set(os.listdir(src_path))
    wanted = ASR_COPY_FILES if kind == "asr" else NLLB_COPY_FILES
    files_to_copy = [f for f in wanted if f in existing]
    print(f"[{kind}] Fichiers copiés : {files_to_copy}")

    converter = ctranslate2.converters.TransformersConverter(
        model_name_or_path=str(src_path),
        copy_files=files_to_copy,
    )
    converter.convert(
        output_dir=str(dst_path),
        quantization=quantization,
        force=force,
    )

    if kind == "asr":
        from transformers import WhisperFeatureExtractor

        cfg_file = src_path / "config.json"
        if cfg_file.exists():
            model_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            fe = WhisperFeatureExtractor(
                feature_size=model_cfg.get("num_mel_bins", 128),
                n_samples=model_cfg.get("max_source_positions", 1500) * 320,
                nb_max_frames=model_cfg.get("max_source_positions", 1500) * 2,
            )
            fe.save_pretrained(str(dst_path))
            print(f"[asr] preprocessor_config.json sauvegardé dans {dst_path}")

    print(f"[{kind}] Conversion terminée ({quantization}) -> {dst_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Conversion CTranslate2 (ASR Whisper / NLLB-200)")
    parser.add_argument("--kind", choices=["asr", "nllb"], required=True)
    parser.add_argument("--src", required=True, help="Dossier du modèle HuggingFace local")
    parser.add_argument("--dst", required=True, help="Dossier de sortie CT2")
    parser.add_argument(
        "--quant",
        default="int8_float16",
        choices=["int8", "int8_float16", "int8_bfloat16", "float16", "float32"],
        help="Utiliser int8 pour CPU, int8_float16 pour GPU.",
    )
    parser.add_argument("--no-force", action="store_true")
    args = parser.parse_args()

    convert_model(args.kind, args.src, args.dst, args.quant, force=not args.no_force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
