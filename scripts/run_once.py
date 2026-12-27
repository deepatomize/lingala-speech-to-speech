#!/usr/bin/env python3
"""Test unitaire rapide (audio ou texte) avec sortie JSON structurée."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import load_config  # noqa: E402
from pipeline.orchestrator import LingalaPipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Exécute une requête unique sur le pipeline Lingala")
    parser.add_argument("--config", required=True, help="Profil YAML")
    parser.add_argument("--audio", help="Chemin vers un fichier audio (webm/mp3/wav/ogg...)")
    parser.add_argument("--text", help="Texte Lingala direct (test sans micro)")
    parser.add_argument("--ref", help="Transcription de référence optionnelle (WER/CER)")
    parser.add_argument("--id", default="once", help="Identifiant du test")
    args = parser.parse_args()

    if not args.audio and not args.text:
        parser.error("Fournir --audio ou --text.")

    cfg = load_config(args.config)
    pipe = LingalaPipeline(cfg)
    if args.audio:
        result = pipe.run_from_audio_file(args.audio, sample_id=args.id, reference_text=args.ref)
    else:
        result = pipe.run(text_input=args.text, sample_id=args.id, reference_text=args.ref)

    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    pipe.unload_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
