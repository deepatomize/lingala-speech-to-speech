#!/usr/bin/env python3
"""Télécharge et prépare les modèles recommandés pour le pipeline vocal Lingala.

Par défaut (profil 12–16 Go+ VRAM, configs/gpu_16gb_react.yaml) :
  - ASR : Sunbird/faster-whisper-51-african-languages -> models/sunflowers-ct2-int8
  - TTT : facebook/nllb-200-distilled-600M             -> models/nllb-ct2-int8 (converti CT2)
  - TTS : UBC-NLP/Simba-TTS-lin                        -> models/simba-tts-lin
  - LLM : Ollama qwen3.5:9b (vérifié ; téléchargé si --pull-ollama)

Note licences :
  - facebook/nllb-200-distilled-600M est sous licence CC-BY-NC 4.0 (usage non commercial).
  - Pour un usage commercial futur, évaluez google/madlad400-3b-mt (Apache 2.0) avec --nllb-repo.

Exemple :
  python3 scripts/setup_models.py --quant int8_float16 --pull-ollama
  python3 scripts/setup_models.py --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ASR_REPO = "Sunbird/faster-whisper-51-african-languages"
DEFAULT_NLLB_REPO = "facebook/nllb-200-distilled-600M"
DEFAULT_TTS_REPO = "UBC-NLP/Simba-TTS-lin"
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"


def _has_model_files(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any((path / marker).exists() for marker in ("model.bin", "config.json", "model.safetensors", "pytorch_model.bin"))


def _resolve_or_download_hf(repo_id: str, dest: Path, dry_run: bool = False) -> Path:
    """Réutilise le dossier local ou le cache HF Hub local avant tout téléchargement réseau."""
    if _has_model_files(dest):
        print(f"[HF] Déjà présent localement dans {dest} — aucun téléchargement.")
        return dest

    if dry_run:
        print(f"[HF] {repo_id} -> vérifie cache HF local, sinon télécharge vers {dest}")
        return dest

    from huggingface_hub import snapshot_download

    # 1. Vérifie d'abord le cache HF Hub local (~/.cache/huggingface/hub ou $HF_HUB_CACHE) sans réseau.
    try:
        cached = snapshot_download(repo_id=repo_id, local_files_only=True)
        cached_path = Path(cached)
        if _has_model_files(cached_path):
            print(f"[HF] Réutilisé depuis le cache HF Hub local : {cached_path} (aucun téléchargement)")
            return cached_path
    except Exception:
        pass

    # 2. Absent du cache local : téléchargement vers dest.
    print(f"[HF] Absent du cache local — téléchargement : {repo_id} -> {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    snapshot_download(repo_id=repo_id, 
                      token=os.environ.get("HF_TOKEN"),
                      local_dir=str(dest))
    return dest


def _ensure_ct2(kind: str, raw_dir: Path, ct2_dir: Path, quant: str, dry_run: bool = False) -> None:
    if raw_dir.exists() and (raw_dir / "model.bin").exists():
        print(f"[{kind}] Déjà au format CTranslate2 dans {raw_dir} — aucune conversion nécessaire.")
        if raw_dir.resolve() != ct2_dir.resolve():
            print(f"[{kind}] Pense à pointer model_path vers {raw_dir} (ou copie vers {ct2_dir}).")
        return
    else: 
        print(f"####################################################")

    print(f"[{kind}] Conversion CTranslate2 ({quant}) : {raw_dir} -> {ct2_dir}")
    if dry_run:
        return
    from scripts.convert_ct2 import convert_model

    convert_model(kind=kind, src=str(raw_dir), dst=str(ct2_dir), quantization=quant, force=True)


def _check_or_pull_ollama(model_tag: str, pull: bool = False, dry_run: bool = False) -> None:
    ollama_bin = shutil.which("ollama")
    if ollama_bin is None:
        print("[Ollama] Non installé. Installe-le puis lance : ollama pull " + model_tag)
        return

    if dry_run:
        action = f"ollama pull {model_tag}" if pull else f"vérifier '{model_tag}' dans ollama list"
        print(f"[Ollama] dry-run : {action}")
        return

    try:
        listed = subprocess.run([ollama_bin, "list"], capture_output=True, text=True, check=False)
        if listed.returncode != 0:
            print("[Ollama] Daemon inactif ? Lance `ollama serve` puis `ollama pull " + model_tag + "`.")
            return
        if model_tag in listed.stdout:
            print(f"[Ollama] Modèle déjà présent : {model_tag}")
            return
    except Exception as exc:
        print(f"[Ollama] Impossible de vérifier ollama list : {exc}")
        return

    if pull:
        print(f"[Ollama] Téléchargement : {model_tag}")
        subprocess.run([ollama_bin, "pull", model_tag], check=True)
    else:
        print(f"[Ollama] Modèle absent ({model_tag}). Lance : ollama pull {model_tag} (ou relance avec --pull-ollama)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Télécharge et convertit les modèles Lingala recommandés")
    parser.add_argument("--models-dir", default="models", help="Dossier cible (défaut: models)")
    parser.add_argument("--asr-repo", default=DEFAULT_ASR_REPO)
    parser.add_argument("--nllb-repo", default=DEFAULT_NLLB_REPO)
    parser.add_argument("--tts-repo", default=DEFAULT_TTS_REPO)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument(
        "--quant",
        default="int8_float16",
        choices=["int8", "int8_float16", "int8_bfloat16", "float16", "float32"],
        help="int8_float16 pour GPU, int8 pour CPU.",
    )
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--skip-nllb", action="store_true")
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--skip-ollama", action="store_true")
    parser.add_argument("--pull-ollama", action="store_true", help="Lance automatiquement `ollama pull`")
    parser.add_argument("--dry-run", action="store_true", help="Affiche les étapes sans rien télécharger")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    if not args.dry_run:
        models_dir.mkdir(parents=True, exist_ok=True)

    resolved_paths: dict[str, str] = {}

    # 1) ASR
    if not args.skip_asr:
        print(f"\n=== Préparation ASR depuis {args.asr_repo} ===")
        asr_raw = models_dir / "sunflowers-raw"
        asr_ct2 = models_dir / "sunflowers-ct2-int8"
        if "faster-whisper" in args.asr_repo.lower():
            # Les dépôts faster-whisper sont déjà au format CTranslate2 (model.bin inclus)
            asr_path = _resolve_or_download_hf(args.asr_repo, asr_ct2, dry_run=args.dry_run)
            resolved_paths["asr.model_path"] = str(asr_path)
        else:
            asr_src = _resolve_or_download_hf(args.asr_repo, asr_raw, dry_run=args.dry_run)
            _ensure_ct2("asr", asr_src, asr_ct2, args.quant, dry_run=args.dry_run)
            resolved_paths["asr.model_path"] = str(asr_ct2)

    # 2) Traduction NLLB-200 (lin_Latn <-> eng_Latn)
    if not args.skip_nllb:
        nllb_raw = models_dir / "nllb-200-distilled-600m-raw"
        nllb_ct2 = models_dir / "nllb-ct2-int8"
        if (nllb_ct2 / "model.bin").exists():
            print(f"[nllb] Déjà converti en CTranslate2 dans {nllb_ct2} — aucun téléchargement ni reconversion.")
        else:
            nllb_src = _resolve_or_download_hf(args.nllb_repo, nllb_raw, dry_run=args.dry_run)
            _ensure_ct2("nllb", nllb_src, nllb_ct2, args.quant, dry_run=args.dry_run)
        resolved_paths["translator.model_path"] = str(nllb_ct2)

    # 3) TTS Lingala (VITS / MMS)
    if not args.skip_tts:
        tts_dir = models_dir / "simba-tts-lin"
        tts_path = _resolve_or_download_hf(args.tts_repo, tts_dir, dry_run=args.dry_run)
        resolved_paths["tts.model_path"] = str(tts_path)

    # 4) LLM via Ollama
    if not args.skip_ollama:
        _check_or_pull_ollama(args.ollama_model, pull=args.pull_ollama, dry_run=args.dry_run)

    if resolved_paths:
        print("\nChemins effectifs résolus :")
        for k, v in resolved_paths.items():
            print(f"  {k}: {v}")

    print("\nPréparation terminée. Commande suivante recommandée :")
    print(
        "  env/bin/python scripts/run_once.py "
        "--config configs/single_gpu_low_vram.yaml "
        '--text "Ndenge nini nakoki kokende kosala ekzamɛ ya dépistage?"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
