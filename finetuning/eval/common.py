from __future__ import annotations

import gc
import json
import os
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

EVAL_RESULTS_DIR = ROOT_DIR / "finetuning" / "results" / "eval_suite"
HF_HUB_DIR = Path.home() / ".cache" / "huggingface" / "hub"


def load_project_dotenv() -> None:
    """Charge discrètement les variables du fichier .env du projet (ex. HF_TOKEN) sans les afficher."""
    env_file = ROOT_DIR / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("\"'")
        if k and v:
            os.environ.setdefault(k, v)


load_project_dotenv()


def resolve_hf_snapshot(repo_id: str, required_file: str | None = None) -> str:
    """Résout le chemin local d'un snapshot HuggingFace en cache (sans accès réseau)."""
    folder = HF_HUB_DIR / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    if not folder.exists():
        return repo_id
    snaps = sorted(
        (p for p in folder.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if required_file:
        for s in snaps:
            if (s / required_file).exists():
                return str(s)
    # Préfère un snapshot complet (contenant config.json + poids)
    for s in snaps:
        if (s / "config.json").exists() and (
            (s / "model.safetensors").exists()
            or (s / "model.safetensors.index.json").exists()
            or (s / "pytorch_model.bin").exists()
        ):
            return str(s)
    return str(snaps[0]) if snaps else repo_id


def get_free_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(0)
            return round(free_b / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def reset_gpu_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
    except Exception:
        pass


def get_gpu_peak_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


_LINGALA_OPEN_VOWELS = str.maketrans({"ɛ": "e", "ε": "e", "ɔ": "o"})
_LINGALA_ORTHO_MAP = {
    "pe": "mpe",
    "po": "mpo",
    "tango": "ntango",
    "tina": "ntina",
    "pasi": "mpasi",
    "pembeni": "mpembeni",
    "kolo": "nkolo",
    "epayi": "epai",
    "mayi": "mai",
    "kristo": "klisto",
    "pyramide": "piramide",
    "soko": "soki",
}


def normalize_lingala_asr(text: str, canonical_ortho: bool = False) -> str:
    """Normalise une transcription Lingala (strict ou avec unification des variantes orthographiques)."""
    t = (text or "").lower().replace("’", "'").translate(_LINGALA_OPEN_VOWELS)
    if canonical_ortho:
        t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    else:
        t = unicodedata.normalize("NFC", t)
    t = "".join(c if c == "'" or unicodedata.category(c)[0] in "LMN" else " " for c in t)
    t = " ".join(t.split())
    if canonical_ortho:
        t = re.sub(r"\bmpo\s+na\b|\bmpona\b|\bpona\b|\bpo\s+na\b", "mpona", t)
        t = " ".join(_LINGALA_ORTHO_MAP.get(w, w) for w in t.split())
    return t


def is_start_clipped(ref_norm: str, pred_norm: str) -> bool:
    """Détecte si le 1er mot ou la 1re syllabe de la référence a été rogné(e) par l'ASR/VAD."""
    rw = (ref_norm or "").split()
    hw = (pred_norm or "").split()
    if not rw or not hw:
        return bool(rw and not hw)
    if hw[0] == rw[0]:
        return False
    if len(rw) >= 2 and hw[0] == rw[1]:
        return True
    if len(hw[0]) >= 2 and rw[0].endswith(hw[0]):
        return True
    return False


def sanitize_path(path: str | Path | None) -> str:
    """Convertit un chemin absolu en chemin relatif au projet (ou repo HF) pour ne jamais exposer $HOME / nom d'utilisateur."""
    if not path:
        return ""
    raw = str(path)
    p = Path(raw)
    try:
        rel = p.resolve().relative_to(ROOT_DIR.resolve())
        return rel.as_posix()
    except Exception:
        pass
    # Transforme un snapshot cache HF (~/.cache/huggingface/hub/models--org--name/snapshots/...) en hf://org/name
    m = re.search(r"models--([^/]+)/snapshots/[^/]+", raw)
    if m:
        return "hf://" + m.group(1).replace("--", "/", 1)
    home = str(Path.home())
    if raw.startswith(home):
        return "~" + raw[len(home) :]
    return raw


def sanitize_obj(obj: Any) -> Any:
    """Assainit récursivement les chemins absolus dans un dictionnaire/liste avant sérialisation JSON."""
    if isinstance(obj, Path):
        return sanitize_path(obj)
    if isinstance(obj, str):
        home = str(Path.home())
        if obj.startswith(home) or obj.startswith(str(ROOT_DIR)):
            return sanitize_path(obj)
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    return obj


def save_eval_artifacts(
    dst_dir: Path,
    base_name: str,
    summary: dict[str, Any],
    details: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Sauvegarde <base_name>_summary.json et <base_name>_pairs.jsonl (+ pointeur latest) avec chemins relatifs."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    sum_path = dst_dir / f"{base_name}_{ts}_summary.json"
    pairs_path = dst_dir / f"{base_name}_{ts}_pairs.jsonl"
    latest_path = dst_dir / f"{base_name}_latest_summary.json"

    summary_out = sanitize_obj(
        {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            **summary,
            "pairs_file": sanitize_path(pairs_path),
        }
    )
    payload = json.dumps(summary_out, ensure_ascii=False, indent=2)
    sum_path.write_text(payload, encoding="utf-8")
    latest_path.write_text(payload, encoding="utf-8")

    with pairs_path.open("w", encoding="utf-8") as fh:
        for row in details:
            fh.write(json.dumps(sanitize_obj(row), ensure_ascii=False) + "\n")
    return sum_path, pairs_path


def ensure_cuda_libs_env() -> None:
    """Aide au diagnostic si libcublas n'est pas dans LD_LIBRARY_PATH."""
    if os.environ.get("LD_LIBRARY_PATH"):
        return
    try:
        import nvidia.cublas  # type: ignore
        import nvidia.cudnn  # type: ignore

        cublas_lib = str(Path(nvidia.cublas.__path__[0]).parent / "cublas" / "lib")
        cudnn_lib = str(Path(nvidia.cudnn.__path__[0]).parent / "cudnn" / "lib")
        os.environ["LD_LIBRARY_PATH"] = f"{cublas_lib}:{cudnn_lib}"
    except Exception:
        pass
