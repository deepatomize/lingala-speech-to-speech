"""
DeepAtomize — Déploiement Modal Serverless GPU NVIDIA T4 (Sprint 1 · v1.4.0)
=============================================================================

Architecture 100 % open-source auto-hébergée (0 API LLM propriétaire) en
configuration coût minimal strict (T4 · 2 CPU · 6 Go RAM · scaledown 60s)
avec scale-to-zero ($0 au repos), facturation à la seconde GPU et cache PTX
CUDA persistant sur Volume (`/mnt/storage/.cuda_cache`) :
  - ASR  : Sunbird/SunflowerASR CT2 int8_float16 (CUDA T4)
  - TTT  : NLLB-200-600M fine-tuné LoRA v1 CT2 int8_float16 (CUDA T4)
  - LLM  : Ollama local qwen2.5:3b-instruct Q4 (CUDA T4)
  - TTS  : UBC-NLP/Simba-TTS-lin ONNX Runtime (CPU, 0 PyTorch)
  - Mode : Vocal Lingala par défaut + mode texte seul FR/EN (0 ASR/NLLB/TTS)

Préparation du Volume persistant Modal (`deepatomize-storage` -> `/mnt/storage`) :
  bash scripts/modal_upload_models.sh

Déploiement en production :
  modal deploy modal_app.py
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

logger = logging.getLogger("deepatomize.modal")

APP_NAME = "deepatomize-lingala-voice"
VOLUME_NAME = "deepatomize-storage"
STORAGE_MOUNT = "/mnt/storage"
OLLAMA_MODELS_DIR = "/opt/ollama-models"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b-instruct"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

app = modal.App(APP_NAME)
storage_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "ca-certificates", "curl", "zstd", "libgomp1")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .run_commands(
        "set -eu; "
        f"mkdir -p {OLLAMA_MODELS_DIR}; "
        f"OLLAMA_MODELS={OLLAMA_MODELS_DIR} OLLAMA_HOST=127.0.0.1:11434 "
        "ollama serve >/tmp/ollama-build.log 2>&1 & "
        "PID=$!; "
        "trap 'kill \"$PID\" 2>/dev/null || true; wait \"$PID\" 2>/dev/null || true; rm -f /tmp/ollama-build.log' EXIT; "
        "ready=0; i=0; "
        "while [ \"$i\" -lt 60 ]; do "
        "  if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then ready=1; break; fi; "
        "  sleep 0.5; i=$((i + 1)); "
        "done; "
        "if [ \"$ready\" -ne 1 ]; then cat /tmp/ollama-build.log >&2 || true; exit 1; fi; "
        f"OLLAMA_MODELS={OLLAMA_MODELS_DIR} OLLAMA_HOST=127.0.0.1:11434 ollama pull {DEFAULT_OLLAMA_MODEL}; "
        "kill \"$PID\" 2>/dev/null || true; "
        "wait \"$PID\" 2>/dev/null || true; "
        "rm -f /tmp/ollama-build.log"
    )
    .pip_install(
        "fastapi>=0.115",
        "uvicorn[standard]>=0.32",
        "python-multipart>=0.0.12",
        "numpy>=1.24",
        "PyYAML>=6.0",
        "onnxruntime>=1.20",
        "faster-whisper>=1.1",
        "ctranslate2>=4.5",
        "transformers>=4.45",
        "sentencepiece",
        "ddgs>=7.0",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12==9.*",
    )
    .env(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PIPELINE_CONFIG": "/app/configs/modal_t4.yaml",
            "PROJECT_MANIFEST_PATH": "/app/project.manifest.json",
            "PERSIST_BACKUP_DIR": STORAGE_MOUNT,
            "PERSIST_SYNC_IMMEDIATE": "true",
            "PERSIST_SYNC_INTERVAL_S": "15",
            "CUDA_CACHE_PATH": f"{STORAGE_MOUNT}/.cuda_cache",
            "CUDA_CACHE_MAXSIZE": "2147483648",
            "OLLAMA_MODELS": OLLAMA_MODELS_DIR,
            "OLLAMA_HOST": "127.0.0.1:11434",
            "OLLAMA_USE_MMAP": "false",
            "OLLAMA_KEEP_ALIVE": "15m",
            "OLLAMA_NUM_PARALLEL": "2",
            "OLLAMA_LOAD_TIMEOUT": "5m",
            "OLLAMA_MODEL": OLLAMA_MODEL,
            "RATE_LIMIT_PER_HOUR": "40",
            "MAX_CONCURRENT_INFERENCE": "4",
            "ALLOWED_ORIGINS": os.environ.get("MODAL_ALLOWED_ORIGINS", "*"),
            "MAX_AUDIO_MB": "5.0",
            "MAX_AUDIO_CONTRIBUTIONS_MB": "1024",
            "TRUST_PROXY_HEADERS": "true",
            "ENABLE_DOCS": "false",
            "EXPOSE_HARDWARE_INFO": "false",
        }
    )
    .add_local_dir("pipeline", remote_path="/app/pipeline")
    .add_local_dir("backend", remote_path="/app/backend")
    .add_local_dir("configs", remote_path="/app/configs")
    .add_local_file("project.manifest.json", remote_path="/app/project.manifest.json")
)


def _configure_cuda_shared_libs() -> None:
    """Expose nvidia/cublas/lib et nvidia/cudnn/lib dans LD_LIBRARY_PATH et précharge les .so CUDA 12."""
    lib_dirs: list[str] = []
    for pkg_name, sub_dir in (("nvidia.cublas", "cublas/lib"), ("nvidia.cudnn", "cudnn/lib")):
        try:
            mod = __import__(pkg_name, fromlist=["__path__"])
            candidate = os.path.join(os.path.dirname(mod.__path__[0]), sub_dir)
            if os.path.isdir(candidate):
                lib_dirs.append(candidate)
        except Exception:
            continue

    if not lib_dirs:
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in [*lib_dirs, current] if p]
    os.environ["LD_LIBRARY_PATH"] = ":".join(parts)

    # Préchargement explicite pour le linker dynamique déjà initialisé dans le process Python
    for lib_dir in lib_dirs:
        for so_name in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"):
            so_path = os.path.join(lib_dir, so_name)
            if os.path.isfile(so_path):
                try:
                    ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _wait_for_ollama(
    api_base: str = "http://127.0.0.1:11434",
    timeout_s: float = 30.0,
    proc: subprocess.Popen | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{api_base}/api/tags", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _read_ollama_log_tail(max_chars: int = 1500) -> str:
    try:
        return Path("/tmp/ollama.log").read_text(encoding="utf-8", errors="replace")[-max_chars:].strip()
    except OSError:
        return ""


@app.cls(
    image=image,
    gpu="T4",
    cpu=2.0,
    memory=6144,
    volumes={STORAGE_MOUNT: storage_volume},
    scaledown_window=60,
    max_containers=1,
    min_containers=0,
    timeout=300,
)
@modal.concurrent(max_inputs=8)
class LingalaVoiceServer:
    """Serveur ASGI FastAPI + Ollama local sur GPU NVIDIA T4 serverless (T4 · 2 CPU · 6 Go RAM · scaledown 60s)."""

    def _commit_volume(self) -> None:
        try:
            storage_volume.commit()
        except Exception as exc:
            logger.warning("Modal volume commit ignoré : %s", exc)

    @modal.enter()
    def startup(self) -> None:
        try:
            storage_volume.reload()
        except Exception as exc:
            logger.warning("Modal volume reload ignoré au démarrage : %s", exc)

        os.chdir("/app")
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")

        # Prépare les répertoires persistants sur le volume Modal et le stockage local rapide (/tmp, /opt)
        for sub in ("models", "backups", "contributions/audio", "outputs/api", ".cuda_cache"):
            Path(STORAGE_MOUNT, sub).mkdir(parents=True, exist_ok=True)
        Path(OLLAMA_MODELS_DIR).mkdir(parents=True, exist_ok=True)
        local_root = Path("/tmp/deepatomize")
        (local_root / "outputs" / "api").mkdir(parents=True, exist_ok=True)
        (local_root / "contributions" / "audio").mkdir(parents=True, exist_ok=True)

        # Construit l'environnement Ollama AVANT _configure_cuda_shared_libs() afin qu'Ollama
        # utilise son propre runtime CUDA sans conflit avec nvidia-cublas/cudnn du venv Python.
        # Lecture séquentielle (OLLAMA_USE_MMAP=false) sans stall overlayfs (T4 · 2 CPU · 6 Go RAM).
        ollama_env = {
            **os.environ,
            "CUDA_CACHE_PATH": f"{STORAGE_MOUNT}/.cuda_cache",
            "CUDA_CACHE_MAXSIZE": "2147483648",
            "OLLAMA_MODELS": OLLAMA_MODELS_DIR,
            "OLLAMA_HOST": "127.0.0.1:11434",
            "OLLAMA_USE_MMAP": "false",
            "OLLAMA_KEEP_ALIVE": "15m",
            "OLLAMA_LOAD_TIMEOUT": "5m",
        }

        _configure_cuda_shared_libs()

        self._ollama_log = open("/tmp/ollama.log", "ab")
        self._ollama_proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=self._ollama_log,
            stderr=subprocess.STDOUT,
            env=ollama_env,
        )

        if _wait_for_ollama(proc=self._ollama_proc):
            target_model = os.environ.get("OLLAMA_MODEL", OLLAMA_MODEL).strip()
            if target_model and target_model != DEFAULT_OLLAMA_MODEL:
                listed = subprocess.run(
                    ["ollama", "list"],
                    capture_output=True,
                    text=True,
                    env=ollama_env,
                    check=False,
                )
                if target_model not in (listed.stdout or ""):
                    logger.info(
                        "Téléchargement du modèle Ollama personnalisé %s dans %s...",
                        target_model,
                        OLLAMA_MODELS_DIR,
                    )
                    pull_res = subprocess.run(
                        ["ollama", "pull", target_model],
                        capture_output=True,
                        text=True,
                        env=ollama_env,
                        check=False,
                    )
                    if pull_res.returncode != 0:
                        logger.error(
                            "Échec ollama pull %s (rc=%s) : %s",
                            target_model,
                            pull_res.returncode,
                            (pull_res.stderr or pull_res.stdout or "").strip()[-1000:],
                        )
        else:
            try:
                self._ollama_log.flush()
            except OSError:
                pass
            logger.error(
                "Ollama indisponible après démarrage (rc=%s). Extrait /tmp/ollama.log :\n%s",
                self._ollama_proc.poll(),
                _read_ollama_log_tail() or "(vide)",
            )

        from backend.app import create_app

        self._fastapi_app = create_app(
            config_path="/app/configs/modal_t4.yaml",
            db_path=local_root / "app.db",
            audio_out_dir=local_root / "outputs" / "api",
            contributions_dir=local_root / "contributions" / "audio",
            persist_backup_dir=STORAGE_MOUNT,
            warmup_on_start=False,
            async_warmup_on_start=True,
            on_persist_sync=self._commit_volume,
        )

    @modal.asgi_app()
    def web(self):
        return self._fastapi_app

    @modal.exit()
    def shutdown(self) -> None:
        proc = getattr(self, "_ollama_proc", None)
        log_fh = getattr(self, "_ollama_log", None)
        if proc is not None:
            rc = proc.poll()
            if rc is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            elif rc != 0:
                if log_fh is not None:
                    try:
                        log_fh.flush()
                    except OSError:
                        pass
                logger.error(
                    "Ollama s'est arrêté prématurément (rc=%s). Extrait /tmp/ollama.log :\n%s",
                    rc,
                    _read_ollama_log_tail() or "(vide)",
                )
        if log_fh is not None:
            try:
                log_fh.close()
            except OSError:
                pass
        # Flush final garanti du Modal Volume avant extinction à zéro
        self._commit_volume()


@app.local_entrypoint()
def info() -> None:
    """Affiche les commandes d'upload des modèles vers le Volume Modal et de déploiement."""
    print(f"=== DeepAtomize · Modal Serverless T4 · 2 CPU · 6 Go RAM · scaledown 60s ({APP_NAME}) ===")
    print(f"1) Créer / remplir le Volume '{VOLUME_NAME}' (3 modèles open-source) :")
    print(f"   modal volume put {VOLUME_NAME} models/sunflowers-ct2-int8 /models/sunflowers-ct2-int8")
    print(f"   modal volume put {VOLUME_NAME} models/nllb-ft-v1-ct2-int8 /models/nllb-ft-v1-ct2-int8")
    print(f"   modal volume put {VOLUME_NAME} models/simba-tts-lin-onnx /models/simba-tts-lin-onnx")
    print("   (ou exécuter : bash scripts/modal_upload_models.sh)")
    print("2) Déployer le microservice GPU T4 scale-to-zero (coût minimal strict) :")
    print("   modal deploy modal_app.py")
