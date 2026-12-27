#!/usr/bin/env bash
set -euo pipefail

# 1. Exposer les bibliothèques CUDA 12 installées via pip (cublas + cudnn) pour CTranslate2 / faster-whisper
CUDA_LIBS="$(python3 -c '
import os
paths = []
for pkg_name, sub in (("nvidia.cublas", "cublas/lib"), ("nvidia.cudnn", "cudnn/lib")):
    try:
        mod = __import__(pkg_name, fromlist=["__path__"])
        p = os.path.join(os.path.dirname(mod.__path__[0]), sub)
        if os.path.isdir(p):
            paths.append(p)
    except Exception:
        pass
print(":".join(paths))
' 2>/dev/null || true)"

if [ -n "${CUDA_LIBS}" ]; then
  export LD_LIBRARY_PATH="${CUDA_LIBS}:${LD_LIBRARY_PATH:-}"
fi

# 2. Relier les modèles depuis le bucket GCS monté (/mnt/storage/models) vers /app/models
STORAGE_DIR="${PERSIST_BACKUP_DIR:-/mnt/storage}"
if [ -d "${STORAGE_DIR}/models" ]; then
  if [ ! -L "/app/models" ]; then
    rm -rf /app/models
    ln -s "${STORAGE_DIR}/models" /app/models
  fi
  echo "[entrypoint] Linked /app/models -> ${STORAGE_DIR}/models"
fi

# 3. Démarrer Ollama en local dans le conteneur (0 API LLM externe) avec cache persistant sur GCS
if command -v ollama >/dev/null 2>&1; then
  if [ -z "${OLLAMA_MODELS:-}" ]; then
    if [ -d "${STORAGE_DIR}" ] && [ -w "${STORAGE_DIR}" ]; then
      export OLLAMA_MODELS="${STORAGE_DIR}/ollama"
    else
      export OLLAMA_MODELS="/app/data/ollama"
    fi
  fi
  mkdir -p "${OLLAMA_MODELS}"
  export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
  export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-15m}"
  export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-2}"
  export OLLAMA_LOAD_TIMEOUT="${OLLAMA_LOAD_TIMEOUT:-5m}"

  echo "[entrypoint] Starting local Ollama server (models cache: ${OLLAMA_MODELS})..."
  ollama serve >/tmp/ollama.log 2>&1 &

  # Attendre que Ollama réponde localement (max 30s)
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done

  TARGET_MODEL="${OLLAMA_MODEL:-qwen2.5:3b-instruct}"
  if [ -n "${TARGET_MODEL}" ]; then
    if ! ollama list 2>/dev/null | grep -Fq "${TARGET_MODEL}"; then
      echo "[entrypoint] Pulling Ollama model ${TARGET_MODEL} once into ${OLLAMA_MODELS}..."
      ollama pull "${TARGET_MODEL}" || echo "[entrypoint] Warning: ollama pull failed (will retry on request)"
    else
      echo "[entrypoint] Ollama model ${TARGET_MODEL} already cached."
    fi
  fi
fi

# 4. Lancer FastAPI en PID 1 (exec) pour recevoir SIGTERM proprement et flusher app.db vers GCS
echo "[entrypoint] Launching FastAPI on port ${PORT:-8080} (config=${PIPELINE_CONFIG:-configs/single_gpu_low_vram.yaml})..."
exec uvicorn backend.app:app --host 0.0.0.0 --port "${PORT:-8080}"
