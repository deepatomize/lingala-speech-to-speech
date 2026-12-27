# DeepAtomize — Backend 100% Open-Source Auto-Hébergé (FastAPI + CT2 INT8 CPU + ONNX + Ollama CPU)
# Optimisé pour Google Cloud Run CPU (4 vCPU · 8 GiB RAM · facturation à la requête = $0 en veille)
# avec un bucket Google Cloud Storage monté en volume FUSE sur /mnt/storage :
#   - /mnt/storage/models/  -> sunflowers-ct2-int8, nllb-ft-v1-ct2-int8, simba-tts-lin-onnx
#   - /mnt/storage/ollama/  -> cache persistant du modèle qwen2.5:3b-instruct (0 API LLM externe)
#   - /mnt/storage/backups/ -> sauvegarde auto synchrone sqlite3.backup() de app.db
#   - /mnt/storage/contributions/audio/ & /mnt/storage/outputs/api/ -> WAVs opt-in & TTS persistés
# (Pour un déploiement GPU L4, utiliser Dockerfile.cloudrun.)

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIPELINE_CONFIG=configs/cloudrun_cpu.yaml \
    PIPELINE_ASYNC_WARMUP=false \
    OLLAMA_MODEL=qwen2.5:3b-instruct \
    OLLAMA_USE_MMAP=false \
    OLLAMA_NUM_PARALLEL=1 \
    OLLAMA_TIMEOUT_S=180 \
    OLLAMA_LOAD_TIMEOUT=5m \
    PERSIST_BACKUP_DIR=/mnt/storage \
    PERSIST_SYNC_IMMEDIATE=true \
    PERSIST_SYNC_INTERVAL_S=20 \
    RATE_LIMIT_PER_HOUR=25 \
    MAX_CONCURRENT_INFERENCE=2 \
    ALLOWED_ORIGINS="https://deepatomize.org,https://www.deepatomize.org" \
    MAX_AUDIO_MB=5.0 \
    MAX_AUDIO_CONTRIBUTIONS_MB=1024 \
    TRUST_PROXY_HEADERS=true \
    ENABLE_DOCS=false \
    EXPOSE_HARDWARE_INFO=false \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    ca-certificates \
    curl \
    zstd \
    libgomp1 \
 && curl -fsSL https://ollama.com/install.sh | sh \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install \
      fastapi \
      "uvicorn[standard]" \
      python-multipart \
      numpy \
      PyYAML \
      onnxruntime \
      faster-whisper \
      ctranslate2 \
      transformers \
      sentencepiece \
      ddgs

COPY pipeline /app/pipeline
COPY backend /app/backend
COPY configs /app/configs
COPY scripts /app/scripts
COPY project.manifest.json /app/project.manifest.json

RUN chmod +x /app/scripts/cloudrun_entrypoint.sh && \
    mkdir -p /app/models /app/data/outputs/api /app/data/contributions/audio

EXPOSE 8080
ENTRYPOINT ["/app/scripts/cloudrun_entrypoint.sh"]
