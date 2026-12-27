# DeepAtomize — Backend 100% Open-Source Auto-Hébergé (FastAPI + CT2 CUDA + ONNX + Ollama local)
# Conçu pour Google Cloud Run GPU (NVIDIA L4 · europe-west1 · min-instances=0 · max-instances=1)
# avec un bucket Google Cloud Storage monté en volume FUSE sur /mnt/storage :
#   - /mnt/storage/models/  -> sunflowers-ct2-int8, nllb-ft-v1-ct2-int8, simba-tts-lin-onnx
#   - /mnt/storage/ollama/  -> cache persistant du modèle qwen2.5:3b-instruct (0 API LLM externe)
#   - /mnt/storage/backups/ -> sauvegarde auto cohérente sqlite3.backup() de app.db
#   - /mnt/storage/contributions/audio/ -> copie des .wav opt-in

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIPELINE_CONFIG=configs/single_gpu_low_vram.yaml \
    PIPELINE_ASYNC_WARMUP=true \
    OLLAMA_MODEL=qwen2.5:3b-instruct \
    OLLAMA_USE_MMAP=false \
    OLLAMA_TIMEOUT_S=150 \
    OLLAMA_LOAD_TIMEOUT=5m \
    PERSIST_BACKUP_DIR=/mnt/storage \
    PERSIST_SYNC_INTERVAL_S=20 \
    RATE_LIMIT_PER_HOUR=25 \
    MAX_CONCURRENT_INFERENCE=4 \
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
      ddgs \
      nvidia-cublas-cu12 \
      "nvidia-cudnn-cu12==9.*"

COPY pipeline /app/pipeline
COPY backend /app/backend
COPY configs /app/configs
COPY scripts /app/scripts
COPY project.manifest.json /app/project.manifest.json

RUN chmod +x /app/scripts/cloudrun_entrypoint.sh && \
    mkdir -p /app/models /app/data/outputs/api /app/data/contributions/audio

EXPOSE 8080
ENTRYPOINT ["/app/scripts/cloudrun_entrypoint.sh"]
