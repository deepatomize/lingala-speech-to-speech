# DeepAtomize — Lingala Speech-to-Speech Pipeline (Sprint 1)

> **Think. Atomize. Build.** — Demonstrator #1 of DeepAtomize: proving a complete, modular, open-source multi-turn voice assistant can be orchestrated on a single **8 GB GPU**.

Standalone FastAPI microservice and modular Python pipeline (`ASR → Specialized Translation → Multi-Turn QA/ReAct Agent → Lightweight ONNX TTS`) designed to remove language and literacy barriers, with built-in privacy controls (automatic PII anonymization, opt-in voice recording with zero voice cloning, and offline mode).

- **Detailed architecture**: [ARCHITECTURE.md](ARCHITECTURE.md)

---

## Hardware Profiles (`configs/`)

- `configs/single_gpu_low_vram.yaml` — **8 GB GPU (~5 GB VRAM)**: `Sunbird/SunflowerASR` (CTranslate2 `int8_float16`) + LoRA-tuned `NLLB-200-600M` (CTranslate2 `int8`) + Ollama `qwen2.5:3b-instruct` (Q4) + `Simba-TTS-lin` (ONNX CPU, zero PyTorch).
- `configs/gpu_16gb_react.yaml` — **12–24 GB GPU**: Ollama `qwen3.5:9b` (`think: false`) + `Simba-TTS-lin` (ONNX CPU).
- `configs/mock_dryrun.yaml` — Lightweight mock profile for CI and unit/API testing without GPU.

## Verified V1.3 Benchmarks

- **ASR (`SunflowerASR CT2`, `without_timestamps=True`)**: `11.81%` ortho WER on `FLEURS ln_cd` (`N=63`), `6.30%` on `Lingala TTS Eval` (`N=63`), `0%` clipped starts, `936 ms` p50 (`2.2×` faster than FP16).
- **Translation (`NLLB-200-600M LoRA v1 CT2`)**: `+4.53 chrF++` / `+5.26 BLEU` average gain across 10 held-out `(dataset × direction)` splits (`FLORES+ devtest`, `Djioni RDC`, `Congo Everyday`), `0%` source leaks/loops.
- **Agent (`Qwen2.5-3B-Instruct Q4`)**: `93.1%` pass rate on our 29-case internal stratified suite (`100%` math, offline, spoken), `832 ms` p50.
- **TTS (`Simba-TTS-lin ONNX CPU`)**: `3.73%` round-trip CER across 18 Lingala stress-test sentences, `0%` clipping, `110 MB` ONNX footprint, `0` PyTorch dependency.

---

## Quickstart

### 1. Environment Configuration

Copy the secret-free template to `.env` (git-ignored):

```bash
cp .env.example .env
```

### 2. Run the FastAPI Server (8 GB GPU, port `8001`)

```bash
export LD_LIBRARY_PATH=$(env/bin/python -c 'import os, nvidia.cublas, nvidia.cudnn; print(os.path.dirname(nvidia.cublas.__path__[0]) + "/cublas/lib:" + os.path.dirname(nvidia.cudnn.__path__[0]) + "/cudnn/lib")'):${LD_LIBRARY_PATH:-}
export PIPELINE_CONFIG=configs/single_gpu_low_vram.yaml
env/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

### 3. Single-Turn CLI Test

```bash
env/bin/python scripts/run_once.py \
  --config configs/single_gpu_low_vram.yaml \
  --text "Ndenge nini nakoki kokende kosala ekzamɛ ya dépistage na kampanye ya libateli ya nzoto?"
```

### 4. Run Automated Tests (31 tests)

```bash
env/bin/python -m unittest discover -s tests -v
```

### 5. Modular Evaluation & TTT LoRA Fine-Tuning

```bash
# Component benchmarks (Full vs Quantized)
env/bin/python finetuning/eval/eval_asr.py   --limit 63
env/bin/python finetuning/eval/eval_ttt.py   --limit 100
env/bin/python finetuning/eval/eval_tts.py
env/bin/python finetuning/eval/eval_agent.py
env/bin/python finetuning/eval/report_all.py

# NLLB-200 LoRA BF16 fine-tuning + CT2 export + held-out comparison
env/bin/python finetuning/train_ttt/prepare_data.py
env/bin/python finetuning/train_ttt/train_nllb_lora.py
env/bin/python finetuning/train_ttt/eval_compare_ft.py
```

---

## Production Security & Concurrency

- Strict Pydantic input limits, regex validation on session/audio IDs, chunked 64 KiB upload cap (anti-OOM `413`), and LRU-bounded sliding-window rate limiting (`429`).
- Configurable reverse-proxy IP trust (`TRUST_PROXY_HEADERS`), production doc disabling (`ENABLE_DOCS=false`), minimal health metadata (`EXPOSE_HARDWARE_INFO=false`), HTTP security headers, and split GPU/CPU locks so CPU ONNX TTS and Web tool calls run without stalling GPU inference.
- SQLite `WAL` mode with automatic PII redaction before persistence and configurable disk quota (`MAX_AUDIO_CONTRIBUTIONS_MB`).

---

## License & Third-Party Model Weights

- **Source code in this repository** (pipeline, FastAPI backend, evaluation and fine-tuning scripts): **Apache License 2.0**.
- **Third-party model weights** (stored outside Git in `models/` and downloaded separately): each model retains its original license. The **V1 Lingala demonstrator** is a **non-commercial R&D prototype**:

| V1 Component | Model / Source | Model License |
| :--- | :--- | :--- |
| ASR | `Sunbird/SunflowerASR` (CTranslate2 export) | See Hugging Face model card |
| Translation (TTT) | `facebook/nllb-200-distilled-600M` (+ LoRA v1) | **CC-BY-NC 4.0** (non-commercial) |
| Agent LLM | `Qwen/Qwen2.5-3B-Instruct` (Ollama Q4) | **Apache 2.0** |
| Speech Synthesis (TTS) | `UBC-NLP/Simba-TTS-lin` (ONNX export) | See UBC-NLP model card |

> Upcoming deliverables (**V2 Fang** and **Sprint 2 Document OCR**) target permissive model bases (`Apache 2.0` / `MIT`) and open community datasets (`CC-BY 4.0`).
