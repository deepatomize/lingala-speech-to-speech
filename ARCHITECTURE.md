# Architecture — Lingala Speech-to-Speech Pipeline (`lingala-sts-pipeline`)

Modular, 100% open-source Speech-to-Speech (STS) microservice for Lingala, exposing a FastAPI HTTP interface connected to the DeepAtomize web portal via `GET /api/manifest`.

---

## 1. End-to-End Data Flow

```mermaid
flowchart LR
    U["Lingala Audio / Text"] --> NORM["ffmpeg Normalization (16 kHz mono WAV)"]
    NORM --> ASR["1. ASR · SunflowerASR CT2 (without_timestamps=True)"]
    ASR --> TTT_F["2a. TTT Forward · NLLB-200 LoRA v1 CT2 (lin -> eng/fra)"]
    TTT_F --> ROUTER{"0 ms Router"}
    ROUTER -->|Generic QA| LLM["3. QA Agent · Qwen Ollama Q4"]
    ROUTER -->|Math / Time| TOOLS["Sandboxed Tools (AST Calc / Datetime)"]
    ROUTER -->|Entity / News| REACT["Bounded ReAct (<=3 steps) + Web Search"]
    TOOLS --> LLM
    REACT --> LLM
    LLM --> DISP["Phase 1 · Structured Screen Answer"]
    LLM --> ORAL["Phase 2 · Concise Spoken Reformat"]
    ORAL --> TTT_B["2b. TTT Backward · NLLB-200 LoRA v1 CT2 (eng/fra -> lin + anti-loop)"]
    TTT_B --> VERB["Lingala Number/Math Verbalization + ɛ/ɔ Folding"]
    VERB --> TTS["4. TTS · Simba-TTS-lin (ONNX Runtime CPU)"]
    TTS --> WAV["16 kHz WAV Audio"]
```

*(In Offline Mode `intranet_only=True`, the `Web Search` branch is strictly disabled at both router and agent levels, and sessions remain RAM-only with zero disk persistence.)*

---

## 2. Repository Structure

```text
lingala-sts-pipeline/
├── ARCHITECTURE.md            # System architecture, API contract, security & privacy
├── README.md                  # Quickstart, benchmarks & licenses
├── Dockerfile.cloudrun        # Standalone container image (FastAPI + CT2/ONNX)
├── project.manifest.json      # Plug-and-play descriptor exposed on /api/manifest
├── .env.example               # Secret-free environment template
├── configs/                   # 3 active hardware profiles
│   ├── single_gpu_low_vram.yaml  # 8 GB GPU (Qwen2.5-3B Q4 + NLLB LoRA v1 + ONNX TTS)
│   ├── gpu_16gb_react.yaml       # 12–24 GB GPU (Qwen3.5-9B Q4 + NLLB LoRA v1 + ONNX TTS)
│   └── mock_dryrun.yaml          # CPU / CI mock profile (zero heavy weights)
├── pipeline/                  # Reusable AI core (independent from FastAPI)
│   ├── config.py              # Configuration dataclasses + CUDA/CPU auto-detection
│   ├── audio.py               # ffmpeg normalization, silence padding, PCM16 WAV
│   ├── asr.py                 # FasterWhisperASRAdapter (CT2, without_timestamps=True)
│   ├── translator.py          # NLLBCT2TranslatorAdapter (sentence splitting, beam>=3, auto-recovery)
│   ├── llm.py                 # Ollama / OpenAI-compatible / Transformers adapters
│   ├── tools.py               # Whitelisted AST calculator, datetime, web_search, route_question
│   ├── agent.py               # QAAgentRunner (fast QA, bounded ReAct, geo-neutrality, 2-phase output)
│   ├── text_clean.py          # Markdown stripping, Lingala verbalization, leak/loop detection
│   ├── tts.py                 # Simba-TTS PyTorch (`normalize_lingala_for_vits`) & ONNX Runtime CPU
│   ├── metrics.py             # WER, CER, start truncation, p50/p95 latency, RAM/VRAM
│   └── orchestrator.py        # LingalaPipeline (one-pass or sequential low-VRAM orchestration)
├── backend/                   # FastAPI HTTP microservice
│   ├── app.py                 # REST endpoints, CORS, security headers, chunked upload, rate-limit
│   ├── service.py             # Thread-safe PipelineService (split GPU/CPU locks, multi-turn sessions)
│   ├── rate_limit.py          # LRU-bounded SlidingWindowRateLimiter per client IP
│   └── storage.py             # SQLite WAL persistence with PII anonymization & auto-migration
├── finetuning/                # Modular evaluation & reproducible LoRA fine-tuning
│   ├── eval/                  # Full vs Quantized suite: eval_{asr,ttt,tts,agent}.py + report_all.py
│   └── train_ttt/             # Leak-free corpus prep, NLLB LoRA BF16 training, CT2 export & eval
├── scripts/                   # CLI utilities (setup_models.py, convert_ct2.py, run_once.py, export_tts_onnx.py)
├── tests/                     # Automated unit & API suite (test_core.py, test_api.py — 31 tests)
└── data/                      # Public evaluation manifests (WAV outputs & SQLite DB git-ignored)
```

---

## 3. Core Model Components (V1.3)

| Component | Deployed Model | Format / Precision | Measured Quality | Critical Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **1. ASR** | `models/sunflowers-ct2-int8` (`Sunbird/SunflowerASR`) | CTranslate2 `int8_float16` (GPU) | Ortho WER **6.3–11.8%** (`FLEURS ln_cd` / `Lingala TTS`, N=63×2), **0%** clipped starts | `without_timestamps: true` required (otherwise clips first BPE token) |
| **2. TTT** | `models/nllb-ft-v1-ct2-int8` (`NLLB-200-600M` + LoRA v1) | CTranslate2 `int8_float16` (GPU) | `FLORES+` `en→ln` **52.22 chrF++**, `Congo Everyday` **58.09–59.27 chrF++**, **0%** loops | `fix_mistral_regex: false`, `beam_size >= 3`, sentence batching + anti-loop |
| **3. Agent** | Ollama `qwen2.5:3b-instruct` (8 GB) / `qwen3.5:9b` (12–24 GB) | GGUF Q4 (`think: false`) | **93.1%** pass rate on 29-case internal suite (`100%` math/offline/spoken) | Geo-neutrality when no location is given; `0` web calls in offline mode |
| **4. TTS** | `models/simba-tts-lin-onnx` (`UBC-NLP/Simba-TTS-lin`) | ONNX Runtime CPU (`110 MB`, 0 PyTorch) | RT-CER **3.73%** on 18 Lingala sentences, **0%** clipping | `verbalize_lingala_for_tts` + `normalize_lingala_for_vits` (`ɛ/ɔ`/diacritics) |

---

## 4. Hardware Profiles (`configs/`)

| Profile | Target Hardware | Estimated VRAM | LLM | TTS |
| :--- | :--- | :--- | :--- | :--- |
| `configs/single_gpu_low_vram.yaml` | **8 GB GPU** | ~4.5–5.5 GB | Ollama `qwen2.5:3b-instruct` | `onnx_vits` (CPU, 4 threads) |
| `configs/gpu_16gb_react.yaml` | **12–24 GB GPU** | ~9–11 GB | Ollama `qwen3.5:9b` (`think=false`) | `onnx_vits` (CPU, 4 threads) |
| `configs/mock_dryrun.yaml` | **CPU / CI** | 0 GB | `mock` | `mock` |

---

## 5. FastAPI Contract (`backend/app.py`)

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Service status, active engines, capabilities, quotas (`hardware` omitted when `EXPOSE_HARDWARE_INFO=false`) |
| `/api/manifest` | `GET` | Plug-and-play project descriptor (`project.manifest.json` + commit + engines) |
| `/api/transcribe` | `POST` | Multipart audio upload (chunked 64 KiB cap `<= MAX_AUDIO_MB`) + opt-in `consent_save_audio` + `session_id` → ffmpeg + Lingala ASR |
| `/api/respond` | `POST` | Lingala text + `session_id` + `intranet_only` + `consent_save_chat` + `pivot_lang` → TTT fwd + multi-turn pivot Agent + TTT bwd |
| `/api/synthesize` | `POST` | Lingala text (+ optional `session_id`, `turn_index`) → WAV synthesis + `/api/audio/<id>.wav` |
| `/api/sessions/{session_id}` | `GET` / `DELETE` | Fetch or permanently delete a chat session (ephemeral RAM or SQLite if persisted) |
| `/api/audio/{filename}` | `GET` | Safe WAV download (strict anti path-traversal regex `_SAFE_WAV_RE`) |
| `/api/submissions` | `POST` | Community Hub / collaboration forms (anti-spam honeypot + mandatory consent) |
| `/api/feedback` | `POST` | Native answer quality rating (`comprehensible`, `approximate`, `error`) linked to session & turn |

---

## 6. Security, Concurrency & Privacy

- **Zero secrets or personal paths**: `.env`, `data/app.db*`, `data/contributions/`, `data/outputs/`, and `models/` are git-ignored. Stored paths are strictly relative (`_safe_rel_path`), and HTTP 500 errors return generic messages while logging full tracebacks server-side.
- **Anti-abuse & production hardening**:
  - Chunked upload reader (64 KiB blocks) rejects oversized audio with HTTP `413` before exhausting RAM.
  - LRU-bounded `SlidingWindowRateLimiter` (`max_keys=10,000`) covers inference, sessions, feedback, and submission endpoints.
  - Reverse-proxy headers (`CF-Connecting-IP`, `X-Forwarded-For`) are ignored unless `TRUST_PROXY_HEADERS=true`.
  - Production flags `ENABLE_DOCS=false` and `EXPOSE_HARDWARE_INFO=false` + HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`).
- **Concurrency on modest hardware**:
  - Split `_gpu_lock` (ASR / TTT) and `_tts_lock` (ONNX CPU TTS) allow CPU speech synthesis to run in parallel with GPU stages, while external Ollama / Web Search calls do not stall GPU translation.
  - Concurrency semaphore (`MAX_CONCURRENT_INFERENCE`, default `4`) returns HTTP `503 Retry-After: 5` under overload instead of crashing.
- **Privacy & PII redaction**:
  - SQLite runs in `WAL` mode (`busy_timeout=5000`); persisted text exchanges automatically redact emails, phone numbers, IPv4 addresses, and card numbers (`anonymize_pii_text`).
  - Raw voice recordings are strictly opt-in (`consent_save_audio=false` by default, zero voice cloning) with a configurable disk cap (`MAX_AUDIO_CONTRIBUTIONS_MB`).
- **Multi-turn isolation**: ASR, TTT, and TTS remain strictly single-turn; only the Agent consumes the sliding pivot window (`max_history_turns=6`, compact tool traces on the last `2` turns, strict `user`/`assistant` role filtering).
- **Safe tool execution**: Calculator uses a whitelisted AST parser (no `eval()`/`exec()`, bounded exponents).
