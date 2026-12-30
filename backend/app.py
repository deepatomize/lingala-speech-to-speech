from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.request
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .persistence import StorageSyncManager
from .rate_limit import SlidingWindowRateLimiter
from .service import PipelineService, resolve_default_config_path
from .storage import AppStore

_SAFE_WAV_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}\.wav$")
_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
logger = logging.getLogger(__name__)


def _validate_session_id(session_id: str | None) -> str | None:
    if session_id is None:
        return None
    cleaned = session_id.strip()
    if not cleaned:
        return None
    if not _SAFE_SESSION_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Identifiant de session invalide (8 à 64 caractères alphanumériques, '-' ou '_').",
        )
    return cleaned

# DeepAtomize Brand Mark — N2 · D-Atome Neuronal (P2 · Cobalt & Cyan)
_BRAND_FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#060E22" />
      <stop offset="100%" stop-color="#0E234E" />
    </linearGradient>
    <linearGradient id="dgrad" x1="12" y1="10" x2="54" y2="54" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#3B82F6" />
      <stop offset="100%" stop-color="#22D3EE" />
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="16" fill="url(#bg)" />
  <path d="M15 12V52M15 12H30C42.5 12 51 20.5 51 32C51 43.5 42.5 52 30 52H15" stroke="url(#dgrad)" stroke-width="4.8" stroke-linecap="round" stroke-linejoin="round" />
  <ellipse cx="33" cy="32" rx="21" ry="9" transform="rotate(-26 33 32)" stroke="#22D3EE" stroke-opacity="0.5" stroke-width="1.9" />
  <path d="M23.5 25L33 21M23.5 25L33 32M23.5 39L33 32M23.5 39L33 43M33 21L42 32M33 32L42 32M33 43L42 32" stroke="#E2E8F0" stroke-opacity="0.78" stroke-width="1.9" stroke-linecap="round" />
  <circle cx="23.5" cy="25" r="2.8" fill="#F1F5F9" />
  <circle cx="23.5" cy="39" r="2.8" fill="#F1F5F9" />
  <circle cx="33" cy="21" r="2.9" fill="#3B82F6" />
  <circle cx="33" cy="32" r="3.2" fill="#FBBF24" />
  <circle cx="33" cy="43" r="2.9" fill="#22D3EE" />
  <circle cx="42" cy="32" r="3.1" fill="#3B82F6" />
</svg>"""


class RespondRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    intranet_only: bool = False
    pivot_lang: Literal["eng_Latn", "fra_Latn"] | None = None
    session_id: str | None = Field(default=None, max_length=64)
    consent_save_chat: bool = False
    input_source: Literal["text", "voice"] = "text"
    audio_contribution_id: int | None = Field(default=None, ge=1)
    asr_latency_ms: float | None = Field(default=None, ge=0.0)
    asr_backend: str | None = Field(default=None, max_length=120)
    session_mode_override: Literal["lingala_voice", "text_only_fr", "text_only_en"] | None = None
    asr_detected_language: str | None = Field(default=None, max_length=16)


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=600)
    session_id: str | None = Field(default=None, max_length=64)
    turn_index: int | None = Field(default=None, ge=1)


class SubmissionRequest(BaseModel):
    kind: Literal[
        "hub_dataset",
        "hub_model",
        "hub_project",
        "course_request",
        "pilot_solution",
        "fang_community",
        "collaboration",
    ]
    name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=160)
    organization: str = Field(default="", max_length=160)
    language: str = Field(default="Lingala", min_length=2, max_length=80)
    sector: str = Field(default="", max_length=100)
    resource_url: str = Field(default="", max_length=400)
    license: str = Field(default="", max_length=80)
    message: str = Field(..., min_length=10, max_length=2500)
    consent: bool = Field(...)
    website_hp: str = Field(default="", max_length=200)


class FeedbackRequest(BaseModel):
    rating: Literal["comprehensible", "approximate", "error"]
    input_text: str = Field(default="", max_length=500)
    output_ln: str = Field(default="", max_length=800)
    qa_route: str = Field(default="", max_length=64)
    comment: str = Field(default="", max_length=500)
    session_id: str | None = Field(default=None, max_length=64)
    turn_index: int | None = Field(default=None, ge=1)
    audio_filename: str | None = Field(default=None, max_length=128)


def _read_git_commit() -> str:
    env_sha = os.environ.get("GIT_COMMIT", "").strip()
    if env_sha:
        return env_sha[:12]
    try:
        head_path = Path(".git/HEAD")
        if not head_path.exists():
            return "local"
        ref = head_path.read_text(encoding="utf-8").strip()
        if ref.startswith("ref: "):
            ref_file = Path(".git") / ref[5:].strip()
            if ref_file.exists():
                return ref_file.read_text(encoding="utf-8").strip()[:12]
            return "local-dev"
        return ref[:12]
    except Exception:
        return "local"


def _load_project_manifest() -> dict:
    manifest_path = Path(os.environ.get("PROJECT_MANIFEST_PATH", "project.manifest.json"))
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "id": "lingala-sts-pipeline",
        "version": "1.0.0",
        "sprint": "Sprint 1",
        "status": "live",
        "modalities": ["voice", "text"],
    }


def _client_ip(request: Request, trust_proxy_headers: bool = False) -> str:
    if trust_proxy_headers:
        cf_ip = request.headers.get("cf-connecting-ip", "").strip()
        if cf_ip:
            return cf_ip[:128]
        fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if fwd:
            return fwd[:128]
    return request.client.host if request.client else "local"


async def _read_upload_bounded(
    file: UploadFile,
    max_bytes: int,
    content_length_header: str | None = None,
) -> bytes:
    """Lit un fichier uploadé par blocs (64 Ko) pour éviter toute saturation RAM (OOM)."""
    max_mb_display = max(1, int(round(max_bytes / (1024 * 1024))))
    if content_length_header:
        try:
            declared = int(content_length_header.strip())
            if declared > max_bytes + 65536:
                raise HTTPException(
                    status_code=413,
                    detail=f"Audio trop volumineux (max {max_mb_display} Mo / ~15 s).",
                )
        except ValueError:
            pass

    buf = bytearray()
    chunk_size = 65536
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Audio trop volumineux (max {max_mb_display} Mo / ~15 s).",
            )
    return bytes(buf)


def _forward_webhook(url: str, payload: dict) -> None:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            resp.read()
    except Exception:
        pass


def create_app(
    config_path: str | Path | None = None,
    db_path: str | Path = "data/app.db",
    audio_out_dir: str | Path = "data/outputs/api",
    contributions_dir: str | Path | None = None,
    max_contributions_mb: float | None = None,
    rate_limit_per_hour: int | None = None,
    max_audio_mb: float | None = None,
    warmup_on_start: bool | None = None,
    async_warmup_on_start: bool | None = None,
    max_concurrent_inference: int | None = None,
    trust_proxy_headers: bool | None = None,
    enable_docs: bool | None = None,
    expose_hardware_info: bool | None = None,
    persist_backup_dir: str | Path | None = None,
    on_persist_sync: Callable[[], None] | None = None,
) -> FastAPI:
    cfg_path = Path(config_path) if config_path else resolve_default_config_path()
    rl_max = rate_limit_per_hour or int(os.environ.get("RATE_LIMIT_PER_HOUR", "60"))
    max_bytes = int((max_audio_mb or float(os.environ.get("MAX_AUDIO_MB", "5.0"))) * 1024 * 1024)
    max_contrib_mb = (
        float(max_contributions_mb)
        if max_contributions_mb is not None
        else float(os.environ.get("MAX_AUDIO_CONTRIBUTIONS_MB", "1024"))
    )
    max_conc = max(1, max_concurrent_inference or int(os.environ.get("MAX_CONCURRENT_INFERENCE", "4")))
    do_warmup = (
        warmup_on_start
        if warmup_on_start is not None
        else os.environ.get("PIPELINE_WARMUP", "false").lower() in ("1", "true", "yes")
    )
    do_async_warmup = (
        async_warmup_on_start
        if async_warmup_on_start is not None
        else os.environ.get("PIPELINE_ASYNC_WARMUP", "false").lower() in ("1", "true", "yes")
    )
    trust_proxy = (
        trust_proxy_headers
        if trust_proxy_headers is not None
        else os.environ.get("TRUST_PROXY_HEADERS", "false").lower() in ("1", "true", "yes")
    )
    docs_enabled = (
        enable_docs
        if enable_docs is not None
        else os.environ.get("ENABLE_DOCS", "true").lower() in ("1", "true", "yes")
    )
    show_hw = (
        expose_hardware_info
        if expose_hardware_info is not None
        else os.environ.get("EXPOSE_HARDWARE_INFO", "true").lower() in ("1", "true", "yes")
    )

    raw_backup_dir = (
        str(persist_backup_dir).strip()
        if persist_backup_dir is not None
        else os.environ.get("PERSIST_BACKUP_DIR", "").strip()
    )
    sync_mgr: StorageSyncManager | None = None
    if raw_backup_dir:
        sync_interval = float(os.environ.get("PERSIST_SYNC_INTERVAL_S", "20"))
        sync_immediate = os.environ.get("PERSIST_SYNC_IMMEDIATE", "false").lower() in ("1", "true", "yes")
        sync_mgr = StorageSyncManager(
            db_path=db_path,
            backup_dir=raw_backup_dir,
            sync_interval_s=sync_interval,
            immediate_sync=sync_immediate,
            on_sync=on_persist_sync,
        )
        sync_mgr.restore_if_present()

    store = AppStore(db_path=db_path)
    contrib_dir = Path(contributions_dir) if contributions_dir else (Path(db_path).parent / "contributions" / "audio")
    service = PipelineService(
        config_path=cfg_path,
        audio_out_dir=audio_out_dir,
        store=store,
        contributions_dir=contrib_dir,
        max_contributions_mb=max_contrib_mb,
        sync_manager=sync_mgr,
    )
    limiter = SlidingWindowRateLimiter(max_requests=rl_max, window_seconds=3600)
    inference_sem = threading.BoundedSemaphore(value=max_conc)

    @contextmanager
    def _inference_slot():
        acquired = inference_sem.acquire(blocking=False)
        if not acquired:
            raise HTTPException(
                status_code=503,
                detail="Serveur IA occupé (capacité simultanée atteinte). Réessayez dans quelques secondes.",
                headers={"Retry-After": "5"},
            )
        try:
            yield
        finally:
            inference_sem.release()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.startup(do_warmup=do_warmup)
        if do_async_warmup and not do_warmup:
            service.start_background_warmup()
        if sync_mgr is not None:
            sync_mgr.start()
        try:
            yield
        finally:
            service.shutdown()
            if sync_mgr is not None:
                sync_mgr.close()

    app = FastAPI(
        title="DeepAtomize — Lingala Open Voice API (Sprint 1)",
        description="100% open-source Speech-to-Speech microservice (ASR CT2 + NLLB + Qwen + Simba-TTS ONNX + FR/EN text-only mode). Brand: P2 Cobalt & Cyan · N2 D-Atome Neuronal.",
        version="1.4.0",
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )

    allowed_origins = [
        o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins or ["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization", "X-Requested-With"],
    )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=()")
        return response

    def _enforce_rate_limit(request: Request) -> None:
        ok, retry_after = limiter.allow(_client_ip(request, trust_proxy_headers=trust_proxy))
        if not ok:
            raise HTTPException(
                status_code=429,
                detail=f"Quota temporaire atteint ({rl_max} req/h). Réessayez dans {retry_after}s ou utilisez les exemples pré-calculés.",
                headers={"Retry-After": str(retry_after)},
            )

    @app.get("/favicon.svg", include_in_schema=False)
    @app.get("/favicon.ico", include_in_schema=False)
    def favicon_svg() -> Response:
        return Response(
            content=_BRAND_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/health")
    def health() -> dict:
        data = service.health()
        if not show_hw:
            data.pop("hardware", None)
        data["rate_limit_per_hour"] = rl_max
        data["max_audio_mb"] = round(max_bytes / (1024 * 1024), 1)
        data["max_concurrent_inference"] = max_conc
        data["persistence_backup_enabled"] = sync_mgr is not None
        return data

    @app.get("/api/manifest")
    def manifest() -> dict:
        base_manifest = _load_project_manifest()
        live = service.health()
        return {
            **base_manifest,
            "git_commit": _read_git_commit(),
            "ready": live.get("ready", False),
            "config_name": live.get("config_name", ""),
            "engines": live.get("engines", {}),
        }

    @app.post("/api/transcribe")
    async def transcribe(
        request: Request,
        file: UploadFile = File(...),
        consent_save_audio: bool = Form(False),
        session_id: str | None = Form(None),
    ) -> dict:
        _enforce_rate_limit(request)
        sid = _validate_session_id(session_id)
        raw = await _read_upload_bounded(
            file,
            max_bytes=max_bytes,
            content_length_header=request.headers.get("content-length"),
        )
        if not raw:
            raise HTTPException(status_code=400, detail="Fichier audio vide.")
        suffix = Path(file.filename or "audio.webm").suffix or ".webm"
        try:
            with _inference_slot():
                return service.transcribe_audio_bytes(
                    raw,
                    suffix=suffix,
                    consent_save_audio=bool(consent_save_audio),
                    session_id=sid,
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Erreur interne transcription ASR")
            raise HTTPException(status_code=500, detail="Erreur interne lors de la transcription ASR.") from exc

    @app.post("/api/respond")
    def respond(request: Request, body: RespondRequest) -> dict:
        _enforce_rate_limit(request)
        sid = _validate_session_id(body.session_id)
        try:
            with _inference_slot():
                return service.respond_text(
                    text_ln=body.text,
                    intranet_only=body.intranet_only,
                    pivot_lang_override=body.pivot_lang,
                    session_id=sid,
                    consent_save_chat=bool(body.consent_save_chat),
                    input_source=body.input_source,
                    audio_contribution_id=body.audio_contribution_id,
                    asr_latency_ms=body.asr_latency_ms,
                    asr_backend=body.asr_backend,
                    session_mode_override=body.session_mode_override,
                    asr_detected_language=body.asr_detected_language,
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Erreur interne raisonnement QA")
            raise HTTPException(status_code=500, detail="Erreur interne lors du raisonnement QA.") from exc

    @app.post("/api/synthesize")
    def synthesize(request: Request, body: SynthesizeRequest) -> dict:
        _enforce_rate_limit(request)
        sid = _validate_session_id(body.session_id)
        try:
            with _inference_slot():
                return service.synthesize_speech(
                    body.text,
                    session_id=sid,
                    turn_index=body.turn_index,
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Erreur interne synthèse TTS")
            raise HTTPException(status_code=500, detail="Erreur interne lors de la synthèse vocale TTS.") from exc

    @app.get("/api/sessions/{session_id}")
    def get_session(request: Request, session_id: str) -> dict:
        _enforce_rate_limit(request)
        sid = _validate_session_id(session_id)
        assert sid is not None
        data = service.get_session(sid)
        if data is None:
            raise HTTPException(status_code=404, detail="Session introuvable.")
        return data

    @app.delete("/api/sessions/{session_id}")
    def delete_session(request: Request, session_id: str) -> dict:
        _enforce_rate_limit(request)
        sid = _validate_session_id(session_id)
        assert sid is not None
        deleted = service.delete_session(sid)
        return {"session_id": sid, "deleted": deleted}

    @app.get("/api/audio/{filename}")
    def get_audio(filename: str) -> FileResponse:
        if not _SAFE_WAV_RE.match(filename):
            raise HTTPException(status_code=400, detail="Nom de fichier invalide.")
        target = (service.audio_out_dir / filename).resolve()
        if target.parent != service.audio_out_dir.resolve() or not target.exists():
            backup_target = sync_mgr.resolve_tts_backup(filename) if sync_mgr is not None else None
            if backup_target is None:
                raise HTTPException(status_code=404, detail="Fichier audio introuvable.")
            target = backup_target
        return FileResponse(
            str(target),
            media_type="audio/wav",
            filename=filename,
            content_disposition_type="inline",
        )

    @app.post("/api/submissions")
    def submit(request: Request, body: SubmissionRequest) -> dict:
        _enforce_rate_limit(request)
        if body.website_hp.strip():
            # Piège anti-spam silencieux : ne pas stocker ni transférer les bots.
            return {"id": 0, "status": "accepted"}
        if not body.consent:
            raise HTTPException(status_code=400, detail="Le consentement explicite est obligatoire.")
        payload = body.model_dump(exclude={"website_hp"})
        row_id = store.add_submission(payload)
        if sync_mgr is not None:
            sync_mgr.mark_dirty()
        webhook_url = os.environ.get("SUBMISSIONS_WEBHOOK_URL", "").strip()
        if webhook_url:
            _forward_webhook(webhook_url, {"id": row_id, **payload})
        return {"id": row_id, "status": "pending_review"}

    @app.get("/api/submissions/summary")
    def submissions_summary(request: Request) -> dict:
        _enforce_rate_limit(request)
        return store.submission_summary()

    @app.post("/api/feedback")
    def feedback(request: Request, body: FeedbackRequest) -> dict:
        _enforce_rate_limit(request)
        sid = _validate_session_id(body.session_id)
        payload = body.model_dump()
        payload["session_id"] = sid or ""
        row_id = store.add_feedback(payload)
        if sync_mgr is not None:
            sync_mgr.mark_dirty()
        return {"id": row_id, "status": "recorded"}

    # Si le build statique du frontend est présent (déploiement conteneur unique), le servir proprement.
    dist_dir = Path(os.environ.get("FRONTEND_DIST_DIR", "frontend/dist"))
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def spa_fallback(full_path: str):
            norm = full_path.lstrip("/")
            if norm == "api" or norm.startswith("api/"):
                raise HTTPException(status_code=404, detail="Endpoint API introuvable.")
            if norm and any(part.startswith(".") for part in Path(norm).parts):
                raise HTTPException(status_code=404, detail="Ressource introuvable.")
            candidate = (dist_dir / norm).resolve()
            if norm and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))
    else:
        @app.get("/", include_in_schema=False)
        def api_landing() -> HTMLResponse:
            live = service.health()
            commit = _read_git_commit()
            engines = live.get("engines", {})
            html = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="icon" type="image/svg+xml" href="/favicon.svg?v=2" />
  <title>DeepAtomize · Lingala Voice API</title>
  <style>
    body{{margin:0;font-family:system-ui,-apple-system,sans-serif;background:linear-gradient(135deg,#060E22 0%,#0E234E 55%,#081530 100%);color:#F1F5F9;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:24px}}
    .card{{max-width:720px;width:100%;background:rgba(15,25,46,.88);border:1px solid #1E3050;border-radius:24px;padding:32px;box-shadow:0 24px 64px rgba(0,0,0,.4)}}
    .top{{display:flex;align-items:center;gap:14px;margin-bottom:20px}}
    .brand{{font-size:22px;font-weight:700;letter-spacing:-.02em}} .brand .deep{{color:#3B82F6}} .brand .atomize{{color:#22D3EE}} .brand .sep{{font-weight:500;color:#94A3B8}}
    .sub{{font-family:ui-monospace,monospace;font-size:12px;color:#22D3EE;margin-top:2px}}
    .badge{{display:inline-flex;align-items:center;gap:8px;background:rgba(59,130,246,.16);border:1px solid rgba(59,130,246,.45);color:#93C5FD;padding:6px 14px;border-radius:999px;font-size:13px;font-weight:600;margin-bottom:16px}}
    .dot{{width:8px;height:8px;border-radius:999px;background:#22D3EE}}
    h1{{margin:0 0 10px;font-size:28px;line-height:1.2}}
    p{{margin:0 0 22px;color:#94A3B8;line-height:1.6}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin-bottom:24px}}
    .box{{background:#070D19;border:1px solid #1E3050;border-radius:14px;padding:12px;font-family:ui-monospace,monospace}}
    .k{{font-size:11px;color:#94A3B8;text-transform:uppercase}} .v{{font-size:13px;color:#F1F5F9;margin-top:4px;word-break:break-word}}
    .actions{{display:flex;flex-wrap:wrap;gap:10px}}
    a{{text-decoration:none;font-weight:600;font-size:14px;padding:10px 20px;border-radius:999px}}
    .p{{background:#22D3EE;color:#041A24}} .s{{border:1px solid #3B82F6;color:#93C5FD}} .a{{border:1px solid #FBBF24;color:#FDE68A}}
  </style>
</head>
<body>
  <main class="card">
    <div class="top">
      <img src="/favicon.svg" width="46" height="46" alt="DeepAtomize" />
      <div>
        <div class="brand"><span class="deep">Deep</span><span class="atomize">Atomize</span><span class="sep"> · Lingala Voice API</span></div>
        <div class="sub">Think. Atomize. Build. · v1.4.0 ({commit})</div>
      </div>
    </div>
    <div class="badge"><span class="dot"></span>Microservice IA détaché · 100 % Open-Source &amp; Local</div>
    <h1>Sprint 1 · Speech-to-Speech Lingala (V1)</h1>
    <p>API autonome branchée au portail DeepAtomize via <code>/api/manifest</code>. Zéro API propriétaire, mode privé (0 Web) pris en charge.</p>
    <div class="grid">
      <div class="box"><div class="k">ASR</div><div class="v">{engines.get("asr", "")}</div></div>
      <div class="box"><div class="k">TTT</div><div class="v">{engines.get("translator", "")}</div></div>
      <div class="box"><div class="k">LLM</div><div class="v">{engines.get("llm", "")}</div></div>
      <div class="box"><div class="k">TTS</div><div class="v">{engines.get("tts", "")}</div></div>
    </div>
    <div class="actions">
      <a class="p" href="/docs">Documentation Swagger /docs</a>
      <a class="s" href="/api/manifest">JSON /api/manifest</a>
      <a class="a" href="/api/health">Statut /api/health</a>
    </div>
  </main>
</body>
</html>"""
            return HTMLResponse(content=html)

    return app


app = create_app()
