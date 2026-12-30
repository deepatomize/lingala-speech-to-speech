from __future__ import annotations

import copy
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from pipeline.agent import ConversationTurn, QAAgentRunner
from pipeline.audio import load_wav_mono_float32, normalize_audio_ffmpeg
from pipeline.config import PipelineConfig, detect_hardware, load_config
from pipeline.lang_detect import (
    detect_confirmation,
    detect_confirmation_language,
    detect_explicit_language_request,
    detect_language,
    detect_return_to_lingala,
    is_pure_language_meta_query,
)
from pipeline.orchestrator import LingalaPipeline, StageTiming, _lang_display_name
from pipeline.text_clean import (
    clean_for_display_translation,
    clean_for_speech,
    detect_source_leaks,
    normalize_lingala_asr_text,
    restore_proper_noun_casing,
)

from .persistence import StorageSyncManager
from .storage import AppStore, _safe_rel_path

_META_ROUTES = frozenset(
    {
        "lang_confirm_prompt",
        "lang_switch_confirmed",
        "lang_switch_cancelled",
        "lang_switch_lingala",
    }
)


def _mode_capabilities(session_mode: str) -> tuple[bool, bool]:
    """Retourne (tts_enabled, voice_input_enabled) selon l'état de la session."""
    if session_mode == "lingala_voice":
        return True, True
    if session_mode == "awaiting_lang_confirm":
        return False, True
    return False, False


def _infer_turn_mode(turn: dict[str, Any]) -> str:
    """Déduit le mode conversationnel d'un tour (RAM ou réhydraté depuis SQLite)."""
    sm = str(turn.get("session_mode") or "").strip()
    if sm in ("lingala_voice", "text_only_fr", "text_only_en", "awaiting_lang_confirm"):
        return sm
    if str(turn.get("mode") or "") == "direct_text":
        for st in turn.get("stages") or []:
            if isinstance(st, dict) and st.get("stage") == "qa_llm":
                extra = st.get("extra") or {}
                dlang = str(extra.get("direct_text_lang") or "").strip().lower()
                if dlang == "fr":
                    return "text_only_fr"
                if dlang == "en":
                    return "text_only_en"
        return "text_only_fr" if str(turn.get("pivot_lang") or "") == "fra_Latn" else "text_only_en"
    return "lingala_voice"


def _build_confirmation_prompt(target_lang: str) -> dict[str, str]:
    if target_lang == "fr_en":
        return {
            "target_lang": "fr_en",
            "target_mode": "text_only_fr",
            "yes_label": "Continuer en français (écrit)",
            "yes_value": "Français",
            "alt_yes_label": "Continue in English (text)",
            "alt_yes_value": "English",
            "no_label": "Rester en vocal Lingala",
            "no_value": "Non",
        }
    if target_lang == "fr":
        return {
            "target_lang": "fr",
            "target_mode": "text_only_fr",
            "yes_label": "Continuer en français (écrit)",
            "no_label": "Rester en vocal Lingala",
            "yes_value": "Oui",
            "no_value": "Non",
        }
    return {
        "target_lang": "en",
        "target_mode": "text_only_en",
        "yes_label": "Continue in English (text)",
        "no_label": "Stay in Lingala voice",
        "yes_value": "Yes",
        "no_value": "No",
    }


def _build_lang_confirm_message(
    target_lang: str,
    input_source: str,
    is_explicit_lang_query: bool = False,
) -> str:
    if target_lang == "fr_en" or input_source == "voice":
        return (
            "Je perçois que vous parlez en français ou en anglais. "
            "Je suis avant tout conçu pour les échanges vocaux en lingala, "
            "mais je peux vous répondre à l'écrit dans l'une de ces deux langues (sans voix ni audio). "
            "/ I noticed you spoke in English or French. "
            "I'm primarily built for Lingala voice conversations, "
            "but I can reply in English or French text-only (no audio)."
        )

    if target_lang == "fr":
        if is_explicit_lang_query:
            return (
                "Oui, je peux aussi vous répondre en français ! "
                "Je suis avant tout conçu pour les échanges vocaux en lingala, "
                "mais nous pouvons continuer cette discussion en français à l'écrit "
                "(sans micro ni synthèse audio). Souhaitez-vous passer en français à l'écrit ?"
            )
        return (
            "Je vois que vous m'écrivez en français. "
            "Je suis avant tout conçu pour les échanges vocaux en lingala, "
            "mais je peux tout à fait vous répondre en français à l'écrit "
            "(sans voix ni audio). Souhaitez-vous continuer en français à l'écrit ?"
        )

    if is_explicit_lang_query:
        return (
            "Yes, I can also reply in English! "
            "I'm primarily built for voice conversations in Lingala, "
            "but we can continue this chat in English text-only "
            "(without microphone or audio replies). Would you like to switch to English text mode?"
        )
    return (
        "I notice you're writing to me in English. "
        "I'm primarily built for voice conversations in Lingala, "
        "but I can gladly answer you in English in text-only mode "
        "(without voice or audio). Would you like to continue in English text-only?"
    )


def _build_lang_confirm_reply(
    target_lang: str,
    input_source: str,
    is_explicit_lang_query: bool = False,
) -> tuple[str, dict[str, str]]:
    return (
        _build_lang_confirm_message(target_lang, input_source, is_explicit_lang_query=is_explicit_lang_query),
        _build_confirmation_prompt(target_lang),
    )


def _safe_model_ref(model_path: str) -> str:
    raw = (model_path or "").strip()
    if not raw:
        return ""
    p = Path(raw)
    return p.name if p.is_absolute() else raw


class PipelineService:
    """Service thread-safe exposant les 3 étapes granulaires (transcribe / respond / synthesize) + sessions chat."""

    def __init__(
        self,
        config_path: str | Path,
        audio_out_dir: str | Path = "data/outputs/api",
        store: AppStore | None = None,
        contributions_dir: str | Path = "data/contributions/audio",
        max_contributions_mb: float = 1024.0,
        ram_session_max: int = 128,
        ram_session_ttl_s: float = 3600.0,
        sync_manager: StorageSyncManager | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.audio_out_dir = Path(audio_out_dir)
        self.audio_out_dir.mkdir(parents=True, exist_ok=True)
        self.contributions_dir = Path(contributions_dir)
        self.max_contributions_bytes = (
            int(float(max_contributions_mb) * 1024 * 1024) if float(max_contributions_mb) > 0 else 0
        )
        self.store = store
        self.sync_manager = sync_manager
        self.cfg: PipelineConfig = load_config(self.config_path)
        self.pipe = LingalaPipeline(self.cfg)
        self._gpu_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._lock = self._gpu_lock  # alias rétrocompatible
        self._session_lock = threading.Lock()
        self._session_mutexes: dict[str, threading.Lock] = {}
        self._ram_sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._ram_session_max = max(8, int(ram_session_max))
        self._ram_session_ttl_s = max(60.0, float(ram_session_ttl_s))
        self.warmup_ms: dict[str, float] = {}
        self.ready = False

    def startup(self, do_warmup: bool = False) -> None:
        if do_warmup:
            with self._gpu_lock, self._tts_lock:
                self.warmup_ms = self.pipe.warmup()
        self.ready = True

    def start_background_warmup(self) -> None:
        """Préchauffe Ollama, NLLB et TTS en tâche de fond sans bloquer /api/health ni la sonde Cloud Run."""
        if self.cfg.low_vram_sequential:
            return

        def _worker() -> None:
            timings: dict[str, float] = {}
            # 1) LLM (Ollama) en premier : le plus long à froid depuis GCS FUSE, sans bloquer _gpu_lock
            try:
                t0 = time.perf_counter()
                self.pipe.llm.load()
                timings["llm_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            except Exception as exc:
                logger.warning("Préchauffage LLM ignoré : %s", exc)

            # 2) Traducteur NLLB (verrou GPU court, idempotent si déjà chargé par une requête)
            if self.cfg.mode == "pivot":
                try:
                    t0 = time.perf_counter()
                    with self._gpu_lock:
                        self.pipe.translator.load()
                    timings["translator_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                except Exception as exc:
                    logger.warning("Préchauffage traducteur ignoré : %s", exc)

            # 3) Synthèse vocale TTS ONNX CPU
            try:
                t0 = time.perf_counter()
                with self._tts_lock:
                    self.pipe.tts.load()
                timings["tts_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            except Exception as exc:
                logger.warning("Préchauffage TTS ignoré : %s", exc)

            if timings:
                self.warmup_ms.update(timings)
                logger.info("Préchauffage arrière-plan terminé : %s", timings)

        threading.Thread(target=_worker, name="deepatomize-warmup", daemon=True).start()

    def shutdown(self) -> None:
        with self._gpu_lock, self._tts_lock:
            self.pipe.unload_all()
        self.ready = False

    def health(self) -> dict[str, Any]:
        hw = detect_hardware()
        return {
            "status": "ok",
            "ready": self.ready,
            "config_name": self.cfg.name,
            "mode": self.cfg.mode,
            "pivot_lang": self.cfg.translator.tgt_lang if self.cfg.mode == "pivot" else self.cfg.translator.src_lang,
            "sovereign_open_source": self.cfg.llm.backend in ("ollama", "transformers", "mock"),
            "intranet_supported": True,
            "multi_turn_chat": True,
            "opt_in_contributions": True,
            "engines": {
                "asr": f"{self.cfg.asr.backend} ({self.cfg.asr.device})",
                "translator": f"{self.cfg.translator.backend} ({self.cfg.translator.device})",
                "llm": f"{self.cfg.llm.backend}:{self.cfg.llm.model}",
                "tts": f"{self.cfg.tts.backend} ({self.cfg.tts.device})",
            },
            "hardware": hw,
            "warmup_ms": self.warmup_ms,
        }

    def _get_session_mutex(self, session_id: str) -> threading.Lock:
        """Retourne un verrou dédié à session_id pour sérialiser respond_text sans bloquer d'autres sessions."""
        with self._session_lock:
            mutex = self._session_mutexes.get(session_id)
            if mutex is None:
                mutex = threading.Lock()
                self._session_mutexes[session_id] = mutex
            return mutex

    def _prune_ram_sessions_locked(self) -> None:
        now = time.monotonic()
        expired = [
            sid for sid, data in self._ram_sessions.items()
            if (now - float(data.get("_updated_mono", 0.0))) > self._ram_session_ttl_s
        ]
        for sid in expired:
            self._ram_sessions.pop(sid, None)
            mtx = self._session_mutexes.get(sid)
            if mtx is not None and not mtx.locked():
                self._session_mutexes.pop(sid, None)
        while len(self._ram_sessions) > self._ram_session_max:
            evicted_sid, _ = self._ram_sessions.popitem(last=False)
            mtx = self._session_mutexes.get(evicted_sid)
            if mtx is not None and not mtx.locked():
                self._session_mutexes.pop(evicted_sid, None)
        if len(self._session_mutexes) > self._ram_session_max * 2:
            orphans = [
                sid
                for sid, mtx in self._session_mutexes.items()
                if sid not in self._ram_sessions and not mtx.locked()
            ]
            for sid in orphans:
                self._session_mutexes.pop(sid, None)

    def _ensure_ram_session_loaded(self, session_id: str) -> dict[str, Any] | None:
        with self._session_lock:
            self._prune_ram_sessions_locked()
            sess = self._ram_sessions.get(session_id)
            if sess is not None:
                self._ram_sessions.move_to_end(session_id)
                return sess

        if self.store is not None:
            stored = self.store.get_session(session_id, limit=50)
            if stored is not None:
                hydrated = {
                    "session_id": session_id,
                    "created_at": stored["created_at"],
                    "updated_at": stored["updated_at"],
                    "pivot_lang": stored["pivot_lang"],
                    "intranet_only": stored["intranet_only"],
                    "session_mode": stored.get("session_mode") or "lingala_voice",
                    "pending_lang": stored.get("pending_lang") or "",
                    "pending_question": "",
                    "persisted": True,
                    "turns": list(stored["turns"]),
                    "_updated_mono": time.monotonic(),
                }
                with self._session_lock:
                    self._ram_sessions[session_id] = hydrated
                    self._prune_ram_sessions_locked()
                return hydrated
        return None

    def _get_session_state(self, session_id: str | None) -> tuple[str, str, str]:
        if not session_id:
            return "lingala_voice", "", ""
        sess = self._ensure_ram_session_loaded(session_id)
        if sess is None:
            return "lingala_voice", "", ""
        return (
            str(sess.get("session_mode") or "lingala_voice"),
            str(sess.get("pending_lang") or ""),
            str(sess.get("pending_question") or ""),
        )

    def _set_session_state(
        self,
        session_id: str,
        session_mode: str,
        pending_lang: str = "",
        pending_question: str = "",
        pivot_lang: str = "eng_Latn",
        intranet_only: bool = False,
        persist: bool = False,
    ) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._session_lock:
            self._prune_ram_sessions_locked()
            sess = self._ram_sessions.get(session_id)
            if sess is None:
                sess = {
                    "session_id": session_id,
                    "created_at": ts,
                    "updated_at": ts,
                    "pivot_lang": pivot_lang,
                    "intranet_only": bool(intranet_only),
                    "session_mode": session_mode,
                    "pending_lang": pending_lang,
                    "pending_question": pending_question,
                    "persisted": bool(persist),
                    "turns": [],
                    "_updated_mono": time.monotonic(),
                }
                self._ram_sessions[session_id] = sess
            else:
                self._ram_sessions.move_to_end(session_id)
                sess["updated_at"] = ts
                sess["session_mode"] = session_mode
                sess["pending_lang"] = pending_lang
                sess["pending_question"] = pending_question
                sess["_updated_mono"] = time.monotonic()
            was_persisted = bool(sess.get("persisted"))

        if (persist or was_persisted) and not intranet_only and self.store is not None:
            if self.store.update_session_state(session_id, session_mode, pending_lang):
                if self.sync_manager is not None:
                    self.sync_manager.mark_dirty()

    def _load_session_history(
        self,
        session_id: str,
        target_mode: str | None = None,
    ) -> list[ConversationTurn]:
        sess = self._ensure_ram_session_loaded(session_id)
        turns = list(sess["turns"]) if sess is not None else []

        selected: list[dict[str, Any]] = []
        if target_mode is None:
            for t in turns:
                if str(t.get("qa_route") or "") in _META_ROUTES:
                    continue
                selected.append(t)
        else:
            # Conserve uniquement les tours consécutifs les plus récents du même mode :
            # évite d'injecter d'anciens tours vocaux Lingala bruités dans un premier tour FR/EN confirmé,
            # tout en préservant le vrai multi-tour entre tours consécutifs du même mode.
            for t in reversed(turns):
                qa_route = str(t.get("qa_route") or "")
                t_mode = _infer_turn_mode(t)
                if qa_route in _META_ROUTES:
                    if qa_route in ("lang_switch_lingala", "lang_switch_confirmed") and t_mode != target_mode:
                        break
                    continue
                if t_mode != target_mode:
                    break
                selected.append(t)
            selected.reverse()

        history: list[ConversationTurn] = []
        for t in selected:
            u_piv = str(t.get("ttt_fwd_pivot") or t.get("input_ln") or "").strip()
            a_piv = str(t.get("display_answer_pivot") or t.get("final_ln_text") or "").strip()
            if u_piv or a_piv:
                history.append(
                    ConversationTurn(
                        user_pivot=u_piv,
                        assistant_pivot=a_piv,
                        tool_calls=list(t.get("tool_calls") or []),
                    )
                )
        return history

    def _record_session_turn(
        self,
        session_id: str,
        turn_record: dict[str, Any],
        persist: bool,
        session_mode: str | None = None,
        pending_lang: str | None = None,
        pending_question: str | None = None,
    ) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record_copy = {**turn_record, "created_at": ts}
        with self._session_lock:
            self._prune_ram_sessions_locked()
            sess = self._ram_sessions.get(session_id)
            if sess is None:
                eff_mode = session_mode or "lingala_voice"
                eff_pending = pending_lang if pending_lang is not None else ""
                sess = {
                    "session_id": session_id,
                    "created_at": ts,
                    "updated_at": ts,
                    "pivot_lang": record_copy["pivot_lang"],
                    "intranet_only": bool(record_copy["intranet_only"]),
                    "session_mode": eff_mode,
                    "pending_lang": eff_pending,
                    "pending_question": pending_question or "",
                    "persisted": bool(persist),
                    "turns": [],
                    "_updated_mono": time.monotonic(),
                }
                self._ram_sessions[session_id] = sess
            else:
                self._ram_sessions.move_to_end(session_id)
                sess["updated_at"] = ts
                if (
                    str(record_copy.get("mode") or "") != "direct_text"
                    and session_mode not in ("text_only_fr", "text_only_en")
                ):
                    sess["pivot_lang"] = record_copy["pivot_lang"]
                sess["intranet_only"] = bool(record_copy["intranet_only"])
                if session_mode is not None:
                    sess["session_mode"] = session_mode
                if pending_lang is not None:
                    sess["pending_lang"] = pending_lang
                if pending_question is not None:
                    sess["pending_question"] = pending_question
                sess["persisted"] = bool(sess.get("persisted") or persist)
                sess["_updated_mono"] = time.monotonic()

            record_copy["session_mode"] = sess.get("session_mode") or "lingala_voice"
            record_copy["pending_lang"] = sess.get("pending_lang") or ""
            next_idx = (int(sess["turns"][-1]["turn_index"]) + 1) if sess["turns"] else 1
            record_copy["turn_index"] = next_idx
            sess["turns"].append(record_copy)
            # Garde une fenêtre bornée en RAM (50 tours max par session)
            if len(sess["turns"]) > 50:
                sess["turns"] = sess["turns"][-50:]

        if persist and self.store is not None:
            self.store.add_chat_turn(session_id, record_copy)
            if self.sync_manager is not None:
                self.sync_manager.mark_dirty()
        return next_idx

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._session_lock:
            self._prune_ram_sessions_locked()
            sess = self._ram_sessions.get(session_id)
            if sess is not None:
                self._ram_sessions.move_to_end(session_id)
                smode = str(sess.get("session_mode") or "lingala_voice")
                tts_ok, voice_ok = _mode_capabilities(smode)
                return {
                    "session_id": sess["session_id"],
                    "created_at": sess["created_at"],
                    "updated_at": sess["updated_at"],
                    "pivot_lang": sess["pivot_lang"],
                    "intranet_only": bool(sess["intranet_only"]),
                    "session_mode": smode,
                    "tts_enabled": tts_ok,
                    "voice_input_enabled": voice_ok,
                    "persisted": bool(sess.get("persisted")),
                    "turns": list(sess["turns"]),
                }
        if self.store is not None:
            return self.store.get_session(session_id, limit=50)
        return None

    def delete_session(self, session_id: str) -> bool:
        removed_ram = False
        with self._session_lock:
            removed_ram = self._ram_sessions.pop(session_id, None) is not None
            mtx = self._session_mutexes.get(session_id)
            if mtx is not None and not mtx.locked():
                self._session_mutexes.pop(session_id, None)
        removed_db = self.store.delete_session(session_id) if self.store is not None else False
        if removed_db and self.sync_manager is not None:
            self.sync_manager.mark_dirty()
        return bool(removed_ram or removed_db)

    def _engines_snapshot(self) -> dict[str, str]:
        return {
            "asr": f"{self.cfg.asr.backend}:{_safe_model_ref(self.cfg.asr.model_path)} ({self.cfg.asr.device})".strip(),
            "translator": f"{self.cfg.translator.backend}:{_safe_model_ref(self.cfg.translator.model_path)} ({self.cfg.translator.device})".strip(),
            "llm": f"{self.cfg.llm.backend}:{self.cfg.llm.model}",
            "tts": f"{self.cfg.tts.backend}:{_safe_model_ref(self.cfg.tts.model_path)} ({self.cfg.tts.device})".strip(),
        }

    def _contributions_bytes_used(self) -> int:
        if not self.contributions_dir.exists():
            return 0
        total = 0
        try:
            for p in self.contributions_dir.glob("asr_*.wav"):
                try:
                    total += p.stat().st_size
                except OSError:
                    continue
        except OSError:
            return total
        return total

    def transcribe_audio_bytes(
        self,
        raw_bytes: bytes,
        suffix: str = ".webm",
        consent_save_audio: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if not raw_bytes:
            raise ValueError("Fichier audio vide.")
        safe_suffix = suffix if suffix.startswith(".") and len(suffix) <= 8 else ".webm"
        tmp_in = tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False)
        tmp_in_path = Path(tmp_in.name)
        tmp_norm_path: Path | None = None
        try:
            tmp_in.write(raw_bytes)
            tmp_in.close()

            t_norm = time.perf_counter()
            tmp_norm_path = normalize_audio_ffmpeg(tmp_in_path, sample_rate=self.cfg.asr.sample_rate)
            ffmpeg_ms = round((time.perf_counter() - t_norm) * 1000.0, 2)
            waveform, sr = load_wav_mono_float32(tmp_norm_path, expected_sr=self.cfg.asr.sample_rate)

            with self._gpu_lock:
                asr_out = self.pipe.asr.transcribe(waveform, sample_rate=sr)
                if self.cfg.low_vram_sequential:
                    self.pipe.asr.unload()

            total_ms = round(ffmpeg_ms + asr_out.latency_ms, 2)
            rtf_val = round(asr_out.rtf, 3)

            audio_saved = False
            contribution_id: int | None = None
            saved_wav_name: str | None = None
            saved_wav_rel: str | None = None
            if consent_save_audio and tmp_norm_path is not None and tmp_norm_path.exists():
                new_size = tmp_norm_path.stat().st_size
                within_quota = (
                    self.max_contributions_bytes <= 0
                    or (self._contributions_bytes_used() + new_size) <= self.max_contributions_bytes
                )
                if not within_quota:
                    logger.warning(
                        "Quota disque atteint pour contributions audio (%s octets max) — sauvegarde ignorée sans bloquer l'ASR.",
                        self.max_contributions_bytes,
                    )
                else:
                    self.contributions_dir.mkdir(parents=True, exist_ok=True)
                    wav_name = f"asr_{uuid.uuid4().hex[:12]}.wav"
                    saved_full_path = self.contributions_dir / wav_name
                    shutil.copyfile(tmp_norm_path, saved_full_path)
                    audio_saved = True
                    saved_wav_name = wav_name
                    saved_wav_rel = _safe_rel_path(self.contributions_dir, wav_name)
                    if self.sync_manager is not None:
                        self.sync_manager.mirror_audio_file(saved_full_path, wav_name)
                    if self.store is not None:
                        contribution_id = self.store.add_audio_contribution(
                            {
                                "session_id": session_id or "",
                                "wav_filename": wav_name,
                                "wav_rel_path": saved_wav_rel,
                                "asr_text": asr_out.text,
                                "language": asr_out.language or self.cfg.asr.language,
                                "audio_duration_s": asr_out.audio_duration_s,
                                "asr_latency_ms": asr_out.latency_ms,
                                "ffmpeg_ms": ffmpeg_ms,
                                "asr_total_ms": total_ms,
                                "asr_rtf": rtf_val,
                                "segments_count": asr_out.segments_count,
                                "asr_backend": asr_out.backend,
                                "consent": True,
                            }
                        )
                        if self.sync_manager is not None:
                            self.sync_manager.mark_dirty()

            return {
                "text": asr_out.text,
                "language": asr_out.language,
                "language_probability": asr_out.language_probability,
                "audio_duration_s": asr_out.audio_duration_s,
                "latency_ms": asr_out.latency_ms,
                "ffmpeg_ms": ffmpeg_ms,
                "total_ms": total_ms,
                "rtf": rtf_val,
                "segments_count": asr_out.segments_count,
                "backend": asr_out.backend,
                "audio_saved": audio_saved,
                "contribution_id": contribution_id,
                "wav_filename": saved_wav_name,
                "wav_rel_path": saved_wav_rel,
            }
        finally:
            tmp_in_path.unlink(missing_ok=True)
            if tmp_norm_path is not None:
                tmp_norm_path.unlink(missing_ok=True)

    def respond_text(
        self,
        text_ln: str,
        intranet_only: bool = False,
        pivot_lang_override: str | None = None,
        session_id: str | None = None,
        consent_save_chat: bool = False,
        input_source: str = "text",
        audio_contribution_id: int | None = None,
        asr_latency_ms: float | None = None,
        asr_backend: str | None = None,
        session_mode_override: str | None = None,
        asr_detected_language: str | None = None,
    ) -> dict[str, Any]:
        cleaned_in = (text_ln or "").strip()
        if not cleaned_in:
            raise ValueError("Le texte d'entrée ne peut pas être vide.")

        t_total = time.perf_counter()
        stages: list[StageTiming] = []
        norm_input_source = "voice" if input_source == "voice" else "text"
        if norm_input_source == "voice" and asr_latency_ms is not None and asr_latency_ms > 0:
            stages.append(
                StageTiming(
                    stage="asr",
                    latency_ms=round(float(asr_latency_ms), 2),
                    backend=(asr_backend or self.cfg.asr.backend)[:64],
                )
            )
        pivot_lang = (
            pivot_lang_override
            if pivot_lang_override in ("eng_Latn", "fra_Latn")
            else self.cfg.translator.tgt_lang
        )
        mode = self.cfg.mode

        # Mode Privé (hors-ligne) : jamais persisté sur disque (RAM éphémère uniquement).
        # On alloue toujours un session_id RAM éphémère si absent pour conserver l'état Oui/Non au tour suivant.
        active_session_id = session_id or f"sess_{uuid.uuid4().hex[:16]}"
        with self._get_session_mutex(active_session_id):
            return self._respond_text_locked(
                cleaned_in=cleaned_in,
                t_total=t_total,
                stages=stages,
                norm_input_source=norm_input_source,
                pivot_lang=pivot_lang,
                mode=mode,
                active_session_id=active_session_id,
                intranet_only=intranet_only,
                consent_save_chat=consent_save_chat,
                audio_contribution_id=audio_contribution_id,
                asr_latency_ms=asr_latency_ms,
                session_mode_override=session_mode_override,
                asr_detected_language=asr_detected_language,
            )

    def _respond_text_locked(
        self,
        *,
        cleaned_in: str,
        t_total: float,
        stages: list[StageTiming],
        norm_input_source: str,
        pivot_lang: str,
        mode: str,
        active_session_id: str,
        intranet_only: bool,
        consent_save_chat: bool,
        audio_contribution_id: int | None,
        asr_latency_ms: float | None,
        session_mode_override: str | None,
        asr_detected_language: str | None,
    ) -> dict[str, Any]:
        should_persist = bool(consent_save_chat and not intranet_only and self.store is not None)
        engines_snap = self._engines_snapshot()

        current_mode, pending_lang, pending_question = self._get_session_state(active_session_id)
        if session_mode_override in ("lingala_voice", "text_only_fr", "text_only_en"):
            current_mode = session_mode_override
            pending_lang = ""
            pending_question = ""
            self._set_session_state(
                active_session_id,
                current_mode,
                pending_lang="",
                pending_question="",
                pivot_lang=pivot_lang if mode == "pivot" else "lin_Latn",
                intranet_only=intranet_only,
                persist=should_persist,
            )

        # Normalisation post-ASR pour détection & NLLB sans altérer l'affichage brut de input_text
        normalized_in = normalize_lingala_asr_text(cleaned_in)
        detected_input_lang = detect_language(normalized_in)
        asr_lang_norm = (asr_detected_language or "").strip().lower()[:2]
        if (
            detected_input_lang != "ln"
            and norm_input_source == "voice"
            and asr_lang_norm in ("fr", "en")
        ):
            if detected_input_lang == "unknown" or detected_input_lang != asr_lang_norm:
                detected_input_lang = asr_lang_norm
        elif detected_input_lang == "unknown" and asr_lang_norm in ("fr", "en"):
            detected_input_lang = asr_lang_norm
        explicit_lang = detect_explicit_language_request(cleaned_in)
        max_hist_cfg = max(0, int(self.cfg.agent.max_history_turns))

        def _build_instant_response(
            *,
            reply_text: str,
            qa_route: str,
            new_session_mode: str,
            response_lang: str,
            new_pending_lang: str = "",
            new_pending_question: str = "",
            confirmation_prompt: dict[str, str] | None = None,
            spoken_ln_text: str = "",
        ) -> dict[str, Any]:
            tts_ok, voice_ok = _mode_capabilities(new_session_mode)
            total_ms_local = round((time.perf_counter() - t_total) * 1000.0, 2)
            stages_dicts_local = [asdict(s) for s in stages]
            t_idx = self._record_session_turn(
                active_session_id,
                {
                    "intranet_only": intranet_only,
                    "pivot_lang": pivot_lang if mode == "pivot" else "lin_Latn",
                    "input_source": norm_input_source,
                    "audio_contribution_id": audio_contribution_id,
                    "mode": mode,
                    "config_name": self.cfg.name,
                    "engines": engines_snap,
                    "history_turns_used": 0,
                    "react_steps": 0,
                    "asr_latency_ms": float(asr_latency_ms or 0.0),
                    "input_ln": cleaned_in,
                    "ttt_fwd_pivot": "",
                    "qa_route": qa_route,
                    "tool_calls": [],
                    "display_answer_pivot": reply_text,
                    "display_answer_ln": reply_text,
                    "speech_answer_pivot": "",
                    "final_ln_text": spoken_ln_text,
                    "audio_filename": None,
                    "audio_url": None,
                    "tts_audio_path": None,
                    "tts_latency_ms": 0.0,
                    "tts_duration_s": 0.0,
                    "tts_rtf": 0.0,
                    "tts_chunks_count": 0,
                    "tts_backend": "",
                    "stages": stages_dicts_local,
                    "source_leaks": [],
                    "total_latency_ms": total_ms_local,
                },
                persist=should_persist,
                session_mode=new_session_mode,
                pending_lang=new_pending_lang,
                pending_question=new_pending_question,
            )
            return {
                "session_id": active_session_id,
                "turn_index": t_idx,
                "history_turns_used": 0,
                "persisted": should_persist,
                "mode": mode,
                "pivot_lang": pivot_lang if mode == "pivot" else "lin_Latn",
                "intranet_only": intranet_only,
                "input_text": cleaned_in,
                "ttt_fwd_text": "",
                "qa_route": qa_route,
                "react_steps": 0,
                "tool_calls": [],
                "display_answer_pivot": reply_text,
                "display_answer_ln": reply_text,
                "speech_answer_pivot": "",
                "final_ln_text": spoken_ln_text,
                "suggested_follow_up_pivot": "",
                "suggested_follow_up_ln": "",
                "source_leaks": [],
                "stages": stages_dicts_local,
                "total_latency_ms": total_ms_local,
                "session_mode": new_session_mode,
                "response_lang": response_lang,
                "tts_enabled": tts_ok,
                "voice_input_enabled": voice_ok,
                "detected_input_lang": detected_input_lang,
                "confirmation_prompt": confirmation_prompt,
            }

        def _run_text_only_direct(question_txt: str, target_mode: str) -> dict[str, Any]:
            resp_lang = "fr" if target_mode == "text_only_fr" else "en"
            target_lang_name_direct = "French" if resp_lang == "fr" else "English"
            tts_ok, voice_ok = _mode_capabilities(target_mode)
            direct_history = self._load_session_history(active_session_id, target_mode=target_mode)
            direct_history_used = min(len(direct_history), max_hist_cfg)

            agent_cfg_direct = copy.copy(self.cfg.agent)
            agent_cfg_direct.reformat_mode = "off"  # Bypass complet de speech_reformat en mode texte seul
            if intranet_only:
                agent_cfg_direct.enable_web_search = False
            mock_tools_direct = agent_cfg_direct.mock_tools or self.cfg.llm.backend == "mock"
            runner_direct = QAAgentRunner(self.pipe.llm, agent_cfg_direct, mock_tools=mock_tools_direct)

            llm_needs_lock_direct = bool(
                self.cfg.low_vram_sequential
                or self.cfg.llm.backend not in ("ollama", "openai_compat", "mock")
            )
            if llm_needs_lock_direct:
                with self._gpu_lock:
                    qa_direct = runner_direct.answer(
                        question_txt,
                        target_lang_name=target_lang_name_direct,
                        history=direct_history or None,
                        direct_text_mode=True,
                    )
                    if self.cfg.low_vram_sequential:
                        self.pipe.llm.unload()
            else:
                qa_direct = runner_direct.answer(
                    question_txt,
                    target_lang_name=target_lang_name_direct,
                    history=direct_history or None,
                    direct_text_mode=True,
                )

            stages.append(
                StageTiming(
                    stage="qa_llm",
                    latency_ms=qa_direct.llm_latency_ms,
                    backend=qa_direct.backend,
                    extra={
                        "route": qa_direct.route,
                        "react_steps": qa_direct.react_steps,
                        "ttft_ms": qa_direct.ttft_ms,
                        "direct_text_lang": resp_lang,
                    },
                )
            )
            if qa_direct.tool_calls:
                stages.append(
                    StageTiming(
                        stage="qa_tools",
                        latency_ms=qa_direct.tool_latency_ms,
                        backend="tools",
                        extra={"calls": len(qa_direct.tool_calls)},
                    )
                )

            disp = qa_direct.display_answer
            fu = (qa_direct.suggested_follow_up or "").strip()
            resolved_pivot = pivot_lang if mode == "pivot" else "lin_Latn"
            total_ms_direct = round((time.perf_counter() - t_total) * 1000.0, 2)
            stages_dicts_direct = [asdict(s) for s in stages]
            t_idx = self._record_session_turn(
                active_session_id,
                {
                    "intranet_only": intranet_only,
                    "pivot_lang": resolved_pivot,
                    "input_source": norm_input_source,
                    "audio_contribution_id": audio_contribution_id,
                    "mode": "direct_text",
                    "config_name": self.cfg.name,
                    "engines": engines_snap,
                    "history_turns_used": direct_history_used,
                    "react_steps": qa_direct.react_steps,
                    "asr_latency_ms": float(asr_latency_ms or 0.0),
                    "input_ln": question_txt,
                    "ttt_fwd_pivot": question_txt,
                    "qa_route": qa_direct.route,
                    "tool_calls": qa_direct.tool_calls,
                    "display_answer_pivot": disp,
                    "display_answer_ln": disp,
                    "speech_answer_pivot": "",
                    "final_ln_text": "",
                    "audio_filename": None,
                    "audio_url": None,
                    "tts_audio_path": None,
                    "tts_latency_ms": 0.0,
                    "tts_duration_s": 0.0,
                    "tts_rtf": 0.0,
                    "tts_chunks_count": 0,
                    "tts_backend": "",
                    "stages": stages_dicts_direct,
                    "source_leaks": [],
                    "total_latency_ms": total_ms_direct,
                },
                persist=should_persist,
                session_mode=target_mode,
                pending_lang="",
                pending_question="",
            )
            return {
                "session_id": active_session_id,
                "turn_index": t_idx,
                "history_turns_used": direct_history_used,
                "persisted": should_persist,
                "mode": "direct_text",
                "pivot_lang": resolved_pivot,
                "intranet_only": intranet_only,
                "input_text": question_txt,
                "ttt_fwd_text": "",
                "qa_route": qa_direct.route,
                "react_steps": qa_direct.react_steps,
                "tool_calls": qa_direct.tool_calls,
                "display_answer_pivot": disp,
                "display_answer_ln": disp,
                "speech_answer_pivot": "",
                "final_ln_text": "",
                "suggested_follow_up_pivot": fu,
                "suggested_follow_up_ln": fu,
                "source_leaks": [],
                "stages": stages_dicts_direct,
                "total_latency_ms": total_ms_direct,
                "session_mode": target_mode,
                "response_lang": resp_lang,
                "tts_enabled": tts_ok,
                "voice_input_enabled": voice_ok,
                "detected_input_lang": detected_input_lang,
                "confirmation_prompt": None,
            }

        # --- Machine à états : 1) En attente de confirmation Oui/Non (ou choix Français/English/Non) ---
        if current_mode == "awaiting_lang_confirm":
            conf = detect_confirmation(cleaned_in)
            wants_lingala = detect_return_to_lingala(cleaned_in)
            chosen_lang = detect_confirmation_language(
                cleaned_in,
                infer_from_yes=(pending_lang == "fr_en"),
            )

            if conf == "no" or wants_lingala:
                cancel_ln = "Malamu ! Tozali kokoba na mongongo na Lingala. Motuna nini ozali na yango?"
                return _build_instant_response(
                    reply_text=cancel_ln,
                    qa_route="lang_switch_cancelled",
                    new_session_mode="lingala_voice",
                    response_lang="ln",
                    new_pending_lang="",
                    new_pending_question="",
                    confirmation_prompt=None,
                    spoken_ln_text=cancel_ln,
                )

            resolved_lang: str | None = None
            if chosen_lang in ("fr", "en"):
                resolved_lang = chosen_lang
            elif conf == "yes" and pending_lang in ("fr", "en"):
                resolved_lang = pending_lang

            if resolved_lang in ("fr", "en"):
                target_mode = f"text_only_{resolved_lang}"
                # N'exécute automatiquement pending_question que si elle a été tapée à l'écrit dans cette langue
                # (jamais une transcription vocale potentiellement déformée issue de pending_lang == "fr_en").
                if pending_lang in ("fr", "en") and resolved_lang == pending_lang and pending_question.strip():
                    return _run_text_only_direct(pending_question.strip(), target_mode)
                confirm_msg = (
                    "C'est noté, nous continuons en français à l'écrit (sans audio). Quelle est votre question ?"
                    if resolved_lang == "fr"
                    else "Got it, let's continue in English text-only (no audio). What is your question?"
                )
                return _build_instant_response(
                    reply_text=confirm_msg,
                    qa_route="lang_switch_confirmed",
                    new_session_mode=target_mode,
                    response_lang=resolved_lang,
                    new_pending_lang="",
                    new_pending_question="",
                    confirmation_prompt=None,
                    spoken_ln_text="",
                )

            if detected_input_lang == "ln" and explicit_lang is None:
                # L'utilisateur a directement écrit/parlé en Lingala -> retour immédiat en lingala_voice
                current_mode = "lingala_voice"
                pending_lang = ""
                pending_question = ""
                self._set_session_state(
                    active_session_id,
                    "lingala_voice",
                    pending_lang="",
                    pending_question="",
                    pivot_lang=pivot_lang if mode == "pivot" else "lin_Latn",
                    intranet_only=intranet_only,
                    persist=should_persist,
                )
            elif norm_input_source == "voice":
                # Nouvelle entrée vocale non-Lingala : repose le choix neutre FR / EN / Lingala sans parier
                re_resp_lang = (
                    explicit_lang
                    or (detected_input_lang if detected_input_lang in ("fr", "en") else None)
                    or (pending_lang if pending_lang in ("fr", "en") else "fr")
                )
                msg_text, conf_prompt = _build_lang_confirm_reply(
                    "fr_en",
                    norm_input_source,
                    is_explicit_lang_query=False,
                )
                return _build_instant_response(
                    reply_text=msg_text,
                    qa_route="lang_confirm_prompt",
                    new_session_mode="awaiting_lang_confirm",
                    response_lang=re_resp_lang,
                    new_pending_lang="fr_en",
                    new_pending_question="",
                    confirmation_prompt=conf_prompt,
                    spoken_ln_text="",
                )
            else:
                # Réponse texte ambiguë ou nouvelle question FR/EN -> repose proprement la confirmation
                detected_text_lang = explicit_lang or (
                    detected_input_lang if detected_input_lang in ("fr", "en") else None
                )
                if detected_text_lang is None and pending_lang == "fr_en":
                    msg_text, conf_prompt = _build_lang_confirm_reply(
                        "fr_en",
                        "voice",
                        is_explicit_lang_query=False,
                    )
                    return _build_instant_response(
                        reply_text=msg_text,
                        qa_route="lang_confirm_prompt",
                        new_session_mode="awaiting_lang_confirm",
                        response_lang="fr",
                        new_pending_lang="fr_en",
                        new_pending_question="",
                        confirmation_prompt=conf_prompt,
                        spoken_ln_text="",
                    )
                re_lang = detected_text_lang or (pending_lang if pending_lang in ("fr", "en") else "fr")
                is_explicit_query = bool(explicit_lang is not None or is_pure_language_meta_query(cleaned_in))
                new_pq = pending_question if pending_lang == re_lang else ""
                if is_pure_language_meta_query(cleaned_in):
                    new_pq = ""
                elif len(cleaned_in.split()) >= 2:
                    new_pq = cleaned_in
                msg_text, conf_prompt = _build_lang_confirm_reply(
                    re_lang,
                    norm_input_source,
                    is_explicit_lang_query=is_explicit_query,
                )
                return _build_instant_response(
                    reply_text=msg_text,
                    qa_route="lang_confirm_prompt",
                    new_session_mode="awaiting_lang_confirm",
                    response_lang=re_lang,
                    new_pending_lang=re_lang,
                    new_pending_question=new_pq,
                    confirmation_prompt=conf_prompt,
                    spoken_ln_text="",
                )

        # --- Machine à états : 2) Déjà en mode texte seul FR ou EN ---
        if current_mode in ("text_only_fr", "text_only_en"):
            if detect_return_to_lingala(cleaned_in):
                back_ln = "Malamu ! Tozongi na mode ya mongongo na Lingala. Okoki koloba to kokoma motuna na yo."
                return _build_instant_response(
                    reply_text=back_ln,
                    qa_route="lang_switch_lingala",
                    new_session_mode="lingala_voice",
                    response_lang="ln",
                    new_pending_lang="",
                    new_pending_question="",
                    confirmation_prompt=None,
                    spoken_ln_text=back_ln,
                )
            if explicit_lang in ("fr", "en"):
                switched_mode = f"text_only_{explicit_lang}"
                if switched_mode != current_mode and is_pure_language_meta_query(cleaned_in):
                    sw_msg = (
                        "C'est noté, nous passons en français à l'écrit (sans audio). Quelle est votre question ?"
                        if explicit_lang == "fr"
                        else "Got it, let's switch to English text-only (no audio). What is your question?"
                    )
                    return _build_instant_response(
                        reply_text=sw_msg,
                        qa_route="lang_switch_confirmed",
                        new_session_mode=switched_mode,
                        response_lang=explicit_lang,
                        new_pending_lang="",
                        new_pending_question="",
                        confirmation_prompt=None,
                        spoken_ln_text="",
                    )
                current_mode = switched_mode
            return _run_text_only_direct(cleaned_in, current_mode)

        # --- Machine à états : 3) Mode vocal Lingala par défaut ---
        trigger_lang = explicit_lang or (detected_input_lang if detected_input_lang in ("fr", "en") else None)
        if trigger_lang in ("fr", "en") and session_mode_override != "lingala_voice":
            if norm_input_source == "voice":
                # En entrée vocale, on ne parie jamais entre FR et EN et on ne stocke pas une transcription ASR
                # potentiellement déformée dans pending_question.
                msg_text, conf_prompt = _build_lang_confirm_reply(
                    "fr_en",
                    norm_input_source,
                    is_explicit_lang_query=False,
                )
                return _build_instant_response(
                    reply_text=msg_text,
                    qa_route="lang_confirm_prompt",
                    new_session_mode="awaiting_lang_confirm",
                    response_lang=trigger_lang,
                    new_pending_lang="fr_en",
                    new_pending_question="",
                    confirmation_prompt=conf_prompt,
                    spoken_ln_text="",
                )
            is_explicit_query = bool(explicit_lang is not None or is_pure_language_meta_query(cleaned_in))
            pending_q = "" if is_pure_language_meta_query(cleaned_in) else cleaned_in
            msg_text, conf_prompt = _build_lang_confirm_reply(
                trigger_lang,
                norm_input_source,
                is_explicit_lang_query=is_explicit_query,
            )
            return _build_instant_response(
                reply_text=msg_text,
                qa_route="lang_confirm_prompt",
                new_session_mode="awaiting_lang_confirm",
                response_lang=trigger_lang,
                new_pending_lang=trigger_lang,
                new_pending_question=pending_q,
                confirmation_prompt=conf_prompt,
                spoken_ln_text="",
            )

        # 1) TTT forward (lin -> pivot) — strictement mono-tour (verrou GPU court)
        history_turns = self._load_session_history(active_session_id, target_mode="lingala_voice")
        history_turns_used = min(len(history_turns), max_hist_cfg)
        if mode == "pivot":
            ttt_input_ln = restore_proper_noun_casing(normalized_in)
            with self._gpu_lock:
                ttt_f = self.pipe.translator.translate(
                    ttt_input_ln,
                    src_lang=self.cfg.translator.src_lang,
                    tgt_lang=pivot_lang,
                )
            ttt_fwd_text = ttt_f.text
            qa_question = ttt_fwd_text
            target_lang_name = _lang_display_name(pivot_lang)
            stages.append(
                StageTiming(
                    stage="ttt_fwd",
                    latency_ms=ttt_f.latency_ms,
                    backend=ttt_f.backend,
                    extra={"src": ttt_f.src_lang, "tgt": ttt_f.tgt_lang},
                )
            )
        else:
            ttt_fwd_text = ""
            qa_question = normalized_in
            target_lang_name = "Lingala"

        # 2) QA / ReAct — seul l'Agent reçoit le contexte multi-tour (en langue pivot + traces outils compactes).
        # Lorsque le LLM est un backend HTTP/externe sans déchargement séquentiel (ex. Ollama),
        # on libère le verrou GPU afin que les recherches Web / générations n'immobilisent pas ASR & TTT.
        agent_cfg = copy.copy(self.cfg.agent)
        if intranet_only:
            agent_cfg.enable_web_search = False
        mock_tools = agent_cfg.mock_tools or self.cfg.llm.backend == "mock"
        runner = QAAgentRunner(self.pipe.llm, agent_cfg, mock_tools=mock_tools)

        llm_needs_gpu_lock = bool(
            self.cfg.low_vram_sequential
            or self.cfg.llm.backend not in ("ollama", "openai_compat", "mock")
        )
        if llm_needs_gpu_lock:
            with self._gpu_lock:
                qa_out = runner.answer(
                    qa_question,
                    target_lang_name=target_lang_name,
                    history=history_turns or None,
                )
                if self.cfg.low_vram_sequential:
                    self.pipe.llm.unload()
        else:
            qa_out = runner.answer(
                qa_question,
                target_lang_name=target_lang_name,
                history=history_turns or None,
            )

        speech_clean_pivot = clean_for_speech(qa_out.speech_answer, self.cfg.text_clean)
        stages.append(
            StageTiming(
                stage="qa_llm",
                latency_ms=qa_out.llm_latency_ms,
                backend=qa_out.backend,
                extra={
                    "route": qa_out.route,
                    "react_steps": qa_out.react_steps,
                    "ttft_ms": qa_out.ttft_ms,
                },
            )
        )
        if qa_out.tool_calls:
            stages.append(
                StageTiming(
                    stage="qa_tools",
                    latency_ms=qa_out.tool_latency_ms,
                    backend="tools",
                    extra={"calls": len(qa_out.tool_calls)},
                )
            )
        if qa_out.reformat_latency_ms > 0:
            stages.append(
                StageTiming(
                    stage="speech_reformat",
                    latency_ms=qa_out.reformat_latency_ms,
                    backend=qa_out.backend,
                )
            )

        # 3) TTT backward (pivot -> lin) — verrou GPU court (+ traduction de la relance contextuelle unique si présente)
        display_answer_ln = ""
        suggested_follow_up_pivot = (qa_out.suggested_follow_up or "").strip()
        suggested_follow_up_ln = ""
        if mode == "pivot":
            with self._gpu_lock:
                ttt_b = self.pipe.translator.translate(
                    speech_clean_pivot,
                    src_lang=pivot_lang,
                    tgt_lang=self.cfg.translator.src_lang,
                )
                ttt_bd = None
                if self.cfg.translate_display:
                    disp_clean = clean_for_display_translation(qa_out.display_answer)
                    ttt_bd = self.pipe.translator.translate(
                        disp_clean,
                        src_lang=pivot_lang,
                        tgt_lang=self.cfg.translator.src_lang,
                    )
                if suggested_follow_up_pivot:
                    try:
                        ttt_fu = self.pipe.translator.translate(
                            suggested_follow_up_pivot,
                            src_lang=pivot_lang,
                            tgt_lang=self.cfg.translator.src_lang,
                        )
                        suggested_follow_up_ln = (ttt_fu.text or "").strip().strip("\"'«»` ")
                    except Exception:
                        suggested_follow_up_ln = ""
                if self.cfg.low_vram_sequential:
                    self.pipe.translator.unload()

            final_ln_text = clean_for_speech(ttt_b.text, self.cfg.text_clean)
            stages.append(
                StageTiming(
                    stage="ttt_bwd",
                    latency_ms=ttt_b.latency_ms,
                    backend=ttt_b.backend,
                    extra={"src": ttt_b.src_lang, "tgt": ttt_b.tgt_lang},
                )
            )
            if ttt_bd is not None:
                display_answer_ln = ttt_bd.text
                stages.append(
                    StageTiming(
                        stage="ttt_bwd_display",
                        latency_ms=ttt_bd.latency_ms,
                        backend=ttt_bd.backend,
                    )
                )
        else:
            final_ln_text = speech_clean_pivot
            display_answer_ln = qa_out.display_answer
            suggested_follow_up_ln = suggested_follow_up_pivot

        leaks = detect_source_leaks(final_ln_text, pivot_lang=pivot_lang if mode == "pivot" else "lin_Latn")
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        stages_dicts = [asdict(s) for s in stages]

        turn_index = self._record_session_turn(
            active_session_id,
            {
                "intranet_only": intranet_only,
                "pivot_lang": pivot_lang if mode == "pivot" else "lin_Latn",
                "input_source": norm_input_source,
                "audio_contribution_id": audio_contribution_id,
                "mode": mode,
                "config_name": self.cfg.name,
                "engines": engines_snap,
                "history_turns_used": history_turns_used,
                "react_steps": qa_out.react_steps,
                "asr_latency_ms": float(asr_latency_ms or 0.0),
                "input_ln": cleaned_in,
                "ttt_fwd_pivot": ttt_fwd_text,
                "qa_route": qa_out.route,
                "tool_calls": qa_out.tool_calls,
                "display_answer_pivot": qa_out.display_answer,
                "display_answer_ln": display_answer_ln,
                "speech_answer_pivot": speech_clean_pivot,
                "final_ln_text": final_ln_text,
                "audio_filename": None,
                "audio_url": None,
                "tts_audio_path": None,
                "tts_latency_ms": 0.0,
                "tts_duration_s": 0.0,
                "tts_rtf": 0.0,
                "tts_chunks_count": 0,
                "tts_backend": "",
                "stages": stages_dicts,
                "source_leaks": leaks,
                "total_latency_ms": total_ms,
            },
            persist=should_persist,
            session_mode="lingala_voice",
            pending_lang="",
            pending_question="",
        )

        return {
            "session_id": active_session_id,
            "turn_index": turn_index,
            "history_turns_used": history_turns_used,
            "persisted": should_persist,
            "mode": mode,
            "pivot_lang": pivot_lang if mode == "pivot" else "lin_Latn",
            "intranet_only": intranet_only,
            "input_text": cleaned_in,
            "ttt_fwd_text": ttt_fwd_text,
            "qa_route": qa_out.route,
            "react_steps": qa_out.react_steps,
            "tool_calls": qa_out.tool_calls,
            "display_answer_pivot": qa_out.display_answer,
            "display_answer_ln": display_answer_ln,
            "speech_answer_pivot": speech_clean_pivot,
            "final_ln_text": final_ln_text,
            "suggested_follow_up_pivot": suggested_follow_up_pivot,
            "suggested_follow_up_ln": suggested_follow_up_ln,
            "source_leaks": leaks,
            "stages": stages_dicts,
            "total_latency_ms": total_ms,
            "session_mode": "lingala_voice",
            "response_lang": "ln",
            "tts_enabled": True,
            "voice_input_enabled": True,
            "detected_input_lang": detected_input_lang,
            "confirmation_prompt": None,
        }

    def synthesize_speech(
        self,
        text_ln: str,
        session_id: str | None = None,
        turn_index: int | None = None,
    ) -> dict[str, Any]:
        if session_id:
            smode, _, _ = self._get_session_state(session_id)
            if smode in ("text_only_fr", "text_only_en", "awaiting_lang_confirm"):
                return {
                    "audio_url": None,
                    "filename": "",
                    "audio_rel_path": None,
                    "sample_rate": 16000,
                    "audio_duration_s": 0.0,
                    "latency_ms": 0.0,
                    "rtf": 0.0,
                    "chunks_count": 0,
                    "backend": "disabled_text_only",
                }
        cleaned = (text_ln or "").strip()
        if not cleaned:
            raise ValueError("Le texte à synthétiser est vide.")
        if self.cfg.tts.backend == "disabled":
            return {
                "audio_url": None,
                "sample_rate": 0,
                "audio_duration_s": 0.0,
                "latency_ms": 0.0,
                "rtf": 0.0,
                "chunks_count": 0,
                "backend": "disabled",
            }

        filename = f"ln_{uuid.uuid4().hex[:12]}.wav"
        out_path = self.audio_out_dir / filename
        tts_is_cpu = (
            str(self.cfg.tts.device or "cpu").strip().lower() == "cpu"
            or self.cfg.tts.backend in ("onnx_vits", "mock")
        )
        tts_lock = self._tts_lock if tts_is_cpu else self._gpu_lock
        with tts_lock:
            tts_out = self.pipe.tts.synthesize(cleaned, output_path=out_path)
            if self.cfg.low_vram_sequential and not tts_is_cpu:
                self.pipe.tts.unload()

        # Nettoie les anciens fichiers WAV au-delà des 80 derniers pour préserver le disque.
        self._prune_old_wavs(keep=80)

        audio_url = f"/api/audio/{filename}" if tts_out.wav_path else None
        saved_filename = filename if tts_out.wav_path else None
        saved_rel_path = _safe_rel_path(self.audio_out_dir, filename) if saved_filename else ""
        tts_rtf = round(tts_out.rtf, 3)

        if saved_filename and self.sync_manager is not None:
            self.sync_manager.mirror_tts_file(out_path, saved_filename)

        if session_id and turn_index and saved_filename:
            with self._session_lock:
                sess = self._ram_sessions.get(session_id)
                if sess is not None:
                    for t in sess["turns"]:
                        if int(t.get("turn_index") or 0) == int(turn_index):
                            t["audio_filename"] = saved_filename
                            t["audio_url"] = audio_url
                            t["tts_audio_path"] = saved_rel_path
                            t["tts_latency_ms"] = tts_out.latency_ms
                            t["tts_duration_s"] = tts_out.audio_duration_s
                            t["tts_rtf"] = tts_rtf
                            t["tts_chunks_count"] = tts_out.chunks_count
                            t["tts_backend"] = tts_out.backend
                            t_stages = list(t.get("stages") or [])
                            if not any(isinstance(s, dict) and s.get("stage") == "tts" for s in t_stages):
                                t_stages.append(
                                    {
                                        "stage": "tts",
                                        "latency_ms": tts_out.latency_ms,
                                        "backend": tts_out.backend,
                                        "rtf": tts_rtf,
                                    }
                                )
                                t["stages"] = t_stages
                            break
            if self.store is not None:
                self.store.attach_tts_audio(
                    session_id,
                    int(turn_index),
                    saved_filename,
                    tts_audio_path=saved_rel_path,
                    tts_latency_ms=tts_out.latency_ms,
                    tts_duration_s=tts_out.audio_duration_s,
                    tts_rtf=tts_rtf,
                    tts_chunks_count=tts_out.chunks_count,
                    tts_backend=tts_out.backend,
                )
                if self.sync_manager is not None:
                    self.sync_manager.mark_dirty()

        return {
            "audio_url": audio_url,
            "filename": saved_filename,
            "audio_rel_path": saved_rel_path or None,
            "sample_rate": tts_out.sample_rate,
            "audio_duration_s": tts_out.audio_duration_s,
            "latency_ms": tts_out.latency_ms,
            "rtf": tts_rtf,
            "chunks_count": tts_out.chunks_count,
            "backend": tts_out.backend,
        }

    def _prune_old_wavs(self, keep: int = 80) -> None:
        try:
            wavs = sorted(self.audio_out_dir.glob("ln_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in wavs[keep:]:
                old.unlink(missing_ok=True)
        except OSError:
            pass


def resolve_default_config_path() -> Path:
    env_cfg = os.environ.get("PIPELINE_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg)
    return Path("configs/mock_dryrun.yaml")
