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
from pipeline.orchestrator import LingalaPipeline, StageTiming, _lang_display_name
from pipeline.text_clean import (
    clean_for_display_translation,
    clean_for_speech,
    detect_source_leaks,
    restore_proper_noun_casing,
)

from .persistence import StorageSyncManager
from .storage import AppStore, _safe_rel_path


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

    def _prune_ram_sessions_locked(self) -> None:
        now = time.monotonic()
        expired = [
            sid for sid, data in self._ram_sessions.items()
            if (now - float(data.get("_updated_mono", 0.0))) > self._ram_session_ttl_s
        ]
        for sid in expired:
            self._ram_sessions.pop(sid, None)
        while len(self._ram_sessions) > self._ram_session_max:
            self._ram_sessions.popitem(last=False)

    def _load_session_history(self, session_id: str) -> list[ConversationTurn]:
        with self._session_lock:
            self._prune_ram_sessions_locked()
            sess = self._ram_sessions.get(session_id)
            if sess is not None:
                self._ram_sessions.move_to_end(session_id)
                turns = list(sess["turns"])
            else:
                turns = []

        if not turns and self.store is not None:
            stored = self.store.get_session(session_id, limit=50)
            if stored is not None:
                turns = list(stored["turns"])
                with self._session_lock:
                    self._ram_sessions[session_id] = {
                        "session_id": session_id,
                        "created_at": stored["created_at"],
                        "updated_at": stored["updated_at"],
                        "pivot_lang": stored["pivot_lang"],
                        "intranet_only": stored["intranet_only"],
                        "persisted": True,
                        "turns": list(turns),
                        "_updated_mono": time.monotonic(),
                    }
                    self._prune_ram_sessions_locked()

        history: list[ConversationTurn] = []
        for t in turns:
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
    ) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record_copy = {**turn_record, "created_at": ts}
        with self._session_lock:
            self._prune_ram_sessions_locked()
            sess = self._ram_sessions.get(session_id)
            if sess is None:
                sess = {
                    "session_id": session_id,
                    "created_at": ts,
                    "updated_at": ts,
                    "pivot_lang": record_copy["pivot_lang"],
                    "intranet_only": bool(record_copy["intranet_only"]),
                    "persisted": bool(persist),
                    "turns": [],
                    "_updated_mono": time.monotonic(),
                }
                self._ram_sessions[session_id] = sess
            else:
                self._ram_sessions.move_to_end(session_id)
                sess["updated_at"] = ts
                sess["pivot_lang"] = record_copy["pivot_lang"]
                sess["intranet_only"] = bool(record_copy["intranet_only"])
                sess["persisted"] = bool(sess.get("persisted") or persist)
                sess["_updated_mono"] = time.monotonic()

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
                return {
                    "session_id": sess["session_id"],
                    "created_at": sess["created_at"],
                    "updated_at": sess["updated_at"],
                    "pivot_lang": sess["pivot_lang"],
                    "intranet_only": bool(sess["intranet_only"]),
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

        # Mode Privé (hors-ligne) : jamais persisté sur disque (RAM éphémère uniquement)
        should_persist = bool(consent_save_chat and not intranet_only and self.store is not None)
        active_session_id = session_id or (f"sess_{uuid.uuid4().hex[:16]}" if should_persist else None)
        history_turns = self._load_session_history(active_session_id) if active_session_id else []
        history_turns_used = min(len(history_turns), max(0, int(self.cfg.agent.max_history_turns)))

        # 1) TTT forward (lin -> pivot) — strictement mono-tour (verrou GPU court)
        if mode == "pivot":
            ttt_input_ln = restore_proper_noun_casing(cleaned_in)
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
            qa_question = cleaned_in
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
        engines_snap = self._engines_snapshot()

        turn_index = 1
        if active_session_id:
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
        }

    def synthesize_speech(
        self,
        text_ln: str,
        session_id: str | None = None,
        turn_index: int | None = None,
    ) -> dict[str, Any]:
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
