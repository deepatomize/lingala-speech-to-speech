from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_CARD = re.compile(r"\b(?:\d{4}[\s-]){3}\d{4}\b")
_RE_IPV4 = re.compile(r"(?<!\d)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?!\d)")
_RE_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RE_PHONE_INTL = re.compile(r"(?<!\w)(?:\+|00)\d{1,3}[\s.-]?(?:\(?\d{1,4}\)?[\s.-]?){2,5}\d{2,4}(?!\w)")
_RE_PHONE_LOCAL_ZERO = re.compile(r"(?<!\w)0[1-9](?:[\s.-]?\d{2}){3,4}(?!\w)|(?<!\w)0\d{8,10}(?!\w)")
_RE_PHONE_GROUPED = re.compile(r"(?<!\w)(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)")


def _replace_ipv4(match: re.Match[str]) -> str:
    octets = match.group(1).split(".")
    if all(0 <= int(o) <= 255 for o in octets):
        return "[IP]"
    return match.group(0)


def _replace_phone(match: re.Match[str]) -> str:
    raw = match.group(0)
    if _RE_ISO_DATE.match(raw.strip()):
        return raw
    digits = sum(ch.isdigit() for ch in raw)
    if 8 <= digits <= 15:
        return "[TEL]"
    return raw


def anonymize_pii_text(text: str) -> str:
    """Masque automatiquement les PII évidentes (emails, téléphones, IP, cartes) avant persistance disque."""
    if not text:
        return ""
    out = _RE_EMAIL.sub("[EMAIL]", text)
    out = _RE_CARD.sub("[CARTE]", out)
    out = _RE_IPV4.sub(_replace_ipv4, out)
    out = _RE_PHONE_INTL.sub(_replace_phone, out)
    out = _RE_PHONE_GROUPED.sub(_replace_phone, out)
    out = _RE_PHONE_LOCAL_ZERO.sub(_replace_phone, out)
    return out


def _anonymize_tool_calls(tool_calls: list[Any]) -> list[Any]:
    sanitized: list[Any] = []
    for item in tool_calls:
        if isinstance(item, dict):
            copy_item = dict(item)
            if isinstance(copy_item.get("input"), str):
                copy_item["input"] = anonymize_pii_text(copy_item["input"])
            if isinstance(copy_item.get("output_preview"), str):
                copy_item["output_preview"] = anonymize_pii_text(copy_item["output_preview"])
            sanitized.append(copy_item)
        else:
            sanitized.append(item)
    return sanitized


def _safe_rel_path(base_dir: Path, filename: str) -> str:
    """Construit un chemin relatif propre (sans jamais stocker de chemin personnel /home/...)."""
    if not filename:
        return ""
    try:
        rel = (base_dir / filename).resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except Exception:
        parts = [p for p in base_dir.parts[-2:] if p and p != "/"]
        return "/".join([*parts, filename])


class AppStore:
    """Stockage SQLite léger : soumissions Hub, retours natifs, sessions chat opt-in et contributions audio."""

    def __init__(self, db_path: str | Path = "data/app.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection, table: str, columns: list[tuple[str, str]]) -> None:
        existing = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col_name, col_def in columns:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    def _init_schema(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    organization TEXT DEFAULT '',
                    language TEXT NOT NULL,
                    sector TEXT DEFAULT '',
                    resource_url TEXT DEFAULT '',
                    license TEXT DEFAULT '',
                    message TEXT NOT NULL,
                    consent INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'pending_review'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    rating TEXT NOT NULL,
                    input_text TEXT DEFAULT '',
                    output_ln TEXT DEFAULT '',
                    qa_route TEXT DEFAULT '',
                    comment TEXT DEFAULT '',
                    session_id TEXT DEFAULT '',
                    turn_index INTEGER DEFAULT NULL,
                    audio_filename TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    pivot_lang TEXT NOT NULL DEFAULT 'eng_Latn',
                    intranet_only INTEGER NOT NULL DEFAULT 0,
                    session_mode TEXT DEFAULT 'lingala_voice',
                    pending_lang TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    intranet_only INTEGER NOT NULL DEFAULT 0,
                    pivot_lang TEXT NOT NULL DEFAULT 'eng_Latn',
                    input_source TEXT DEFAULT 'text',
                    audio_contribution_id INTEGER DEFAULT NULL,
                    input_audio_filename TEXT DEFAULT '',
                    input_audio_path TEXT DEFAULT '',
                    mode TEXT DEFAULT 'pivot',
                    config_name TEXT DEFAULT '',
                    engines_json TEXT DEFAULT '{}',
                    history_turns_used INTEGER DEFAULT 0,
                    react_steps INTEGER DEFAULT 0,
                    asr_latency_ms REAL DEFAULT 0.0,
                    input_ln TEXT NOT NULL,
                    ttt_fwd_pivot TEXT DEFAULT '',
                    qa_route TEXT DEFAULT '',
                    tool_calls_json TEXT DEFAULT '[]',
                    display_answer_pivot TEXT DEFAULT '',
                    display_answer_ln TEXT DEFAULT '',
                    speech_answer_pivot TEXT DEFAULT '',
                    final_ln_text TEXT DEFAULT '',
                    audio_filename TEXT DEFAULT '',
                    tts_audio_path TEXT DEFAULT '',
                    tts_latency_ms REAL DEFAULT 0.0,
                    tts_duration_s REAL DEFAULT 0.0,
                    tts_rtf REAL DEFAULT 0.0,
                    tts_chunks_count INTEGER DEFAULT 0,
                    tts_backend TEXT DEFAULT '',
                    stages_json TEXT DEFAULT '[]',
                    source_leaks_json TEXT DEFAULT '[]',
                    total_latency_ms REAL DEFAULT 0.0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_turns_session ON chat_turns(session_id, turn_index)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audio_contributions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    session_id TEXT DEFAULT '',
                    turn_index INTEGER DEFAULT NULL,
                    wav_filename TEXT NOT NULL,
                    wav_rel_path TEXT DEFAULT '',
                    asr_text TEXT DEFAULT '',
                    language TEXT DEFAULT 'ln',
                    audio_duration_s REAL DEFAULT 0.0,
                    asr_latency_ms REAL DEFAULT 0.0,
                    ffmpeg_ms REAL DEFAULT 0.0,
                    asr_total_ms REAL DEFAULT 0.0,
                    asr_rtf REAL DEFAULT 0.0,
                    segments_count INTEGER DEFAULT 0,
                    asr_backend TEXT DEFAULT '',
                    consent INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            # Migrations rétro-compatibles sur bases app.db existantes
            self._ensure_columns(
                conn,
                "chat_sessions",
                [
                    ("session_mode", "TEXT DEFAULT 'lingala_voice'"),
                    ("pending_lang", "TEXT DEFAULT ''"),
                ],
            )
            self._ensure_columns(
                conn,
                "feedback",
                [
                    ("session_id", "TEXT DEFAULT ''"),
                    ("turn_index", "INTEGER DEFAULT NULL"),
                    ("audio_filename", "TEXT DEFAULT ''"),
                ],
            )
            self._ensure_columns(
                conn,
                "chat_turns",
                [
                    ("input_source", "TEXT DEFAULT 'text'"),
                    ("audio_contribution_id", "INTEGER DEFAULT NULL"),
                    ("input_audio_filename", "TEXT DEFAULT ''"),
                    ("input_audio_path", "TEXT DEFAULT ''"),
                    ("mode", "TEXT DEFAULT 'pivot'"),
                    ("config_name", "TEXT DEFAULT ''"),
                    ("engines_json", "TEXT DEFAULT '{}'"),
                    ("history_turns_used", "INTEGER DEFAULT 0"),
                    ("react_steps", "INTEGER DEFAULT 0"),
                    ("asr_latency_ms", "REAL DEFAULT 0.0"),
                    ("tts_audio_path", "TEXT DEFAULT ''"),
                    ("tts_latency_ms", "REAL DEFAULT 0.0"),
                    ("tts_duration_s", "REAL DEFAULT 0.0"),
                    ("tts_rtf", "REAL DEFAULT 0.0"),
                    ("tts_chunks_count", "INTEGER DEFAULT 0"),
                    ("tts_backend", "TEXT DEFAULT ''"),
                    ("stages_json", "TEXT DEFAULT '[]'"),
                ],
            )
            self._ensure_columns(
                conn,
                "audio_contributions",
                [
                    ("turn_index", "INTEGER DEFAULT NULL"),
                    ("wav_rel_path", "TEXT DEFAULT ''"),
                    ("asr_latency_ms", "REAL DEFAULT 0.0"),
                    ("ffmpeg_ms", "REAL DEFAULT 0.0"),
                    ("asr_total_ms", "REAL DEFAULT 0.0"),
                    ("asr_rtf", "REAL DEFAULT 0.0"),
                    ("segments_count", "INTEGER DEFAULT 0"),
                    ("asr_backend", "TEXT DEFAULT ''"),
                ],
            )

    def add_submission(self, record: dict[str, Any]) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO submissions (
                    created_at, kind, name, email, organization, language,
                    sector, resource_url, license, message, consent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    record["kind"],
                    record["name"],
                    record["email"],
                    record.get("organization", ""),
                    record["language"],
                    record.get("sector", ""),
                    record.get("resource_url", ""),
                    record.get("license", ""),
                    record["message"],
                    1 if record.get("consent") else 0,
                ),
            )
            return int(cur.lastrowid)

    def submission_summary(self) -> dict[str, Any]:
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute("SELECT kind, COUNT(*) AS cnt FROM submissions GROUP BY kind").fetchall()
            fb_rows = conn.execute("SELECT rating, COUNT(*) AS cnt FROM feedback GROUP BY rating").fetchall()
            sess_cnt = int(conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0])
            turns_cnt = int(conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0])
            audio_cnt = int(conn.execute("SELECT COUNT(*) FROM audio_contributions").fetchone()[0])
        by_kind = {r["kind"]: int(r["cnt"]) for r in rows}
        by_rating = {r["rating"]: int(r["cnt"]) for r in fb_rows}
        return {
            "submissions_total": sum(by_kind.values()),
            "submissions_by_kind": by_kind,
            "feedback_total": sum(by_rating.values()),
            "feedback_by_rating": by_rating,
            "chat_sessions_total": sess_cnt,
            "chat_turns_total": turns_cnt,
            "audio_contributions_total": audio_cnt,
        }

    def add_feedback(self, record: dict[str, Any]) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        turn_idx = record.get("turn_index")
        turn_idx_val = int(turn_idx) if isinstance(turn_idx, int) and turn_idx >= 1 else None
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (
                    created_at, rating, input_text, output_ln, qa_route, comment,
                    session_id, turn_index, audio_filename
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    record["rating"],
                    anonymize_pii_text(record.get("input_text", ""))[:500],
                    anonymize_pii_text(record.get("output_ln", ""))[:800],
                    record.get("qa_route", "")[:64],
                    anonymize_pii_text(record.get("comment", ""))[:500],
                    str(record.get("session_id") or "")[:64],
                    turn_idx_val,
                    str(record.get("audio_filename") or "")[:128],
                ),
            )
            return int(cur.lastrowid)

    def add_chat_turn(self, session_id: str, record: dict[str, Any]) -> int:
        ts = str(record.get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        pivot_lang = str(record.get("pivot_lang") or "eng_Latn")[:16]
        intranet_flag = 1 if record.get("intranet_only") else 0
        session_mode = str(record.get("session_mode") or "lingala_voice")[:32]
        pending_lang = str(record.get("pending_lang") or "")[:8]
        turn_mode = str(record.get("mode") or "pivot")[:16]
        contrib_id = record.get("audio_contribution_id")
        contrib_id_val = int(contrib_id) if isinstance(contrib_id, int) and contrib_id >= 1 else None
        input_audio_filename = str(record.get("input_audio_filename") or "")[:128]
        input_audio_path = str(record.get("input_audio_path") or "")[:256]

        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (
                    session_id, created_at, updated_at, pivot_lang, intranet_only, session_mode, pending_lang
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    pivot_lang = CASE
                        WHEN ? = 'direct_text' OR excluded.session_mode IN ('text_only_fr', 'text_only_en')
                        THEN chat_sessions.pivot_lang
                        ELSE excluded.pivot_lang
                    END,
                    intranet_only = excluded.intranet_only,
                    session_mode = excluded.session_mode,
                    pending_lang = excluded.pending_lang
                """,
                (session_id, ts, ts, pivot_lang, intranet_flag, session_mode, pending_lang, turn_mode),
            )
            turn_index = int(record.get("turn_index") or 0)
            if turn_index <= 0:
                row = conn.execute(
                    "SELECT COALESCE(MAX(turn_index), 0) FROM chat_turns WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                turn_index = int(row[0]) + 1

            # Si une contribution audio est liée, récupère son nom/chemin et rattache le turn_index
            if contrib_id_val is not None:
                ac_row = conn.execute(
                    "SELECT wav_filename, wav_rel_path FROM audio_contributions WHERE id = ?",
                    (contrib_id_val,),
                ).fetchone()
                if ac_row is not None:
                    if not input_audio_filename:
                        input_audio_filename = str(ac_row["wav_filename"] or "")[:128]
                    if not input_audio_path:
                        input_audio_path = str(ac_row["wav_rel_path"] or "")[:256]
                    conn.execute(
                        """
                        UPDATE audio_contributions
                        SET turn_index = ?, session_id = CASE WHEN session_id = '' THEN ? ELSE session_id END
                        WHERE id = ?
                        """,
                        (turn_index, session_id, contrib_id_val),
                    )

            conn.execute(
                """
                INSERT INTO chat_turns (
                    session_id, turn_index, created_at, intranet_only, pivot_lang,
                    input_source, audio_contribution_id, input_audio_filename, input_audio_path,
                    mode, config_name, engines_json, history_turns_used, react_steps, asr_latency_ms,
                    input_ln, ttt_fwd_pivot, qa_route, tool_calls_json,
                    display_answer_pivot, display_answer_ln, speech_answer_pivot,
                    final_ln_text, audio_filename, tts_audio_path,
                    tts_latency_ms, tts_duration_s, tts_rtf, tts_chunks_count, tts_backend,
                    stages_json, source_leaks_json, total_latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    turn_index,
                    ts,
                    intranet_flag,
                    pivot_lang,
                    str(record.get("input_source") or "text")[:16],
                    contrib_id_val,
                    input_audio_filename,
                    input_audio_path,
                    str(record.get("mode") or "pivot")[:16],
                    str(record.get("config_name") or "")[:64],
                    json.dumps(record.get("engines") or {}, ensure_ascii=False),
                    int(record.get("history_turns_used") or 0),
                    int(record.get("react_steps") or 0),
                    float(record.get("asr_latency_ms") or 0.0),
                    anonymize_pii_text(str(record.get("input_ln") or ""))[:1500],
                    anonymize_pii_text(str(record.get("ttt_fwd_pivot") or ""))[:1500],
                    str(record.get("qa_route") or "")[:64],
                    json.dumps(_anonymize_tool_calls(list(record.get("tool_calls") or [])), ensure_ascii=False),
                    anonymize_pii_text(str(record.get("display_answer_pivot") or ""))[:3000],
                    anonymize_pii_text(str(record.get("display_answer_ln") or ""))[:3000],
                    anonymize_pii_text(str(record.get("speech_answer_pivot") or ""))[:1500],
                    anonymize_pii_text(str(record.get("final_ln_text") or ""))[:1500],
                    str(record.get("audio_filename") or "")[:128],
                    str(record.get("tts_audio_path") or "")[:256],
                    float(record.get("tts_latency_ms") or 0.0),
                    float(record.get("tts_duration_s") or 0.0),
                    float(record.get("tts_rtf") or 0.0),
                    int(record.get("tts_chunks_count") or 0),
                    str(record.get("tts_backend") or "")[:64],
                    json.dumps(record.get("stages") or [], ensure_ascii=False),
                    json.dumps(record.get("source_leaks") or [], ensure_ascii=False),
                    float(record.get("total_latency_ms") or 0.0),
                ),
            )
            return turn_index

    def update_session_state(self, session_id: str, session_mode: str, pending_lang: str = "") -> bool:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                UPDATE chat_sessions
                SET updated_at = ?, session_mode = ?, pending_lang = ?
                WHERE session_id = ?
                """,
                (ts, str(session_mode or "lingala_voice")[:32], str(pending_lang or "")[:8], session_id),
            )
            return cur.rowcount > 0

    def get_session(self, session_id: str, limit: int = 50) -> dict[str, Any] | None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            sess = conn.execute(
                "SELECT session_id, created_at, updated_at, pivot_lang, intranet_only, session_mode, pending_lang FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                return None
            rows = conn.execute(
                """
                SELECT turn_index, created_at, intranet_only, pivot_lang,
                       input_source, audio_contribution_id, input_audio_filename, input_audio_path,
                       mode, config_name, engines_json, history_turns_used, react_steps, asr_latency_ms,
                       input_ln, ttt_fwd_pivot, qa_route, tool_calls_json,
                       display_answer_pivot, display_answer_ln, speech_answer_pivot,
                       final_ln_text, audio_filename, tts_audio_path,
                       tts_latency_ms, tts_duration_s, tts_rtf, tts_chunks_count, tts_backend,
                       stages_json, source_leaks_json, total_latency_ms
                FROM chat_turns
                WHERE session_id = ?
                ORDER BY turn_index ASC
                LIMIT ?
                """,
                (session_id, max(1, int(limit))),
            ).fetchall()
        turns: list[dict[str, Any]] = []
        for r in rows:
            try:
                tool_calls = json.loads(r["tool_calls_json"] or "[]")
            except Exception:
                tool_calls = []
            try:
                leaks = json.loads(r["source_leaks_json"] or "[]")
            except Exception:
                leaks = []
            try:
                stages = json.loads(r["stages_json"] or "[]")
            except Exception:
                stages = []
            try:
                engines = json.loads(r["engines_json"] or "{}")
            except Exception:
                engines = {}
            turns.append(
                {
                    "turn_index": int(r["turn_index"]),
                    "created_at": r["created_at"],
                    "intranet_only": bool(r["intranet_only"]),
                    "pivot_lang": r["pivot_lang"],
                    "input_source": r["input_source"] or "text",
                    "audio_contribution_id": r["audio_contribution_id"],
                    "input_audio_filename": r["input_audio_filename"] or None,
                    "input_audio_path": r["input_audio_path"] or None,
                    "mode": r["mode"] or "pivot",
                    "config_name": r["config_name"] or "",
                    "engines": engines,
                    "history_turns_used": int(r["history_turns_used"] or 0),
                    "react_steps": int(r["react_steps"] or 0),
                    "asr_latency_ms": float(r["asr_latency_ms"] or 0.0),
                    "input_ln": r["input_ln"],
                    "ttt_fwd_pivot": r["ttt_fwd_pivot"],
                    "qa_route": r["qa_route"],
                    "tool_calls": tool_calls,
                    "display_answer_pivot": r["display_answer_pivot"],
                    "display_answer_ln": r["display_answer_ln"],
                    "speech_answer_pivot": r["speech_answer_pivot"],
                    "final_ln_text": r["final_ln_text"],
                    "audio_filename": r["audio_filename"] or None,
                    "audio_url": f"/api/audio/{r['audio_filename']}" if r["audio_filename"] else None,
                    "tts_audio_path": r["tts_audio_path"] or None,
                    "tts_latency_ms": float(r["tts_latency_ms"] or 0.0),
                    "tts_duration_s": float(r["tts_duration_s"] or 0.0),
                    "tts_rtf": float(r["tts_rtf"] or 0.0),
                    "tts_chunks_count": int(r["tts_chunks_count"] or 0),
                    "tts_backend": r["tts_backend"] or "",
                    "stages": stages,
                    "source_leaks": leaks,
                    "total_latency_ms": float(r["total_latency_ms"] or 0.0),
                }
            )
        session_mode = str(sess["session_mode"] or "lingala_voice")
        pending_lang = str(sess["pending_lang"] or "")
        return {
            "session_id": sess["session_id"],
            "created_at": sess["created_at"],
            "updated_at": sess["updated_at"],
            "pivot_lang": sess["pivot_lang"],
            "intranet_only": bool(sess["intranet_only"]),
            "session_mode": session_mode,
            "pending_lang": pending_lang,
            "tts_enabled": session_mode == "lingala_voice",
            "voice_input_enabled": session_mode not in ("text_only_fr", "text_only_en"),
            "persisted": True,
            "turns": turns,
        }

    def attach_tts_audio(
        self,
        session_id: str,
        turn_index: int,
        audio_filename: str,
        *,
        tts_audio_path: str = "",
        tts_latency_ms: float = 0.0,
        tts_duration_s: float = 0.0,
        tts_rtf: float = 0.0,
        tts_chunks_count: int = 0,
        tts_backend: str = "",
    ) -> bool:
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT stages_json FROM chat_turns WHERE session_id = ? AND turn_index = ?",
                (session_id, int(turn_index)),
            ).fetchone()
            stages_json: str | None = None
            if row is not None:
                try:
                    stages = json.loads(row["stages_json"] or "[]")
                except Exception:
                    stages = []
                if not any(isinstance(s, dict) and s.get("stage") == "tts" for s in stages):
                    stages.append(
                        {
                            "stage": "tts",
                            "latency_ms": float(tts_latency_ms or 0.0),
                            "backend": str(tts_backend or "")[:64],
                            "rtf": float(tts_rtf or 0.0),
                            "extra": {
                                "duration_s": float(tts_duration_s or 0.0),
                                "chunks": int(tts_chunks_count or 0),
                            },
                        }
                    )
                stages_json = json.dumps(stages, ensure_ascii=False)

            cur = conn.execute(
                """
                UPDATE chat_turns
                SET audio_filename = ?,
                    tts_audio_path = ?,
                    tts_latency_ms = ?,
                    tts_duration_s = ?,
                    tts_rtf = ?,
                    tts_chunks_count = ?,
                    tts_backend = ?,
                    stages_json = COALESCE(?, stages_json)
                WHERE session_id = ? AND turn_index = ?
                """,
                (
                    audio_filename[:128],
                    str(tts_audio_path or "")[:256],
                    float(tts_latency_ms or 0.0),
                    float(tts_duration_s or 0.0),
                    float(tts_rtf or 0.0),
                    int(tts_chunks_count or 0),
                    str(tts_backend or "")[:64],
                    stages_json,
                    session_id,
                    int(turn_index),
                ),
            )
            return cur.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            c1 = conn.execute("DELETE FROM chat_turns WHERE session_id = ?", (session_id,)).rowcount
            c2 = conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,)).rowcount
            return (c1 + c2) > 0

    def add_audio_contribution(self, record: dict[str, Any]) -> int:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        turn_idx = record.get("turn_index")
        turn_idx_val = int(turn_idx) if isinstance(turn_idx, int) and turn_idx >= 1 else None
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO audio_contributions (
                    created_at, session_id, turn_index, wav_filename, wav_rel_path,
                    asr_text, language, audio_duration_s,
                    asr_latency_ms, ffmpeg_ms, asr_total_ms, asr_rtf, segments_count, asr_backend,
                    consent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    str(record.get("session_id") or "")[:64],
                    turn_idx_val,
                    str(record["wav_filename"])[:128],
                    str(record.get("wav_rel_path") or "")[:256],
                    anonymize_pii_text(str(record.get("asr_text") or ""))[:1500],
                    str(record.get("language") or "ln")[:16],
                    float(record.get("audio_duration_s") or 0.0),
                    float(record.get("asr_latency_ms") or 0.0),
                    float(record.get("ffmpeg_ms") or 0.0),
                    float(record.get("asr_total_ms") or 0.0),
                    float(record.get("asr_rtf") or 0.0),
                    int(record.get("segments_count") or 0),
                    str(record.get("asr_backend") or "")[:64],
                    1 if record.get("consent", True) else 0,
                ),
            )
            return int(cur.lastrowid)
