from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import create_app  # noqa: E402
from backend.storage import AppStore, anonymize_pii_text  # noqa: E402
from pipeline.audio import write_wav_pcm16  # noqa: E402


class TestFastAPIBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.app = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "app.db",
            audio_out_dir=self.tmp_dir / "audio",
            rate_limit_per_hour=50,
            warmup_on_start=False,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_health_and_sovereign_flags(self) -> None:
        with self.client as c:
            resp = c.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "ok")
            self.assertTrue(data["ready"])
            self.assertTrue(data["sovereign_open_source"])
            self.assertTrue(data["intranet_supported"])
            self.assertIn("asr", data["engines"])

            man = c.get("/api/manifest")
            self.assertEqual(man.status_code, 200)
            mdata = man.json()
            self.assertEqual(mdata["id"], "lingala-sts-pipeline")
            self.assertIn("git_commit", mdata)
            self.assertIn("engines", mdata)
            self.assertEqual(mdata["brand"]["palette"], "P2 · Cobalt & Cyan")

            fav = c.get("/favicon.svg")
            self.assertEqual(fav.status_code, 200)
            self.assertIn("image/svg+xml", fav.headers["content-type"])

            root = c.get("/")
            self.assertEqual(root.status_code, 200)
            self.assertIn("Deep", root.text)

    def test_three_stage_voice_flow_and_intranet_mode(self) -> None:
        with self.client as c:
            # 1. Transcribe WAV via ffmpeg normalization
            wav_in = self.tmp_dir / "input.wav"
            sr = 16000
            tone = 0.1 * np.sin(2.0 * np.pi * 300.0 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
            write_wav_pcm16(wav_in, tone, sample_rate=sr)

            with wav_in.open("rb") as fh:
                r1 = c.post("/api/transcribe", files={"file": ("sample.wav", fh, "audio/wav")})
            self.assertEqual(r1.status_code, 200)
            t_data = r1.json()
            self.assertTrue(t_data["text"])
            self.assertGreater(t_data["audio_duration_s"], 0.4)

            # 2. Respond in Intranet mode (web_search MUST NOT run even on 'today' / live query)
            r2 = c.post(
                "/api/respond",
                json={"text": "sango ya lelo latest weather in Kinshasa", "intranet_only": True},
            )
            self.assertEqual(r2.status_code, 200)
            resp_in = r2.json()
            self.assertTrue(resp_in["intranet_only"])
            self.assertTrue(resp_in["final_ln_text"])
            # En mode intranet, aucun appel web_search ne doit réussir
            for tc in resp_in["tool_calls"]:
                self.assertFalse(tc["tool"] == "web_search" and tc["ok"])

            # 3. Synthesize + fetch WAV safely
            r3 = c.post("/api/synthesize", json={"text": resp_in["final_ln_text"]})
            self.assertEqual(r3.status_code, 200)
            s_data = r3.json()
            self.assertTrue(s_data["audio_url"].startswith("/api/audio/"))

            r_wav = c.get(s_data["audio_url"])
            self.assertEqual(r_wav.status_code, 200)
            self.assertEqual(r_wav.headers["content-type"], "audio/wav")
            self.assertGreater(len(r_wav.content), 100)

            # Path traversal bloqué
            bad = c.get("/api/audio/..%2F..%2F.env")
            self.assertIn(bad.status_code, (400, 404))

    def test_submissions_feedback_and_rate_limit(self) -> None:
        with self.client as c:
            # Consentement obligatoire
            r_bad = c.post(
                "/api/submissions",
                json={
                    "kind": "hub_dataset",
                    "name": "Amina",
                    "email": "amina@example.org",
                    "language": "Fang",
                    "message": "Corpus audio Fang 5h pour la V2.",
                    "consent": False,
                },
            )
            self.assertEqual(r_bad.status_code, 400)

            # Soumission valide
            r_ok = c.post(
                "/api/submissions",
                json={
                    "kind": "hub_dataset",
                    "name": "Amina",
                    "email": "amina@example.org",
                    "language": "Fang",
                    "resource_url": "https://huggingface.co/datasets/example/fang",
                    "license": "CC-BY 4.0",
                    "message": "Corpus audio Fang 5h relu par locuteurs natifs.",
                    "consent": True,
                },
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["status"], "pending_review")

            # Soumission collaboration valide
            r_collab = c.post(
                "/api/submissions",
                json={
                    "kind": "collaboration",
                    "name": "David",
                    "email": "david@example.org",
                    "language": "Multilingue / OCR",
                    "sector": "Ingénieur IA / ML",
                    "resource_url": "https://github.com/example",
                    "message": "Je souhaite contribuer au Sprint 2 OCR et aux benchmarks.",
                    "consent": True,
                },
            )
            self.assertEqual(r_collab.status_code, 200)
            self.assertEqual(r_collab.json()["status"], "pending_review")

            # Piège honeypot anti-spam : retourne 200 accepted SANS écrire dans SQLite
            r_bot = c.post(
                "/api/submissions",
                json={
                    "kind": "collaboration",
                    "name": "Spam Bot",
                    "email": "bot@spam.invalid",
                    "language": "Multilingue",
                    "message": "Buy cheap links right now on my spam site.",
                    "consent": True,
                    "website_hp": "https://spam.invalid",
                },
            )
            self.assertEqual(r_bot.status_code, 200)
            self.assertEqual(r_bot.json()["id"], 0)

            # Feedback natif
            r_fb = c.post(
                "/api/feedback",
                json={"rating": "comprehensible", "input_text": "Mbote", "output_ln": "Mbote ndeko"},
            )
            self.assertEqual(r_fb.status_code, 200)

            summary = c.get("/api/submissions/summary").json()
            self.assertEqual(summary["submissions_total"], 2)
            self.assertEqual(summary["feedback_total"], 1)

        # Test dédié rate-limit strict (max 2 req/h)
        tight_app = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "tight.db",
            audio_out_dir=self.tmp_dir / "audio2",
            rate_limit_per_hour=2,
            warmup_on_start=False,
        )
        with TestClient(tight_app) as tc:
            self.assertEqual(tc.post("/api/synthesize", json={"text": "Mbote"}).status_code, 200)
            self.assertEqual(tc.post("/api/synthesize", json={"text": "Mbote"}).status_code, 200)
            self.assertEqual(tc.post("/api/synthesize", json={"text": "Mbote"}).status_code, 429)

    def test_multiturn_sessions_and_opt_in_consents(self) -> None:
        with self.client as c:
            # 1. Opt-in audio consent : False par défaut -> 0 fichier sauvegardé ; True -> WAV + SQLite enregistrés
            wav_in = self.tmp_dir / "voice_optin.wav"
            sr = 16000
            tone = 0.1 * np.sin(2.0 * np.pi * 260.0 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
            write_wav_pcm16(wav_in, tone, sample_rate=sr)

            with wav_in.open("rb") as fh:
                r_no = c.post("/api/transcribe", files={"file": ("s1.wav", fh, "audio/wav")})
            self.assertEqual(r_no.status_code, 200)
            self.assertFalse(r_no.json()["audio_saved"])
            contrib_dir = self.tmp_dir / "contributions" / "audio"
            self.assertFalse(contrib_dir.exists())

            sid = "conv_test_123456"
            with wav_in.open("rb") as fh:
                r_yes = c.post(
                    "/api/transcribe",
                    files={"file": ("s2.wav", fh, "audio/wav")},
                    data={"consent_save_audio": "true", "session_id": sid},
                )
            self.assertEqual(r_yes.status_code, 200)
            self.assertTrue(r_yes.json()["audio_saved"])
            self.assertIsNotNone(r_yes.json()["contribution_id"])
            self.assertEqual(len(list(contrib_dir.glob("asr_*.wav"))), 1)

            # 2. Multi-tour avec consent_save_chat=True (Mode Standard) -> persisté dans SQLite
            t1 = c.post(
                "/api/respond",
                json={"text": "Mbote, nini kosala na fièvre?", "session_id": sid, "consent_save_chat": True},
            )
            self.assertEqual(t1.status_code, 200)
            d1 = t1.json()
            self.assertEqual(d1["session_id"], sid)
            self.assertEqual(d1["turn_index"], 1)
            self.assertEqual(d1["history_turns_used"], 0)
            self.assertTrue(d1["persisted"])

            t2 = c.post(
                "/api/respond",
                json={"text": "Mpe mpo na mwana moke?", "session_id": sid, "consent_save_chat": True},
            )
            self.assertEqual(t2.status_code, 200)
            d2 = t2.json()
            self.assertEqual(d2["turn_index"], 2)
            self.assertEqual(d2["history_turns_used"], 1)
            self.assertTrue(d2["persisted"])

            # Attache l'audio TTS au tour 2
            synth = c.post(
                "/api/synthesize",
                json={"text": d2["final_ln_text"], "session_id": sid, "turn_index": 2},
            )
            self.assertEqual(synth.status_code, 200)

            sess = c.get(f"/api/sessions/{sid}")
            self.assertEqual(sess.status_code, 200)
            sdata = sess.json()
            self.assertTrue(sdata["persisted"])
            self.assertEqual(len(sdata["turns"]), 2)
            self.assertTrue(sdata["turns"][1]["audio_url"])

            # 3. Mode Privé (intranet_only=True) : multi-tour RAM uniquement, JAMAIS persisté dans SQLite même si consent=True
            priv_sid = "priv_sess_987654"
            p1 = c.post(
                "/api/respond",
                json={
                    "text": "Mbote",
                    "session_id": priv_sid,
                    "intranet_only": True,
                    "consent_save_chat": True,
                },
            )
            self.assertEqual(p1.status_code, 200)
            self.assertFalse(p1.json()["persisted"])
            p2 = c.post(
                "/api/respond",
                json={
                    "text": "Mpe lisusu?",
                    "session_id": priv_sid,
                    "intranet_only": True,
                    "consent_save_chat": True,
                },
            )
            self.assertEqual(p2.status_code, 200)
            self.assertEqual(p2.json()["history_turns_used"], 1)
            self.assertFalse(p2.json()["persisted"])

            summary = c.get("/api/submissions/summary").json()
            self.assertEqual(summary["chat_sessions_total"], 1)  # seule la session standard est en DB
            self.assertEqual(summary["chat_turns_total"], 2)
            self.assertEqual(summary["audio_contributions_total"], 1)

            # 4. Suppression de session + validation stricte session_id
            del_r = c.delete(f"/api/sessions/{sid}")
            self.assertEqual(del_r.status_code, 200)
            self.assertTrue(del_r.json()["deleted"])
            self.assertEqual(c.get(f"/api/sessions/{sid}").status_code, 404)
            self.assertEqual(c.get("/api/sessions/bad").status_code, 400)

    def test_pii_anonymization_before_disk_persistence(self) -> None:
        sample = (
            "Contacte-moi à jean.mbala@example.org ou au +243 81 234 56 78 / 06 12 34 56 78, "
            "IP 192.168.1.42, carte 4532 1234 5678 9012. Calcul 125 * 4 + 50 = 550 le 2026-12-26."
        )
        redacted = anonymize_pii_text(sample)
        self.assertNotIn("jean.mbala@example.org", redacted)
        self.assertNotIn("+243 81 234 56 78", redacted)
        self.assertNotIn("06 12 34 56 78", redacted)
        self.assertNotIn("192.168.1.42", redacted)
        self.assertNotIn("4532 1234 5678 9012", redacted)
        self.assertIn("[EMAIL]", redacted)
        self.assertIn("[TEL]", redacted)
        self.assertIn("[IP]", redacted)
        self.assertIn("[CARTE]", redacted)
        # Les expressions mathématiques et dates ISO restent intactes
        self.assertIn("125 * 4 + 50 = 550", redacted)
        self.assertIn("2026-12-26", redacted)

        sid = "pii_sess_123456"
        with self.client as c:
            r = c.post(
                "/api/respond",
                json={
                    "text": "Mbote, email na ngai ezali test.user@example.org mpe numero +243 81 234 5678",
                    "session_id": sid,
                    "consent_save_chat": True,
                },
            )
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["persisted"])

        # Vérifie directement dans SQLite (disque) que les PII sont masquées
        store = AppStore(db_path=self.tmp_dir / "app.db")
        stored = store.get_session(sid)
        self.assertIsNotNone(stored)
        assert stored is not None
        saved_input = stored["turns"][0]["input_ln"]
        self.assertNotIn("test.user@example.org", saved_input)
        self.assertNotIn("+243 81 234 5678", saved_input)
        self.assertIn("[EMAIL]", saved_input)
        self.assertIn("[TEL]", saved_input)

    def test_full_pipeline_observability_and_legacy_db_migration(self) -> None:
        import sqlite3

        # 1. Migration rétro-compatible sur une base SQLite ancien schéma
        legacy_db = self.tmp_dir / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute(
            "CREATE TABLE chat_sessions (session_id TEXT PRIMARY KEY, created_at TEXT, updated_at TEXT, pivot_lang TEXT, intranet_only INTEGER)"
        )
        conn.execute(
            "CREATE TABLE chat_turns (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, turn_index INTEGER, created_at TEXT, intranet_only INTEGER, pivot_lang TEXT, input_ln TEXT, ttt_fwd_pivot TEXT, qa_route TEXT, tool_calls_json TEXT, display_answer_pivot TEXT, display_answer_ln TEXT, speech_answer_pivot TEXT, final_ln_text TEXT, audio_filename TEXT, source_leaks_json TEXT, total_latency_ms REAL)"
        )
        conn.execute(
            "CREATE TABLE audio_contributions (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, session_id TEXT, wav_filename TEXT, asr_text TEXT, language TEXT, audio_duration_s REAL, consent INTEGER)"
        )
        conn.execute(
            "CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, rating TEXT, input_text TEXT, output_ln TEXT, qa_route TEXT, comment TEXT)"
        )
        conn.execute(
            "INSERT INTO chat_sessions VALUES ('legacy_sess_01', '2026-12-26T22:00:00Z', '2026-12-26T22:00:00Z', 'eng_Latn', 0)"
        )
        conn.execute(
            "INSERT INTO chat_turns (session_id, turn_index, created_at, intranet_only, pivot_lang, input_ln, final_ln_text) VALUES ('legacy_sess_01', 1, '2026-12-26T22:00:00Z', 0, 'eng_Latn', 'Mbote', 'Mbote ndeko')"
        )
        conn.commit()
        conn.close()

        migrated_store = AppStore(db_path=legacy_db)
        restored_legacy = migrated_store.get_session("legacy_sess_01")
        self.assertIsNotNone(restored_legacy)
        assert restored_legacy is not None
        self.assertEqual(len(restored_legacy["turns"]), 1)
        self.assertEqual(restored_legacy["turns"][0]["input_ln"], "Mbote")
        self.assertEqual(restored_legacy["turns"][0]["input_source"], "text")

        # 2. Flux complet voix -> respond -> synthesize -> feedback avec liaison de toutes les métriques
        wav_in = self.tmp_dir / "obs_voice.wav"
        sr = 16000
        tone = 0.1 * np.sin(2.0 * np.pi * 240.0 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
        write_wav_pcm16(wav_in, tone, sample_rate=sr)

        sid = "obs_sess_998877"
        with self.client as c:
            with wav_in.open("rb") as fh:
                tr = c.post(
                    "/api/transcribe",
                    files={"file": ("voice.wav", fh, "audio/wav")},
                    data={"consent_save_audio": "true", "session_id": sid},
                )
            self.assertEqual(tr.status_code, 200)
            tr_data = tr.json()
            contrib_id = tr_data["contribution_id"]
            self.assertIsNotNone(contrib_id)
            self.assertTrue(tr_data["wav_filename"].startswith("asr_"))
            self.assertTrue(tr_data["wav_rel_path"].endswith(tr_data["wav_filename"]))

            rs = c.post(
                "/api/respond",
                json={
                    "text": tr_data["text"],
                    "session_id": sid,
                    "consent_save_chat": True,
                    "input_source": "voice",
                    "audio_contribution_id": contrib_id,
                    "asr_latency_ms": tr_data["total_ms"],
                    "asr_backend": tr_data["backend"],
                },
            )
            self.assertEqual(rs.status_code, 200)
            rs_data = rs.json()

            sy = c.post(
                "/api/synthesize",
                json={
                    "text": rs_data["final_ln_text"],
                    "session_id": sid,
                    "turn_index": rs_data["turn_index"],
                },
            )
            self.assertEqual(sy.status_code, 200)
            sy_data = sy.json()

            fb = c.post(
                "/api/feedback",
                json={
                    "rating": "approximate",
                    "input_text": tr_data["text"],
                    "output_ln": rs_data["final_ln_text"],
                    "qa_route": rs_data["qa_route"],
                    "session_id": sid,
                    "turn_index": rs_data["turn_index"],
                    "audio_filename": sy_data["filename"],
                },
            )
            self.assertEqual(fb.status_code, 200)

        # Vérifie directement les colonnes enrichies dans SQLite
        store = AppStore(db_path=self.tmp_dir / "app.db")
        sess = store.get_session(sid)
        self.assertIsNotNone(sess)
        assert sess is not None
        turn = sess["turns"][0]
        self.assertEqual(turn["input_source"], "voice")
        self.assertEqual(turn["audio_contribution_id"], contrib_id)
        self.assertEqual(turn["input_audio_filename"], tr_data["wav_filename"])
        self.assertTrue(turn["input_audio_path"].endswith(tr_data["wav_filename"]))
        self.assertEqual(turn["config_name"], "mock_dryrun")
        self.assertIn("asr", turn["engines"])
        self.assertIn("llm", turn["engines"])
        self.assertTrue(turn["tts_audio_path"].endswith(sy_data["filename"]))
        self.assertEqual(turn["tts_backend"], "mock")
        stage_names = [s["stage"] for s in turn["stages"]]
        self.assertIn("ttt_fwd", stage_names)
        self.assertIn("qa_llm", stage_names)
        self.assertIn("tts", stage_names)

        # Vérifie le back-link turn_index sur audio_contributions et feedback
        conn2 = sqlite3.connect(str(self.tmp_dir / "app.db"))
        ac_row = conn2.execute(
            "SELECT turn_index, wav_rel_path, asr_backend FROM audio_contributions WHERE id = ?",
            (contrib_id,),
        ).fetchone()
        fb_row = conn2.execute(
            "SELECT session_id, turn_index, audio_filename FROM feedback ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn2.close()
        self.assertEqual(ac_row[0], 1)
        self.assertTrue(ac_row[1].endswith(tr_data["wav_filename"]))
        self.assertEqual(ac_row[2], "mock")
        self.assertEqual(fb_row, (sid, 1, sy_data["filename"]))

    def test_sqlite_wal_mode_and_audio_contributions_quota(self) -> None:
        import sqlite3

        # 1. SQLite WAL activé pour les lectures/écritures concurrentes
        conn = sqlite3.connect(str(self.tmp_dir / "app.db"))
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        self.assertEqual(str(mode).lower(), "wal")

        # 2. Plafond disque dépassé -> ASR répond toujours 200 OK mais n'écrit aucun WAV supplémentaire
        capped_dir = self.tmp_dir / "capped_contrib"
        capped_app = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "capped.db",
            audio_out_dir=self.tmp_dir / "audio_capped",
            contributions_dir=capped_dir,
            max_contributions_mb=0.001,  # ~1 Ko max -> inférieur au WAV 0.5s (~16 Ko)
            warmup_on_start=False,
        )
        wav_in = self.tmp_dir / "quota_voice.wav"
        sr = 16000
        tone = 0.1 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
        write_wav_pcm16(wav_in, tone, sample_rate=sr)

        with TestClient(capped_app) as tc, wav_in.open("rb") as fh:
            resp = tc.post(
                "/api/transcribe",
                files={"file": ("q.wav", fh, "audio/wav")},
                data={"consent_save_audio": "true", "session_id": "quota_sess_1234"},
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["text"])
        self.assertFalse(data["audio_saved"])
        self.assertIsNone(data["contribution_id"])
        self.assertFalse(capped_dir.exists())

    def test_rate_limiter_spoofing_protection_and_memory_cap(self) -> None:
        from backend.rate_limit import SlidingWindowRateLimiter

        # 1. Borne mémoire LRU sur le rate limiter
        rl = SlidingWindowRateLimiter(max_requests=5, window_seconds=60, max_keys=20)
        for i in range(45):
            ok, _ = rl.allow(f"198.51.100.{i}")
            self.assertTrue(ok)
        self.assertLessEqual(rl.tracked_keys_count(), 20)

        # 2. Par défaut (trust_proxy_headers=False), X-Forwarded-For ne contourne PAS la limite
        strict_app = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "strict_rl.db",
            audio_out_dir=self.tmp_dir / "audio_strict",
            rate_limit_per_hour=2,
            warmup_on_start=False,
            trust_proxy_headers=False,
        )
        with TestClient(strict_app) as tc:
            r1 = tc.get("/api/submissions/summary", headers={"X-Forwarded-For": "10.0.0.1"})
            r2 = tc.get("/api/submissions/summary", headers={"X-Forwarded-For": "10.0.0.2"})
            r3 = tc.get("/api/submissions/summary", headers={"X-Forwarded-For": "10.0.0.3"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r3.status_code, 429)

        # 3. Derrière proxy de confiance (trust_proxy_headers=True), CF-Connecting-IP distingue les clients
        proxy_app = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "proxy_rl.db",
            audio_out_dir=self.tmp_dir / "audio_proxy",
            rate_limit_per_hour=1,
            warmup_on_start=False,
            trust_proxy_headers=True,
        )
        with TestClient(proxy_app) as tc:
            a1 = tc.get("/api/submissions/summary", headers={"CF-Connecting-IP": "203.0.113.10"})
            a2 = tc.get("/api/submissions/summary", headers={"CF-Connecting-IP": "203.0.113.10"})
            b1 = tc.get("/api/submissions/summary", headers={"CF-Connecting-IP": "203.0.113.11"})
            self.assertEqual(a1.status_code, 200)
            self.assertEqual(a2.status_code, 429)
            self.assertEqual(b1.status_code, 200)

    def test_chunked_upload_rejects_oversized_audio(self) -> None:
        tiny_app = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "tiny_upload.db",
            audio_out_dir=self.tmp_dir / "audio_tiny",
            max_audio_mb=0.05,  # ~50 Ko max
            warmup_on_start=False,
        )
        oversized = b"\x00" * (120 * 1024)  # 120 Ko > 50 Ko
        with TestClient(tiny_app) as tc:
            resp = tc.post(
                "/api/transcribe",
                files={"file": ("huge.webm", oversized, "audio/webm")},
            )
        self.assertEqual(resp.status_code, 413)

    def test_production_hardening_flags_and_security_headers(self) -> None:
        prod_app = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "prod_flags.db",
            audio_out_dir=self.tmp_dir / "audio_prod",
            warmup_on_start=False,
            enable_docs=False,
            expose_hardware_info=False,
        )
        with TestClient(prod_app) as tc:
            h = tc.get("/api/health")
            self.assertEqual(h.status_code, 200)
            self.assertNotIn("hardware", h.json())
            self.assertEqual(h.headers.get("x-content-type-options"), "nosniff")
            self.assertEqual(h.headers.get("x-frame-options"), "DENY")
            self.assertEqual(h.headers.get("referrer-policy"), "strict-origin-when-cross-origin")
            self.assertIn("camera=()", h.headers.get("permissions-policy", ""))
            self.assertEqual(tc.get("/docs").status_code, 404)
            self.assertEqual(tc.get("/openapi.json").status_code, 404)

    def test_split_gpu_and_cpu_tts_locks_allow_parallel_execution(self) -> None:
        from backend.service import PipelineService

        svc = PipelineService(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            audio_out_dir=self.tmp_dir / "audio_parallel",
        )
        # Même si le verrou GPU est occupé (ex. ASR ou TTT en cours), le TTS CPU ne bloque pas
        with svc._gpu_lock:
            out = svc.synthesize_speech("Mbote ndeko, nazali malamu.")
        self.assertIsNotNone(out["audio_url"])
        self.assertEqual(out["backend"], "mock")

    def test_cloudrun_persistence_backup_and_restore_across_restart(self) -> None:
        # Simule un cycle complet Cloud Run scale-to-zero :
        # Conteneur #1 écrit une conversation + un audio opt-in + un feedback -> arrêt propre ->
        # disque local effacé -> Conteneur #2 démarre et restaure tout depuis persist_backup_dir.
        backup_mount = self.tmp_dir / "gcs_mount"
        db_container_1 = self.tmp_dir / "container1" / "app.db"
        db_container_2 = self.tmp_dir / "container2" / "app.db"

        wav_in = self.tmp_dir / "persist_voice.wav"
        sr = 16000
        tone = 0.1 * np.sin(2.0 * np.pi * 300.0 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
        write_wav_pcm16(wav_in, tone, sample_rate=sr)

        sid = "cloudrun_sess_01"
        app1 = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=db_container_1,
            audio_out_dir=self.tmp_dir / "audio_c1",
            warmup_on_start=False,
            persist_backup_dir=backup_mount,
        )
        with TestClient(app1) as tc1:
            h1 = tc1.get("/api/health").json()
            self.assertTrue(h1["persistence_backup_enabled"])
            with wav_in.open("rb") as fh:
                tr = tc1.post(
                    "/api/transcribe",
                    files={"file": ("v.wav", fh, "audio/wav")},
                    data={"consent_save_audio": "true", "session_id": sid},
                )
            self.assertEqual(tr.status_code, 200)
            wav_name = tr.json()["wav_filename"]
            rs = tc1.post(
                "/api/respond",
                json={
                    "text": "Mbote, nalingi koyeba 10 + 15",
                    "session_id": sid,
                    "consent_save_chat": True,
                },
            )
            self.assertEqual(rs.status_code, 200)
            sy = tc1.post(
                "/api/synthesize",
                json={
                    "text": rs.json()["final_ln_text"],
                    "session_id": sid,
                    "turn_index": rs.json()["turn_index"],
                },
            )
            self.assertEqual(sy.status_code, 200)
            tts_audio_url = sy.json()["audio_url"]
            tts_filename = sy.json()["filename"]
            fb = tc1.post(
                "/api/feedback",
                json={"rating": "comprehensible", "session_id": sid, "turn_index": 1},
            )
            self.assertEqual(fb.status_code, 200)
        # À la sortie du `with TestClient(app1)`, lifespan shutdown a flushé app.db dans backup_mount
        self.assertTrue((backup_mount / "backups" / "app.db").is_file())
        # Attend brièvement la copie asynchrone du .wav opt-in et du .wav TTS (threads daemon)
        import time
        mirrored_wav = backup_mount / "contributions" / "audio" / wav_name
        mirrored_tts = backup_mount / "outputs" / "api" / tts_filename
        for _ in range(30):
            if mirrored_wav.is_file() and mirrored_tts.is_file():
                break
            time.sleep(0.05)
        self.assertTrue(mirrored_wav.is_file())
        self.assertTrue(mirrored_tts.is_file())

        # Conteneur #2 démarre sur un disque local totalement vierge (db_container_2 + audio_c2 inexistants)
        self.assertFalse(db_container_2.exists())
        app2 = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=db_container_2,
            audio_out_dir=self.tmp_dir / "audio_c2",
            warmup_on_start=False,
            persist_backup_dir=backup_mount,
        )
        with TestClient(app2) as tc2:
            restored = tc2.get(f"/api/sessions/{sid}")
            self.assertEqual(restored.status_code, 200)
            payload = restored.json()
            self.assertEqual(len(payload["turns"]), 1)
            self.assertIn("10 + 15", payload["turns"][0]["input_ln"])
            # Le WAV TTS généré par le Conteneur #1 reste téléchargeable/lisible en inline depuis le Conteneur #2 !
            audio_resp = tc2.get(tts_audio_url)
            self.assertEqual(audio_resp.status_code, 200)
            self.assertIn("audio/wav", audio_resp.headers.get("content-type", ""))
            self.assertIn("inline", audio_resp.headers.get("content-disposition", ""))

    def test_ollama_cold_start_retry_and_use_mmap(self) -> None:
        import io
        import json as _json
        import os as _os
        import urllib.error
        from unittest.mock import patch

        from pipeline.config import LLMConfig
        from pipeline.llm import OllamaLLMAdapter

        cfg = LLMConfig(
            backend="ollama",
            model="qwen2.5:3b-instruct",
            api_base="http://127.0.0.1:11434",
            stream=False,
            timeout_seconds=150.0,
        )
        adapter = OllamaLLMAdapter(cfg)
        calls: list[dict] = []

        class _FakeResp:
            status = 200

            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/api/tags"):
                return _FakeResp(b'{"models":[]}')
            payload = _json.loads(req.data.decode("utf-8"))
            calls.append({"payload": payload, "timeout": timeout})
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 500, "Internal Server Error", {}, io.BytesIO(b'{"error":"loading model"}')
                )
            return _FakeResp(
                _json.dumps({"message": {"content": "Mbote"}, "prompt_eval_count": 5, "eval_count": 2}).encode("utf-8")
            )

        with (
            patch.dict(_os.environ, {"OLLAMA_USE_MMAP": "false", "OLLAMA_MAX_RETRIES": "2"}, clear=False),
            patch("pipeline.llm.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("pipeline.llm.time.sleep", return_value=None),
        ):
            res = adapter.generate("Hello")

        self.assertEqual(res.text, "Mbote")
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0]["payload"]["options"].get("use_mmap"), False)
        self.assertEqual(calls[0]["timeout"], 150.0)

    def test_async_background_warmup_non_blocking(self) -> None:
        app_async = create_app(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            db_path=self.tmp_dir / "async_warmup.db",
            audio_out_dir=self.tmp_dir / "audio_async",
            warmup_on_start=False,
            async_warmup_on_start=True,
        )
        with TestClient(app_async) as tc:
            h = tc.get("/api/health")
            self.assertEqual(h.status_code, 200)
            self.assertTrue(h.json()["ready"])

    def test_cloudrun_cpu_profile_and_immediate_sync(self) -> None:
        import os as _os
        from unittest.mock import patch

        from pipeline.config import load_config

        cpu_cfg = load_config(ROOT / "configs" / "cloudrun_cpu.yaml")
        self.assertEqual(cpu_cfg.asr.device, "cpu")
        self.assertEqual(cpu_cfg.asr.compute_type, "int8")
        self.assertEqual(cpu_cfg.translator.device, "cpu")
        self.assertEqual(cpu_cfg.translator.compute_type, "int8")
        self.assertFalse(cpu_cfg.translator.fix_mistral_regex)
        self.assertEqual(cpu_cfg.llm.ollama_num_gpu, 0)
        self.assertGreaterEqual(cpu_cfg.llm.timeout_seconds, 150.0)
        self.assertEqual(cpu_cfg.tts.device, "cpu")

        backup_mount = self.tmp_dir / "gcs_cpu_immediate"
        with patch.dict(_os.environ, {"PERSIST_SYNC_IMMEDIATE": "true"}, clear=False):
            app_imm = create_app(
                config_path=ROOT / "configs" / "mock_dryrun.yaml",
                db_path=self.tmp_dir / "imm.db",
                audio_out_dir=self.tmp_dir / "audio_imm",
                warmup_on_start=False,
                persist_backup_dir=backup_mount,
            )
            with TestClient(app_imm) as tc:
                sid = "imm_sess_123456"
                rs = tc.post(
                    "/api/respond",
                    json={"text": "10 + 15", "session_id": sid, "consent_save_chat": True},
                )
                self.assertEqual(rs.status_code, 200)
                # Avant même le shutdown du conteneur (et sans aucun sleep), app.db est déjà synchronisé !
                self.assertTrue((backup_mount / "backups" / "app.db").is_file())
                sy = tc.post(
                    "/api/synthesize",
                    json={"text": rs.json()["final_ln_text"], "session_id": sid, "turn_index": 1},
                )
                self.assertEqual(sy.status_code, 200)
                self.assertTrue((backup_mount / "outputs" / "api" / sy.json()["filename"]).is_file())

    def test_fr_en_text_only_state_machine_and_tts_guard(self) -> None:
        with self.client as c:
            # 1) consent_save_chat=False & aucun session_id fourni : session RAM éphémère allouée automatiquement
            r1 = c.post(
                "/api/respond",
                json={"text": "qui es tu ?", "consent_save_chat": False},
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            sid = d1["session_id"]
            self.assertIsNotNone(sid)
            self.assertFalse(d1["persisted"])
            self.assertEqual(d1["session_mode"], "awaiting_lang_confirm")
            self.assertEqual(d1["response_lang"], "fr")
            self.assertFalse(d1["tts_enabled"])
            self.assertTrue(d1["voice_input_enabled"])
            self.assertEqual(d1["detected_input_lang"], "fr")
            self.assertEqual(d1["final_ln_text"], "")
            self.assertEqual(d1["qa_route"], "lang_confirm_prompt")
            self.assertEqual(d1["stages"], [])  # 0 LLM, 0 NLLB, 0 TTS
            self.assertIsNotNone(d1["confirmation_prompt"])
            self.assertEqual(d1["confirmation_prompt"]["target_lang"], "fr")
            self.assertEqual(d1["confirmation_prompt"]["target_mode"], "text_only_fr")
            self.assertEqual(d1["confirmation_prompt"]["yes_value"], "Oui")
            self.assertEqual(d1["confirmation_prompt"]["no_value"], "Non")

            # Filet serveur TTS actif dès awaiting_lang_confirm
            sy_wait = c.post("/api/synthesize", json={"text": "Bonjour", "session_id": sid})
            self.assertEqual(sy_wait.status_code, 200)
            self.assertEqual(sy_wait.json()["backend"], "disabled_text_only")
            self.assertIsNone(sy_wait.json()["audio_url"])

            # 2) Confirmation "Oui" -> bascule text_only_fr + réponse immédiate à pending_question ("qui es tu ?")
            r2 = c.post(
                "/api/respond",
                json={"text": "Oui", "session_id": sid, "consent_save_chat": False},
            )
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()
            self.assertEqual(d2["session_mode"], "text_only_fr")
            self.assertEqual(d2["response_lang"], "fr")
            self.assertFalse(d2["tts_enabled"])
            self.assertFalse(d2["voice_input_enabled"])
            self.assertEqual(d2["final_ln_text"], "")
            self.assertTrue(d2["display_answer_ln"])
            self.assertIsNone(d2["confirmation_prompt"])
            stage_names_2 = [s["stage"] for s in d2["stages"]]
            self.assertIn("qa_llm", stage_names_2)
            self.assertNotIn("ttt_fwd", stage_names_2)
            self.assertNotIn("ttt_bwd", stage_names_2)
            self.assertNotIn("speech_reformat", stage_names_2)

            # Filet serveur TTS actif en text_only_fr
            sy_fr = c.post("/api/synthesize", json={"text": d2["display_answer_ln"], "session_id": sid})
            self.assertEqual(sy_fr.status_code, 200)
            self.assertEqual(sy_fr.json()["backend"], "disabled_text_only")
            self.assertIsNone(sy_fr.json()["audio_url"])
            self.assertEqual(sy_fr.json()["filename"], "")

            # GET /api/sessions/{sid} expose session_mode, tts_enabled, voice_input_enabled
            sess_resp = c.get(f"/api/sessions/{sid}")
            self.assertEqual(sess_resp.status_code, 200)
            sdata = sess_resp.json()
            self.assertEqual(sdata["session_mode"], "text_only_fr")
            self.assertFalse(sdata["tts_enabled"])
            self.assertFalse(sdata["voice_input_enabled"])

            # 3) Tour suivi multi-tour en français (toujours sans NLLB ni TTS)
            r3 = c.post(
                "/api/respond",
                json={"text": "Et quelle est la capitale du Gabon ?", "session_id": sid, "consent_save_chat": False},
            )
            self.assertEqual(r3.status_code, 200)
            d3 = r3.json()
            self.assertEqual(d3["session_mode"], "text_only_fr")
            self.assertEqual(d3["response_lang"], "fr")
            self.assertGreaterEqual(d3["history_turns_used"], 1)
            self.assertFalse(d3["tts_enabled"])
            self.assertFalse(d3["voice_input_enabled"])
            self.assertEqual(d3["final_ln_text"], "")

            # 4) Retour explicite en Lingala -> lingala_voice, tts_enabled=True, voice_input_enabled=True
            r4 = c.post(
                "/api/respond",
                json={"text": "retour en lingala", "session_id": sid, "consent_save_chat": False},
            )
            self.assertEqual(r4.status_code, 200)
            d4 = r4.json()
            self.assertEqual(d4["session_mode"], "lingala_voice")
            self.assertEqual(d4["response_lang"], "ln")
            self.assertTrue(d4["tts_enabled"])
            self.assertTrue(d4["voice_input_enabled"])
            self.assertTrue(d4["final_ln_text"])

            # 5) Cas méta-requête ("tu parles français ?") + "Oui" -> confirmation sans appel LLM
            r_meta = c.post("/api/respond", json={"text": "tu parles français ?"})
            self.assertEqual(r_meta.status_code, 200)
            sid_meta = r_meta.json()["session_id"]
            self.assertEqual(r_meta.json()["session_mode"], "awaiting_lang_confirm")
            r_meta_yes = c.post("/api/respond", json={"text": "Oui", "session_id": sid_meta})
            self.assertEqual(r_meta_yes.status_code, 200)
            self.assertEqual(r_meta_yes.json()["session_mode"], "text_only_fr")
            self.assertEqual(r_meta_yes.json()["qa_route"], "lang_switch_confirmed")
            self.assertEqual(r_meta_yes.json()["stages"], [])

            # 6) Cas EN + "Non" -> retour immédiat en lingala_voice
            r_en = c.post("/api/respond", json={"text": "you speak english then ?"})
            self.assertEqual(r_en.status_code, 200)
            sid_en = r_en.json()["session_id"]
            self.assertEqual(r_en.json()["session_mode"], "awaiting_lang_confirm")
            self.assertEqual(r_en.json()["confirmation_prompt"]["target_lang"], "en")
            r_en_no = c.post("/api/respond", json={"text": "No", "session_id": sid_en})
            self.assertEqual(r_en_no.status_code, 200)
            self.assertEqual(r_en_no.json()["session_mode"], "lingala_voice")
            self.assertEqual(r_en_no.json()["response_lang"], "ln")
            self.assertTrue(r_en_no.json()["tts_enabled"])

            # 7) Cas voix (input_source="voice") non-Lingala -> message bilingue neutre + 3 choix ; puis réponse directe en Lingala
            r_voice_fr = c.post(
                "/api/respond",
                json={"text": "Bonjour, comment ça va ?", "input_source": "voice"},
            )
            self.assertEqual(r_voice_fr.status_code, 200)
            d_vf = r_voice_fr.json()
            self.assertEqual(d_vf["session_mode"], "awaiting_lang_confirm")
            self.assertIn("vocaux", d_vf["display_answer_ln"].lower())
            self.assertEqual(d_vf["confirmation_prompt"]["target_lang"], "fr_en")
            # Utilisateur parle directement en Lingala au tour suivant -> reprise normale en lingala_voice
            r_voice_ln = c.post(
                "/api/respond",
                json={
                    "text": "Mbote, mwana azali na fie makasi",
                    "session_id": d_vf["session_id"],
                    "input_source": "voice",
                },
            )
            self.assertEqual(r_voice_ln.status_code, 200)
            d_vln = r_voice_ln.json()
            self.assertEqual(d_vln["session_mode"], "lingala_voice")
            self.assertEqual(d_vln["response_lang"], "ln")
            self.assertTrue(d_vln["tts_enabled"])
            self.assertTrue(d_vln["final_ln_text"])

            # 8) session_mode_override + Mode Privé (intranet_only=True) en text_only_fr : 0 Web, 0 disque
            r_priv_fr = c.post(
                "/api/respond",
                json={
                    "text": "Quelle est la météo aujourd'hui à Kinshasa ?",
                    "session_mode_override": "text_only_fr",
                    "intranet_only": True,
                    "consent_save_chat": True,
                },
            )
            self.assertEqual(r_priv_fr.status_code, 200)
            d_pf = r_priv_fr.json()
            self.assertEqual(d_pf["session_mode"], "text_only_fr")
            self.assertFalse(d_pf["persisted"])
            self.assertFalse(d_pf["tts_enabled"])
            for tc_call in d_pf["tool_calls"]:
                self.assertFalse(tc_call["tool"] == "web_search" and tc_call["ok"])

    def test_modal_on_persist_sync_hook_and_session_mode_persistence(self) -> None:
        import os as _os
        from unittest.mock import patch

        sync_calls: list[int] = []
        backup_mount = self.tmp_dir / "modal_vol_mount"
        db1 = self.tmp_dir / "m1" / "app.db"
        db2 = self.tmp_dir / "m2" / "app.db"
        sid = "modal_sess_123456"

        with patch.dict(_os.environ, {"PERSIST_SYNC_IMMEDIATE": "true"}, clear=False):
            app1 = create_app(
                config_path=ROOT / "configs" / "mock_dryrun.yaml",
                db_path=db1,
                audio_out_dir=self.tmp_dir / "audio_m1",
                warmup_on_start=False,
                persist_backup_dir=backup_mount,
                on_persist_sync=lambda: sync_calls.append(1),
            )
            with TestClient(app1) as tc1:
                r1 = tc1.post(
                    "/api/respond",
                    json={"text": "Hello, how are you?", "session_id": sid, "consent_save_chat": True},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["session_mode"], "awaiting_lang_confirm")
                r2 = tc1.post(
                    "/api/respond",
                    json={"text": "Yes", "session_id": sid, "consent_save_chat": True},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["session_mode"], "text_only_en")
            self.assertGreaterEqual(len(sync_calls), 2)

            # Redémarrage conteneur vierge : restaure session_mode="text_only_en" depuis backups/app.db
            app2 = create_app(
                config_path=ROOT / "configs" / "mock_dryrun.yaml",
                db_path=db2,
                audio_out_dir=self.tmp_dir / "audio_m2",
                warmup_on_start=False,
                persist_backup_dir=backup_mount,
            )
            with TestClient(app2) as tc2:
                sess = tc2.get(f"/api/sessions/{sid}")
                self.assertEqual(sess.status_code, 200)
                self.assertEqual(sess.json()["session_mode"], "text_only_en")
                self.assertFalse(sess.json()["tts_enabled"])
                self.assertFalse(sess.json()["voice_input_enabled"])
                sy_blocked = tc2.post("/api/synthesize", json={"text": "Hello", "session_id": sid})
                self.assertEqual(sy_blocked.status_code, 200)
                self.assertEqual(sy_blocked.json()["backend"], "disabled_text_only")

    def test_session_mutex_serializes_same_session_and_isolates_others(self) -> None:
        import concurrent.futures
        import time as _time
        from backend.service import PipelineService
        from pipeline.llm import LLMResult

        svc = PipelineService(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            audio_out_dir=self.tmp_dir / "audio_mutex",
        )
        sid = "mutex_sess_001"
        other_sid = "mutex_sess_002"
        call_order: list[str] = []

        orig_generate = svc.pipe.llm.generate

        def _slow_first_generate(user_prompt: str, system_prompt: str | None = None, history=None) -> LLMResult:
            if "question_one" in user_prompt:
                call_order.append("start_1")
                _time.sleep(0.15)
                call_order.append("end_1")
            elif "question_two" in user_prompt:
                call_order.append("start_2")
            elif "other_session" in user_prompt:
                call_order.append("other_ran")
            return orig_generate(user_prompt, system_prompt=system_prompt, history=history)

        svc.pipe.llm.generate = _slow_first_generate  # type: ignore[method-assign]

        def _run_req(text: str, target_sid: str, delay_s: float = 0.0) -> dict:
            if delay_s > 0:
                _time.sleep(delay_s)
            return svc.respond_text(
                text_ln=text,
                session_id=target_sid,
                session_mode_override="text_only_en" if target_sid == other_sid else None,
            )

        # Met d'abord sid en text_only_en pour éviter les étapes NLLB et isoler le verrou de session
        svc.respond_text("Init", session_id=sid, session_mode_override="text_only_en")

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(_run_req, "This is question_one", sid, 0.0)
            f2 = pool.submit(_run_req, "This is question_two", sid, 0.03)
            f_other = pool.submit(_run_req, "This is other_session", other_sid, 0.03)
            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)
            r_other = f_other.result(timeout=5.0)

        # Ordre strict sur le même session_id : turn 2 puis turn 3, jamais inversé
        self.assertEqual(r1["turn_index"], 2)
        self.assertEqual(r2["turn_index"], 3)
        self.assertEqual(r2["history_turns_used"], 2)
        self.assertLess(call_order.index("end_1"), call_order.index("start_2"))
        # L'autre session a pu s'exécuter pendant que sid était verrouillée (pas de blocage inter-sessions)
        self.assertEqual(r_other["turn_index"], 1)
        self.assertLess(call_order.index("other_ran"), call_order.index("end_1"))

    def test_mode_switch_history_isolation_and_asr_detected_language_handoff(self) -> None:
        from backend.service import PipelineService
        from pipeline.llm import LLMResult

        svc = PipelineService(
            config_path=ROOT / "configs" / "mock_dryrun.yaml",
            audio_out_dir=self.tmp_dir / "audio_iso",
        )
        recorded_histories: list[tuple[str, list | None]] = []

        def _spy_generate(user_prompt: str, system_prompt: str | None = None, history=None) -> LLMResult:
            recorded_histories.append((user_prompt, list(history) if history is not None else None))
            return LLMResult(text="Réponse de test claire.", latency_ms=1.0, backend="spy")

        svc.pipe.llm.generate = _spy_generate  # type: ignore[method-assign]
        sid = "iso_sess_123456"

        # 1. Tour vocal Lingala bruité initial
        r_ln = svc.respond_text(
            text_ln="Mbote ndeko, mwana azali na fie makasi",
            session_id=sid,
            input_source="voice",
        )
        self.assertEqual(r_ln["session_mode"], "lingala_voice")
        self.assertEqual(r_ln["turn_index"], 1)

        # 2. Tour vocal détecté en FR par Pass 2 ASR (phrase courte neutre -> asr_detected_language="fr")
        r_prompt = svc.respond_text(
            text_ln="Donald Trump ?",
            session_id=sid,
            input_source="voice",
            asr_detected_language="fr",
        )
        self.assertEqual(r_prompt["session_mode"], "awaiting_lang_confirm")
        self.assertEqual(r_prompt["response_lang"], "fr")
        self.assertEqual(r_prompt["detected_input_lang"], "fr")
        self.assertIsNotNone(r_prompt["confirmation_prompt"])
        self.assertEqual(r_prompt["confirmation_prompt"]["target_lang"], "fr_en")
        self.assertEqual(r_prompt["confirmation_prompt"]["alt_yes_label"], "Continue in English (text)")

        # 3. Confirmation "Français" après déclenchement vocal -> bascule propre SANS réexécuter la transcription ASR
        recorded_histories.clear()
        r_sw = svc.respond_text(text_ln="Français", session_id=sid)
        self.assertEqual(r_sw["session_mode"], "text_only_fr")
        self.assertEqual(r_sw["qa_route"], "lang_switch_confirmed")
        self.assertEqual(r_sw["stages"], [])
        self.assertEqual(recorded_histories, [])

        # 4. 1er vrai tour FR tapé : AUCUN ancien tour Lingala injecté dans history !
        r_fr1 = svc.respond_text(text_ln="Qui est Donald Trump ?", session_id=sid)
        self.assertEqual(r_fr1["session_mode"], "text_only_fr")
        self.assertEqual(r_fr1["input_text"], "Qui est Donald Trump ?")
        self.assertEqual(r_fr1["history_turns_used"], 0)
        self.assertTrue(recorded_histories)
        self.assertIsNone(recorded_histories[0][1])

        # 5. 2e tour consécutif en FR -> vrai multi-tour FR conservé (1 tour FR, 0 tour Lingala)
        recorded_histories.clear()
        r_fr2 = svc.respond_text(text_ln="Et quel est son âge ?", session_id=sid)
        self.assertEqual(r_fr2["session_mode"], "text_only_fr")
        self.assertEqual(r_fr2["history_turns_used"], 1)
        self.assertTrue(recorded_histories)
        hist_passed = recorded_histories[0][1]
        self.assertIsNotNone(hist_passed)
        assert hist_passed is not None
        self.assertEqual(len(hist_passed), 2)  # 1 user + 1 assistant du tour FR1 uniquement
        self.assertIn("Donald Trump", hist_passed[0]["content"])
        self.assertNotIn("Mbote", " ".join(m["content"] for m in hist_passed))

        # 6. Même isolation d'historique lorsque la bascule est déclenchée au clavier (réponse immédiate à pending_question)
        sid_kb = "iso_kb_sess_654"
        svc.respond_text(text_ln="Mbote ndeko, mwana azali na fie makasi", session_id=sid_kb, input_source="voice")
        r_kb_prompt = svc.respond_text(text_ln="Qui est Donald Trump ?", session_id=sid_kb, input_source="text")
        self.assertEqual(r_kb_prompt["confirmation_prompt"]["target_lang"], "fr")
        self.assertNotIn("alt_yes_label", r_kb_prompt["confirmation_prompt"])
        recorded_histories.clear()
        r_kb_yes = svc.respond_text(text_ln="Oui", session_id=sid_kb, input_source="text")
        self.assertEqual(r_kb_yes["session_mode"], "text_only_fr")
        self.assertEqual(r_kb_yes["input_text"], "Qui est Donald Trump ?")
        self.assertEqual(r_kb_yes["history_turns_used"], 0)
        self.assertIsNone(recorded_histories[0][1])

    def test_natural_lang_confirm_wording_three_cases_and_transitions(self) -> None:
        with self.client as c:
            # Cas 2 (FR écrit direct) : ne commence PAS par "Oui," et n'inclut pas "Répondez **Oui**"
            r_direct_fr = c.post("/api/respond", json={"text": "qui est donald trump"})
            self.assertEqual(r_direct_fr.status_code, 200)
            d_df = r_direct_fr.json()
            self.assertEqual(d_df["session_mode"], "awaiting_lang_confirm")
            self.assertFalse(d_df["display_answer_ln"].startswith("Oui,"))
            self.assertTrue(d_df["display_answer_ln"].startswith("Je vois que vous m'écrivez en français."))
            self.assertNotIn("Répondez **Oui**", d_df["display_answer_ln"])
            self.assertEqual(d_df["confirmation_prompt"]["yes_label"], "Continuer en français (écrit)")
            self.assertEqual(d_df["confirmation_prompt"]["no_label"], "Rester en vocal Lingala")
            self.assertEqual(d_df["confirmation_prompt"]["yes_value"], "Oui")
            self.assertEqual(d_df["confirmation_prompt"]["no_value"], "Non")

            # Cas 1 (FR méta-question explicite) : commence bien par "Oui,"
            r_meta_fr = c.post("/api/respond", json={"text": "tu parles français ?"})
            self.assertEqual(r_meta_fr.status_code, 200)
            d_mf = r_meta_fr.json()
            self.assertTrue(d_mf["display_answer_ln"].startswith("Oui,"))
            self.assertIn("nous pouvons continuer cette discussion en français à l'écrit", d_mf["display_answer_ln"])
            self.assertNotIn("Répondez **Oui**", d_mf["display_answer_ln"])
            # Confirmation "Oui" sans pending_question -> message fluide FR
            r_meta_fr_yes = c.post("/api/respond", json={"text": "Oui", "session_id": d_mf["session_id"]})
            self.assertEqual(r_meta_fr_yes.status_code, 200)
            self.assertEqual(
                r_meta_fr_yes.json()["display_answer_ln"],
                "C'est noté, nous continuons en français à l'écrit (sans audio). Quelle est votre question ?",
            )
            # Retour en Lingala -> message fluide LN
            r_back_ln = c.post("/api/respond", json={"text": "retour en lingala", "session_id": d_mf["session_id"]})
            self.assertEqual(r_back_ln.status_code, 200)
            self.assertEqual(
                r_back_ln.json()["display_answer_ln"],
                "Malamu ! Tozongi na mode ya mongongo na Lingala. Okoki koloba to kokoma motuna na yo.",
            )

            # Cas 3 (vocal non-Lingala au micro) -> formulation bilingue neutre FR/EN + 3 choix
            r_voice_fr = c.post("/api/respond", json={"text": "Bonjour, comment ça va ?", "input_source": "voice"})
            self.assertEqual(r_voice_fr.status_code, 200)
            d_vf = r_voice_fr.json()
            self.assertFalse(d_vf["display_answer_ln"].startswith("Oui,"))
            self.assertTrue(
                d_vf["display_answer_ln"].startswith("Je perçois que vous parlez en français ou en anglais.")
            )
            self.assertIn("I noticed you spoke in English or French.", d_vf["display_answer_ln"])
            self.assertNotIn("Répondez **Oui**", d_vf["display_answer_ln"])
            self.assertEqual(d_vf["confirmation_prompt"]["target_lang"], "fr_en")
            self.assertEqual(d_vf["confirmation_prompt"]["yes_value"], "Français")
            self.assertEqual(d_vf["confirmation_prompt"]["alt_yes_label"], "Continue in English (text)")
            self.assertEqual(d_vf["confirmation_prompt"]["alt_yes_value"], "English")
            self.assertEqual(d_vf["confirmation_prompt"]["no_value"], "Non")
            # Refus "Non" -> message fluide LN
            r_no_fr = c.post("/api/respond", json={"text": "Non", "session_id": d_vf["session_id"]})
            self.assertEqual(r_no_fr.status_code, 200)
            self.assertEqual(
                r_no_fr.json()["display_answer_ln"],
                "Malamu ! Tozali kokoba na mongongo na Lingala. Motuna nini ozali na yango?",
            )

            # Cas 2 (EN écrit direct) : ne commence PAS par "Yes,"
            r_direct_en = c.post("/api/respond", json={"text": "who is donald trump"})
            self.assertEqual(r_direct_en.status_code, 200)
            d_de = r_direct_en.json()
            self.assertFalse(d_de["display_answer_ln"].startswith("Yes,"))
            self.assertTrue(d_de["display_answer_ln"].startswith("I notice you're writing to me in English."))
            self.assertNotIn("Reply **Yes**", d_de["display_answer_ln"])
            self.assertEqual(d_de["confirmation_prompt"]["yes_label"], "Continue in English (text)")
            self.assertEqual(d_de["confirmation_prompt"]["no_label"], "Stay in Lingala voice")
            self.assertEqual(d_de["confirmation_prompt"]["yes_value"], "Yes")
            self.assertEqual(d_de["confirmation_prompt"]["no_value"], "No")
            self.assertNotIn("alt_yes_label", d_de["confirmation_prompt"])

            # Cas 1 (EN méta-question explicite) : commence bien par "Yes,"
            r_meta_en = c.post("/api/respond", json={"text": "you speak english?"})
            self.assertEqual(r_meta_en.status_code, 200)
            d_me = r_meta_en.json()
            self.assertTrue(d_me["display_answer_ln"].startswith("Yes,"))
            self.assertIn("continue this chat in English text-only", d_me["display_answer_ln"])
            r_meta_en_yes = c.post("/api/respond", json={"text": "Yes", "session_id": d_me["session_id"]})
            self.assertEqual(r_meta_en_yes.status_code, 200)
            self.assertEqual(
                r_meta_en_yes.json()["display_answer_ln"],
                "Got it, let's continue in English text-only (no audio). What is your question?",
            )

            # Cas 3 (EN vocal au micro) -> même formulation bilingue neutre (ne parie jamais FR vs EN)
            r_voice_en = c.post("/api/respond", json={"text": "Hello, how are you?", "input_source": "voice"})
            self.assertEqual(r_voice_en.status_code, 200)
            d_ve = r_voice_en.json()
            self.assertTrue(
                d_ve["display_answer_ln"].startswith("Je perçois que vous parlez en français ou en anglais.")
            )
            self.assertIn("I noticed you spoke in English or French.", d_ve["display_answer_ln"])
            self.assertEqual(d_ve["confirmation_prompt"]["target_lang"], "fr_en")

    def test_text_only_fr_never_contaminates_session_pivot_lang_and_voice_3choice_flow(self) -> None:
        import sqlite3

        with self.client as c:
            # 1) Vérifie que text_only_fr ne contamine JAMAIS chat_sessions.pivot_lang (reste "eng_Latn")
            sid = "pivot_guard_1234"
            r_ln1 = c.post(
                "/api/respond",
                json={"text": "Mbote ndeko", "session_id": sid, "consent_save_chat": True},
            )
            self.assertEqual(r_ln1.status_code, 200)
            self.assertEqual(r_ln1.json()["pivot_lang"], "eng_Latn")

            # Passe en text_only_fr au clavier (réponse immédiate à pending_question)
            r_fr_ask = c.post(
                "/api/respond",
                json={
                    "text": "Quelle est la capitale de la RDC ?",
                    "session_id": sid,
                    "consent_save_chat": True,
                },
            )
            self.assertEqual(r_fr_ask.status_code, 200)
            self.assertEqual(r_fr_ask.json()["session_mode"], "awaiting_lang_confirm")
            self.assertEqual(r_fr_ask.json()["confirmation_prompt"]["target_lang"], "fr")

            r_fr_go = c.post(
                "/api/respond",
                json={"text": "Oui", "session_id": sid, "consent_save_chat": True},
            )
            self.assertEqual(r_fr_go.status_code, 200)
            d_fr = r_fr_go.json()
            self.assertEqual(d_fr["session_mode"], "text_only_fr")
            self.assertEqual(d_fr["response_lang"], "fr")
            self.assertEqual(d_fr["input_text"], "Quelle est la capitale de la RDC ?")
            # CRUCIAL : pivot_lang de la réponse API & session reste "eng_Latn" !
            self.assertEqual(d_fr["pivot_lang"], "eng_Latn")

            sess = c.get(f"/api/sessions/{sid}").json()
            self.assertEqual(sess["pivot_lang"], "eng_Latn")

            # Vérifie directement la colonne SQLite chat_sessions.pivot_lang
            conn = sqlite3.connect(str(self.tmp_dir / "app.db"))
            db_pivot = conn.execute(
                "SELECT pivot_lang, session_mode FROM chat_sessions WHERE session_id = ?",
                (sid,),
            ).fetchone()
            conn.close()
            self.assertEqual(db_pivot, ("eng_Latn", "text_only_fr"))

            # Retour en Lingala : la traduction suivante utilise bien eng_Latn (jamais fra_Latn)
            c.post("/api/respond", json={"text": "retour en lingala", "session_id": sid, "consent_save_chat": True})
            r_ln2 = c.post(
                "/api/respond",
                json={"text": "capitale na rdc ezali nini.", "session_id": sid, "consent_save_chat": True},
            )
            self.assertEqual(r_ln2.status_code, 200)
            self.assertEqual(r_ln2.json()["session_mode"], "lingala_voice")
            self.assertEqual(r_ln2.json()["pivot_lang"], "eng_Latn")

            # 2) Flux vocal non-Lingala 3 choix : cliquer "English" alors que l'ASR avait transcrit en FR ("qui est donald trump.")
            v_en = c.post(
                "/api/respond",
                json={
                    "text": "qui est donald trump.",
                    "input_source": "voice",
                    "asr_detected_language": "fr",
                },
            )
            self.assertEqual(v_en.status_code, 200)
            d_ven = v_en.json()
            self.assertEqual(d_ven["session_mode"], "awaiting_lang_confirm")
            cp = d_ven["confirmation_prompt"]
            self.assertEqual(cp["target_lang"], "fr_en")
            self.assertEqual(cp["yes_label"], "Continuer en français (écrit)")
            self.assertEqual(cp["yes_value"], "Français")
            self.assertEqual(cp["alt_yes_label"], "Continue in English (text)")
            self.assertEqual(cp["alt_yes_value"], "English")
            self.assertEqual(cp["no_label"], "Rester en vocal Lingala")
            self.assertEqual(cp["no_value"], "Non")

            # Clic sur "English" -> bascule text_only_en SANS réexécuter "qui est donald trump."
            v_en_pick = c.post(
                "/api/respond",
                json={"text": "English", "session_id": d_ven["session_id"]},
            )
            self.assertEqual(v_en_pick.status_code, 200)
            d_pick_en = v_en_pick.json()
            self.assertEqual(d_pick_en["session_mode"], "text_only_en")
            self.assertEqual(d_pick_en["response_lang"], "en")
            self.assertEqual(d_pick_en["qa_route"], "lang_switch_confirmed")
            self.assertEqual(d_pick_en["stages"], [])
            self.assertEqual(d_pick_en["pivot_lang"], "eng_Latn")
            self.assertIn("What is your question?", d_pick_en["display_answer_ln"])

            # 3) Flux vocal non-Lingala 3 choix : cliquer "Français" -> bascule text_only_fr
            v_fr = c.post(
                "/api/respond",
                json={"text": "who is donald trump", "input_source": "voice", "asr_detected_language": "en"},
            )
            self.assertEqual(v_fr.status_code, 200)
            v_fr_pick = c.post(
                "/api/respond",
                json={"text": "Français", "session_id": v_fr.json()["session_id"]},
            )
            self.assertEqual(v_fr_pick.status_code, 200)
            d_pick_fr = v_fr_pick.json()
            self.assertEqual(d_pick_fr["session_mode"], "text_only_fr")
            self.assertEqual(d_pick_fr["response_lang"], "fr")
            self.assertEqual(d_pick_fr["qa_route"], "lang_switch_confirmed")
            self.assertEqual(d_pick_fr["stages"], [])
            self.assertEqual(d_pick_fr["pivot_lang"], "eng_Latn")
            self.assertIn("Quelle est votre question ?", d_pick_fr["display_answer_ln"])

            # 4) Flux vocal non-Lingala 3 choix : cliquer "Non" -> retour immédiat en lingala_voice
            v_no = c.post(
                "/api/respond",
                json={"text": "Bonjour test", "input_source": "voice"},
            )
            v_no_pick = c.post(
                "/api/respond",
                json={"text": "Non", "session_id": v_no.json()["session_id"]},
            )
            self.assertEqual(v_no_pick.status_code, 200)
            self.assertEqual(v_no_pick.json()["session_mode"], "lingala_voice")
            self.assertEqual(v_no_pick.json()["response_lang"], "ln")
            self.assertTrue(v_no_pick.json()["tts_enabled"])

            # 5) Variantes textuelles ("oui, français", "yes, english") depuis awaiting_lang_confirm vocal
            for voice_in, reply_txt, expected_mode in (
                ("Bonjour", "oui, français", "text_only_fr"),
                ("Bonjour", "french", "text_only_fr"),
                ("Hello there", "yes, english", "text_only_en"),
                ("Hello there", "anglais", "text_only_en"),
            ):
                vp = c.post("/api/respond", json={"text": voice_in, "input_source": "voice"}).json()
                vr = c.post("/api/respond", json={"text": reply_txt, "session_id": vp["session_id"]}).json()
                self.assertEqual(vr["session_mode"], expected_mode, msg=f"{voice_in} -> {reply_txt}")
                self.assertEqual(vr["qa_route"], "lang_switch_confirmed", msg=f"{voice_in} -> {reply_txt}")


if __name__ == "__main__":
    unittest.main()
