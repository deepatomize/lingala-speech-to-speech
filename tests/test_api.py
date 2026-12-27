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


if __name__ == "__main__":
    unittest.main()
