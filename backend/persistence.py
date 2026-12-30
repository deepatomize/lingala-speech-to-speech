from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


def _is_valid_sqlite_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 100:
        return False
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3.0)
        try:
            row = conn.execute("PRAGMA quick_check").fetchone()
            return bool(row and str(row[0]).lower() == "ok")
        finally:
            conn.close()
    except Exception:
        return False


class StorageSyncManager:
    """
    Synchronisation sûre de SQLite WAL + contributions audio opt-in vers un dossier persistant
    (ex. volume Google Cloud Storage FUSE `/mnt/storage` sur Cloud Run scale-to-zero).

    - SQLite reste toujours ouvert sur le disque local rapide (jamais en WAL directement sur FUSE).
    - Les sauvegardes utilisent l'API officielle `sqlite3.Connection.backup()` (cohérente sous charge).
    - Les fichiers `.wav` opt-in sont copiés en arrière-plan sans jamais bloquer l'ASR.
    """

    def __init__(
        self,
        db_path: str | Path,
        backup_dir: str | Path,
        sync_interval_s: float = 20.0,
        immediate_sync: bool = False,
        on_sync: Callable[[], None] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.backup_dir = Path(backup_dir)
        self.db_backup_dir = self.backup_dir / "backups"
        self.db_backup_path = self.db_backup_dir / "app.db"
        self.audio_backup_dir = self.backup_dir / "contributions" / "audio"
        self.tts_backup_dir = self.backup_dir / "outputs" / "api"
        self.sync_interval_s = max(0.5, float(sync_interval_s))
        self.immediate_sync = bool(immediate_sync)
        self.on_sync = on_sync

        self._sync_lock = threading.Lock()
        self._dirty_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._has_synced_once = False

    def _notify_sync(self) -> None:
        if self.on_sync is None:
            return
        try:
            self.on_sync()
        except Exception:
            logger.exception("Erreur lors du callback on_sync du stockage persistant.")

    def restore_if_present(self) -> bool:
        """Restaure `backups/app.db` vers le disque local avant ouverture d'AppStore si absent en local."""
        try:
            local_exists = self.db_path.is_file() and self.db_path.stat().st_size > 0
            if local_exists:
                return False
            if not _is_valid_sqlite_file(self.db_backup_path):
                return False

            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            for suffix in ("-wal", "-shm"):
                stale = Path(f"{self.db_path}{suffix}")
                stale.unlink(missing_ok=True)

            shutil.copyfile(self.db_backup_path, self.db_path)
            logger.info("Base SQLite restaurée depuis le stockage persistant (%s).", self.db_backup_path.name)
            return True
        except Exception:
            logger.exception("Échec de restauration SQLite depuis le stockage persistant (démarrage à vide).")
            return False

    def sync_db_now(self) -> bool:
        """Crée un snapshot cohérent via sqlite3.backup() puis le copie dans `backups/app.db`."""
        with self._sync_lock:
            if not self.db_path.is_file() or self.db_path.stat().st_size == 0:
                return False

            tmp_local_path: Path | None = None
            try:
                self.db_backup_dir.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=".app_snap_", suffix=".db", dir=str(self.db_path.parent))
                os.close(fd)
                tmp_local_path = Path(tmp_name)

                src_conn = sqlite3.connect(str(self.db_path), timeout=5.0)
                dst_conn = sqlite3.connect(str(tmp_local_path), timeout=5.0)
                try:
                    src_conn.backup(dst_conn)
                finally:
                    dst_conn.close()
                    src_conn.close()

                remote_tmp = self.db_backup_dir / "app.db.tmp"
                shutil.copyfile(tmp_local_path, remote_tmp)
                try:
                    os.replace(remote_tmp, self.db_backup_path)
                except OSError:
                    # Fallback sûr si FUSE n'autorise pas rename atomique par-dessus un fichier existant
                    shutil.copyfile(tmp_local_path, self.db_backup_path)
                    remote_tmp.unlink(missing_ok=True)

                self._has_synced_once = True
                self._notify_sync()
                return True
            except Exception:
                logger.exception("Erreur lors de la sauvegarde SQLite vers le stockage persistant.")
                return False
            finally:
                if tmp_local_path is not None:
                    tmp_local_path.unlink(missing_ok=True)

    def mark_dirty(self) -> None:
        if self.immediate_sync:
            self.sync_db_now()
            return
        self._dirty_event.set()

    def mirror_audio_file(self, local_path: str | Path, filename: str, blocking: bool = False) -> None:
        src = Path(local_path)
        safe_name = Path(filename).name
        if not src.is_file() or not safe_name:
            return

        def _copy() -> None:
            try:
                self.audio_backup_dir.mkdir(parents=True, exist_ok=True)
                dst = self.audio_backup_dir / safe_name
                shutil.copyfile(src, dst)
                self._notify_sync()
            except Exception:
                logger.exception("Erreur lors de la copie de l'audio opt-in vers le stockage persistant.")

        if blocking or self.immediate_sync:
            _copy()
        else:
            t = threading.Thread(target=_copy, name="da-audio-sync", daemon=True)
            t.start()

    def mirror_tts_file(self, local_path: str | Path, filename: str, keep: int = 80, blocking: bool = False) -> None:
        """Recopie le WAV TTS généré vers le stockage persistant pour survivre aux redémarrages Cloud Run."""
        src = Path(local_path)
        safe_name = Path(filename).name
        if not src.is_file() or not safe_name:
            return

        def _copy() -> None:
            try:
                self.tts_backup_dir.mkdir(parents=True, exist_ok=True)
                dst = self.tts_backup_dir / safe_name
                shutil.copyfile(src, dst)
                # Garde au maximum les `keep` derniers WAV TTS sur le stockage persistant (~12 Mo max)
                wavs = sorted(self.tts_backup_dir.glob("ln_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
                for old in wavs[keep:]:
                    old.unlink(missing_ok=True)
                self._notify_sync()
            except Exception:
                logger.exception("Erreur lors de la copie du WAV TTS vers le stockage persistant.")

        if blocking or self.immediate_sync:
            _copy()
        else:
            t = threading.Thread(target=_copy, name="da-tts-sync", daemon=True)
            t.start()

    def resolve_tts_backup(self, filename: str) -> Path | None:
        safe_name = Path(filename).name
        if not safe_name:
            return None
        candidate = (self.tts_backup_dir / safe_name).resolve()
        try:
            if candidate.parent == self.tts_backup_dir.resolve() and candidate.is_file():
                return candidate
        except OSError:
            return None
        return None

    def start(self) -> None:
        if self.immediate_sync:
            # En mode synchrone (Cloud Run facturation à la requête / CPU throttlé hors requête),
            # chaque écriture flushe immédiatement sans dépendre d'un thread en arrière-plan.
            return
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_loop, name="da-sqlite-sync", daemon=True)
        self._worker.start()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            triggered = self._dirty_event.wait(timeout=self.sync_interval_s)
            if self._stop_event.is_set():
                break
            if triggered:
                # Regroupe les écritures rapprochées avant un snapshot propre
                self._stop_event.wait(timeout=min(2.0, self.sync_interval_s))
                if self._stop_event.is_set():
                    break
                self._dirty_event.clear()
                self.sync_db_now()

    def close(self) -> None:
        self._stop_event.set()
        self._dirty_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=5.0)
        # Flush synchrone final avant arrêt du conteneur (Cloud Run scale-to-zero SIGTERM)
        if self._dirty_event.is_set() or not self._has_synced_once:
            self._dirty_event.clear()
            self.sync_db_now()
