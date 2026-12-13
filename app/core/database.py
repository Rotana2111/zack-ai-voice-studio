"""SQLite persistence layer for projects, voice library, history, sessions, and pronunciation."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from app.core.models import Project, VoiceProfile, VoiceSettings, utc_now_iso


class DatabaseManager:
    """Thread-safe SQLite storage for ZACK AI VOICE STUDIO with deterministic connection cleanup."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection, commit/rollback, and ALWAYS close it (prevents WinError 32)."""
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    root_path TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    default_engine TEXT DEFAULT 'voxcpm2',
                    default_language TEXT DEFAULT 'English',
                    default_voice_id TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS voice_profiles (
                    voice_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    engine_id TEXT NOT NULL,
                    model_version TEXT DEFAULT '',
                    language TEXT DEFAULT 'English',
                    accent TEXT DEFAULT '',
                    gender_presentation TEXT DEFAULT '',
                    category TEXT DEFAULT 'General',
                    reference_audio_path TEXT DEFAULT '',
                    reference_transcript TEXT DEFAULT '',
                    thumbnail_path TEXT DEFAULT '',
                    voice_prompt TEXT DEFAULT '',
                    settings_json TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    consent_confirmed INTEGER NOT NULL DEFAULT 0,
                    consent_note TEXT DEFAULT '',
                    consent_timestamp TEXT DEFAULT '',
                    is_favorite INTEGER NOT NULL DEFAULT 0,
                    is_designed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS generation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT DEFAULT '',
                    engine_id TEXT NOT NULL,
                    model_version TEXT DEFAULT '',
                    voice_id TEXT DEFAULT '',
                    voice_name TEXT DEFAULT '',
                    language TEXT DEFAULT 'English',
                    text_preview TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    duration_sec REAL DEFAULT 0.0,
                    sample_rate INTEGER DEFAULT 48000,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pronunciation_dictionary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    language TEXT NOT NULL,
                    term TEXT NOT NULL,
                    replacement TEXT NOT NULL,
                    case_sensitive INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(language, term)
                );

                CREATE TABLE IF NOT EXISTS project_recovery (
                    project_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for existing DBs missing newer columns
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(voice_profiles)").fetchall()
            }
            if "category" not in existing_cols:
                conn.execute("ALTER TABLE voice_profiles ADD COLUMN category TEXT DEFAULT 'General'")
            if "reference_transcript" not in existing_cols:
                conn.execute("ALTER TABLE voice_profiles ADD COLUMN reference_transcript TEXT DEFAULT ''")

    # --- Projects ---

    def upsert_project(self, project: Project) -> None:
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, root_path, description,
                    default_engine, default_language, default_voice_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name = excluded.name,
                    root_path = excluded.root_path,
                    description = excluded.description,
                    default_engine = excluded.default_engine,
                    default_language = excluded.default_language,
                    default_voice_id = excluded.default_voice_id,
                    updated_at = excluded.updated_at
                """,
                (
                    project.project_id,
                    project.name,
                    project.root_path,
                    project.description,
                    project.default_engine,
                    project.default_language,
                    project.default_voice_id,
                    project.created_at,
                    project.updated_at,
                ),
            )

    def list_projects(self) -> List[Project]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [Project(**dict(r)) for r in rows]

    def get_project(self, project_id: str) -> Optional[Project]:
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
        return Project(**dict(row)) if row else None

    def delete_project(self, project_id: str) -> None:
        with self._session() as conn:
            conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM project_recovery WHERE project_id = ?", (project_id,))

    # --- Project Recovery ---

    def save_recovery_state(self, project_id: str, state: Dict[str, Any]) -> None:
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO project_recovery (project_id, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (project_id, json.dumps(state, ensure_ascii=False), utc_now_iso()),
            )

    def load_recovery_state(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self._session() as conn:
            row = conn.execute(
                "SELECT state_json FROM project_recovery WHERE project_id = ?", (project_id,)
            ).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["state_json"])
        except Exception:
            return None

    # --- Voice Profiles ---

    def upsert_voice_profile(self, voice: VoiceProfile) -> None:
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO voice_profiles (
                    voice_id, name, description, engine_id, model_version,
                    language, accent, gender_presentation, category,
                    reference_audio_path, reference_transcript,
                    thumbnail_path, voice_prompt, settings_json, tags_json,
                    consent_confirmed, consent_note, consent_timestamp,
                    is_favorite, is_designed, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(voice_id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    engine_id = excluded.engine_id,
                    model_version = excluded.model_version,
                    language = excluded.language,
                    accent = excluded.accent,
                    gender_presentation = excluded.gender_presentation,
                    category = excluded.category,
                    reference_audio_path = excluded.reference_audio_path,
                    reference_transcript = excluded.reference_transcript,
                    thumbnail_path = excluded.thumbnail_path,
                    voice_prompt = excluded.voice_prompt,
                    settings_json = excluded.settings_json,
                    tags_json = excluded.tags_json,
                    consent_confirmed = excluded.consent_confirmed,
                    consent_note = excluded.consent_note,
                    consent_timestamp = excluded.consent_timestamp,
                    is_favorite = excluded.is_favorite,
                    is_designed = excluded.is_designed,
                    updated_at = excluded.updated_at
                """,
                (
                    voice.voice_id,
                    voice.name,
                    voice.description,
                    voice.engine_id,
                    voice.model_version,
                    voice.language,
                    voice.accent,
                    voice.gender_presentation,
                    voice.category,
                    voice.reference_audio_path,
                    voice.reference_transcript,
                    voice.thumbnail_path,
                    voice.voice_prompt,
                    json.dumps(voice.settings.to_dict()),
                    json.dumps(voice.tags),
                    1 if voice.consent_confirmed else 0,
                    voice.consent_note,
                    voice.consent_timestamp,
                    1 if voice.is_favorite else 0,
                    1 if voice.is_designed else 0,
                    voice.created_at,
                    voice.updated_at,
                ),
            )

    @staticmethod
    def _row_to_voice(row: sqlite3.Row) -> VoiceProfile:
        d = dict(row)
        settings = VoiceSettings.from_dict(json.loads(d.pop("settings_json") or "{}"))
        tags = json.loads(d.pop("tags_json") or "[]")
        d["consent_confirmed"] = bool(d["consent_confirmed"])
        d["is_favorite"] = bool(d["is_favorite"])
        d["is_designed"] = bool(d["is_designed"])
        valid = {k: v for k, v in d.items() if k in VoiceProfile.__dataclass_fields__}
        return VoiceProfile(settings=settings, tags=tags, **valid)

    def list_voice_profiles(
        self, search: str = "", engine_id: str = "", category: str = ""
    ) -> List[VoiceProfile]:
        query = "SELECT * FROM voice_profiles WHERE 1=1"
        params: List[Any] = []
        if engine_id:
            query += " AND engine_id = ?"
            params.append(engine_id)
        if category and category != "All":
            query += " AND category = ?"
            params.append(category)
        if search:
            query += " AND (name LIKE ? OR description LIKE ? OR tags_json LIKE ? OR language LIKE ?)"
            pat = f"%{search}%"
            params.extend([pat, pat, pat, pat])
        query += " ORDER BY is_favorite DESC, updated_at DESC"
        with self._session() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_voice(r) for r in rows]

    def get_voice_profile(self, voice_id: str) -> Optional[VoiceProfile]:
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM voice_profiles WHERE voice_id = ?", (voice_id,)
            ).fetchone()
        return self._row_to_voice(row) if row else None

    def delete_voice_profile(self, voice_id: str) -> None:
        with self._session() as conn:
            conn.execute("DELETE FROM voice_profiles WHERE voice_id = ?", (voice_id,))

    # --- Generation History ---

    def add_history(
        self,
        *,
        project_id: str,
        engine_id: str,
        model_version: str,
        voice_id: str,
        voice_name: str,
        language: str,
        text_preview: str,
        audio_path: str,
        duration_sec: float,
        sample_rate: int,
        status: str,
    ) -> None:
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO generation_history (
                    project_id, engine_id, model_version, voice_id, voice_name,
                    language, text_preview, audio_path, duration_sec, sample_rate,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    engine_id,
                    model_version,
                    voice_id,
                    voice_name,
                    language,
                    text_preview[:250],
                    audio_path,
                    duration_sec,
                    sample_rate,
                    status,
                    utc_now_iso(),
                ),
            )

    def list_history(self, limit: int = 100, project_id: str = "") -> List[Dict[str, Any]]:
        with self._session() as conn:
            if project_id:
                rows = conn.execute(
                    "SELECT * FROM generation_history WHERE project_id = ? ORDER BY id DESC LIMIT ?",
                    (project_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM generation_history ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_history_entry(self, entry_id: int) -> None:
        with self._session() as conn:
            conn.execute("DELETE FROM generation_history WHERE id = ?", (entry_id,))

    def get_stats(self) -> Dict[str, Any]:
        with self._session() as conn:
            total_gen = conn.execute(
                "SELECT COUNT(*) FROM generation_history WHERE status = 'Completed'"
            ).fetchone()[0]
            total_dur = conn.execute(
                "SELECT COALESCE(SUM(duration_sec), 0.0) FROM generation_history WHERE status = 'Completed'"
            ).fetchone()[0]
            total_voices = conn.execute("SELECT COUNT(*) FROM voice_profiles").fetchone()[0]
            total_projects = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        return {
            "total_generated": int(total_gen),
            "total_duration_sec": float(total_dur),
            "saved_voices": int(total_voices),
            "total_projects": int(total_projects),
        }

    # --- Pronunciation Dictionary ---

    def upsert_pronunciation(
        self, language: str, term: str, replacement: str, case_sensitive: bool = False
    ) -> None:
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO pronunciation_dictionary (language, term, replacement, case_sensitive)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(language, term) DO UPDATE SET
                    replacement = excluded.replacement,
                    case_sensitive = excluded.case_sensitive
                """,
                (language, term, replacement, 1 if case_sensitive else 0),
            )

    def list_pronunciations(self, language: str = "") -> List[Dict[str, Any]]:
        with self._session() as conn:
            if language:
                rows = conn.execute(
                    "SELECT * FROM pronunciation_dictionary WHERE language = ? OR language = 'All' ORDER BY term",
                    (language,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM pronunciation_dictionary ORDER BY language, term"
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_pronunciation(self, entry_id: int) -> None:
        with self._session() as conn:
            conn.execute("DELETE FROM pronunciation_dictionary WHERE id = ?", (entry_id,))
