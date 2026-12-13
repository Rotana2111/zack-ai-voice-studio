"""Project and workspace file management with Save/Save As, Open Folder, and Auto-Recovery."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import AppSettings
from app.core.database import DatabaseManager
from app.core.models import Project, utc_now_iso


PROJECT_SUBDIRS = (
    "source_text",
    "reference_audio",
    "generated_audio",
    "transcripts",
    "translations",
    "subtitles",
    "exports",
    "previews",
    "logs",
)


def _safe_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name.strip())
    return cleaned or f"Project_{uuid.uuid4().hex[:6]}"


class ProjectService:
    """Manages ZACK AI VOICE STUDIO projects, workspace trees, Save/Save As, and automatic recovery."""

    def __init__(self, settings: AppSettings, db: DatabaseManager) -> None:
        self.settings = settings
        self.db = db
        Path(settings.project_dir).mkdir(parents=True, exist_ok=True)

    def create_project(
        self,
        name: str,
        *,
        description: str = "",
        custom_parent_dir: Optional[str | Path] = None,
    ) -> Project:
        parent = Path(custom_parent_dir) if custom_parent_dir else Path(self.settings.project_dir)
        folder = _safe_folder_name(name)
        root = parent / folder
        if root.exists():
            root = parent / f"{folder}_{uuid.uuid4().hex[:4]}"
        for sub in PROJECT_SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)

        proj = Project(
            project_id=f"proj_{uuid.uuid4().hex[:10]}",
            name=name.strip() or folder,
            root_path=str(root),
            description=description,
            default_engine=self.settings.default_engine,
            default_language=self.settings.default_language,
            default_voice_id=self.settings.default_voice_id,
        )
        self._write_project_json(proj)
        self.db.upsert_project(proj)
        self.settings.last_project_id = proj.project_id
        self.settings.save()
        return proj

    def open_project_from_folder(self, folder_path: str | Path) -> Project:
        """Open an existing studio project folder (with or without project.json) and register it."""
        root = Path(folder_path).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Project folder does not exist: {root}")
        for sub in PROJECT_SUBDIRS:
            (root / sub).mkdir(parents=True, exist_ok=True)

        pfile = root / "project.json"
        if pfile.exists():
            try:
                data = json.loads(pfile.read_text(encoding="utf-8"))
                data["root_path"] = str(root)
                proj = Project.from_dict(data)
            except Exception:
                proj = Project(project_id=f"proj_{uuid.uuid4().hex[:10]}", name=root.name, root_path=str(root))
        else:
            proj = Project(project_id=f"proj_{uuid.uuid4().hex[:10]}", name=root.name, root_path=str(root))

        proj.updated_at = utc_now_iso()
        self._write_project_json(proj)
        self.db.upsert_project(proj)
        self.settings.last_project_id = proj.project_id
        self.settings.save()
        return proj

    def save_project_as(self, project_id: str, new_name: str, target_parent_dir: str | Path) -> Optional[Project]:
        """Save a complete copy of a project under a new name and directory."""
        orig = self.db.get_project(project_id)
        if not orig:
            return None
        new_proj = self.create_project(new_name, description=orig.description, custom_parent_dir=target_parent_dir)
        src_root = Path(orig.root_path)
        dst_root = Path(new_proj.root_path)
        for sub in PROJECT_SUBDIRS:
            if (src_root / sub).exists():
                shutil.copytree(src_root / sub, dst_root / sub, dirs_exist_ok=True)
        for extra in ("project_state.json", "recovery.json"):
            if (src_root / extra).exists():
                shutil.copy2(src_root / extra, dst_root / extra)
        return new_proj

    def save_project_state(self, project: Project, state: Dict[str, Any], is_recovery: bool = False) -> None:
        """Persist scripts, voice references, generation settings, and unfinished tasks."""
        root = Path(project.root_path)
        root.mkdir(parents=True, exist_ok=True)
        filename = "recovery.json" if is_recovery else "project_state.json"
        payload = {
            "project_id": project.project_id,
            "updated_at": utc_now_iso(),
            "state": state,
        }
        (root / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.db.save_recovery_state(project.project_id, state)
        project.updated_at = utc_now_iso()
        self._write_project_json(project)
        self.db.upsert_project(project)

    def load_project_state(self, project: Project) -> Dict[str, Any]:
        """Load saved or auto-recovered state for a project."""
        root = Path(project.root_path)
        for filename in ("project_state.json", "recovery.json"):
            fp = root / filename
            if fp.exists():
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(raw, dict) and "state" in raw:
                        return dict(raw["state"])
                except Exception:
                    pass
        db_state = self.db.load_recovery_state(project.project_id)
        return db_state or {}

    @staticmethod
    def _write_project_json(proj: Project) -> None:
        pfile = Path(proj.root_path) / "project.json"
        pfile.parent.mkdir(parents=True, exist_ok=True)
        pfile.write_text(json.dumps(proj.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    def list_projects(self) -> List[Project]:
        return self.db.list_projects()

    def get_project(self, project_id: str) -> Optional[Project]:
        return self.db.get_project(project_id)

    def rename_project(self, project_id: str, new_name: str) -> Optional[Project]:
        proj = self.db.get_project(project_id)
        if not proj:
            return None
        proj.name = new_name.strip() or proj.name
        proj.updated_at = utc_now_iso()
        self._write_project_json(proj)
        self.db.upsert_project(proj)
        return proj

    def duplicate_project(self, project_id: str, new_name: Optional[str] = None) -> Optional[Project]:
        orig = self.db.get_project(project_id)
        if not orig:
            return None
        copy_name = new_name or f"{orig.name} (Copy)"
        return self.save_project_as(project_id, copy_name, self.settings.project_dir)

    def clear_project_workspace(self, project_id: str) -> None:
        """Clear temporary generated/preview files inside a project; NEVER touches VoiceLibrary."""
        proj = self.db.get_project(project_id)
        if not proj:
            return
        root = Path(proj.root_path)
        for sub in ("generated_audio", "previews", "subtitles"):
            target = root / sub
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
                target.mkdir(parents=True, exist_ok=True)
        proj.updated_at = utc_now_iso()
        self._write_project_json(proj)
        self.db.upsert_project(proj)

    def delete_project(self, project_id: str, delete_files: bool = False) -> None:
        proj = self.db.get_project(project_id)
        self.db.delete_project(project_id)
        if delete_files and proj:
            root = Path(proj.root_path)
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)

    def get_or_create_default_project(self) -> Project:
        if self.settings.last_project_id:
            existing = self.db.get_project(self.settings.last_project_id)
            if existing and Path(existing.root_path).exists():
                return existing
        projects = self.db.list_projects()
        if projects:
            return projects[0]
        return self.create_project("Default_Studio_Project", description="Auto-created workspace project.")
