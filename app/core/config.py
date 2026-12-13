"""Application configuration and directory management."""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import shutil
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, List

from app.core.models import EngineId
from app.core.paths import default_user_data_dir, discover_default_model_dir


def default_base_dir() -> Path:
    return default_user_data_dir()


@dataclass
class AppSettings:
    base_dir: str = ""
    model_dir: str = ""
    project_dir: str = ""
    export_dir: str = ""
    voice_library_dir: str = ""
    temp_dir: str = ""
    default_engine: str = EngineId.VOXCPM2.value
    default_voice_id: str = ""
    default_language: str = "English"
    ui_language: str = "en"  # "en" or "km"
    default_audio_format: str = "wav"
    default_sample_rate: int = 48000
    default_bitrate: str = "192k"
    audio_quality: str = "studio"  # "studio", "high", "standard"
    export_naming_template: str = "{project}_{name}_{date}"
    compute_device: str = "auto"  # "auto", "cuda", "cpu"
    auto_unload_models: bool = True
    max_loaded_models: int = 1
    theme: str = "dark"  # "dark", "midnight"
    auto_save_projects: bool = True
    auto_cleanup_temp: bool = True
    log_level: str = "INFO"
    open_last_project_on_startup: bool = True
    last_project_id: str = ""
    stt_model_size: str = "base"  # tiny, base, small, medium, large-v3
    translation_backend: str = "auto"  # auto, nllb, argos, google_web
    render_mode: str = "balanced"  # fast, balanced, high_quality
    max_chunk_chars: int = 420
    enable_feature_cache: bool = True
    low_vram_mode: str = "auto"  # auto, on, off
    favorite_preset_voices: List[str] = field(default_factory=list)
    recent_voice_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        root = Path(self.base_dir) if self.base_dir else default_base_dir()
        self.base_dir = str(root)
        if not self.model_dir:
            self.model_dir = str(discover_default_model_dir(root))
        if not self.project_dir:
            self.project_dir = str(root / "Projects")
        if not self.export_dir:
            self.export_dir = str(root / "Exports")
        if not self.voice_library_dir:
            self.voice_library_dir = str(root / "VoiceLibrary")
        if not self.temp_dir:
            self.temp_dir = str(root / "storage" / "temp")

    def ensure_directories(self) -> None:
        for p in (
            self.base_dir,
            self.model_dir,
            self.project_dir,
            self.export_dir,
            self.voice_library_dir,
            self.temp_dir,
            str(Path(self.base_dir) / "storage"),
            str(Path(self.base_dir) / "logs"),
            str(Path(self.base_dir) / "config"),
        ):
            Path(p).mkdir(parents=True, exist_ok=True)

    def clear_temp_files(self) -> int:
        """Safely clear temporary workspace files without touching VoiceLibrary or Projects."""
        tmp = Path(self.temp_dir)
        removed = 0
        if tmp.exists():
            for child in list(tmp.iterdir()):
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                    removed += 1
                except Exception:
                    pass
        tmp.mkdir(parents=True, exist_ok=True)
        return removed

    @property
    def config_file(self) -> Path:
        return Path(self.base_dir) / "config" / "settings.json"

    @property
    def db_path(self) -> Path:
        return Path(self.base_dir) / "storage" / "zack_studio.db"

    @property
    def log_dir(self) -> Path:
        return Path(self.base_dir) / "logs"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self) -> None:
        self.ensure_directories()
        self.config_file.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, base_dir: str | Path | None = None) -> "AppSettings":
        root = Path(base_dir).resolve() if base_dir else default_base_dir()
        cfg_file = root / "config" / "settings.json"
        if cfg_file.exists():
            try:
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                raw.setdefault("base_dir", str(root))
                valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
                settings = cls(**valid)
                # If saved model_dir currently has no weights, auto-discover nearby Models folder
                from app.core.paths import _dir_has_model_weights

                if not _dir_has_model_weights(Path(settings.model_dir)):
                    discovered = discover_default_model_dir(root)
                    if _dir_has_model_weights(discovered):
                        settings.model_dir = str(discovered)
                        settings.save()
                settings.ensure_directories()
                return settings
            except Exception:
                pass
        settings = cls(base_dir=str(root))
        settings.ensure_directories()
        settings.save()
        return settings


def configure_logging(settings: AppSettings) -> logging.Logger:
    settings.ensure_directories()
    log_file = settings.log_dir / "zack_studio.log"
    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    logger = logging.getLogger("zack_studio")
    logger.setLevel(level)
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        if sys.stderr is not None:
            sh = logging.StreamHandler(sys.stderr)
            sh.setLevel(level)
            sh.setFormatter(fmt)
            logger.addHandler(sh)
    return logger
