"""Frozen-safe resource, user-data, model-directory, and FFmpeg path utilities for Windows distribution."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

from app.version import APP_NAME


def is_frozen() -> bool:
    """Return True when running from a PyInstaller frozen executable."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def bundle_root() -> Path:
    """Read-only bundle root containing packaged resources (theme.qss, icons, examples)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return Path(__file__).resolve().parent.parent.parent


def install_root() -> Path:
    """Directory containing the executable when frozen, or repository root in dev mode."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


def resource_path(*parts: str) -> Path:
    """Locate a packaged read-only asset across both frozen (_MEIPASS) and source runs."""
    cand = bundle_root().joinpath(*parts)
    if cand.exists():
        return cand
    alt = install_root().joinpath(*parts)
    if alt.exists():
        return alt
    return cand


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".zack_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def default_user_data_dir() -> Path:
    """Resolve the writable user-data directory (Projects, Exports, Config, Logs, VoiceLibrary).

    Priority:
    1. ZACK_STUDIO_HOME environment variable (explicit override)
    2. Development source checkout (non-frozen): project root (preserves local dev workflow)
    3. Frozen portable mode: if 'portable.flag' sits beside the .exe AND folder is writable
    4. Frozen standard Windows install: %LOCALAPPDATA%\\ZACK AI VOICE STUDIO (safe when installed in Program Files)
    """
    env_dir = os.environ.get("ZACK_STUDIO_HOME")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    if not is_frozen():
        return Path(__file__).resolve().parent.parent.parent

    exe_dir = install_root()
    if (exe_dir / "portable.flag").exists() and _is_dir_writable(exe_dir):
        return exe_dir

    local_app = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if local_app:
        return (Path(local_app) / APP_NAME).resolve()
    return (Path.home() / f".{APP_NAME.lower().replace(' ', '_')}").resolve()


def _dir_has_model_weights(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    for pat in ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.onnx"):
        try:
            if any(path.rglob(pat)):
                return True
        except Exception:
            pass
    return False


def discover_default_model_dir(user_data_dir: Path) -> Path:
    """Locate the AI Models directory cleanly without embedding multi-GB weights in the EXE.

    Priority:
    1. ZACK_MODELS_DIR environment variable
    2. Development mode (non-frozen): <user_data_dir>/models
    3. Frozen mode: check <install_root>/Models, <install_root>/models,
       <install_root>/../Models, <install_root>/../models if weights exist there,
       otherwise default to writable <user_data_dir>/Models (or existing Models folder beside install).
    """
    env_models = os.environ.get("ZACK_MODELS_DIR")
    if env_models:
        return Path(env_models).expanduser().resolve()

    if not is_frozen():
        return user_data_dir / "models"

    exe_dir = install_root()
    candidates = [
        exe_dir / "Models",
        exe_dir / "models",
        exe_dir.parent / "Models",
        exe_dir.parent / "models",
        exe_dir.parent.parent / "Models",
        exe_dir.parent.parent / "models",
        exe_dir.parent.parent.parent / "Models",
        exe_dir.parent.parent.parent / "models",
        user_data_dir / "Models",
        user_data_dir / "models",
    ]
    for cand in candidates:
        if _dir_has_model_weights(cand):
            return cand.resolve()

    # Prefer writable user-data Models directory so downloads never require Admin rights
    return (user_data_dir / "Models").resolve()


def read_build_edition() -> str:
    """Read build edition ('GPU' or 'CPU') from packaged edition.txt or infer from torch CUDA."""
    for base in (install_root(), bundle_root()):
        ef = base / "edition.txt"
        if ef.exists():
            val = ef.read_text(encoding="utf-8-sig", errors="ignore").strip()
            if val:
                return val
    try:
        import torch

        return "GPU (CUDA)" if getattr(torch.version, "cuda", None) else "CPU"
    except Exception:
        return "CPU"


def find_ffmpeg() -> Optional[str]:
    """Locate bundled FFmpeg (ffmpeg/ or bin/ next to the executable) first, then fall back to system PATH."""
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates = [
        install_root() / "ffmpeg" / exe_name,
        install_root() / "bin" / exe_name,
        install_root() / exe_name,
        install_root().parent / "ffmpeg" / exe_name,
        install_root().parent / "bin" / exe_name,
        bundle_root() / "ffmpeg" / exe_name,
        bundle_root() / "bin" / exe_name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return str(cand)
    return shutil.which("ffmpeg")


def find_ffprobe() -> Optional[str]:
    """Locate bundled FFprobe (ffmpeg/ or bin/ next to the executable) first, then fall back to system PATH."""
    exe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    candidates = [
        install_root() / "ffmpeg" / exe_name,
        install_root() / "bin" / exe_name,
        install_root() / exe_name,
        install_root().parent / "ffmpeg" / exe_name,
        install_root().parent / "bin" / exe_name,
        bundle_root() / "ffmpeg" / exe_name,
        bundle_root() / "bin" / exe_name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return str(cand)
    return shutil.which("ffprobe")


def subprocess_no_window_kwargs() -> Dict[str, object]:
    """Suppress flashing console windows when invoking subprocesses from a windowed Windows GUI EXE."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}
