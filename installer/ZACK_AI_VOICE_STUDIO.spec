# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for ZACK AI VOICE STUDIO (Windows 64-bit GPU / CPU Editions)."""

from pathlib import Path
import os
from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH).resolve().parent
EDITION = os.environ.get("ZACK_BUILD_EDITION", "GPU").upper()

datas = [
    (str(ROOT / "app" / "ui" / "theme.qss"), "app/ui"),
    (str(ROOT / "app" / "assets" / "zack_studio.ico"), "app/assets"),
    (str(ROOT / "app" / "assets" / "zack_studio.png"), "app/assets"),
]
if (ROOT / "examples").exists():
    datas.append((str(ROOT / "examples"), "examples"))

binaries = []
hiddenimports = [
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNetwork",
    "sklearn.cluster",
    "scipy.signal",
    "scipy.special",
    "soundfile",
    "librosa",
    "pydub",
    "soxr",
    "docx",
    "pypdf",
    "langdetect",
    "psutil",
    "safetensors",
    "tokenizers",
    "transformers",
    "huggingface_hub",
    "einops",
    "wetext",
    "inflect",
    "argbind",
    "pydantic",
    "yaml",
    "regex",
    "torchaudio",
    "torch",
]

# Collect all app submodules
hiddenimports += collect_submodules("app")

# Critical runtime package data & native libraries
for pkg in ("wetext", "langdetect", "librosa", "inflect", "tiktoken"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

for pkg in ("_soundfile_data", "soxr", "llvmlite"):
    try:
        datas += collect_data_files(pkg)
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

# Collect VoxCPM 2 cleanly if installed in build environment
try:
    v_datas, v_bins, v_hiddens = collect_all("voxcpm")
    datas += v_datas
    binaries += v_bins
    hiddenimports += v_hiddens
except Exception:
    pass

# Collect tiktoken encodings if installed
try:
    hiddenimports += collect_submodules("tiktoken_ext")
except Exception:
    pass

# Exclude massive unused packages to keep distribution lean and fast
excludes = [
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtDesigner",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "matplotlib",
    "gradio",
    "gradio_client",
    "fastapi",
    "uvicorn",
    "starlette",
    "funasr",
    "tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
]

a = Analysis(
    [str(ROOT / "app" / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Strip unused PyTorch C++ development headers/static libs to save ~250 MB
a.datas = [
    d for d in a.datas
    if not (
        d[0].startswith(("torch\\include\\", "torch/include/", "torch\\share\\", "torch/share/"))
        or d[0].endswith((".h", ".hpp", ".cuh", ".lib", ".a"))
    )
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ZACK_AI_VOICE_STUDIO",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "app" / "assets" / "zack_studio.ico"),
    version=str(ROOT / "installer" / "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ZACK_AI_VOICE_STUDIO",
)
