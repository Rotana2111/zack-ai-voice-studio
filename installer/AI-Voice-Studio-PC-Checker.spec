# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller One-File spec for lightweight standalone AI-Voice-Studio-PC-Checker.exe."""

from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent

a = Analysis(
    [str(ROOT / "tools" / "pc_compatibility_checker.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[],
    hiddenimports=["tkinter", "tkinter.scrolledtext", "tkinter.filedialog", "tkinter.messagebox"],
    excludes=["torch", "torchaudio", "PySide6", "numpy", "scipy", "librosa", "transformers", "matplotlib"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="AI-Voice-Studio-PC-Checker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ROOT / "app" / "assets" / "zack_studio.ico"),
)
