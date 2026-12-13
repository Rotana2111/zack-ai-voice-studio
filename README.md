# ZACK AI VOICE STUDIO v2.0.0

**Local-First, GPU-Accelerated Multilingual AI Voice Generation, Khmer Voice Library, Voice Cloning, Speech-to-Text, Subtitle & Audio Production Studio for Windows 10 & Windows 11 (64-bit).**

---

## 1. Overview

**ZACK AI VOICE STUDIO** is a standalone desktop audio production studio built with **Python 3.11 + PySide6 + PyTorch + VoxCPM 2**. Designed with a clean, commercial dark interface (inspired by ElevenLabs, Descript, and Adobe Audition), it runs **100% locally** on your Windows PC without cloud subscriptions or sending scripts to external servers.

### Clean 4-Area Studio Layout & 5-Step Workflow
1. **Step 1 — Write or Import Script**: Spacious center editor with `TXT`, `DOCX`, `PDF`, `SRT`, and `VTT` import, Undo/Redo, Paste/Clear, `A-`/`A+` zoom, live word/character/paragraph counters, and automatic language detection.
2. **Step 2 — Select Voice**: Collapsible Left Voice Library with search, favorites, recently used voices, 13 Khmer categories, real AI previews, and 4-voice side-by-side comparison.
3. **Step 3 — Voice Configuration**: Collapsible Right Settings accordion for Speed, Pitch, Emotion, Voice Style, Pronunciation, Render Mode (`Fast` / `Balanced` / `High Quality`), and Advanced Settings.
4. **Step 4 — Generate Audio**: Generate full scripts, selected paragraphs, or individual sentences with live stage, GPU/VRAM, CPU/RAM, and queue telemetry.
5. **Step 5 — Listen & Export**: Built-in waveform player (Play, Pause, Resume, Stop, Replay, Speed, Volume, collapsible waveform) and export to `MP3`, `WAV`, `FLAC`, `OGG`, `M4A`, `SRT`, `VTT`, `ASS`, `TXT`, `DOCX`, `PDF`, `JSON`, and `MP4`.

---

## 2. Main Features

- **Single Voice Identity Anchor Locking (Default)**: Locks speaker identity across every paragraph, sentence, and chunk—zero random voice changes on long stories.
- **Multi-Voice Character Narration**: Tag dialogue with `[NARRATOR]`, `[DARA]`, `[FATHER]`, `[MOTHER]`, or custom speakers. Assign each character manually (never randomly), with optional AI speaker-tag suggestion requiring confirmation and separate per-character WAV export.
- **33+ Khmer Voice Character Library**: 15 Khmer Male characters (`Sokha`, `Dara`, `Vicheka`, `Piseth`, `Rithy`, `Borey`, `Sovann`, `Visal`, `Chantha`, `Ratanak`, `Makara`, `Vibol`, `Samnang`, `Rotha`, `Chenda`), 15 Khmer Female characters (`Sreymom`, `Sophea`, `Bopha`, `Malika`, `Davy`, `Kunthea`, `Sovannary`, `Sreyneang`, `Monika`, `Chanmony`, `Sreyleak`, `Pisey`, `Mony`, `Rachana`, `Chansophal`), plus Young Boy, Young Girl, and Cartoon archetypes.
- **Zero-Shot Voice Cloning**: Record from microphone or import WAV/MP3/FLAC reference clips with quality/SNR analysis, noise cleanup, silence trimming, and mandatory ownership/consent confirmation.
- **Complete 13-Module Studio**: Dashboard, Text to Speech, Voice Library, Character Manager, Voice Cloning, Projects & Auto-Recovery, Audio Editor (EQ, Compressor, Reverb, Noise Reduction, Auto-Ducking BGM), Subtitle Studio (Khmer Unicode ASS/SRT/VTT), Speech to Text, AI Voice Translator, Batch Processing, AI Models Manager, and Settings.
- **Khmer & English Interface**: Toggle UI language between English and ខ្មែរ from the top bar.

---

## 3. Supported Languages & AI Engines

| Engine | Khmer (`km`) | Multilingual Support | Voice Cloning | License | Notes |
|---|---|---|---|---|---|
| **VoxCPM 2** *(Primary)* | **Verified (48 kHz)** | 30 languages (Khmer, English, Chinese, Japanese, Korean, Thai, Vietnamese, etc.) | Zero-Shot + Voice Design | Apache-2.0 | Primary studio engine; ~4.4 GB VRAM in Low-VRAM mode |
| **Kokoro-82M** *(Optional)* | Not supported | English, Japanese, Chinese, European | No | Apache-2.0 | Ultra-fast lightweight TTS |
| **Piper TTS** *(Optional)* | Community ONNX | 30+ languages | No | MIT | Lightweight offline CPU engine |
| **F5-TTS** *(Optional)* | Experimental | English, Chinese | Zero-Shot | MIT | Flow-matching expressive cloning |
| **CosyVoice 3** *(Optional)* | Experimental | Chinese, English, JP, KR | Zero-Shot | Apache-2.0 | Cross-lingual cloning |
| **XTTS-v2** *(Optional)* | Not supported | 17 languages | Zero-Shot | **CPML (Non-Commercial)** | Clearly flagged in Model Manager |
| **Faster-Whisper** *(Optional)* | Supported | 99 languages | STT only | MIT | Local speech-to-text transcription |

---

## 4. System Requirements

### GPU Edition (Recommended)
- **OS**: Windows 10 (64-bit, 1809+) or Windows 11 (64-bit)
- **GPU**: NVIDIA GPU with **CUDA 12.1+** driver support and **≥ 6 GB VRAM** (tested live on NVIDIA RTX 4050 6 GB at `4.435 GB` peak VRAM)
- **RAM**: 16 GB recommended (8 GB minimum)
- **Storage**: 12 GB+ free space (application runtime + external AI models)

### CPU Edition
- **OS**: Windows 10 / 11 (64-bit)
- **GPU**: Not required (runs on CPU with PyTorch `2.5.1+cpu`; expect slower generation speed than GPU)
- **RAM**: 16 GB recommended

---

## 5. Installation Guide

### Option A — Windows Installer (Recommended)
1. Download **`ZACK_AI_VOICE_STUDIO_SETUP.exe`** from Releases.
2. Run the installer (default path: `C:\Program Files\ZACK AI VOICE STUDIO\`).
3. Choose your external **AI Models** directory (default: `%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models`).
4. Launch **ZACK AI VOICE STUDIO** from the Start Menu or Desktop shortcut.

> **Safe User Data Separation:** Projects, Exports, Voice Profiles, Logs, and `settings.json` are stored in `%LOCALAPPDATA%\ZACK AI VOICE STUDIO\`, never inside `Program Files`, so standard Windows users never hit permission errors and upgrades never erase your work.

### Option B — Portable Folder
Extract `ZACK_AI_VOICE_STUDIO` to any folder and run `app\ZACK_AI_VOICE_STUDIO.exe`. To keep config and projects inside that folder, create an empty `portable.flag` file beside `ZACK_AI_VOICE_STUDIO.exe`.

---

## 6. AI Model Setup

Large AI checkpoints are **never** embedded inside the `.exe` and are **never** downloaded without your consent.

1. Open **AI Models Manager** in the sidebar to download **VoxCPM 2** (`openbmb/VoxCPM2`, ~4.9 GB, Apache-2.0), **or**
2. Copy an existing `voxcpm2` model folder into `%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models\voxcpm2`, **or**
3. Set your custom folder in **Settings → AI Models Directory** (or `ZACK_MODELS_DIR` env variable).

See [docs/MODEL_INSTALLATION_GUIDE.md](docs/MODEL_INSTALLATION_GUIDE.md) for full details.

---

## 7. Building From Source (Windows 10 / 11)

```powershell
# 1. Create virtual environment & install GPU (or CPU) dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements-gpu.txt   # or requirements-cpu.txt

# 2. Run automated 18-test verification suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Build standalone EXE, PDF docs, release folder, and Inno Setup installer
.\scripts\build_windows.ps1 -Edition GPU                 # or -Edition CPU
```

---

## 8. Troubleshooting

- **Missing model error**: Verify `Models\voxcpm2\config.json` and `.safetensors` exist and match **Settings → AI Models Directory**.
- **MP3 / MP4 export**: Requires FFmpeg (bundled in `bin\ffmpeg.exe` if built with `-BundleFFmpeg`, or install via `winget install Gyan.FFmpeg`).
- **Logs**: Check `%LOCALAPPDATA%\ZACK AI VOICE STUDIO\logs\zack_studio.log` and `fault.log`.

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md), [docs/PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md), and [docs/TEST_REPORT.md](docs/TEST_REPORT.md).

---

## 9. Version & License

- **Version**: `2.0.0`
- **Target Platform**: Windows 10 / Windows 11 (64-bit)
- **Third-Party Model Licenses**: Respect each model's license (VoxCPM 2: Apache-2.0; XTTS-v2: CPML Non-Commercial; FFmpeg full build: GPLv3). Only clone voices that you own or have explicit permission to use.
