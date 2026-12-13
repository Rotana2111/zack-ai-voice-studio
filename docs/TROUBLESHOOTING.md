# ZACK AI VOICE STUDIO v2.0 — Troubleshooting Guide

## 1. "Python package 'voxcpm' / 'kokoro' / 'faster-whisper' is not installed"
- **Cause**: The local weights are downloaded in `models/`, but the Python inference runtime package is not installed in `.venv` yet.
- **Fix**: Run:
  ```bat
  .venv\Scripts\pip.exe install voxcpm "kokoro>=0.9.4" faster-whisper
  ```

## 2. FFmpeg Not Found
- **Symptom**: Exporting MP3/M4A/OGG/FLAC, video audio extraction, or MP4 muxing fails with `FileNotFoundError`.
- **Fix**: Install FFmpeg via `winget install -e --id Gyan.FFmpeg` and restart the terminal or application.

## 3. Out of VRAM / CUDA Out of Memory (e.g., 6 GB Laptop GPU)
- **Fix**:
  1. Keep **Auto-unload inactive AI models** enabled in **Settings** so only 1 large AI model resides in VRAM at a time.
  2. Click **Unload All Models (Free VRAM)** in **AI Models Manager** before switching between VoxCPM 2, Whisper Large-v3, and NLLB-200.
  3. For fast low-VRAM English/Chinese/Japanese narration, use **Kokoro (82M)** or **Piper TTS**.
  4. For STT on 6 GB VRAM, use Whisper `base`, `small`, or `medium` (or `large-v3` with int8/float16).

## 4. Khmer Text Display or Subtitle Font Issues
- **Fix**: Windows 10/11 includes `Leelawadee UI` by default. For best Khmer subtitle rendering in ASS/MP4 burn-in, install **Khmer OS Siemreap** or **Noto Sans Khmer** and select it in Subtitle Studio's font dropdown.

## 5. Offline Translation Says "No local translation model installed"
- **Fix**: Open **10. AI Models Manager** and download **NLLB-200 Distilled 600M** for 100% offline Khmer/English/Chinese/200-language translation, or install `argostranslate` / `deep-translator`, or edit the Translated Dialogue column manually before dubbing.

## 6. Microphone Recording Does Not Capture Audio
- **Fix**: Check **Windows Settings -> Privacy & security -> Microphone** and ensure desktop apps are allowed to access your microphone. Verify your default recording device in Windows Sound Settings.

## 7. Zonos 3 Mini Shows "License Unverified"
- **Fix**: Place both the model weights/config (`config.json` / `.safetensors`) AND its `LICENSE` file (or accepted `license_verified.json`) inside `models/zonos3_mini/`.
