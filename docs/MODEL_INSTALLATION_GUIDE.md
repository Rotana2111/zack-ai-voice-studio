# AI Model Installation & Language Matrix Guide

ZACK AI VOICE STUDIO prioritizes **local-first, offline AI execution** and enforces a **Single-Model VRAM Guard** (`auto_unload_models = true`) so large models never compete for GPU memory.

---

## Model Comparison & Honest Khmer Support Matrix

| Model | Category | License / Commercial | Min VRAM / RAM | Disk Size | Khmer Support | Runtime Package |
|---|---|---|---|---|---|---|
| **VoxCPM 2** (`openbmb/VoxCPM2`) | TTS / Cloning / Voice Design (48 kHz) | Apache-2.0 (Commercial OK) | 6 GB / 12 GB | ~4.9 GB | **Yes (Official `km`, 30 languages)** | `pip install voxcpm` |
| **CosyVoice 3** (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`) | Multilingual TTS & Cross-Lingual Cloning | Apache-2.0 (Commercial OK) | 4 GB / 8 GB | ~1.8 GB | No (EN/ZH/JA/KO/EU) | `cosyvoice` |
| **F5-TTS** (`SWivid/F5-TTS`) | Fast Expressive Zero-Shot Cloning | MIT (Commercial OK) | 4 GB / 8 GB | ~1.35 GB | No (Base EN/ZH) | `pip install f5-tts` |
| **XTTS-v2** (`coqui/XTTS-v2`) | 17-Language Voice Cloning | **CPML (Non-Commercial)** | 4 GB / 8 GB | ~1.9 GB | No (17 langs only) | `pip install coqui-tts` |
| **Piper TTS** (`rhasspy/piper-voices`) | Ultra-Lightweight Offline CPU ONNX TTS | MIT (Commercial OK) | 0 GB / 1 GB | ~80 MB | No official Khmer pack | `pip install piper-tts` |
| **Kokoro 82M** (`hexgrad/Kokoro-82M`) | Ultra-Fast Preset-Voice Local TTS | Apache-2.0 (Commercial OK) | 1 GB / 2 GB | ~350 MB | No (EN/JA/ZH/FR/ES/IT/PT/HI) | `pip install kokoro>=0.9.4` |
| **Qwen3-TTS** (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`) | Multilingual TTS & Voice Design | Apache-2.0 (Commercial OK) | 4 GB / 8 GB | ~3.5 GB | No (10 major langs) | `pip install qwen-tts` |
| **Zonos 3 Mini** (`Zyphra/Zonos-v0.1-transformer`) | Optional Expressive Cloning | Apache-2.0 (Verify local LICENSE) | 4 GB / 8 GB | ~2.2 GB | No (EN/JA/ZH/FR/DE) | `zonos` |
| **Whisper Base / Large-v3** (`Systran/faster-whisper-*`) | Multilingual Speech-to-Text (STT) | MIT (Commercial OK) | 1–4 GB / 2–8 GB | 0.15–3.1 GB | **Yes (`km` supported; Large-v3 best)** | `pip install faster-whisper` |
| **Silero VAD** (`snakers4/silero-vad`) | Neural Voice Activity Detection | MIT (Commercial OK) | 0 GB / 0.5 GB | ~2 MB | **Language-agnostic (All)** | Included (`torch`) |
| **NLLB-200 600M** (`facebook/nllb-200-distilled-600M`) | Offline 200-Language Translator | **CC-BY-NC-4.0 (Non-Commercial)** | 3 GB / 6 GB | ~2.4 GB | **Yes (`khm_Khmr` <-> 200 langs)** | Included (`transformers`) |

---

## Installing Recommended Local Runtimes in `.venv`

Your workspace already has `models/voxcpm2` (4.9 GB) and `models/kokoro` (330 MB) downloaded locally! To enable live inference for those downloaded weights plus fast local Whisper STT, run:

```bat
.venv\Scripts\pip.exe install voxcpm "kokoro>=0.9.4" faster-whisper
```

Optional runtimes (install only if needed):
```bat
.venv\Scripts\pip.exe install f5-tts piper-tts demucs argostranslate
```

## Downloading Additional Model Weights via CLI or UI

Either use **10. AI Models Manager** inside the application, or run:
```bat
.venv\Scripts\python.exe scripts\install_models.py --engines whisper_base silero_vad nllb_200_600m
```

## Voice Cloning Consent & Licensing Policy
- Only clone voices that you own or have explicit permission from the speaker to clone.
- ZACK AI VOICE STUDIO enforces consent confirmation before saving or synthesizing with any cloned voice profile.
- Commercial restrictions (such as Coqui CPML for XTTS-v2 and CC-BY-NC for NLLB-200) are clearly flagged in the AI Models Manager.
