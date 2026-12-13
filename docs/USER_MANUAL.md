# ZACK AI VOICE STUDIO v2.0 — User Manual

## Interface Language (English / ភាសាខ្មែរ)
Click **EN / ខ្មែរ** in the top studio bar (or choose Interface Language in **Settings**) to switch the navigation and studio headings between English and Khmer Unicode at any time.

## Drag-and-Drop Anywhere
- Drop `.txt`, `.docx`, `.pdf` onto the window -> opens in **Text to Speech**.
- Drop `.mp4`, `.mkv`, `.mov` onto the window -> opens in **Speech to Text**.
- Drop `.wav`, `.mp3`, `.flac`, `.m4a` onto the window -> opens in **Audio Editor**.

## Module Guide

### 1. Dashboard
Displays total audio generated, saved voices, active projects, active engine, real-time asynchronous CPU/RAM/GPU/VRAM gauges, quick-launch workflow buttons, clickable recent projects, and playable history.

### 2. Text to Speech (+ Voice Design)
- **Long-Form Script Editor**: Paste or drop unlimited text. Auto-detects language (Khmer, English, Chinese, Japanese, Korean, Thai, Vietnamese, etc.), applies pronunciation dictionary entries, and joins chunks seamlessly with configurable crossfade and pauses.
- **Sentence-Level Regeneration**: Switch to the *Sentence-Level Regeneration* tab, click **Split Script into Sentences**, edit any individual sentence, click **Regenerate Selected Sentence**, and click **Combine All Sentences** without regenerating the entire narration.
- **Voice Design Studio**: Switch to the *Voice Design Studio* tab to design new voices from natural-language descriptions (using VoxCPM 2 or Qwen3-TTS) and save them as reusable templates.

### 3. Voice Cloning
- Upload reference audio (MP3/WAV/FLAC/M4A/OGG) or click **● Record Mic** to record directly from your microphone and click **⏹ Stop** when done.
- Click **Clean Noise & Silence** to denoise and strip silence, and **Analyze Quality** to inspect SNR, clipping, speech ratio, and recommended segment.
- Provide the optional **Reference Audio Transcript** to unlock VoxCPM 2 Ultimate Cloning and F5-TTS fidelity.
- Tune Similarity, Speaker Consistency, Naturalness, Emotion Preservation, Pronunciation Accuracy, and Speed; confirm consent; test; and save to Voice Library.

### 4. Voice Library
Search and filter saved voice profiles by category or engine, edit metadata, favorite, preview, rename, duplicate, send directly to Text to Speech, or share via `.zackvoice` bundles.

### 5. Speech to Text (STT)
Import audio or video (MP3/WAV/M4A/FLAC/MP4/MKV/MOV), select Whisper model size (`tiny` to `large-v3`), enable VAD overlapping chunks and speaker identification, edit timestamps/text inline, search & replace, export TXT/SRT/VTT/DOCX/JSON, or send straight to Subtitle Studio or AI Voice Translator.

### 6. AI Voice Translator
1. Import audio or video.
2. Detect original language & transcribe with speaker identification.
3. Choose target language (e.g., Khmer, English, Chinese) and click **Translate Script** (or edit translations manually).
4. Assign authorized Voice Profiles to each detected speaker.
5. Toggle **Preserve Background Music & SFX**, adjust timing, generate dubbed audio/video, preview with **Original / Translated Dialogue / Translated + BGM** buttons, and export final audio, separate tracks, or remuxed MP4 video.

### 7. Audio Editor
Drag on the waveform to select a region. Perform Trim, Cut, Split, Copy, Paste, Merge, Undo/Redo, 3-Band EQ, Dynamic Compressor, Reverb, Pitch Shift, Speed, Noise Reduction, Silence Removal, Normalize, Voice/Music Separation, and Background Music Mixing with automatic speech ducking.

### 8. Subtitle Studio
Generate subtitles directly from audio/video via STT or align a script acoustically. Edit rows inline, shift timestamps, translate subtitles, style Khmer Unicode fonts/colors/outlines/position, preview with video, burn subtitles into MP4, and export SRT/VTT/ASS/TXT/JSON.

### 9. Batch Processing
Drag and drop multiple TXT/DOCX/PDF/SRT files, assign per-file or global voices, run with Cancel & Retry Failed support, and export with custom naming templates.

### 10. AI Models Manager
Inspect all 8 TTS engines + Whisper STT + Silero VAD + NLLB-200 Translator: view disk size, hardware requirements, license/commercial status, Khmer support, download/update/delete weights, load/unload into VRAM, and benchmark speed.

### 11. History & Projects (+ Export Center)
Create, Open Folder, Save As, Rename, Duplicate, Clear Workspace (preserves Voice Library), or Delete projects; browse and replay generation history; and batch-export multiple audio files or replace video audio in the Export Center.

### 12. Settings
Configure all directories (including Temp Directory), UI language (English / ភាសាខ្មែរ), GPU/CPU mode, auto-unload VRAM guard, audio quality presets, export naming templates, and automatic temp cleanup.
