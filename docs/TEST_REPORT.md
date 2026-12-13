# ZACK AI VOICE STUDIO v2.0 — Verification & Test Report

**Test Date:** 2026-12-13  
**Environment:** Windows (Python 3.11.9 `.venv`, PySide6 6.12.1, PyTorch 2.5.1+cu121, NVIDIA GeForce RTX 4050 Laptop GPU 6 GB VRAM, FFmpeg 9.1)

---

## Automated Test Suite Results (`tests/test_studio.py`)

Command executed:
```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

| # | Test Case | Scope Verified | Status |
|---|---|---|---|
| 1 | `test_01_ast_syntax_all_python_files` | AST syntax validation across all `app/` and `scripts/` Python modules | **PASS** |
| 2 | `test_02_settings_i18n_and_hardware` | Settings save/reload, temp directory cleanup, EN/Khmer `I18n`, CPU/RAM/GPU/VRAM/CUDA/FFmpeg telemetry | **PASS** |
| 3 | `test_03_model_manager_khmer_matrix_and_license` | 8 TTS + 4 auxiliary models registered, honest Khmer matrix (VoxCPM2 verified, Kokoro/XTTS-v2 excluded), XTTS-v2 non-commercial flag, Zonos weight+license gating, model weight deletion | **PASS** |
| 4 | `test_04_text_processor_khmer_english_chinese_and_exports` | Deterministic Khmer/English/Chinese/Japanese detection, Khmer `។` sentence splitting, pronunciation dictionary, number/pause normalization, chunking, TXT/DOCX/JSON/PDF export | **PASS** |
| 5 | `test_05_audio_editor_effects_multitrack_separation_and_video_mux` | Reference audio analysis (SNR/VAD/clipping), Trim, Cut, Split, Copy/Paste, Crossfade Merge, 3-Band EQ, Compressor, Reverb, Pitch Shift, Speed, Noise Reduction, Auto-Ducking BGM Mix, Voice/Music Separation, WAV/MP3/FLAC/OGG/M4A export, MP4 audio extract & remux (`-c:v copy`) | **PASS** |
| 6 | `test_06_stt_chunking_speaker_clustering_and_exports` | Overlapping chunk windowing, acoustic MFCC multi-speaker clustering, transcript export to TXT/SRT/VTT/DOCX/JSON | **PASS** |
| 7 | `test_07_subtitle_service_khmer_ass_shift_and_roundtrip` | VAD forced alignment, Khmer Unicode ASS styling & export, timestamp shifting, SRT/VTT/ASS/TXT/JSON roundtrip, split/merge/search-replace | **PASS** |
| 8 | `test_08_voice_library_projects_recovery_and_export_center` | Voice consent enforcement, category filtering, `.zackvoice` export/import, Project create/save state/auto-recovery/Save As/Open Folder/clear workspace (preserving VoiceLibrary)/delete, SQLite clean close (zero WinError 32), Export Center batch export & naming templates | **PASS** |
| 9 | `test_09_headless_ui_main_window_and_all_12_modules` | Headless PySide6 `MainWindow` launch, switching across all 12 sidebar modules, live EN <-> Khmer (`km`) UI translation, Voice Library -> TTS routing, `LiveRenderMonitor` & Render Mode controls | **PASS** |
| 10 | `test_10_cache_manager_validation_and_eviction` | Thread-safe LRU `CacheManager` prompt-feature cache hit/miss, automatic `file_fingerprint` invalidation when reference WAV changes, audio array cache, stats, and `clear_all()` | **PASS** |
| 11 | `test_11_render_modes_memory_merge_and_serialized_queue` | Fast/Balanced/High-Quality `RENDER_MODE_PRESETS`, zero-disk `AudioProcessor.merge_arrays()`, fast-path WAV copy export, and strictly serialized single-GPU `RenderQueueService` execution across 3 queued jobs | **PASS** |
| 12 | `test_12_single_voice_20_sentences_consistency` | **TEST 1**: 20-sentence story in Single Voice mode uses 100% identical `voice_id` & locked persistent anchor `prompt_cache` across all chunks | **PASS** |
| 13 | `test_13_multi_voice_three_characters_consistency_and_export` | **TEST 2**: 3-character Khmer Multi-Voice dialogue (`Narrator`, `Father`, `Dara`), blocks unassigned characters (no random fallback), exports combined MP3 + SRT/VTT/TXT + 3 separate character tracks | **PASS** |
| 14 | `test_14_long_story_multi_chunk_no_voice_drift` | **TEST 3**: Long 12-paragraph story (>2,000 chars) across many chunks preserves paragraph order and single locked voice identity with zero drift | **PASS** |
| 15 | `test_15_project_save_and_reopen_voice_assignments` | **TEST 4**: Save & reopen project restores narration mode, language, speed/pitch, selected voice, and all 4 character-to-voice mappings unchanged | **PASS** |
| 16 | `test_16_switch_single_to_multi_voice_no_random_assignment_and_library` | **TEST 5**: Switching Single -> Multi-Voice shows manual character table with zero random voice assignments, plus Voice Library catalog filters, favorites, and speaker detection review | **PASS** |
| 17 | `test_17_khmer_30_voices_engine_discovery_comparison_and_invalid_id_guard` | **Khmer Library & Discovery**: Real engine scan with 0 models loaded, all 33+ Khmer Voice-Design presets (15 Male + 15 Female + Young Boy/Girl/Cartoon), honest 0 fixed-speaker reporting, 4-voice side-by-side comparison + cache, and strict invalid voice ID rejection | **PASS** |
| 18 | `test_18_redesigned_5step_ui_collapsible_panels_and_resolutions` | **Commercial UI/UX Redesign**: 5-step interactive stepper, collapsible Sidebar/Voices/Settings/Waveform/Progress/Audition panels, Script Editor zoom & Khmer stats, Recently Used voices, all 13 Khmer categories + Available-Only honesty, and zero-overflow responsive layout at **1920×1080**, **1600×900**, and **1366×768** across all 13 pages | **PASS** |

**Summary:** **18 / 18 tests PASSED**, plus live workspace smoke check (`app.main` + `app/ui/theme.qss` + real installed `VoxCPM 2` weights) and live GPU verification on VoxCPM2 (0 models loaded during discovery, 4-voice Khmer comparison across `Sokha`/`Dara`/`Piseth`/`Sreymom`, instant preview cache hit, 3-character Khmer Multi-Voice narration + per-character WAV tracks, and strict rejection of invalid voice IDs).

---

## Critical Bugs Fixed During Upgrade

1. **SQLite File Lock (`WinError 32`)**: Replaced unclosed `with sqlite3.connect()` usage with a deterministic `_session()` context manager that commits/rolls back and always closes connections.
2. **Voice Library -> TTS Crash (`AttributeError`)**: Implemented `TextToVoicePage.select_voice(voice_id)`.
3. **Voice Design Crash (`TypeError`)**: Added missing `accent` field to `VoiceSettings` and added failure handling in `_on_preview_done`.
4. **Project Delete Crash (`TypeError`)**: Fixed `ProjectManagerPage._delete_project` to pass `delete_files=True` instead of `remove_files=True`.
5. **VoxCPM 2 API & Missing Languages**: Updated `VoxCPM2Engine` to match `openbmb/VoxCPM2`'s official 30 languages (including **Khmer**) and official `generate()` signature (`reference_wav_path`, `prompt_wav_path`, `prompt_text`, `cfg_value`, `inference_timesteps`, `(style)text`).
6. **Model `is_installed()` False Positive**: Fixed `any(path.glob(...) for ...)` generator truthiness bug so uninstalled models accurately report `Not Installed`.
7. **Deterministic Language Detection**: Fixed `langdetect` misclassifying short English sentences as Italian by combining Unicode script detection, Vietnamese diacritic detection, Latin stopword scoring, and seeded `DetectorFactory`.
8. **STT Overlapping Chunk Step**: Fixed `step = max(0.5, max_chunk_sec - overlap_sec)` so short chunk sizes split cleanly without skipping windows.
9. **UI Thread Freezing**: Moved hardware polling, audio effects/mixing/separation, subtitle alignment, STT transcription, translation, and mic recording off the UI thread.

---

## Honest Runtime Notes (Local Machine Status)

- **Weights & Runtime Installed Locally**: `models/voxcpm2` (~4.9 GB) + `voxcpm 2.0.3` (verified live on NVIDIA RTX 4050 CUDA with 48 kHz studio output; see `docs/PERFORMANCE_REPORT.md`), plus `models/kokoro` (~330 MB).
- **Optional pip packages not yet installed in `.venv`**: `kokoro`, `faster-whisper`, `f5-tts`, `piper-tts`, `coqui-tts`, `qwen-tts`, `cosyvoice`, `demucs`. The studio cleanly detects missing runtimes in **AI Models Manager** and shows the exact `pip install` command.
