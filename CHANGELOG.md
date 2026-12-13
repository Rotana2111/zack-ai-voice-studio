# Changelog

All notable changes to **ZACK AI VOICE STUDIO** are documented in this file.

## [2.0.0] — 2026-12-13

### Added
- **Standalone Windows 64-bit Packaging**: PyInstaller One-Folder distribution (`ZACK_AI_VOICE_STUDIO.exe`) with multi-resolution studio icon, Windows AppUserModelID, splash screen, PE version metadata, frozen-safe resource & `%LOCALAPPDATA%` user-data paths, and external `Models/` auto-discovery.
- **Professional Windows Installer**: Inno Setup 6 configuration (`ZACK_AI_VOICE_STUDIO_SETUP.exe`) with custom Models folder selection, Desktop/Start Menu shortcuts, and safe uninstall that preserves user projects and models unless explicitly confirmed.
- **Commercial 4-Area UI/UX Redesign**: Clean dark theme, 5-step interactive workflow stepper, collapsible Sidebar/Voices/Settings/Waveform/Progress/Audition panels, responsive fit across **1920×1080**, **1600×900**, and **1366×768**.
- **33+ Khmer Voice Character Library**: 15 named Khmer Male characters, 15 named Khmer Female characters, plus Young Boy, Young Girl, and Cartoon archetypes across 13 filterable Khmer categories, Recently Used tracking, and 4-voice side-by-side comparison.
- **Single Voice Identity Anchor Locking & Multi-Voice Mode**: Persistent per-voice anchor clips eliminate sentence-to-sentence voice drift; Multi-Voice mode enforces manual character mapping with zero random fallback and optional per-character WAV track export.
- **GPU Performance Optimization**: Active-prefix fused SDPA patch, low-VRAM 6 GB layout (`4.435 GB` steady peak on RTX 4050), tokenizer-aware Khmer chunking with dynamic KV cache (`2048` slots), Fast/Balanced/High Quality render modes, LRU `CacheManager`, and serialized `RenderQueueService`.
- **CI/CD & Documentation**: GitHub Actions Windows build/release workflow (`.github/workflows/build-windows.yml`), PDF Installation Guide, User Guide, and Troubleshooting Guide.

### Fixed
- Eliminated VoxCPM 2 sentence-to-sentence voice drift on long Khmer/English scripts.
- Fixed Khmer KV-cache overflow (`1024 vs 1171` tensor mismatch) via dynamic cache expansion and token-budget chunking.
- Fixed SQLite `WinError 32` file lock during project deletion and temp cleanup.
- Fixed subprocess console window flashes when invoking FFmpeg from a windowed GUI executable.
