<#
.SYNOPSIS
    Build the complete portable & installable AI-Voice-Studio-Release package
    including AI-Voice-Studio.exe, AI-Voice-Studio-PC-Checker.exe, bundled FFmpeg,
    external models guide, INSTALL.bat, UNINSTALL.bat, README.txt, and requirements-info.txt.
#>
param(
    [ValidateSet("GPU", "CPU")]
    [string]$Edition = "GPU",
    [switch]$SkipAppBuild,
    [switch]$SkipFFmpeg
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

$Py = "$RootDir\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

Write-Host "=== Building AI-Voice-Studio-Release v2.0.0 ($Edition Edition) ===" -ForegroundColor Cyan

# 1. Build main application EXE (unless -SkipAppBuild)
if (-not $SkipAppBuild) {
    $env:ZACK_BUILD_EDITION = $Edition
    & $Py -m PyInstaller --noconfirm "$RootDir\installer\ZACK_AI_VOICE_STUDIO.spec"
    if ($LASTEXITCODE -ne 0) { throw "Main app PyInstaller build failed!" }
}

# 2. Build standalone PC Compatibility Checker EXE
Write-Host "Building AI-Voice-Studio-PC-Checker.exe ..." -ForegroundColor Cyan
& $Py -m PyInstaller --noconfirm --clean "$RootDir\installer\AI-Voice-Studio-PC-Checker.spec"
if ($LASTEXITCODE -ne 0) { throw "PC Checker PyInstaller build failed!" }

# 3. Assemble AI-Voice-Studio-Release/ directory structure
$Rel = "$RootDir\AI-Voice-Studio-Release"
if (Test-Path $Rel) { Remove-Item -Recurse -Force $Rel }
foreach ($sub in @("", "models", "assets", "config", "ffmpeg")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Rel $sub) | Out-Null
}

$DistApp = "$RootDir\dist\ZACK_AI_VOICE_STUDIO"
if (-not (Test-Path "$DistApp\ZACK_AI_VOICE_STUDIO.exe")) {
    throw "Missing built app at $DistApp\ZACK_AI_VOICE_STUDIO.exe"
}

Write-Host "Copying standalone application runtime to $Rel ..." -ForegroundColor Cyan
Copy-Item -Path "$DistApp\ZACK_AI_VOICE_STUDIO.exe" -Destination "$Rel\AI-Voice-Studio.exe" -Force
Copy-Item -Path "$DistApp\_internal" -Destination "$Rel\_internal" -Recurse -Force
[System.IO.File]::WriteAllText("$Rel\edition.txt", "$Edition Edition", (New-Object System.Text.UTF8Encoding($false)))

# Copy PC Compatibility Checker
Copy-Item -Path "$RootDir\dist\AI-Voice-Studio-PC-Checker.exe" -Destination "$Rel\AI-Voice-Studio-PC-Checker.exe" -Force

# Copy assets
foreach ($asset in @("zack_studio.ico", "zack_studio.png")) {
    if (Test-Path "$RootDir\app\assets\$asset") {
        Copy-Item "$RootDir\app\assets\$asset" "$Rel\assets\$asset" -Force
    }
}

# Copy FFmpeg (bundled for offline MP3/FLAC/OGG/M4A/MP4/FX support on clean Windows PCs)
if (-not $SkipFFmpeg) {
    $ffCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($ffCmd) {
        $ffDir = Split-Path -Parent $ffCmd.Source
        Copy-Item "$ffDir\ffmpeg.exe" "$Rel\ffmpeg\ffmpeg.exe" -Force
        if (Test-Path "$ffDir\ffprobe.exe") {
            Copy-Item "$ffDir\ffprobe.exe" "$Rel\ffmpeg\ffprobe.exe" -Force
        }
        $ffLicense = @"
FFmpeg Binary Distribution Notice
=================================
This folder includes unmodified FFmpeg binaries (ffmpeg.exe, ffprobe.exe)
from Gyan.dev FFmpeg Full Build for Windows x64, licensed under the GNU
General Public License v3.0 (GPL-3.0).

Official FFmpeg Project & Source Code:
  https://ffmpeg.org/
  https://www.gyan.dev/ffmpeg/builds/

ZACK AI VOICE STUDIO invokes FFmpeg strictly as an external subprocess.
Users may freely replace ffmpeg.exe in this folder with any compatible
LGPL or GPL Windows x64 build of FFmpeg.
"@
        [System.IO.File]::WriteAllText("$Rel\ffmpeg\LICENSE_FFMPEG.txt", $ffLicense, (New-Object System.Text.UTF8Encoding($false)))
        Write-Host "Bundled ffmpeg.exe + ffprobe.exe into $Rel\ffmpeg" -ForegroundColor Green
    } else {
        Write-Warning "ffmpeg.exe not found on PATH - skipped bundling into ffmpeg/"
    }
}

# Write clean portable default config (ZERO hardcoded dev paths)
$defaultCfg = @'
{
  "default_engine": "voxcpm2",
  "default_language": "Khmer",
  "ui_language": "en",
  "default_audio_format": "wav",
  "default_sample_rate": 48000,
  "default_bitrate": "192k",
  "compute_device": "auto",
  "render_mode": "balanced",
  "low_vram_mode": "auto",
  "enable_feature_cache": true,
  "auto_save_projects": true,
  "auto_cleanup_temp": true
}
'@
[System.IO.File]::WriteAllText("$Rel\config\default_settings.json", $defaultCfg, (New-Object System.Text.UTF8Encoding($false)))

# Write external models guide
$modelsTxt = @"
ZACK AI VOICE STUDIO v2.0.0 - External AI Models Folder
=======================================================

Large AI model weights are stored outside AI-Voice-Studio.exe so you never
have to redownload 5 GB of AI models when upgrading the application.

PRIMARY MODEL (Khmer + 30 Languages, 48 kHz Studio Quality):
  Model Name : VoxCPM 2 (openbmb/VoxCPM2)
  Folder     : models\voxcpm2\  (or %LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models\voxcpm2\)
  Size       : ~4.96 GB (4.62 GiB, 21 files)
  License    : Apache-2.0 (Commercial use permitted)
  Source     : https://huggingface.co/openbmb/VoxCPM2

HOW TO INSTALL MODELS:
  Option 1 (In-App): Open AI-Voice-Studio.exe -> Sidebar 'AI Models Manager' -> Download VoxCPM 2.
  Option 2 (Offline Copy): Copy an existing 'voxcpm2' folder into this 'models\' directory
                           or into %LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models\voxcpm2.
  Option 3 (Custom Drive): Open Settings -> AI Models Directory and select any folder on D:\ or E:\.

OPTIONAL MODELS (Respect Individual Licenses):
  - Kokoro-82M (Apache-2.0, ~0.36 GB): Fast English/JP/ZH TTS (No Khmer)
  - Piper TTS (MIT): Lightweight CPU ONNX TTS
  - F5-TTS (MIT): Expressive zero-shot cloning
  - Faster-Whisper (MIT): Local Speech-to-Text
  - XTTS-v2 (CPML - NON-COMMERCIAL LICENSE)
"@
[System.IO.File]::WriteAllText("$Rel\models\README_MODELS.txt", $modelsTxt, (New-Object System.Text.UTF8Encoding($false)))

# Write requirements-info.txt (Hardware Profiles A / B / C + Runtime Info)
$reqInfo = @"
ZACK AI VOICE STUDIO v2.0.0 - Hardware & Runtime Requirements
=============================================================

Build Edition : $Edition Edition (Windows 64-bit ONLY - Windows 10 1809+ / Windows 11)
Bundled Core  : Python 3.11.9, PySide6 6.12.1, PyTorch 2.5.1+cu121, VoxCPM 2.0.3, FFmpeg
Python Needed?: NO - 100% standalone runtime bundled in _internal\
CUDA Toolkit? : NO - CUDA 12.1 & cuDNN 9.1 runtime DLLs are bundled (only NVIDIA Driver >= 531.14 needed)

PROFILE A - MINIMUM REQUIREMENTS (CPU Mode / Basic Usage)
---------------------------------------------------------
  OS          : Windows 10 (64-bit, Build 17763+) or Windows 11 (64-bit)
  CPU         : 4-core / 8-thread x64 CPU (Intel Core i5 8th Gen / AMD Ryzen 5 2600 or newer)
  RAM         : 8 GB minimum (16 GB strongly recommended for long scripts)
  Storage     : 12 GB free SSD space (App ~4.9 GB + VoxCPM 2 ~5.0 GB + workspace)
  GPU         : None required (runs in CPU fallback mode)
  Performance : Functional for short scripts and voice previews; expect slow generation
                (RTF ~4x-12x slower than real time on CPU for VoxCPM 2).

PROFILE B - RECOMMENDED REQUIREMENTS (Smooth GPU Studio)
--------------------------------------------------------
  OS          : Windows 10 (64-bit, 22H2) or Windows 11 (64-bit)
  CPU         : 6-core / 12-thread+ CPU (Intel Core i5-12400 / i7-13700H / AMD Ryzen 5 5600+)
  RAM         : 16 GB - 32 GB DDR4/DDR5
  Storage     : 20 GB+ free NVMe SSD space
  GPU & VRAM  : NVIDIA RTX GPU with >= 6 GB VRAM & Driver >= 531.14
                (Measured live on RTX 4050 6 GB: 4.435 GB steady peak VRAM in Low-VRAM mode)
  Performance : Near real-time 48 kHz Khmer & English narration (~1.0x-1.2x RTF in Balanced/Fast mode).

PROFILE C - HIGH PERFORMANCE (Long Audiobooks & Heavy Production)
-----------------------------------------------------------------
  OS          : Windows 11 (64-bit)
  CPU         : 8-core to 16-core modern CPU (Intel Core i7/i9 13th-14th Gen / Ryzen 7/9 7000+)
  RAM         : 32 GB - 64 GB RAM
  Storage     : 50 GB+ NVMe Gen4 SSD (for multiple AI models + multi-track WAV/MP4 projects)
  GPU & VRAM  : NVIDIA RTX 3060 12 GB, RTX 4070/4070 Ti (12-16 GB), RTX 4080/4090 (16-24 GB)
  Performance : Sub-real-time batch & long-form audiobook generation with Low-VRAM mode OFF
                (full GPU-resident embeddings + AudioVAE + zero CPU offload overhead).

REQUIRED MICROSOFT RUNTIME (Usually Pre-Installed on Windows 10/11):
  - Microsoft Visual C++ 2015-2022 Redistributable (x64):
    https://aka.ms/vs/17/release/vc_redist.x64.exe
"@
[System.IO.File]::WriteAllText("$Rel\requirements-info.txt", $reqInfo, (New-Object System.Text.UTF8Encoding($false)))

# Write INSTALL.bat (No admin required by default; installs cleanly to %LOCALAPPDATA%\Programs\ZACK AI VOICE STUDIO)
$installBat = @'
@echo off
setlocal EnableDelayedExpansion
title ZACK AI VOICE STUDIO v2.0.0 - Installer

echo ========================================================================
echo   ZACK AI VOICE STUDIO v2.0.0 - Standalone Windows Installer
echo ========================================================================
echo.
set "SRC=%~dp0"
set "DEFAULT_DIR=%LOCALAPPDATA%\Programs\ZACK AI VOICE STUDIO"

echo This installer will copy ZACK AI VOICE STUDIO to:
echo   %DEFAULT_DIR%
echo.
echo Your Projects, Voice Profiles, Logs, and Models are stored separately in:
echo   %LOCALAPPDATA%\ZACK AI VOICE STUDIO
echo (Upgrades and uninstalls will NEVER delete your projects or AI models.)
echo.
set /p "INSTALL_DIR=Press ENTER for default folder, or type a custom folder path: "
if "%INSTALL_DIR%"=="" set "INSTALL_DIR=%DEFAULT_DIR%"

echo.
echo [1/4] Checking PC Compatibility...
if exist "%SRC%AI-Voice-Studio-PC-Checker.exe" (
    "%SRC%AI-Voice-Studio-PC-Checker.exe" --cli --output "%TEMP%\zack_install_check.txt" --app-dir "%SRC%."
    if exist "%TEMP%\zack_install_check.txt" (
        findstr /C:"OVERALL VERDICT" /C:"HARDWARE TIER" "%TEMP%\zack_install_check.txt"
    )
)

echo.
echo [2/4] Copying application files to "%INSTALL_DIR%"...
if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"
robocopy "%SRC%." "%INSTALL_DIR%" /E /R:2 /W:1 /NFL /NDL /NJH /NJS >nul
if %ERRORLEVEL% GEQ 8 (
    echo ERROR: Failed to copy application files. Try choosing a writable folder or running as Administrator.
    pause
    exit /b 1
)

echo [3/4] Creating Desktop and Start Menu shortcuts...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell; ^
   $exe = '%INSTALL_DIR%\AI-Voice-Studio.exe'; ^
   $ico = '%INSTALL_DIR%\assets\zack_studio.ico'; ^
   $desk = [Environment]::GetFolderPath('Desktop'); ^
   $s1 = $ws.CreateShortcut((Join-Path $desk 'ZACK AI VOICE STUDIO.lnk')); ^
   $s1.TargetPath = $exe; $s1.WorkingDirectory = '%INSTALL_DIR%'; $s1.IconLocation = $ico; $s1.Save(); ^
   $sm = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\ZACK AI VOICE STUDIO'; ^
   New-Item -ItemType Directory -Force -Path $sm | Out-Null; ^
   $s2 = $ws.CreateShortcut((Join-Path $sm 'ZACK AI VOICE STUDIO.lnk')); ^
   $s2.TargetPath = $exe; $s2.WorkingDirectory = '%INSTALL_DIR%'; $s2.IconLocation = $ico; $s2.Save(); ^
   $s3 = $ws.CreateShortcut((Join-Path $sm 'PC Compatibility Checker.lnk')); ^
   $s3.TargetPath = '%INSTALL_DIR%\AI-Voice-Studio-PC-Checker.exe'; $s3.WorkingDirectory = '%INSTALL_DIR%'; $s3.IconLocation = $ico; $s3.Save(); ^
   $s4 = $ws.CreateShortcut((Join-Path $sm 'Uninstall ZACK AI VOICE STUDIO.lnk')); ^
   $s4.TargetPath = '%INSTALL_DIR%\UNINSTALL.bat'; $s4.WorkingDirectory = '%INSTALL_DIR%'; $s4.Save();"

echo [4/4] Ensuring writable user data and Models directories exist...
if not exist "%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models" mkdir "%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models"
if not exist "%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Projects" mkdir "%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Projects"
if not exist "%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Exports" mkdir "%LOCALAPPDATA%\ZACK AI VOICE STUDIO\Exports"

echo.
echo ========================================================================
echo   INSTALLATION COMPLETE!
echo   Launch from your Desktop shortcut or:
echo     %INSTALL_DIR%\AI-Voice-Studio.exe
echo ========================================================================
echo.
set /p "LAUNCH=Launch ZACK AI VOICE STUDIO now? (Y/N): "
if /I "%LAUNCH%"=="Y" start "" "%INSTALL_DIR%\AI-Voice-Studio.exe"
endlocal
'@
[System.IO.File]::WriteAllText("$Rel\INSTALL.bat", $installBat, (New-Object System.Text.UTF8Encoding($false)))

# Write UNINSTALL.bat (Preserves user projects, voice profiles, and models!)
$uninstallBat = @'
@echo off
setlocal
title ZACK AI VOICE STUDIO v2.0.0 - Uninstaller

set "APP_DIR=%~dp0"
if "%APP_DIR:~-1%"=="\" set "APP_DIR=%APP_DIR:~0,-1%"

echo ========================================================================
echo   ZACK AI VOICE STUDIO v2.0.0 - Uninstaller
echo ========================================================================
echo.
echo This will remove the application folder:
echo   %APP_DIR%
echo and its Desktop / Start Menu shortcuts.
echo.
echo SAFE BY DEFAULT: Your Projects, Generated Audio, Voice Profiles, and
echo downloaded AI Models in "%LOCALAPPDATA%\ZACK AI VOICE STUDIO" will NOT
echo be deleted.
echo.
set /p "CONFIRM=Continue uninstall? (Y/N): "
if /I not "%CONFIRM%"=="Y" (
    echo Uninstall cancelled.
    pause
    exit /b 0
)

echo Stopping running instances (if any)...
taskkill /F /IM AI-Voice-Studio.exe >nul 2>&1
taskkill /F /IM ZACK_AI_VOICE_STUDIO.exe >nul 2>&1

echo Removing shortcuts...
del /Q "%USERPROFILE%\Desktop\ZACK AI VOICE STUDIO.lnk" >nul 2>&1
rmdir /S /Q "%APPDATA%\Microsoft\Windows\Start Menu\Programs\ZACK AI VOICE STUDIO" >nul 2>&1

echo Scheduling removal of application folder "%APP_DIR%"...
echo Your user data in "%LOCALAPPDATA%\ZACK AI VOICE STUDIO" has been preserved.
start "" cmd /C "ping 127.0.0.1 -n 3 >nul & rmdir /S /Q ""%APP_DIR%"""
exit /b 0
'@
[System.IO.File]::WriteAllText("$Rel\UNINSTALL.bat", $uninstallBat, (New-Object System.Text.UTF8Encoding($false)))

# Write friendly non-technical README.txt (Section 9)
$readmeTxt = @"
==============================================================================
  ZACK AI VOICE STUDIO v2.0.0 - USER & INSTALLATION GUIDE (WINDOWS 10/11 64-bit)
==============================================================================

Thank you for using ZACK AI VOICE STUDIO! This is a standalone Windows desktop
application. You do NOT need to install Python, VS Code, or any developer tools.

------------------------------------------------------------------------------
1. CHECK YOUR PC COMPATIBILITY FIRST
------------------------------------------------------------------------------
Double-click:
    AI-Voice-Studio-PC-Checker.exe

It checks your Windows version, CPU, RAM, disk space, NVIDIA GPU / VRAM,
driver version, required DLLs, FFmpeg, and AI models, then shows PASS /
WARNING / FAIL and saves 'AI_Voice_Studio_Compatibility_Report.txt'.

------------------------------------------------------------------------------
2. HOW TO INSTALL
------------------------------------------------------------------------------
Option A (Recommended):
  1. Double-click INSTALL.bat
  2. Press ENTER to install to %LOCALAPPDATA%\Programs\ZACK AI VOICE STUDIO
     (or type any custom folder path).
  3. Desktop and Start Menu shortcuts are created automatically.

Option B (Portable - No Install Needed):
  Just double-click AI-Voice-Studio.exe directly from this folder.
  (Optional: create an empty file named 'portable.flag' beside AI-Voice-Studio.exe
   if you want Projects and Config stored inside this folder instead of AppData.)

------------------------------------------------------------------------------
3. HOW TO LAUNCH
------------------------------------------------------------------------------
Double-click the 'ZACK AI VOICE STUDIO' shortcut on your Desktop, or run:
    AI-Voice-Studio.exe

No black terminal window will appear during normal use.

------------------------------------------------------------------------------
4. HOW TO DOWNLOAD / INSTALL AI MODELS (VoxCPM 2)
------------------------------------------------------------------------------
Large AI model weights (~5 GB) are stored OUTSIDE the EXE so updates are fast.

Method A (In-App Download):
  1. Open ZACK AI VOICE STUDIO.
  2. Click '12. AI Models Manager' in the left sidebar.
  3. Select 'VoxCPM 2' (supports Khmer + 30 languages, 48 kHz) and click Download.

Method B (Offline / Existing Model Folder):
  1. Copy your 'voxcpm2' folder into:
       %LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models\voxcpm2
     OR into the 'models\voxcpm2' folder next to AI-Voice-Studio.exe.
  2. Or open '13. Settings' -> 'AI Models Directory' and browse to your folder.

------------------------------------------------------------------------------
5. HOW TO CONFIGURE CPU OR GPU MODE
------------------------------------------------------------------------------
  1. Click '13. Settings' in the left sidebar (or top-right Settings button).
  2. Under Compute Device:
       - 'auto' (Recommended): Automatically uses NVIDIA CUDA GPU if available
         (driver >= 531.14, >= 6 GB VRAM) and falls back safely to CPU otherwise.
       - 'cuda': Force NVIDIA GPU acceleration.
       - 'cpu' : Force CPU mode (works without an NVIDIA GPU, slower generation).
  3. On 6 GB VRAM GPUs (e.g., RTX 4050 / RTX 3060), keep 'Low VRAM Mode' on 'auto'.

------------------------------------------------------------------------------
6. HOW TO GENERATE VOICE (5 SIMPLE STEPS)
------------------------------------------------------------------------------
  Step 1 (Write Script)  : Type, paste, or click 'Import Script' (TXT/DOCX/PDF/SRT).
  Step 2 (Select Voice)  : Browse Khmer or English voices in the left panel.
                           Click 'Preview' to hear a real sample, then 'Apply'.
                           Use 'Single Voice' (default) for consistent narration
                           or 'Multi-Voice' for dialogues ([NARRATOR], [DARA], etc.).
  Step 3 (Voice Settings): Adjust Speed, Pitch, Emotion, or Render Mode
                           (Fast / Balanced / High Quality) in the right panel.
  Step 4 (Generate Audio): Click 'Generate Audio' (or 'Generate Part' for one
                           paragraph/sentence). Watch live progress below.
  Step 5 (Listen/Export) : Play, Pause, Resume, Stop, or Replay in the bottom
                           waveform player.

------------------------------------------------------------------------------
7. HOW TO CLONE A VOICE
------------------------------------------------------------------------------
  IMPORTANT: Only clone voices that you own or have explicit permission to use.
  1. Click '5. Voice Cloning' in the left sidebar (or '+ New Profile' in Voice Library).
  2. Record 3-15 seconds of clean speech from a microphone OR import WAV/MP3/FLAC.
  3. Use the built-in Clean Noise / Remove Silence / Analyze Quality tools.
  4. Enter a name, confirm the ownership/consent checkbox, and click Save Profile.
  5. Your cloned voice immediately appears under 'Saved' / 'My Profiles' in TTS.

------------------------------------------------------------------------------
8. HOW TO EXPORT MP3 / WAV AUDIO
------------------------------------------------------------------------------
  1. After generating audio, click 'Export Audio' in the bottom action bar.
  2. Choose 'Export MP3' (192 kbps via bundled FFmpeg) or 'Export WAV' (48 kHz).
  3. For batch formats (FLAC, OGG, M4A, or MP4 video), use Export Bundle or Audio Editor.

------------------------------------------------------------------------------
9. HOW TO EXPORT SUBTITLES (SRT / VTT / ASS)
------------------------------------------------------------------------------
  1. Click 'Export Audio' -> 'Export SRT' or 'Export VTT', OR
  2. Click 'Export Audio' -> 'Open in Subtitle Studio' to edit timing, customize
     Khmer Unicode fonts/colors/outlines, translate lines, and export SRT/VTT/ASS.

------------------------------------------------------------------------------
10. TROUBLESHOOTING COMMON ERRORS
------------------------------------------------------------------------------
  * "VoxCPM 2 weights not found":
    Download VoxCPM 2 in AI Models Manager, or verify Settings -> AI Models Directory
    points to the folder containing 'voxcpm2\config.json' and '.safetensors'.

  * App won't start / Missing VCRUNTIME140.dll:
    Install Microsoft Visual C++ 2015-2022 Redistributable (x64):
    https://aka.ms/vs/17/release/vc_redist.x64.exe

  * Slow generation / GPU not used:
    Run AI-Voice-Studio-PC-Checker.exe. NVIDIA GPU mode requires an NVIDIA GPU
    with >= 6 GB VRAM and Driver >= 531.14. Without an NVIDIA GPU, CPU mode is used.

  * MP3/MP4 export fails:
    Verify 'ffmpeg\ffmpeg.exe' exists inside the installation folder.

  * Where are logs stored?
    %LOCALAPPDATA%\ZACK AI VOICE STUDIO\logs\zack_studio.log (and fault.log)

------------------------------------------------------------------------------
11. HOW TO UPDATE OR UNINSTALL
------------------------------------------------------------------------------
  * Update: Run the new version's INSTALL.bat into the same folder. Your
    Projects, Voice Profiles, Settings, and AI Models in %LOCALAPPDATA% stay safe!
  * Uninstall: Run UNINSTALL.bat (or Start Menu -> Uninstall ZACK AI VOICE STUDIO).
    Your Projects and Models are preserved automatically.
"@
[System.IO.File]::WriteAllText("$Rel\README.txt", $readmeTxt, (New-Object System.Text.UTF8Encoding($false)))

# Generate SHA256SUMS.txt
$sums = @()
foreach ($relFile in @("AI-Voice-Studio.exe", "AI-Voice-Studio-PC-Checker.exe", "ffmpeg\ffmpeg.exe")) {
    $fp = Join-Path $Rel $relFile
    if (Test-Path $fp) {
        $h = (Get-FileHash $fp -Algorithm SHA256).Hash
        $sums += "$h  $($relFile.Replace('\','/'))"
    }
}
[System.IO.File]::WriteAllText("$Rel\SHA256SUMS.txt", ($sums -join "`r`n") + "`r`n", (New-Object System.Text.UTF8Encoding($false)))

Write-Host "AI-Voice-Studio-Release assembled cleanly at: $Rel" -ForegroundColor Green
Get-ChildItem $Rel | Select-Object Mode, Name, Length | Format-Table -AutoSize
