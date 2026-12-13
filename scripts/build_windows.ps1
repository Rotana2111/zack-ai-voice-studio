<#
.SYNOPSIS
    Build & package ZACK AI VOICE STUDIO v2.0.0 standalone Windows EXE, distribution folder,
    PDF documentation, SHA256 checksums, and optional Inno Setup 6 installer.
.PARAMETER Edition
    GPU (CUDA 12.1) or CPU
.PARAMETER BundleFFmpeg
    Copy local ffmpeg.exe into app/bin/ so MP3/MP4 export works without system FFmpeg
.PARAMETER SkipBuild
    Skip PyInstaller step and only assemble release folder / docs / installer from existing dist/
#>
param(
    [ValidateSet("GPU", "CPU")]
    [string]$Edition = "GPU",
    [switch]$BundleFFmpeg,
    [switch]$SkipBuild,
    [switch]$Incremental
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

$Py = "$RootDir\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

Write-Host "=== ZACK AI VOICE STUDIO v2.0.0 Windows Builder ($Edition Edition) ===" -ForegroundColor Cyan

# 1. Ensure studio icon exists
if (-not (Test-Path "$RootDir\app\assets\zack_studio.ico")) {
    Write-Host "Generating application icon..." -ForegroundColor Yellow
    & $Py "$RootDir\scripts\generate_icon.py"
}

# 2. Build standalone executable with PyInstaller
if (-not $SkipBuild) {
    $env:ZACK_BUILD_EDITION = $Edition
    Write-Host "Running PyInstaller build (One-Folder distribution)..." -ForegroundColor Cyan
    $pyiArgs = @("-m", "PyInstaller", "--noconfirm")
    if (-not $Incremental) { $pyiArgs += "--clean" }
    $pyiArgs += "$RootDir\installer\ZACK_AI_VOICE_STUDIO.spec"
    & $Py @pyiArgs
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed with exit code $LASTEXITCODE" }
}

$DistApp = "$RootDir\dist\ZACK_AI_VOICE_STUDIO"
if (-not (Test-Path "$DistApp\ZACK_AI_VOICE_STUDIO.exe")) {
    throw "Expected executable not found at $DistApp\ZACK_AI_VOICE_STUDIO.exe"
}

# Write build edition marker beside the EXE (UTF-8 without BOM)
[System.IO.File]::WriteAllText("$DistApp\edition.txt", "$Edition Edition", (New-Object System.Text.UTF8Encoding($false)))

# Optional FFmpeg bundling
if ($BundleFFmpeg) {
    $ff = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($ff) {
        $binDir = "$DistApp\bin"
        New-Item -ItemType Directory -Force -Path $binDir | Out-Null
        Copy-Item -Path $ff.Source -Destination "$binDir\ffmpeg.exe" -Force
        Write-Host "Bundled ffmpeg.exe into $binDir" -ForegroundColor Green
    } else {
        Write-Warning "BundleFFmpeg requested, but ffmpeg.exe was not found on PATH."
    }
}

# 3. Assemble clean release directory structure
$RelRoot = "$RootDir\release\ZACK_AI_VOICE_STUDIO"
$RelApp = "$RelRoot\app"
$RelModels = "$RelRoot\Models"
$RelConfig = "$RelRoot\Config"
$RelLogs = "$RelRoot\Logs"
$RelDocs = "$RelRoot\Documentation"
$RelInstaller = "$RelRoot\Installer"

foreach ($d in @($RelRoot, $RelModels, $RelConfig, $RelLogs, $RelDocs, $RelInstaller)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

Write-Host "Assembling release folder at $RelRoot ..." -ForegroundColor Cyan
if (Test-Path $RelApp) { Remove-Item -Recurse -Force $RelApp }
Copy-Item -Path $DistApp -Destination $RelApp -Recurse -Force

# Models README (large model checkpoints are strictly external)
$ModelsReadme = @"
ZACK AI VOICE STUDIO v2.0.0 — AI Models Directory Guide
=======================================================

Large AI model weights are intentionally kept outside ZACK_AI_VOICE_STUDIO.exe
so the application stays portable, updates cleanly, and respects model licenses.

Recommended Primary Model (Multilingual + Khmer 48 kHz):
--------------------------------------------------------
Model:   VoxCPM 2 (openbmb/VoxCPM2)
License: Apache-2.0 (Commercial use permitted)
Folder:  Models\voxcpm2\
Size:    ~4.9 GB
URL:     https://huggingface.co/openbmb/VoxCPM2

How to Install Models:
----------------------
1. Launch ZACK AI VOICE STUDIO -> open 'AI Models Manager' in the sidebar.
2. Click Download for VoxCPM 2 (downloads only with your explicit action), OR
3. Manually copy an existing 'voxcpm2' folder into:
     %LOCALAPPDATA%\ZACK AI VOICE STUDIO\Models\voxcpm2
   or point Settings -> AI Models Directory to your existing Models folder.

Optional Models (Check Licenses Before Commercial Use):
-------------------------------------------------------
- Kokoro-82M (Apache-2.0) — Fast English/multilingual TTS (No Khmer)
- Piper TTS (MIT) — Lightweight offline CPU ONNX voices
- F5-TTS (MIT) — Expressive zero-shot cloning
- Faster-Whisper (MIT) — Local Speech-to-Text transcription
- XTTS-v2 (CPML — NON-COMMERCIAL LICENSE)
"@
Set-Content -Path "$RelModels\README_MODELS.txt" -Value $ModelsReadme -Encoding UTF8

# Generate crisp PDF documentation
Write-Host "Generating PDF documentation..." -ForegroundColor Cyan
& $Py "$RootDir\scripts\build_docs_pdf.py" "$RelDocs"

# Copy top-level release files
foreach ($f in @("README.md", "CHANGELOG.md", "requirements.txt", "requirements-gpu.txt", "requirements-cpu.txt")) {
    if (Test-Path "$RootDir\$f") { Copy-Item "$RootDir\$f" "$RelRoot\$f" -Force }
}
if (Test-Path "$RootDir\LICENSE") { Copy-Item "$RootDir\LICENSE" "$RelRoot\LICENSE" -Force }

# 4. Compile Inno Setup 6 installer if ISCC.exe is installed
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { $Iscc = $cmd.Source }
}

if ($Iscc) {
    Write-Host "Compiling Windows Installer (ZACK_AI_VOICE_STUDIO_SETUP.exe) via $Iscc ..." -ForegroundColor Cyan
    & $Iscc "/DBuildEdition=$Edition" "$RootDir\installer\zack_ai_voice_studio.iss"
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed with exit code $LASTEXITCODE" }
} else {
    Write-Warning "Inno Setup 6 (ISCC.exe) not installed. Standalone distribution is ready at $RelRoot."
}

# 5. Generate SHA256 checksums for release binaries
$Checksums = @()
$ExeFile = "$RelApp\ZACK_AI_VOICE_STUDIO.exe"
if (Test-Path $ExeFile) {
    $h = (Get-FileHash $ExeFile -Algorithm SHA256).Hash
    $Checksums += "$h  app/ZACK_AI_VOICE_STUDIO.exe"
}
if (Test-Path $RelInstaller) {
    Get-ChildItem -Path $RelInstaller -File | Sort-Object Name | ForEach-Object {
        $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash
        $Checksums += "$h  Installer/$($_.Name)"
    }
}
Set-Content -Path "$RelRoot\SHA256SUMS.txt" -Value ($Checksums -join "`r`n") -Encoding UTF8

Write-Host "Build & release packaging complete: $RelRoot" -ForegroundColor Green
