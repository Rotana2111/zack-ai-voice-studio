# ZACK AI VOICE STUDIO v2.0 — Windows 10/11 Setup Script (PowerShell)
param(
    [switch]$Cuda121 = $true,
    [switch]$InstallOptionalRuntimes = $false,
    [switch]$DownloadDefaultModels = $false
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

Write-Host "=== ZACK AI VOICE STUDIO v2.0: Windows Setup ===" -ForegroundColor Cyan

# Check Python 3.11+
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "Python 3.11+ not found in PATH. Install Python 3.11 (64-bit) from python.org first."
}

if (-not (Test-Path "$RootDir\.venv")) {
    Write-Host "Creating virtual environment (.venv)..."
    python -m venv "$RootDir\.venv"
}

& "$RootDir\.venv\Scripts\python.exe" -m pip install --upgrade pip wheel setuptools

if ($Cuda121) {
    Write-Host "Installing PyTorch + TorchAudio with CUDA 12.1 support..."
    & "$RootDir\.venv\Scripts\pip.exe" install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
}

Write-Host "Installing ZACK AI VOICE STUDIO core dependencies..."
& "$RootDir\.venv\Scripts\pip.exe" install -r "$RootDir\requirements.txt"

if ($InstallOptionalRuntimes) {
    Write-Host "Installing recommended local AI runtimes (voxcpm, kokoro, faster-whisper)..." -ForegroundColor Cyan
    & "$RootDir\.venv\Scripts\pip.exe" install voxcpm "kokoro>=0.9.4" faster-whisper
}

# Check FFmpeg
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    Write-Warning "FFmpeg was not found in PATH. Attempting winget install (Gyan.FFmpeg)..."
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install -e --id Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
    }
}

if ($DownloadDefaultModels) {
    Write-Host "Downloading default VoxCPM 2, Kokoro, and Whisper Base models..."
    & "$RootDir\.venv\Scripts\python.exe" "$RootDir\scripts\install_models.py" --engines voxcpm2 kokoro whisper_base silero_vad
}

Write-Host "Setup complete! Run scripts\launch.bat to start ZACK AI VOICE STUDIO." -ForegroundColor Green
