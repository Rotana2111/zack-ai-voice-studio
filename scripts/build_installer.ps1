# Build standalone Windows executable (PyInstaller) and optional Inno Setup 6 installer
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

$Py = "$RootDir\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

Write-Host "Installing / verifying PyInstaller..." -ForegroundColor Cyan
& $Py -m pip install pyinstaller

Write-Host "Building ZACK AI VOICE STUDIO v2.0 Windows executable..." -ForegroundColor Cyan
& $Py -m PyInstaller `
    --noconfirm `
    --windowed `
    --name "ZackAIVoiceStudio" `
    --add-data "app/ui/theme.qss;app/ui" `
    --add-data "examples;examples" `
    --hidden-import "PySide6.QtMultimedia" `
    --hidden-import "PySide6.QtMultimediaWidgets" `
    --hidden-import "sklearn.cluster" `
    --hidden-import "scipy.signal" `
    app/main.py

$Iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (Test-Path $Iscc) {
    Write-Host "Compiling Inno Setup installer..." -ForegroundColor Cyan
    & $Iscc "$RootDir\installer\zack_ai_voice_studio.iss"
} else {
    Write-Warning "Inno Setup 6 not found at $Iscc. Standalone app folder is ready at dist\ZackAIVoiceStudio\ZackAIVoiceStudio.exe."
}
