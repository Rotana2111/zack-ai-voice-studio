@echo off
setlocal
cd /d "%~dp0\.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m app.main
) else (
    python -m app.main
)
if errorlevel 1 (
    echo.
    echo [ZACK AI VOICE STUDIO] Exited with an error.
    pause
)
