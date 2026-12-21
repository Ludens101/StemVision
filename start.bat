@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   StemVision v2 — Local AI Studio (Demucs + Basic Pitch + Whisper)
echo   http://127.0.0.1:8000
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
    echo   StemVision is not installed yet. Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" server.py --open
pause
