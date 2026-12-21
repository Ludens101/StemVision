@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   StemVision — Local AI Studio Setup (Windows)
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment...
    python -m venv .venv || goto :failed
)

echo [2/4] Installing PyTorch (CUDA 12.8 — compatible with RTX 30/40/50 series)...
echo       (If you do not have an NVIDIA GPU, edit this line to remove --index-url)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 || goto :failed

echo [3/4] Installing Demucs, Faster-Whisper, ONNX Runtime, Librosa, FastAPI...
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed

echo [4/4] Installing Spotify Basic Pitch (ONNX mode, no TensorFlow)...
".venv\Scripts\python.exe" -m pip install --no-deps basic-pitch || goto :failed

echo.
echo ============================================================
echo   Setup complete! Run start.bat to launch StemVision.
echo ============================================================
pause
exit /b 0

:failed
echo.
echo   Setup stopped: the last step failed. Read the error above, fix it, then run setup.bat again.
pause
exit /b 1
