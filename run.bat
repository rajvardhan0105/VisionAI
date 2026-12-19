@echo off
setlocal EnableExtensions
title VisionAI - Multimodal Assistive Vision Studio
color 0B
set TF_ENABLE_ONEDNN_OPTS=0
set TF_CPP_MIN_LOG_LEVEL=3
set USE_TF=0
set TRANSFORMERS_NO_TF=1
set HF_HUB_DISABLE_TELEMETRY=1
set GRADIO_ANALYTICS_ENABLED=False
set PYTHONUNBUFFERED=1
cls
echo ===============================================================
echo              VISIONAI - MULTIMODAL ASSISTIVE VISION STUDIO
echo       High-Accuracy Scene Intelligence for Low-Vision Users
echo ===============================================================
echo.
cd /d "%~dp0"

set "PY_EXE="
set "PY_ARGS="

if exist ".venv\Scripts\python.exe" (
    echo  [*] Using virtual environment: .venv
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    echo  [*] Using virtual environment: venv
    set "PY_EXE=%~dp0venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if %ERRORLEVEL% EQU 0 (
        python --version >nul 2>&1
        if %ERRORLEVEL% EQU 0 (
            set "PY_EXE=python"
        )
    )
    if not defined PY_EXE (
        where py >nul 2>&1
        if %ERRORLEVEL% EQU 0 (
            py -3 --version >nul 2>&1
            if %ERRORLEVEL% EQU 0 (
                set "PY_EXE=py"
                set "PY_ARGS=-3"
            )
        )
    )
)

if not defined PY_EXE (
    echo [!] Python 3.10+ was not found in PATH.
    echo [*] Please install Python 3.10+ from python.org and enable "Add to PATH".
    echo.
    pause
    exit /b 1
)

echo  [*] Verifying Python runtime:
"%PY_EXE%" %PY_ARGS% --version

echo  [*] Fast-checking core dependencies...
"%PY_EXE%" %PY_ARGS% -c "import importlib.util, importlib.metadata, sys; mods=['gradio','edge_tts','transformers','torch','torchvision','timm','PIL','einops','numpy','accelerate','cv2','rapidocr_onnxruntime','plotly']; missing=[m for m in mods if importlib.util.find_spec(m) is None]; print('Missing packages:', ', '.join(missing)) if missing else None; sys.exit(2 if missing else 0)"
set "DEP_RC=%ERRORLEVEL%"

if %DEP_RC% EQU 2 (
    echo  [*] Installing missing dependencies from requirements.txt...
    "%PY_EXE%" %PY_ARGS% -m pip install -r "%~dp0requirements.txt"
    if %ERRORLEVEL% NEQ 0 (
        echo [!] Failed to install dependencies. Please verify your Python/pip setup.
        pause
        exit /b 1
    )
) else if %DEP_RC% NEQ 0 (
    echo [!] Dependency check failed with code %DEP_RC%.
    pause
    exit /b 1
)

"%PY_EXE%" %PY_ARGS% -c "import importlib.metadata, re, sys; v=tuple(int(m.group(1)) for x in importlib.metadata.version('edge-tts').split('.')[:3] if (m:=re.match(r'(\d+)', x))); sys.exit(0 if v>=(7,3,1) else 1)" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo  [*] Upgrading edge-tts to ^>=7.3.1...
    "%PY_EXE%" %PY_ARGS% -m pip install --upgrade "edge-tts>=7.3.1"
)

echo  [*] Clearing stale listener on port 7860 if any...
for /f "tokens=5" %%a in ('netstat -ano -p TCP 2^>nul ^| findstr ":7860 " ^| findstr LISTENING') do (
    taskkill /F /PID %%a >nul 2>&1
)

echo.
echo ===============================================================
echo  Status: Starting VisionAI Server...
echo  Local URL: http://127.0.0.1:7860 (auto-fallback if busy)
echo.
echo  Browser Keyboard Controls:
echo    [D] Describe Scene       [N] Navigation ^& Hazard Scan
echo    [O] Hybrid OCR           [R] Toggle Realtime Mode
echo    [P] Repeat Spoken Audio  [Esc] Stop All Audio / Realtime
echo    [V] Voice Assistant      (Hands-free Voice Commands)
echo.
echo  Note: Loading AI engines takes ~4-8 seconds on first boot.
echo        Your browser will open automatically once ready!
echo ===============================================================
echo.

"%PY_EXE%" %PY_ARGS% -u "%~dp0app.py"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] VisionAI exited with error code: %ERRORLEVEL%
    echo [*] Review the traceback above for troubleshooting.
    pause
)
