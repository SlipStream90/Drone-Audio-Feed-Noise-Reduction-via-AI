@echo off
REM Clone-and-run installer for the Drone Audio GCS desktop app.
REM   1. git clone <repo-url>
REM   2. double-click setup.bat  (this file)
REM   3. run the app  OR  build the exe  (see messages at the end)
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo [setup] Python 3.11+ is required: https://www.python.org/downloads/
  echo [setup] Re-run this script after installing Python - tick Add to PATH.
  pause
  exit /b 1
)
python --version

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating virtual environment in .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo [setup] Failed to create .venv - aborting.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
echo [setup] Installing dependencies (this takes a few minutes) ...
python -m pip install --upgrade pip
pip install -r requirements_qt.txt
if errorlevel 1 (
  echo [setup] Dependency install failed - check your network and retry.
  pause
  exit /b 1
)

echo.
echo [setup] DONE. The app is ready.
echo [setup]   Run it (Qt):  python drone_app_qt.py
echo [setup]   Run it (Tk):  python drone_app_tk.py
echo [setup]   Build exe:  build_exe_qt.bat   -^>  dist\DroneAudioQt\DroneAudioQt.exe
echo [setup] NOTE: place your finetuned weights at
echo [setup]   DFN2_finetune\dpdfnet_finetuned (1).pth
echo [setup] for the finetuned AI. Without them the app auto-downloads the
echo [setup] base dpdfnet2 model (~10 MB) on first AI run instead.
pause
