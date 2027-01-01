@echo off
REM ---------------------------------------------------------------
REM  Smart Attendance System - Windows launcher
REM  First run: creates a virtual environment and installs packages.
REM  Usage:  start.bat            (built-in webcam)
REM          start.bat --camera 1 (second / USB webcam)
REM ---------------------------------------------------------------
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3.12"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY (
  echo Python 3.10+ was not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv || goto :fail
  echo Installing dependencies ^(first run only, needs internet once^)...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
)

if not exist "models\face_recognition_sface_2021dec.onnx" (
  echo Downloading the pretrained face models ^(once, about 37 MB^)...
  ".venv\Scripts\python.exe" scripts\download_models.py || goto :fail
)
if not exist "models\face_detection_yunet_2023mar.onnx" (
  ".venv\Scripts\python.exe" scripts\download_models.py || goto :fail
)

".venv\Scripts\python.exe" run.py %*
goto :eof

:fail
echo.
echo Setup failed. See the messages above and the Troubleshooting section of README.md.
pause
exit /b 1
