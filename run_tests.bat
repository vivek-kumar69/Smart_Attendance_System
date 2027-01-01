@echo off
REM Runs the automated test suite (no webcam needed).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run start.bat once first to create the environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pytest -v
pause
