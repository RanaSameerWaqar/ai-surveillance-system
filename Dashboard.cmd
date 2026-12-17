@echo off
setlocal
cd /d "%~dp0"
if not exist ".runtime\Scripts\python.exe" python -m venv .runtime
".runtime\Scripts\python.exe" -c "import cv2" 2>nul || ".runtime\Scripts\python.exe" -m pip install -r requirements.txt
".runtime\Scripts\python.exe" -m surveillance.dashboard
if errorlevel 1 pause
