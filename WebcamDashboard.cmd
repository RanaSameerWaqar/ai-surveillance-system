@echo off
setlocal
cd /d "%~dp0"
rem Run independently of the SAP Room recorder and its credentials.
if not exist ".runtime\Scripts\python.exe" (
    python -m venv .runtime || goto failed
)
set "PY=%~dp0.runtime\Scripts\python.exe"
"%PY%" -c "import cv2,numpy" 2>nul
if errorlevel 1 (
    "%PY%" -m pip install -r requirements.txt || goto failed
)
set "INDEX=%~1"
if not defined INDEX set "INDEX=0"
"%PY%" -u -m surveillance.dashboard --webcam "%INDEX%"
if errorlevel 1 goto failed
exit /b 0
:failed
echo Webcam dashboard failed. Check the message above.
pause
exit /b 1
