@echo off
setlocal
cd /d "%~dp0"
if not exist ".runtime\Scripts\python.exe" (
    python -m venv .runtime || goto failed
)
set "PY=.runtime\Scripts\python.exe"
"%PY%" -c "import numpy, cv2" 2>nul
if errorlevel 1 (
    "%PY%" -m pip install -r requirements.txt || goto failed
)
if "%~1"=="" (
    "%PY%" -u -m surveillance.monitor --source 0
) else (
    "%PY%" -u -m surveillance.monitor --source "%~1"
)
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start or read the source. Check the error above.
pause
exit /b 1
