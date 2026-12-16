@echo off
rem Keep launcher settings local to this process.
setlocal
rem Resolve all paths from the project folder.
cd /d "%~dp0"
rem Check for the private Python environment.
if not exist ".runtime\Scripts\python.exe" (
rem Create the environment on first use.
    python -m venv .runtime || goto failed
)
rem Select the project interpreter.
set "PY=.runtime\Scripts\python.exe"
rem Check that both runtime libraries can load.
"%PY%" -c "import numpy, cv2" 2>nul
rem Install dependencies only if the import check failed.
if errorlevel 1 (
rem Use the versions specified in the project.
    "%PY%" -m pip install -r requirements.txt || goto failed
)
rem Choose between the default camera and a supplied source.
if "%~1"=="" (
rem Launch camera zero with automatic event snapshots.
    "%PY%" -u -m surveillance.monitor --source 0
) else (
rem Preserve spaces in a dropped video path.
    "%PY%" -u -m surveillance.monitor --source "%~1"
)
rem Keep the console open after a failed run.
if errorlevel 1 goto failed
rem Return success on a normal exit.
exit /b 0
:failed
rem Display a troubleshooting hint.
echo Could not start or read the source. Check the error above.
rem Wait for the user to read the error.
pause
rem Pass the failure status to the caller.
exit /b 1
