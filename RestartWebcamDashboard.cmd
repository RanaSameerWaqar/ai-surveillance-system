@echo off
setlocal
cd /d "%~dp0"
call StopWebcamDashboard.cmd
if errorlevel 1 exit /b 1
call WebcamDashboard.cmd "%~1"
