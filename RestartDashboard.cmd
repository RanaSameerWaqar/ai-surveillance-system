@echo off
setlocal
cd /d "%~dp0"
call StopDashboard.cmd
if errorlevel 1 exit /b 1
call Dashboard.cmd
