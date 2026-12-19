@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo  CinemaCore Studio v2.0 Dynamic - One-Click Setup and Launch
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ not found on PATH. Please install Python 3.10-3.12 first.
    pause
    exit /b 1
)

echo %* | findstr /i "--dry-run" >nul
if not errorlevel 1 (
    python tools\auto_setup.py %*
    exit /b %ERRORLEVEL%
)

python tools\auto_setup.py --interactive %*
if errorlevel 1 (
    echo.
    echo [ERROR] Auto-setup exited with errors. Check the report above or hand AGENTS.md to your Coding Agent.
    pause
    exit /b 1
)

echo.
echo Starting CinemaCore Studio v2.0 Dynamic...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0web_v2\launch_v2_studio.ps1"
endlocal
