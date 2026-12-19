@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [WARN] .venv not found. Run setup_and_launch.bat first, or continuing with system Python...
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0web_v2\launch_v2_studio.ps1"
endlocal
