@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ not found on PATH.
    pause
    exit /b 1
)

python adapter\cinemacore_adapter.py --interactive --html compat_report.html --json compat_report.json --open-html %*
echo.
pause
endlocal
