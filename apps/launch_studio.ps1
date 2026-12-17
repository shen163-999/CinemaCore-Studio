# -*- coding: utf-8 -*-
# CinemaCore Studio v1.3 Portable Desktop App Launcher (Port 8199)
$ErrorActionPreference = 'SilentlyContinue'

$ROOT = Split-Path -Parent $PSScriptRoot
$APP  = Join-Path $ROOT "apps\studio_app.py"
$PY   = Join-Path $ROOT ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PY)) {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $PY = $cmdPy.Source }
}
if (-not $PY -or -not (Test-Path -LiteralPath $PY)) {
    Write-Host "[ERROR] Python executable not found. Run setup_and_launch.bat first." -ForegroundColor Red
    exit 1
}
$PORT = 8199
$URL  = "http://127.0.0.1:$PORT/"
$EXPECTED_VERSION = "CinemaCore Studio v1.3"

function Get-StudioStatus([string]$u) {
    try {
        return Invoke-RestMethod -Uri "${u}api/status" -TimeoutSec 2
    } catch { return $null }
}

function Stop-PortListener([int]$p) {
    try {
        $conns = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction Stop
        foreach ($c in $conns) {
            if ($c.OwningProcess -gt 4) {
                $proc = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
                if ($proc -and $proc.ProcessName -match '^python') {
                    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
                }
            }
        }
    } catch {}
}

$needStart = $true
$st = Get-StudioStatus $URL
if ($st -and $st.ok -and $st.version -eq $EXPECTED_VERSION) {
    $needStart = $false
} elseif ($st -or (Get-NetTCPConnection -LocalPort $PORT -State Listen -ErrorAction SilentlyContinue)) {
    try { Invoke-RestMethod -Uri "${URL}api/shutdown" -Method Post -TimeoutSec 2 | Out-Null } catch {}
    Start-Sleep -Milliseconds 600
    Stop-PortListener $PORT
    Start-Sleep -Milliseconds 400
}

if ($needStart) {
    Start-Process -FilePath $PY -WorkingDirectory $ROOT -WindowStyle Hidden -ArgumentList @($APP)
    $startedOk = $false
    for ($i = 0; $i -lt 30; $i++) {
        $st2 = Get-StudioStatus $URL
        if ($st2 -and $st2.ok) { $startedOk = $true; break }
        Start-Sleep -Milliseconds 300
    }
    if (-not $startedOk) {
        Write-Host "[ERROR] CinemaCore Studio server failed to start on $URL. Run `python apps\studio_app.py` manually to view traceback." -ForegroundColor Red
        exit 1
    }
}

$candidates = @(
    (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path $env:ProgramFiles       'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path $env:ProgramFiles       'Google\Chrome\Application\chrome.exe'),
    (Join-Path $env:LOCALAPPDATA       'Google\Chrome\Application\chrome.exe')
)

$opened = $false
foreach ($exe in $candidates) {
    if ($exe -and (Test-Path -LiteralPath $exe)) {
        Start-Process -FilePath $exe -ArgumentList @(
            "--app=$URL",
            "--window-size=1440,890",
            "--window-position=80,40"
        )
        $opened = $true
        break
    }
}

if (-not $opened) {
    Start-Process $URL
}
exit 0
