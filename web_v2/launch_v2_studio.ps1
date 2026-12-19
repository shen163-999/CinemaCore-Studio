# -*- coding: utf-8 -*-
# CinemaCore V2 Dynamic Portable Desktop App Launcher (Port 8198, zero hardcoded drive letters)
$ErrorActionPreference = 'SilentlyContinue'

$ROOT = Split-Path -Parent $PSScriptRoot
$APP  = Join-Path $ROOT "web_v2\studio_v2_server.py"
$PATHS_JSON = Join-Path $ROOT "configs\paths.json"

# Portable-first Python resolution: bundled ./.venv -> configs/paths.json -> fallback
# Auto-heal portable .venv/pyvenv.cfg home path (UTF-8 without BOM) when moved to any drive/PC!
$HEAL_PS1 = Join-Path $ROOT "tools\heal_portable_venv.ps1"
if (Test-Path -LiteralPath $HEAL_PS1) {
    & $HEAL_PS1 -RootDir $ROOT
}
$PY = Join-Path $ROOT ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PY)) {
    if (Test-Path -LiteralPath $PATHS_JSON) {
        try {
            $cfg = Get-Content -LiteralPath $PATHS_JSON -Raw | ConvertFrom-Json
            if ($cfg.control_python -and (Test-Path -LiteralPath $cfg.control_python)) { $PY = $cfg.control_python }
            elseif ($cfg.gpu_python -and (Test-Path -LiteralPath $cfg.gpu_python)) { $PY = $cfg.gpu_python }
        } catch {}
    }
}
if (-not (Test-Path -LiteralPath $PY)) {
    Write-Host "[ERROR] Python environment not found. Configure configs\paths.json or bundle .venv." -ForegroundColor Red
    exit 1
}

$PORT = 8198
$URL  = "http://127.0.0.1:$PORT/"
$EXPECTED_VERSION = "CinemaCore V2 Dynamic"
$EXPECTED_BUILD   = "2.5-rtx30plus-ready"

# Run fast Chinese startup preflight guard (path ASCII, RTX 30+ SM80+ >=8GB, Driver >=580 CUDA 13.0, RAM advisory)
$PREFLIGHT = Join-Path $ROOT "tools\preflight_check.py"
if (Test-Path -LiteralPath $PREFLIGHT) {
    & $PY $PREFLIGHT --gui
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

function Get-V2Status([string]$u) {
    try { return Invoke-RestMethod -Uri "${u}api/status" -TimeoutSec 2 } catch { return $null }
}

$st = Get-V2Status $URL
$needStart = -not ($st -and $st.ok -and $st.version -eq $EXPECTED_VERSION -and $st.build -eq $EXPECTED_BUILD)
if ($needStart -and $st -and $st.ok) {
    try {
        Invoke-RestMethod -Uri "${URL}api/shutdown" -Method Post -ContentType "application/json" -Body '{"force":false}' -TimeoutSec 2 | Out-Null
        Start-Sleep -Milliseconds 600
    } catch {}
    $stCheck = Get-V2Status $URL
    if ($stCheck -and $stCheck.ok) {
        Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'studio_v2_server\.py' } | ForEach-Object {
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Milliseconds 600
    }
}
if ($needStart) {
    $logOut = Join-Path $ROOT "tmp\studio_v2_stdout.log"
    $logErr = Join-Path $ROOT "tmp\studio_v2_stderr.log"
    New-Item -ItemType Directory -Force -Path (Join-Path $ROOT "tmp") | Out-Null
    Start-Process -FilePath $PY -WorkingDirectory $ROOT -WindowStyle Hidden `
        -ArgumentList @("-u", $APP) `
        -RedirectStandardOutput $logOut -RedirectStandardError $logErr

    $ready = $false
    for ($i = 0; $i -lt 35; $i++) {
        $st2 = Get-V2Status $URL
        if ($st2 -and $st2.ok) { $ready = $true; break }
        Start-Sleep -Milliseconds 300
    }
    if (-not $ready) {
        Write-Host "[ERROR] CinemaCore V2 Studio failed to start on port $PORT. Check $logErr" -ForegroundColor Red
        if (Test-Path -LiteralPath $logErr) { Get-Content $logErr -Tail 30 }
        exit 1
    }
}

$candidates = @(
    (Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path ${env:ProgramFiles}      'Microsoft\Edge\Application\msedge.exe'),
    (Join-Path ${env:ProgramFiles}      'Google\Chrome\Application\chrome.exe'),
    (Join-Path ${env:LOCALAPPDATA}      'Google\Chrome\Application\chrome.exe')
)
$opened = $false
foreach ($exe in $candidates) {
    if ($exe -and (Test-Path -LiteralPath $exe)) {
        Start-Process -FilePath $exe -ArgumentList @("--app=$URL", "--window-size=1440,890", "--window-position=80,40")
        $opened = $true
        break
    }
}
if (-not $opened) { Start-Process $URL }
exit 0
