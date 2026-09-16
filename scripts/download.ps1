<#
.SYNOPSIS
Run scripts/download.py in the Prep Env with KAGGLEHUB_CACHE set to the share, logging to logs/.

.DESCRIPTION
Reads the cache location from configs/paths.yaml (profile `windows`, key `kagglehub_cache`)
through rsna.config so the share path is written in exactly one place. Every line of the
script's output is timestamped and appended to logs\download.log; nothing is ever truncated,
so the log doubles as the download history. Kaggle credentials are read by kagglehub from
~\.kaggle\kaggle.json and never appear in the log.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\download.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File scripts\download.ps1
#>
[CmdletBinding()]
param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$Prefix = "D:\Vachuskuv_pruser\envs\rsna-prep"
$Python = Join-Path $Prefix "python.exe"
if (-not (Test-Path $Python)) { throw "Prep Env not found at $Prefix; run env\windows-prep\create.ps1 first" }

$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LogDir = Join-Path $Repo "logs"
$Log = Join-Path $LogDir "download.log"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# kagglehub reports progress through tqdm; PowerShell turns every carriage return into a log
# line, so throttle the bar to one line per minute (tqdm reads TQDM_* as defaults).
$env:TQDM_MININTERVAL = "60"

$env:KAGGLEHUB_CACHE = & $Python -c "from rsna.config import load_paths; print(load_paths('windows').kagglehub_cache)"
if ($LASTEXITCODE -ne 0 -or -not $env:KAGGLEHUB_CACHE) { throw "Could not read windows.kagglehub_cache from configs/paths.yaml" }

function Write-Log([string]$Line) {
    $stamped = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $Line
    Write-Host $stamped
    Add-Content -Path $Log -Value $stamped -Encoding utf8
}

$ScriptArgs = @()
if ($DryRun) { $ScriptArgs += "--dry-run" }

Write-Log "=== download.ps1 start (dry-run=$DryRun) KAGGLEHUB_CACHE=$env:KAGGLEHUB_CACHE"
# 2>&1 merges stderr so the guard's refusal is logged. Under "Stop", Windows PowerShell turns any
# native stderr line into a terminating error, so relax it for the one call.
$ErrorActionPreference = "Continue"
& $Python (Join-Path $Repo "scripts\download.py") @ScriptArgs 2>&1 | ForEach-Object {
    if ($_ -is [System.Management.Automation.ErrorRecord]) { Write-Log $_.Exception.Message } else { Write-Log ([string]$_) }
}
$exit = if ($null -eq $LASTEXITCODE) { 1 } else { $LASTEXITCODE }
$ErrorActionPreference = "Stop"
Write-Log "=== download.ps1 end exit=$exit"
exit $exit
