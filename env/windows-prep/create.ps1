<#
.SYNOPSIS
Create or update the Prep Env (Windows conda) at an explicit prefix on D:.

.DESCRIPTION
Re-runnable: creates the env if absent, otherwise updates it from environment.yml.
Everything lands on D: (env prefix, conda package cache, pip cache) via variables set
only for this process; no .condarc is read or written for these settings. CONDA_ENVS_PATH
also lets `conda activate rsna-prep` work by name. conda never prunes pip packages, so
removing one from environment.yml needs a delete-and-recreate.
Also installs the repo package editable, and with -Lock refreezes requirements.lock.txt.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File env\windows-prep\create.ps1
powershell -ExecutionPolicy Bypass -File env\windows-prep\create.ps1 -Lock
#>
[CmdletBinding()]
param(
    [switch]$Lock
)

$ErrorActionPreference = "Stop"

$Prefix = "D:\Vachuskuv_pruser\envs\rsna-prep"
$env:CONDA_PKGS_DIRS = "D:\Vachuskuv_pruser\conda\pkgs"
$env:PIP_CACHE_DIR = "D:\Vachuskuv_pruser\conda\pip-cache"
$env:CONDA_ENVS_PATH = "D:\Vachuskuv_pruser\envs"

$EnvDir = $PSScriptRoot
$Repo = (Resolve-Path (Join-Path $EnvDir "..\..")).Path
$EnvFile = Join-Path $EnvDir "environment.yml"
$LockFile = Join-Path $EnvDir "requirements.lock.txt"

$Conda = "E:\ProgramData\anaconda3\condabin\conda.bat"
if (-not (Test-Path $Conda)) {
    $Conda = (Get-Command conda -ErrorAction Stop).Source
}

New-Item -ItemType Directory -Force -Path $env:CONDA_PKGS_DIRS, $env:PIP_CACHE_DIR, $env:CONDA_ENVS_PATH | Out-Null

function Invoke-Conda {
    & $Conda @args
    if ($LASTEXITCODE -ne 0) { throw "conda $($args -join ' ') failed with exit code $LASTEXITCODE" }
}

if (Test-Path (Join-Path $Prefix "conda-meta")) {
    Write-Host "Updating existing env at $Prefix"
    Invoke-Conda env update --prefix $Prefix --file $EnvFile
} else {
    Write-Host "Creating env at $Prefix"
    Invoke-Conda env create --prefix $Prefix --file $EnvFile
}

Write-Host "Installing repo package editable from $Repo"
Invoke-Conda run --prefix $Prefix --no-capture-output python -m pip install --no-deps --editable $Repo

if ($Lock) {
    Write-Host "Freezing $LockFile"
    $frozen = & $Conda run --prefix $Prefix python -m pip freeze --exclude-editable
    if ($LASTEXITCODE -ne 0) { throw "pip freeze failed" }
    # conda-forge's own pip dependencies (e.g. packaging) freeze as `name @ file:///home/conda/...`,
    # which pip cannot install anywhere else; keep only real pins.
    $frozen = @($frozen | Where-Object { $_ -match '==' })
    $header = "# Frozen by create.ps1 -Lock on $(Get-Date -Format yyyy-MM-dd). Loose specs: environment.yml."
    [System.IO.File]::WriteAllText($LockFile, ((@($header) + $frozen) -join "`n") + "`n")
}

Write-Host ""
Write-Host "Done. Activate with:"
Write-Host "    conda activate $Prefix"
