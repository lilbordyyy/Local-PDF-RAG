<#
.SYNOPSIS
    Windows setup script for local-pdf-rag.
.DESCRIPTION
    Checks for uv and ollama (offers to install missing tools via winget),
    runs uv sync first so the package is installed before launching the wizard,
    pulls the selected Ollama model for your PC hardware tier, and writes
    config\hardware_profile.json.
#>
[CmdletBinding()]
param(
    [ValidateSet('minimum', 'recommended', 'best')]
    [string]$Tier,
    [switch]$SkipPull,
    [switch]$AutoInstall
)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Get-Location).ProviderPath
}

function Update-SessionPath {
    $MachinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $Parts = @($MachinePath, $UserPath) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    $Current = ($Parts -join ';')
    $ExtraDirs = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Ollama'),
        (Join-Path $env:USERPROFILE '.local\bin')
    )
    foreach ($Dir in $ExtraDirs) {
        if ((Test-Path -LiteralPath $Dir -PathType Container) -and ($Current -notlike "*$Dir*")) {
            $Current = "$Current;$Dir"
        }
    }
    $env:Path = $Current
}

function Install-MissingTool {
    param(
        [Parameter(Mandatory = $true)][string]$CommandName,
        [Parameter(Mandatory = $true)][string]$WingetId,
        [Parameter(Mandatory = $true)][string]$ManualUrl,
        [switch]$AllowAuto
    )

    if (Get-Command $CommandName -ErrorAction SilentlyContinue) {
        return $true
    }

    Write-Host "'$CommandName' is not installed or not on PATH." -ForegroundColor Yellow

    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host "winget is not available on this PC." -ForegroundColor Red
        Write-Host "Install $CommandName manually from: $ManualUrl"
        return $false
    }

    $ShouldInstall = $AllowAuto.IsPresent
    if (-not $ShouldInstall) {
        $Reply = Read-Host "Install $CommandName now using winget ($WingetId)? [Y/n]"
        $ShouldInstall = [string]::IsNullOrWhiteSpace($Reply) -or ($Reply.Trim().ToLower() -in @('y', 'yes'))
    }

    if (-not $ShouldInstall) {
        Write-Host "Skipped $CommandName install. Download it from: $ManualUrl"
        return $false
    }

    Write-Host "Installing $CommandName via winget..." -ForegroundColor Cyan
    $PrevAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & winget install --id $WingetId -e --source winget --accept-package-agreements --accept-source-agreements
        $Code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $PrevAction
    }

    if ($Code -ne 0) {
        Write-Host "winget install for $CommandName failed (exit code $Code)." -ForegroundColor Red
        Write-Host "Install $CommandName manually from: $ManualUrl"
        return $false
    }

    Update-SessionPath
    if (-not (Get-Command $CommandName -ErrorAction SilentlyContinue)) {
        Write-Host "$CommandName was installed, but is not visible in this terminal yet." -ForegroundColor Yellow
        Write-Host "Close and reopen PowerShell, then re-run .\install.ps1."
        return $false
    }

    Write-Host "$CommandName installed." -ForegroundColor Green
    return $true
}

Write-Host "=== local-pdf-rag Setup ===" -ForegroundColor Cyan

# [1/4] Check (and optionally install) uv
Write-Host "`n[1/4] Checking uv..." -ForegroundColor Cyan
$HasUv = Install-MissingTool `
    -CommandName 'uv' `
    -WingetId 'astral-sh.uv' `
    -ManualUrl 'https://docs.astral.sh/uv/getting-started/installation/' `
    -AllowAuto:$AutoInstall
if (-not $HasUv) {
    exit 1
}
Write-Host "uv is ready." -ForegroundColor Green

# [2/4] Check (and optionally install) ollama
Write-Host "`n[2/4] Checking Ollama..." -ForegroundColor Cyan
if (-not $SkipPull) {
    $HasOllama = Install-MissingTool `
        -CommandName 'ollama' `
        -WingetId 'Ollama.Ollama' `
        -ManualUrl 'https://ollama.com/download' `
        -AllowAuto:$AutoInstall
    if (-not $HasOllama) {
        Write-Host "Or re-run with -SkipPull to configure Python dependencies first."
        exit 1
    }
    Write-Host "Ollama is ready." -ForegroundColor Green
}
else {
    Write-Host "Skipped Ollama check (-SkipPull)." -ForegroundColor DarkGray
}

$WizardPath = Join-Path $RepoRoot 'scripts\setup_wizard.py'
if (-not (Test-Path -LiteralPath $WizardPath -PathType Leaf)) {
    Write-Host "Error: Setup wizard not found at $WizardPath" -ForegroundColor Red
    exit 1
}

$WizardArgs = @('run', '--no-sync', 'python', $WizardPath, '--skip-sync')
if (-not [string]::IsNullOrWhiteSpace($Tier)) {
    $WizardArgs += @('--tier', $Tier)
}
if ($SkipPull) {
    $WizardArgs += '--skip-pull'
}

$PrevErrorAction = $ErrorActionPreference
Push-Location -LiteralPath $RepoRoot
try {
    # Prevent PS 5.1 from treating native stderr warnings as terminating errors.
    $ErrorActionPreference = 'Continue'
    # [3/4] Install locked Python dependencies
    Write-Host "`n[3/4] Installing Python dependencies (uv sync --frozen)..." -ForegroundColor Cyan
    & uv sync --frozen
    $SyncCode = $LASTEXITCODE
    if ($SyncCode -ne 0) {
        Write-Host "uv sync --frozen failed with exit code $SyncCode." -ForegroundColor Red
        exit $SyncCode
    }

    # [4/4] Select hardware tier and pull model
    Write-Host "`n[4/4] Configuring hardware tier and Ollama model..." -ForegroundColor Cyan
    & uv @WizardArgs
    $ExitCode = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $PrevErrorAction
    Pop-Location
}

if ($ExitCode -ne 0) {
    Write-Host "Setup failed with exit code $ExitCode." -ForegroundColor Red
    exit $ExitCode
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Run the app with: powershell -ExecutionPolicy Bypass -File .\run.ps1" -ForegroundColor Cyan
