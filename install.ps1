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
    $env:Path = $Parts -join ';'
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

# Check (and optionally install) uv
$HasUv = Install-MissingTool `
    -CommandName 'uv' `
    -WingetId 'astral-sh.uv' `
    -ManualUrl 'https://docs.astral.sh/uv/getting-started/installation/' `
    -AllowAuto:$AutoInstall
if (-not $HasUv) {
    exit 1
}

# Check (and optionally install) ollama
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
    Write-Host "Installing Python dependencies with uv sync..." -ForegroundColor Cyan
    & uv sync --frozen
    $SyncCode = $LASTEXITCODE
    if ($SyncCode -ne 0) {
        Write-Host "uv sync --frozen failed with exit code $SyncCode." -ForegroundColor Red
        exit $SyncCode
    }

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

Write-Host "`nSetup complete." -ForegroundColor Green
