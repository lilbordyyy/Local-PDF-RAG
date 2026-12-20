<#
.SYNOPSIS
    Windows setup script for local-pdf-rag.
.DESCRIPTION
    Checks for uv and ollama, installs Python dependencies, pulls the selected
    Ollama model for your PC hardware tier, and writes config\hardware_profile.json.
#>
[CmdletBinding()]
param(
    [ValidateSet('minimum', 'recommended', 'best')]
    [string]$Tier,
    [switch]$SkipPull
)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Get-Location).ProviderPath
}

Write-Host "=== local-pdf-rag Setup ===" -ForegroundColor Cyan

# Check uv
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Error: 'uv' is not installed or not on PATH." -ForegroundColor Red
    Write-Host "Install uv: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
}

# Check ollama
if (-not $SkipPull -and -not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Error: 'ollama' is not installed or not on PATH." -ForegroundColor Red
    Write-Host "Install Ollama: https://ollama.com/download"
    Write-Host "Or re-run with -SkipPull to configure Python dependencies first."
    exit 1
}

$WizardPath = Join-Path $RepoRoot 'scripts\setup_wizard.py'
if (-not (Test-Path -LiteralPath $WizardPath -PathType Leaf)) {
    Write-Host "Error: Setup wizard not found at $WizardPath" -ForegroundColor Red
    exit 1
}

$WizardArgs = @('run', '--no-sync', 'python', $WizardPath)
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
