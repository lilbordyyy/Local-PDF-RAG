<#
.SYNOPSIS
    Launcher script for local-pdf-rag on Windows.
.DESCRIPTION
    Checks uv and .venv, verifies Ollama connectivity (starts 'ollama serve'
    in the background if installed and not running), and launches Streamlit.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Get-Location).ProviderPath
}

function Test-OllamaReady {
    param([int]$TimeoutSec = 2)
    try {
        $Request = [System.Net.HttpWebRequest]::Create('http://localhost:11434/api/tags')
        $Request.Method = 'GET'
        $Request.Timeout = $TimeoutSec * 1000
        $Request.Proxy = $null
        $Response = $Request.GetResponse()
        $Response.Close()
        return $true
    }
    catch {
        return $false
    }
}

Write-Host "=== local-pdf-rag Launcher ===" -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Error: 'uv' is not installed or not on PATH." -ForegroundColor Red
    Write-Host "Run setup first: powershell -ExecutionPolicy Bypass -File .\install.ps1"
    exit 1
}

$VenvDir = Join-Path $RepoRoot '.venv'
if (-not (Test-Path -LiteralPath $VenvDir -PathType Container)) {
    Write-Host "Error: Python environment (.venv) not found." -ForegroundColor Red
    Write-Host "Run setup first: powershell -ExecutionPolicy Bypass -File .\install.ps1"
    exit 1
}

# Check Ollama connectivity; start it if installed and stopped.
if (Test-OllamaReady) {
    Write-Host "Ollama is running." -ForegroundColor Green
}
elseif (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "Starting Ollama in the background..." -ForegroundColor Cyan
    try {
        Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    }
    catch {
        Write-Host "Warning: could not auto-start Ollama ($($_.Exception.Message))." -ForegroundColor Yellow
    }

    $Ready = $false
    for ($i = 0; $i -lt 8; $i++) {
        Start-Sleep -Seconds 1
        if (Test-OllamaReady) {
            $Ready = $true
            break
        }
    }

    if ($Ready) {
        Write-Host "Ollama is now running." -ForegroundColor Green
    }
    else {
        Write-Host "Warning: Ollama did not respond yet at http://localhost:11434." -ForegroundColor Yellow
        Write-Host "Open the Ollama app manually (or run 'ollama serve'), then click Refresh status in the UI."
    }
}
else {
    Write-Host "Warning: Ollama is not installed or not on PATH." -ForegroundColor Yellow
    Write-Host "Run 'powershell -ExecutionPolicy Bypass -File .\install.ps1' to install Ollama and pull a model."
}

$PrevErrorAction = $ErrorActionPreference
Push-Location -LiteralPath $RepoRoot
try {
    # Prevent PS 5.1 from treating native stderr warnings as terminating errors.
    $ErrorActionPreference = 'Continue'
    Write-Host "Launching Streamlit at http://localhost:8501 (Ctrl+C to stop)..." -ForegroundColor Cyan
    & uv run --no-sync streamlit run app.py
    $ExitCode = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $PrevErrorAction
    Pop-Location
}

exit $ExitCode
