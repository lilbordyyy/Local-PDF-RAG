<#
.SYNOPSIS
    Interactive uninstaller for local-pdf-rag on Windows.
.DESCRIPTION
    Prompts before removing each component so you can choose a light reset
    (indexed PDFs and settings only) or a full cleanup (.venv, cached models,
    and optionally Ollama). All prompts default to No.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Get-Location).ProviderPath
}

function Confirm-Action {
    param([Parameter(Mandatory = $true)][string]$Prompt)
    $Reply = Read-Host "$Prompt [y/N]"
    return (-not [string]::IsNullOrWhiteSpace($Reply)) -and ($Reply.Trim().ToLower() -in @('y', 'yes'))
}

Write-Host "=== local-pdf-rag Uninstall ===" -ForegroundColor Cyan
Write-Host "Close any running Streamlit window before continuing."
Write-Host "All prompts default to No (nothing is deleted unless you type 'y').`n"

# 1. Local library data & saved hardware profile
$DataDir = Join-Path $RepoRoot 'data'
$ProfilePath = Join-Path $RepoRoot 'config\hardware_profile.json'
if ((Test-Path -LiteralPath $DataDir) -or (Test-Path -LiteralPath $ProfilePath)) {
    if (Confirm-Action -Prompt "Remove indexed PDFs (data\) and saved tier (config\hardware_profile.json)?") {
        if (Test-Path -LiteralPath $DataDir) {
            Remove-Item -LiteralPath $DataDir -Recurse -Force
            Write-Host "Removed data\." -ForegroundColor Green
        }
        if (Test-Path -LiteralPath $ProfilePath) {
            Remove-Item -LiteralPath $ProfilePath -Force
            Write-Host "Removed config\hardware_profile.json." -ForegroundColor Green
        }
    }
}
else {
    Write-Host "No data\ or config\hardware_profile.json found." -ForegroundColor DarkGray
}

# 2. Local Python virtual environment
$VenvDir = Join-Path $RepoRoot '.venv'
if (Test-Path -LiteralPath $VenvDir) {
    if (Confirm-Action -Prompt "Remove Python virtual environment (.venv\)?") {
        Remove-Item -LiteralPath $VenvDir -Recurse -Force
        Write-Host "Removed .venv\." -ForegroundColor Green
    }
}
else {
    Write-Host "No .venv\ found." -ForegroundColor DarkGray
}

# 3. Cached Hugging Face embedding model (~90 MB)
$HfModelDir = Join-Path $env:USERPROFILE '.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2'
if (Test-Path -LiteralPath $HfModelDir) {
    if (Confirm-Action -Prompt "Remove cached embedding model (all-MiniLM-L6-v2, ~90 MB)?") {
        Remove-Item -LiteralPath $HfModelDir -Recurse -Force
        Write-Host "Removed cached embedding model." -ForegroundColor Green
    }
}

# 4. Pulled Ollama models used by local-pdf-rag
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    if (Confirm-Action -Prompt "Remove local-pdf-rag Ollama models (qwen2.5:1.5b, 3b, 7b if installed)?") {
        $PrevAction = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $InstalledList = (& ollama list 2>$null) | Out-String
            foreach ($Model in @('qwen2.5:1.5b', 'qwen2.5:3b', 'qwen2.5:7b')) {
                if ($InstalledList -match [regex]::Escape($Model)) {
                    Write-Host "Removing $Model..." -ForegroundColor Cyan
                    & ollama rm $Model
                    if ($LASTEXITCODE -ne 0) {
                        Write-Host "Warning: failed to remove $Model (exit code $LASTEXITCODE)." -ForegroundColor Yellow
                    }
                }
            }
        }
        finally {
            $ErrorActionPreference = $PrevAction
        }
    }

    # 5. Optional Ollama application uninstall via winget
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        if (Confirm-Action -Prompt "Uninstall Ollama completely via winget (Ollama.Ollama)?") {
            $PrevAction = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                & winget uninstall --id Ollama.Ollama -e --source winget
                $Code = $LASTEXITCODE
            }
            finally {
                $ErrorActionPreference = $PrevAction
            }
            if ($Code -ne 0) {
                Write-Host "Warning: winget uninstall Ollama.Ollama exited with code $Code." -ForegroundColor Yellow
            }
            else {
                Write-Host "Ollama uninstalled." -ForegroundColor Green
            }
        }
    }
}
else {
    Write-Host "Ollama is not installed or not on PATH." -ForegroundColor DarkGray
}

Write-Host "`nDone. Note: this script does not delete the repository folder itself." -ForegroundColor Cyan
