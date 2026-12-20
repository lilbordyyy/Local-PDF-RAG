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

function Update-SessionPath {
    $MachinePath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $ExtraDirs = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Ollama'),
        (Join-Path $env:USERPROFILE '.local\bin')
    ) | Where-Object { Test-Path -LiteralPath $_ -PathType Container }

    $RawEntries = @($env:Path, $MachinePath, $UserPath) -join ';'
    $Seen = @{}
    $Result = New-Object System.Collections.Generic.List[string]
    foreach ($Entry in ($RawEntries -split ';')) {
        $Trimmed = $Entry.Trim()
        if ([string]::IsNullOrWhiteSpace($Trimmed)) { continue }
        $Key = $Trimmed.TrimEnd('\').ToLowerInvariant()
        if (-not $Seen.ContainsKey($Key)) {
            $Seen[$Key] = $true
            $Result.Add($Trimmed)
        }
    }
    foreach ($Dir in $ExtraDirs) {
        $Key = $Dir.TrimEnd('\').ToLowerInvariant()
        if (-not $Seen.ContainsKey($Key)) {
            $Seen[$Key] = $true
            $Result.Add($Dir)
        }
    }
    $env:Path = ($Result -join ';')
}

function Confirm-Action {
    param([Parameter(Mandatory = $true)][string]$Prompt)
    $Reply = Read-Host "$Prompt [y/N]"
    return (-not [string]::IsNullOrWhiteSpace($Reply)) -and ($Reply.Trim().ToLower() -in @('y', 'yes'))
}

function Remove-SafePath {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Label
    )
    try {
        Remove-Item -LiteralPath $Path -Recurse -Force
        Write-Host "Removed $Label." -ForegroundColor Green
    }
    catch {
        try {
            if (Test-Path -LiteralPath $Path -PathType Container) {
                [System.IO.Directory]::Delete($Path, $true)
                Write-Host "Removed $Label." -ForegroundColor Green
                return
            }
        }
        catch {}
        try {
            if (Test-Path -LiteralPath $Path -PathType Container) {
                & cmd.exe /d /c "rmdir /s /q `"$Path`"" 2>$null | Out-Null
                if (-not (Test-Path -LiteralPath $Path)) {
                    Write-Host "Removed $Label." -ForegroundColor Green
                    return
                }
            }
        }
        catch {}
        Write-Host "Warning: could not remove $Label ($($_.Exception.Message))." -ForegroundColor Yellow
        Write-Host "Close any running app using it and try again."
    }
}

Update-SessionPath

Write-Host "=== local-pdf-rag Uninstall ===" -ForegroundColor Cyan
Write-Host "Close any running Streamlit window before continuing."
Write-Host "All prompts default to No (nothing is deleted unless you type 'y').`n"

$MarkerPath = Join-Path $RepoRoot 'src\local_pdf_rag'
if (-not (Test-Path -LiteralPath $MarkerPath -PathType Container)) {
    Write-Host "Error: '$RepoRoot' does not look like the local-pdf-rag repository folder." -ForegroundColor Red
    Write-Host "Skipping local data\ and .venv\ deletion for safety."
}
else {
    # 1. Local library data & saved hardware profile
    $DataDir = Join-Path $RepoRoot 'data'
    $ProfilePath = Join-Path $RepoRoot 'config\hardware_profile.json'
    if ((Test-Path -LiteralPath $DataDir) -or (Test-Path -LiteralPath $ProfilePath)) {
        if (Confirm-Action -Prompt "Remove indexed PDFs (data\) and saved tier (config\hardware_profile.json)?") {
            if (Test-Path -LiteralPath $DataDir) {
                Remove-SafePath -Path $DataDir -Label 'data\'
            }
            if (Test-Path -LiteralPath $ProfilePath) {
                Remove-SafePath -Path $ProfilePath -Label 'config\hardware_profile.json'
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
            Remove-SafePath -Path $VenvDir -Label '.venv\'
        }
    }
    else {
        Write-Host "No .venv\ found." -ForegroundColor DarkGray
    }
}

# 3. Cached Hugging Face retrieval models
$HfHubDir = Join-Path $env:USERPROFILE '.cache\huggingface\hub'
$HfModels = @(
    @{ Dir = 'models--BAAI--bge-small-en-v1.5'; Label = 'BAAI/bge-small-en-v1.5 embedder (~130 MB)' },
    @{ Dir = 'models--cross-encoder--ms-marco-MiniLM-L-6-v2'; Label = 'ms-marco-MiniLM-L-6-v2 reranker (~90 MB)' },
    @{ Dir = 'models--sentence-transformers--all-MiniLM-L6-v2'; Label = 'legacy all-MiniLM-L6-v2 embedder (~90 MB)' }
)
foreach ($Item in $HfModels) {
    $TargetDir = Join-Path $HfHubDir $Item.Dir
    if (Test-Path -LiteralPath $TargetDir) {
        if (Confirm-Action -Prompt "Remove cached $($Item.Label)?") {
            Remove-SafePath -Path $TargetDir -Label $Item.Label
        }
    }
}

# 4. Pulled Ollama models used by local-pdf-rag
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    if (Confirm-Action -Prompt "Remove local-pdf-rag Ollama models (qwen2.5, gemma3:4b, qwen2.5vl:7b if installed)?") {
        $PrevAction = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $Lines = @(& ollama list 2>$null)
            $ListCode = $LASTEXITCODE
            if ($ListCode -ne 0) {
                Write-Host "Warning: 'ollama list' failed (exit code $ListCode). Start Ollama first to remove models." -ForegroundColor Yellow
            }
            else {
                $InstalledNames = @()
                foreach ($Line in $Lines) {
                    $Trimmed = ([string]$Line).Trim()
                    if ([string]::IsNullOrWhiteSpace($Trimmed)) { continue }
                    $FirstCol = ($Trimmed -split '\s+')[0]
                    if ($FirstCol -ne 'NAME') {
                        $InstalledNames += $FirstCol
                    }
                }
                foreach ($Model in @('qwen2.5:1.5b', 'qwen2.5:3b', 'qwen2.5:7b', 'gemma3:4b', 'qwen2.5vl:7b')) {
                    if ($InstalledNames -contains $Model) {
                        Write-Host "Removing $Model..." -ForegroundColor Cyan
                        & ollama rm $Model
                        if ($LASTEXITCODE -ne 0) {
                            Write-Host "Warning: failed to remove $Model (exit code $LASTEXITCODE)." -ForegroundColor Yellow
                        }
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
            $RunningOllama = @(Get-Process -Name 'ollama', 'ollama app' -ErrorAction SilentlyContinue)
            if ($RunningOllama.Count -gt 0) {
                if (Confirm-Action -Prompt "Stop running Ollama process(es) before uninstalling?") {
                    $RunningOllama | Stop-Process -Force -ErrorAction SilentlyContinue
                    Start-Sleep -Seconds 1
                }
            }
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
