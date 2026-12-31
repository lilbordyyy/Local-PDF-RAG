<#
.SYNOPSIS
    Windows setup script for local-pdf-rag.
.DESCRIPTION
    Checks for uv and ollama (offers to install missing tools via winget),
    runs uv sync first so the package is installed before launching the wizard,
    ensures Ollama is running, pulls the selected Ollama model for your PC
    hardware tier, and writes config\hardware_profile.json.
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

function Get-EnvSyncStamp {
    param([Parameter(Mandatory = $true)][string]$RootDir)
    $Sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $Buffer = New-Object System.IO.MemoryStream
        try {
            $Utf8 = New-Object System.Text.UTF8Encoding($false)
            foreach ($RelPath in @('pyproject.toml', 'uv.lock', '.python-version')) {
                $FullPath = Join-Path $RootDir $RelPath
                if (-not (Test-Path -LiteralPath $FullPath -PathType Leaf)) {
                    return $null
                }
                $Bytes = [System.IO.File]::ReadAllBytes($FullPath)
                $Header = $Utf8.GetBytes(("{0}:{1}`n" -f $RelPath, $Bytes.Length))
                $Buffer.Write($Header, 0, $Header.Length)
                $Buffer.Write($Bytes, 0, $Bytes.Length)
            }
            $Buffer.Position = 0
            $HashBytes = $Sha.ComputeHash($Buffer)
            return ([System.BitConverter]::ToString($HashBytes) -replace '-', '').ToLowerInvariant()
        }
        finally {
            $Buffer.Dispose()
        }
    }
    finally {
        $Sha.Dispose()
    }
}

function Write-EnvSyncStamp {
    param(
        [Parameter(Mandatory = $true)][string]$StampPath,
        [Parameter(Mandatory = $true)][string]$StampValue
    )
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($StampPath, ($StampValue + "`n"), $Utf8NoBom)
}

function Test-OllamaReady {
    param([int]$TimeoutSec = 2)
    $Response = $null
    try {
        $Request = [System.Net.HttpWebRequest]::Create('http://127.0.0.1:11434/api/tags')
        $Request.Method = 'GET'
        $Request.Timeout = $TimeoutSec * 1000
        $Request.Proxy = $null
        $Response = $Request.GetResponse()
        return $true
    }
    catch {
        return $false
    }
    finally {
        if ($null -ne $Response) {
            $Response.Close()
            $Response.Dispose()
        }
    }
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
        Update-SessionPath
        if (Get-Command $CommandName -ErrorAction SilentlyContinue) {
            Write-Host "$CommandName is already installed and ready." -ForegroundColor Green
            return $true
        }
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

Update-SessionPath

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

$WizardArgs = @('run', '--no-sync', 'python', $WizardPath, '--skip-sync', '--no-launch-hint')
if (-not [string]::IsNullOrWhiteSpace($Tier)) {
    $WizardArgs += @('--tier', $Tier)
}
if ($SkipPull) {
    $WizardArgs += '--skip-pull'
}

$OllamaProc = $null
$PrevErrorAction = $ErrorActionPreference
Push-Location -LiteralPath $RepoRoot
try {
    # Prevent PS 5.1 from treating native stderr warnings as terminating errors.
    $ErrorActionPreference = 'Continue'

    # [3/4] Install locked Python dependencies
    Write-Host "`n[3/4] Installing Python dependencies (uv sync --frozen)..." -ForegroundColor Cyan
    $VenvDir = Join-Path $RepoRoot '.venv'
    $StreamlitExe = Join-Path $VenvDir 'Scripts\streamlit.exe'
    $StampPath = Join-Path $VenvDir '.sync-stamp'
    if (Test-Path -LiteralPath $StampPath -PathType Leaf) {
        Remove-Item -LiteralPath $StampPath -Force -ErrorAction SilentlyContinue
    }
    & uv sync --frozen
    $SyncCode = $LASTEXITCODE
    if ($SyncCode -ne 0) {
        Write-Host "uv sync --frozen failed with exit code $SyncCode." -ForegroundColor Red
        exit $SyncCode
    }
    if (-not (Test-Path -LiteralPath $StreamlitExe -PathType Leaf)) {
        Write-Host "Error: uv sync finished, but .venv\Scripts\streamlit.exe was not found." -ForegroundColor Red
        exit 1
    }
    $ExpectedStamp = Get-EnvSyncStamp -RootDir $RepoRoot
    if (-not [string]::IsNullOrWhiteSpace($ExpectedStamp)) {
        Write-EnvSyncStamp -StampPath $StampPath -StampValue $ExpectedStamp
    }

    # Ensure Ollama daemon is running before setup_wizard invokes 'ollama pull'.
    if (-not $SkipPull -and -not (Test-OllamaReady)) {
        $OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
        if ($null -ne $OllamaCmd) {
            Write-Host "Starting Ollama daemon so the model can be pulled..." -ForegroundColor Cyan
            try {
                $OllamaProc = Start-Process -FilePath $OllamaCmd.Source -ArgumentList 'serve' -WindowStyle Hidden -PassThru
            }
            catch {
                Write-Host "Warning: could not auto-start Ollama ($($_.Exception.Message))." -ForegroundColor Yellow
            }
            if ($null -ne $OllamaProc) {
                for ($i = 0; $i -lt 10; $i++) {
                    if ($OllamaProc.HasExited) {
                        break
                    }
                    Start-Sleep -Seconds 1
                    if ($OllamaProc.HasExited) {
                        break
                    }
                    if (Test-OllamaReady) {
                        break
                    }
                }
            }
            if (-not (Test-OllamaReady)) {
                Write-Host "Warning: Ollama did not respond at http://127.0.0.1:11434 yet." -ForegroundColor Yellow
            }
        }
    }

    # [4/4] Select hardware tier and pull model
    Write-Host "`n[4/4] Configuring hardware tier and Ollama model..." -ForegroundColor Cyan
    & uv @WizardArgs
    $ExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
    $ErrorActionPreference = 'Continue'
    if ($null -ne $OllamaProc -and -not $OllamaProc.HasExited) {
        try {
            & taskkill /PID $OllamaProc.Id /T /F 2>$null | Out-Null
        }
        catch {
            Stop-Process -Id $OllamaProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
    $ErrorActionPreference = $PrevErrorAction
}

if ($ExitCode -ne 0) {
    Write-Host "Setup failed with exit code $ExitCode." -ForegroundColor Red
    exit $ExitCode
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Run the app with: powershell -ExecutionPolicy Bypass -File .\run.ps1" -ForegroundColor Cyan
