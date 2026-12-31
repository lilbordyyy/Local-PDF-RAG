<#
.SYNOPSIS
    Launcher script for local-pdf-rag on Windows.
.DESCRIPTION
    Checks uv and .venv, verifies Ollama connectivity (starts 'ollama serve'
    in the background if installed and not running), launches Streamlit bound
    to 127.0.0.1, and stops the Ollama process started by this launcher on exit.
    Pass -KeepOllama to keep that process running, or -StopAllOllama to stop
    all Ollama processes.
#>
[CmdletBinding()]
param(
    [switch]$KeepOllama,
    [switch]$StopAllOllama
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

Update-SessionPath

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

$OllamaProc = $null
$ExitCode = 0
$PrevErrorAction = $ErrorActionPreference
Push-Location -LiteralPath $RepoRoot
try {
    $StreamlitExe = Join-Path $VenvDir 'Scripts\streamlit.exe'
    $StampPath = Join-Path $VenvDir '.sync-stamp'
    $ExpectedStamp = Get-EnvSyncStamp -RootDir $RepoRoot
    $SavedStamp = $null
    if (Test-Path -LiteralPath $StampPath -PathType Leaf) {
        try {
            $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
            $SavedStamp = ([System.IO.File]::ReadAllText($StampPath, $Utf8NoBom)).Trim()
        }
        catch {
            $SavedStamp = $null
        }
    }

    $HasStreamlit = Test-Path -LiteralPath $StreamlitExe -PathType Leaf
    $StampValid = (-not [string]::IsNullOrWhiteSpace($ExpectedStamp)) -and ($SavedStamp -eq $ExpectedStamp)
    if ((-not $HasStreamlit) -or (-not $StampValid)) {
        Write-Host "Python environment is incomplete or out of date. Syncing locked dependencies..." -ForegroundColor Yellow
        $ErrorActionPreference = 'Continue'
        & uv sync --frozen --inexact --offline
        $SyncCode = $LASTEXITCODE
        if ($SyncCode -ne 0) {
            & uv sync --frozen --inexact
            $SyncCode = $LASTEXITCODE
        }
        $ErrorActionPreference = $PrevErrorAction
        if ($SyncCode -ne 0) {
            Write-Host "Error: uv sync failed with exit code $SyncCode." -ForegroundColor Red
            Write-Host "Check your internet connection and re-run: powershell -ExecutionPolicy Bypass -File .\install.ps1"
            exit $SyncCode
        }
        if (-not (Test-Path -LiteralPath $StreamlitExe -PathType Leaf)) {
            Write-Host "Error: .venv\Scripts\streamlit.exe is still missing after sync." -ForegroundColor Red
            Write-Host "Re-run setup: powershell -ExecutionPolicy Bypass -File .\install.ps1"
            exit 1
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedStamp)) {
            Write-EnvSyncStamp -StampPath $StampPath -StampValue $ExpectedStamp
        }
    }

    # Check Ollama connectivity; start it if installed and stopped.
    $OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if (Test-OllamaReady) {
        Write-Host "Ollama is running." -ForegroundColor Green
    }
    elseif ($null -ne $OllamaCmd) {
        Write-Host "Starting Ollama in the background..." -ForegroundColor Cyan
        try {
            $OllamaProc = Start-Process -FilePath $OllamaCmd.Source -ArgumentList 'serve' -WindowStyle Hidden -PassThru
        }
        catch {
            Write-Host "Warning: could not auto-start Ollama ($($_.Exception.Message))." -ForegroundColor Yellow
        }

        $Ready = $false
        if ($null -ne $OllamaProc) {
            for ($i = 0; $i -lt 10; $i++) {
                if ($OllamaProc.HasExited) {
                    Write-Host "Warning: Ollama process exited early (code $($OllamaProc.ExitCode))." -ForegroundColor Yellow
                    break
                }
                Start-Sleep -Seconds 1
                if ($OllamaProc.HasExited) {
                    Write-Host "Warning: Ollama process exited early (code $($OllamaProc.ExitCode))." -ForegroundColor Yellow
                    break
                }
                if (Test-OllamaReady) {
                    $Ready = $true
                    break
                }
            }
        }

        if ($Ready) {
            Write-Host "Ollama is now running." -ForegroundColor Green
        }
        else {
            Write-Host "Warning: Ollama did not respond yet at http://127.0.0.1:11434." -ForegroundColor Yellow
            Write-Host "Open the Ollama app manually (or run 'ollama serve'), then click Refresh status in the UI."
        }
    }
    else {
        Write-Host "Warning: Ollama is not installed or not on PATH." -ForegroundColor Yellow
        Write-Host "Run 'powershell -ExecutionPolicy Bypass -File .\install.ps1' to install Ollama and pull a model."
    }

    # Prevent PS 5.1 from treating native stderr warnings as terminating errors.
    $ErrorActionPreference = 'Continue'
    Write-Host "Launching Streamlit at http://127.0.0.1:8501 (Ctrl+C stops Streamlit and launcher-started Ollama; -KeepOllama keeps it running; -StopAllOllama stops all Ollama processes)..." -ForegroundColor Cyan
    & uv run --no-sync streamlit run app.py --server.address 127.0.0.1
    $ExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
    $ErrorActionPreference = 'Continue'
    if (-not $KeepOllama -and $null -ne $OllamaProc -and -not $OllamaProc.HasExited) {
        try {
            & taskkill /PID $OllamaProc.Id /T /F 2>$null | Out-Null
        }
        catch {
            Stop-Process -Id $OllamaProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
    if ($StopAllOllama -and -not $KeepOllama) {
        $Remaining = @(Get-Process -Name 'ollama', 'ollama app' -ErrorAction SilentlyContinue)
        foreach ($Proc in $Remaining) {
            try {
                & taskkill /PID $Proc.Id /T /F 2>$null | Out-Null
            }
            catch {}
            try {
                Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue
            }
            catch {}
        }
        Write-Host "Stopped Streamlit and Ollama." -ForegroundColor Cyan
    }
    elseif (-not $KeepOllama -and $null -ne $OllamaProc) {
        Write-Host "Stopped Streamlit and the Ollama process started by this launcher." -ForegroundColor Cyan
    }
    $ErrorActionPreference = $PrevErrorAction
}

exit $ExitCode
