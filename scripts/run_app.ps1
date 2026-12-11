$ErrorActionPreference = "Continue"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[ERROR] Virtual environment (.venv) not found." -ForegroundColor Red
    Write-Host "Please run setup.bat first to install Python, dependencies, OCR data, Ollama, and gemma3:1b." -ForegroundColor Yellow
    exit 1
}

$EnvPath = Join-Path $ProjectRoot ".env"
if (-not (Test-Path $EnvPath)) {
    $randomBytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($randomBytes)
    $secretKey = [System.BitConverter]::ToString($randomBytes).Replace("-", "").ToLowerInvariant()
    $envContent = "OPENAI_API_KEY=ollama`r`nOPENAI_BASE_URL=http://localhost:11434/v1`r`nOPENAI_CHAT_MODEL=gemma3:1b`r`nAPP_TITLE=SEHAT META`r`nFLASK_SECRET_KEY=$secretKey`r`n"
    [System.IO.File]::WriteAllText($EnvPath, $envContent, [System.Text.UTF8Encoding]::new($false))
    Write-Host "[INFO] Created default .env for SEHAT META with local Ollama (gemma3:1b)." -ForegroundColor Cyan
}

function Find-Ollama {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd -and (Test-Path $cmd.Source)) { return $cmd.Source }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "C:\Program Files\Ollama\ollama.exe"
    )
    foreach ($path in $candidates) {
        if (Test-Path $path) { return $path }
    }
    return $null
}

function Test-OllamaRunning {
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3 -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

$OllamaExe = Find-Ollama
if (-not $OllamaExe) {
    Write-Host "[ERROR] Ollama is not installed. Please run setup.bat first." -ForegroundColor Red
    exit 1
}

if (-not (Test-OllamaRunning)) {
    Write-Host "[INFO] Starting Ollama server..." -ForegroundColor Cyan
    Start-Process -FilePath $OllamaExe -ArgumentList "serve" -WindowStyle Hidden
    $ready = $false
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Seconds 1
        if (Test-OllamaRunning) {
            $ready = $true
            break
        }
    }
    if (-not $ready) {
        Write-Host "[ERROR] Ollama did not start in time on http://127.0.0.1:11434." -ForegroundColor Red
        exit 1
    }
}

$tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5 -ErrorAction Stop
$hasGemma = $false
if ($tags -and $tags.models) {
    foreach ($m in $tags.models) {
        if ($m.name -eq "gemma3:1b" -or $m.model -eq "gemma3:1b") {
            $hasGemma = $true
            break
        }
    }
}
if (-not $hasGemma) {
    Write-Host "[INFO] Pulling gemma3:1b model..." -ForegroundColor Cyan
    & $OllamaExe pull gemma3:1b
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[INFO] Launching SEHAT META inside .venv..." -ForegroundColor Green
Write-Host "[INFO] Opening http://localhost:5000 in your browser shortly. Press Ctrl+C here to stop." -ForegroundColor Cyan

Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-Command", "Start-Sleep -Seconds 2; Start-Process 'http://localhost:5000'"

& $VenvPython app.py
exit $LASTEXITCODE
