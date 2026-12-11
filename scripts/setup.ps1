$ErrorActionPreference = "Continue"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Write-Info($msg) { Write-Host "[INFO] $msg" -ForegroundColor Cyan }
function Write-Skip($msg) { Write-Host "[SKIP] $msg" -ForegroundColor Green }
function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Yellow }

function Find-PythonSupported {
    $candidates = @()
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        foreach ($v in @("3.13", "3.12", "3.11", "3.10", "3.9")) {
            $exe = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe -and (Test-Path $exe.Trim())) {
                return $exe.Trim()
            }
        }
    }

    foreach ($verDir in @("Python313", "Python312", "Python311", "Python310", "Python39")) {
        $candidates += "$env:LOCALAPPDATA\Programs\Python\$verDir\python.exe"
        $candidates += "C:\$verDir\python.exe"
        $candidates += "C:\Program Files\$verDir\python.exe"
    }
    foreach ($path in $candidates) {
        if (Test-Path $path) {
            $ver = (& $path --version 2>&1) | Out-String
            if ($ver -match "Python 3\.(9|10|11|12|13)\.") {
                return $path
            }
        }
    }

    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        $ver = (& $pythonCmd.Source --version 2>&1) | Out-String
        if ($ver -match "Python 3\.(9|10|11|12|13)\.") {
            return $pythonCmd.Source
        }
    }

    return $null
}

function Install-Python312 {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Info "Installing Python 3.12 via winget..."
        & winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements --scope user
        $found = Find-PythonSupported
        if ($found) { return $found }
    }

    Write-Info "Downloading official Python 3.9.13 installer..."
    $installer = Join-Path $env:TEMP "python-3.9.13-amd64.exe"
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.9.13/python-3.9.13-amd64.exe" -OutFile $installer
    Write-Info "Installing Python 3.9.13 silently..."
    $proc = Start-Process -FilePath $installer -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0" -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        Write-Host "[ERROR] Python installer exited with code $($proc.ExitCode)." -ForegroundColor Red
        exit 1
    }

    $found = Find-PythonSupported
    if (-not $found) {
        Write-Host "[ERROR] Python installation completed, but python.exe could not be located." -ForegroundColor Red
        exit 1
    }
    return $found
}

function Find-Ollama {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd -and (Test-Path $cmd.Source)) {
        return $cmd.Source
    }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "C:\Program Files\Ollama\ollama.exe"
    )
    foreach ($path in $candidates) {
        if (Test-Path $path) {
            return $path
        }
    }
    return $null
}

function Install-Ollama {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Info "Installing Ollama via winget..."
        & winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
        $found = Find-Ollama
        if ($found) { return $found }
    }

    Write-Info "Downloading OllamaSetup.exe..."
    $installer = Join-Path $env:TEMP "OllamaSetup.exe"
    Invoke-WebRequest -Uri "https://ollama.com/download/OllamaSetup.exe" -OutFile $installer
    Write-Info "Installing Ollama silently..."
    $proc = Start-Process -FilePath $installer -ArgumentList "/VERYSILENT /NORESTART" -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        Write-Host "[ERROR] Ollama installer exited with code $($proc.ExitCode)." -ForegroundColor Red
        exit 1
    }

    $found = Find-Ollama
    if (-not $found) {
        Write-Host "[ERROR] Ollama installation completed, but ollama.exe could not be found." -ForegroundColor Red
        exit 1
    }
    return $found
}

function Test-OllamaRunning {
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3 -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

# 1. Python (3.9 - 3.13)
Write-Step "1/7 Checking Python (3.9 - 3.13)"
$PythonExe = Find-PythonSupported
if ($PythonExe) {
    $pyVer = ((& $PythonExe --version 2>&1) | Out-String).Trim()
    Write-Skip "Supported Python already installed ($pyVer at $PythonExe)."
} else {
    $PythonExe = Install-Python312
    Write-Info "Installed Python at $PythonExe."
}

# 2. Virtual Environment (.venv)
Write-Step "2/7 Checking Virtual Environment (.venv)"
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if (Test-Path $VenvPython) {
    $venvVer = ((& $VenvPython --version 2>&1) | Out-String).Trim()
    if ($venvVer -match "Python 3\.(9|10|11|12|13)\.") {
        Write-Skip "Virtual environment (.venv) already exists ($venvVer)."
    } else {
        Write-Info "Existing .venv uses $venvVer; recreating with $PythonExe..."
        Remove-Item $VenvDir -Recurse -Force
        & $PythonExe -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { Write-Host "[ERROR] Failed to create .venv." -ForegroundColor Red; exit 1 }
    }
} else {
    Write-Info "Creating .venv..."
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { Write-Host "[ERROR] Failed to create .venv." -ForegroundColor Red; exit 1 }
}

# 3. Python Packages
Write-Step "3/7 Checking Python Dependencies (requirements.txt)"
$ReqFile = Join-Path $ProjectRoot "requirements.txt"
Write-Info "Ensuring required packages from requirements.txt are installed..."
& $VenvPython -m pip --disable-pip-version-check install -r $ReqFile
if ($LASTEXITCODE -ne 0) { Write-Host "[ERROR] pip install failed." -ForegroundColor Red; exit 1 }

# 4. Multilingual OCR (tesserocr + tessdata_fast)
Write-Step "4/7 Checking Local Multilingual OCR Support"
& $VenvPython -c "import tesserocr" 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Skip "tesserocr is already installed in .venv."
} else {
    $pyTag = (& $VenvPython -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')" 2>$null).Trim()
    $wheelUrl = "https://github.com/simonflueckiger/tesserocr-windows_build/releases/download/tesserocr-v2.11.0-tesseract-5.5.3/tesserocr-2.11.0-$pyTag-$pyTag-win_amd64.whl"
    Write-Info "Installing pre-built tesserocr wheel ($pyTag)..."
    & $VenvPython -m pip --disable-pip-version-check install $wheelUrl
    if ($LASTEXITCODE -ne 0) {
        Write-Info "Optional tesserocr wheel skipped; rapidocr-onnxruntime fallback remains available."
    }
}

$TessDir = Join-Path $ProjectRoot "tessdata"
if (-not (Test-Path $TessDir)) { New-Item -ItemType Directory -Force -Path $TessDir | Out-Null }
foreach ($lang in @("eng", "hin", "guj", "tel", "tam")) {
    $target = Join-Path $TessDir "$lang.traineddata"
    if (Test-Path $target) {
        Write-Skip "OCR language pack $lang.traineddata already exists."
    } else {
        Write-Info "Downloading OCR language pack: $lang.traineddata..."
        curl.exe -sL --max-time 30 "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/$lang.traineddata" -o $target
    }
}

# 5. Ollama
Write-Step "5/7 Checking Ollama"
$OllamaExe = Find-Ollama
if ($OllamaExe) {
    Write-Skip "Ollama is already installed ($OllamaExe)."
} else {
    $OllamaExe = Install-Ollama
    Write-Info "Installed Ollama at $OllamaExe."
}

# 6. Start Ollama Server & Pull gemma3:1b
Write-Step "6/7 Checking Ollama Service and Gemma Model (gemma3:1b)"
if (Test-OllamaRunning) {
    Write-Skip "Ollama server is already running."
} else {
    Write-Info "Starting Ollama server in the background..."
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
        Write-Host "[ERROR] Ollama server did not respond on http://127.0.0.1:11434 within 25 seconds." -ForegroundColor Red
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

if ($hasGemma) {
    Write-Skip "Ollama model gemma3:1b is already installed."
} else {
    Write-Info "Pulling Ollama model gemma3:1b (this may take a minute on first run)..."
    & $OllamaExe pull gemma3:1b
    if ($LASTEXITCODE -ne 0) { Write-Host "[ERROR] Failed to pull gemma3:1b." -ForegroundColor Red; exit 1 }
}

# 7. .env Configuration
Write-Step "7/7 Checking .env Configuration"
$EnvPath = Join-Path $ProjectRoot ".env"
if (Test-Path $EnvPath) {
    Write-Skip ".env file already exists."
} else {
    $randomBytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($randomBytes)
    $secretKey = [System.BitConverter]::ToString($randomBytes).Replace("-", "").ToLowerInvariant()
    $envContent = "OPENAI_API_KEY=ollama`r`nOPENAI_BASE_URL=http://localhost:11434/v1`r`nOPENAI_CHAT_MODEL=gemma3:1b`r`nAPP_TITLE=SEHAT META`r`nFLASK_SECRET_KEY=$secretKey`r`n"
    [System.IO.File]::WriteAllText($EnvPath, $envContent, [System.Text.UTF8Encoding]::new($false))
    Write-Info "Created .env configured for SEHAT META with local Ollama (gemma3:1b)."
}

Write-Host "`nAll SEHAT META checks and installations succeeded!" -ForegroundColor Green
exit 0
