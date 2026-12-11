@echo off
title SEHAT META - Running Application
cd /d "%~dp0"
echo ============================================================
echo   Starting SEHAT META - Understand Your Health. Live Better.
echo ============================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_app.ps1"
set EXIT_CODE=%ERRORLEVEL%
if %EXIT_CODE% NEQ 0 (
    echo.
    echo [ERROR] Application stopped with exit code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)
exit /b 0
