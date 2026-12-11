@echo off
title SEHAT META - Automated Setup
cd /d "%~dp0"
echo ============================================================
echo   SEHAT META - Environment Setup
echo   Understand Your Health. Live Better.
echo ============================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1"
set EXIT_CODE=%ERRORLEVEL%
echo.
if %EXIT_CODE% NEQ 0 (
    echo [ERROR] Setup encountered an issue ^(exit code %EXIT_CODE%^).
    echo Please review the message above and try again.
    pause
    exit /b %EXIT_CODE%
)
echo [SUCCESS] Setup complete! You can now run: run_app.bat
pause
exit /b 0
