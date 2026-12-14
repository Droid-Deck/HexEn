@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0HexEn.ps1" --onboard %*
set "HEXEN_RC=%ERRORLEVEL%"
if /I "%~1"=="--tray-import" if "%HEXEN_RC%"=="3" exit /b 3
if /I "%~1"=="--tray-import" if "%HEXEN_RC%"=="4" exit /b 4
if not "%HEXEN_RC%"=="0" (
    echo %CMDCMDLINE% | find /i "/c" >nul
    if not errorlevel 1 (
        echo.
        echo [HexEn] Onboarding exited with code %HEXEN_RC%. Press any key to close...
        pause >nul
    )
)
exit /b %HEXEN_RC%
