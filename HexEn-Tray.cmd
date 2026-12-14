@echo off
setlocal
call "%~dp0HexEn.cmd" --tray %*
exit /b %ERRORLEVEL%
