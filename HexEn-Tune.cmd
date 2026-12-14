@echo off
setlocal
title HexEn - GGML benchmark
call "%~dp0HexEn.cmd" --gguf-tune --foreground %*
exit /b %ERRORLEVEL%
