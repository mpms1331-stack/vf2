@echo off
chcp 65001 >nul
title VISION FABRIC AI v0.1.0
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
    echo [AVISO] Ambiente virtual nao encontrado. Execute scripts\install.bat primeiro.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo.
    echo [ERRO] O aplicativo foi encerrado com erro. Verifique as mensagens acima.
    pause
)
