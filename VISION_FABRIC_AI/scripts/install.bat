@echo off
chcp 65001 >nul
title VISION FABRIC AI v0.1.0 - Instalacao do Ambiente
cd /d "%~dp0\.."

echo ============================================================
echo   VISION FABRIC AI v0.1.0 - Instalador Automatico (Windows)
echo ============================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao encontrado no PATH do Windows.
    echo Instale o Python 3.10 ou 3.11 em https://www.python.org/downloads/
    echo e marque a opcao "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/3] Criando ambiente virtual Python (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERRO] Falha ao criar o ambiente virtual.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Ambiente virtual .venv ja existente.
)

echo [2/3] Atualizando pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/3] Instalando PySide6, OpenCV, PyTorch, Ultralytics YOLO e NumPy...
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo [ERRO] Falha durante a instalacao das dependencias.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Instalacao concluida com sucesso!
echo   Para iniciar o software, execute scripts\start.bat
echo ============================================================
pause
