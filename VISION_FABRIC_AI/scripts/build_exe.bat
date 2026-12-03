@echo off
chcp 65001 >nul
title VISION FABRIC AI - Geracao de Executavel Windows (PyInstaller)
cd /d "%~dp0\.."

if not exist ".venv\Scripts\pyinstaller.exe" (
    echo [ERRO] PyInstaller nao encontrado no ambiente virtual. Execute scripts\install.bat primeiro.
    pause
    exit /b 1
)

echo Gerando executavel Windows a partir de vision_fabric_ai.spec...
".venv\Scripts\pyinstaller.exe" --noconfirm vision_fabric_ai.spec
echo.
echo Concluido! Verifique a pasta dist\VISION_FABRIC_AI\
pause
