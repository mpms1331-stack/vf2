@echo off
chcp 65001 >nul
title VISION FABRIC AI - Treinamento YOLO via Terminal
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
    echo [ERRO] Ambiente virtual nao encontrado. Execute scripts\install.bat primeiro.
    pause
    exit /b 1
)

if not exist "dataset\data.yaml" (
    echo [ERRO] dataset\data.yaml nao encontrado.
    echo Prepare o dataset primeiro no Laboratorio de IA dentro do VISION FABRIC AI.
    pause
    exit /b 1
)

echo Iniciando treinamento Ultralytics YOLO utilizando dataset\data.yaml...
".venv\Scripts\python.exe" -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); m.train(data='dataset/data.yaml', epochs=30, imgsz=640, batch=8, project='models/runs', name='cli_train')"
pause
