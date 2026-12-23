@echo off
chcp 65001 >nul
rem 一键启动时尚图像服装检测与解析演示系统（GUI）
set "HF_ENDPOINT=https://hf-mirror.com"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "VENV_PY=C:\Users\TNT foever\venvs\fashion-detector\Scripts\python.exe"

if exist "%VENV_PY%" (
    "%VENV_PY%" "%~dp0app.py"
) else (
    python "%~dp0app.py"
)
if errorlevel 1 pause
