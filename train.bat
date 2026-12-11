@echo off
title AVA Model Training (GPU)
cd /d "%~dp0"

echo.
echo   ============================================
echo     AVA Aesthetic Model Training
echo   ============================================
echo.
echo   Python: active environment or local venv
echo.
echo   Optional: train.bat --subset 20000
echo   ============================================
echo.

set "CULL_PYTHON=python"
if not defined VIRTUAL_ENV if not defined CONDA_PREFIX if exist "venv\Scripts\python.exe" set "CULL_PYTHON=%CD%\venv\Scripts\python.exe"
"%CULL_PYTHON%" "%~dp0train_aesthetic.py" %*
exit /b %ERRORLEVEL%
