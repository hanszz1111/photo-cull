@echo off
title AVA Model Training (GPU)
cd /d "%~dp0"

echo.
echo   ============================================
echo     AVA Aesthetic Model Training
echo   ============================================
echo.
echo   GPU: NVIDIA RTX 3060 (CUDA 12.4)
echo   Python: conda photo-cull (3.12)
echo.
echo   Optional: train.bat --subset 20000
echo   ============================================
echo.

C:\Users\yh\miniconda3\envs\photo-cull\python.exe "%~dp0train_aesthetic.py" %*
pause
