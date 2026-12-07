@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo.
echo   ============================================
echo         AI 智能筛图工具 v2.0
echo   ============================================
echo.
echo   🚀 正在启动服务...
echo.
echo   浏览器会自动打开: http://127.0.0.1:8765
echo   按 Ctrl+C 停止服务
echo   ============================================
echo.

timeout /t 1 /nobreak >nul
C:\Users\yh\miniconda3\envs\photo-cull\python.exe "%~dp0desktop_app.py"
pause
