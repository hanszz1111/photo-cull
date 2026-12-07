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
echo   程序将在桌面窗口中打开
echo   按 Ctrl+C 停止服务
echo   ============================================
echo.

if not exist "%~dp0venv\Scripts\python.exe" (
    echo 请按 README.md 的 Windows 安装步骤创建 venv。
    pause
    exit /b 1
)
"%~dp0venv\Scripts\python.exe" "%~dp0desktop_app.py"
pause
