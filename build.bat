@echo off
chcp 65001 >nul
echo ========================================
echo   AI 智能筛图 v2.0 — 打包构建
echo ========================================
echo.

cd /d "%~dp0"
set "CULL_PYTHON=python"
if exist "venv\Scripts\python.exe" set "CULL_PYTHON=%CD%\venv\Scripts\python.exe"
"%CULL_PYTHON%" -m pip install pyinstaller --quiet
if errorlevel 1 exit /b 1
"%CULL_PYTHON%" download_runtime_model.py
if errorlevel 1 exit /b 1

echo [2/3] 开始 PyInstaller 打包（需要几分钟）...
echo.
"%CULL_PYTHON%" -m PyInstaller --noconfirm app.spec

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ========================================
    echo   构建失败！请检查错误信息。
    echo ========================================
    pause
    exit /b 1
)

echo.
if not exist "dist\AI-PhotoCull.exe" exit /b 1

echo [3/3] 创建分发包...
powershell -Command "Compress-Archive -ErrorAction Stop -Path 'dist\AI-PhotoCull.exe' -DestinationPath 'AI智能筛图_v2.0_portable.zip' -Force"
if errorlevel 1 exit /b 1

echo.
echo ========================================
echo   构建成功！
echo   输出: dist\AI-PhotoCull.exe
echo   分发包: AI智能筛图_v2.0_portable.zip
echo ========================================
echo.
echo 使用方法: 将 AI智能筛图_v2.0_portable.zip 发给其他人，
echo 解压后双击 AI-PhotoCull.exe 即可使用。
echo.
pause
