@echo off
chcp 65001 >nul
echo ========================================
echo   AI 智能筛图 v2.0 — 打包构建
echo ========================================
echo.

REM Check PyInstaller
where pyinstaller >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [提示] 正在安装 PyInstaller...
    pip install pyinstaller --quiet
    echo.
)

REM Clean previous builds
if exist build (
    echo [1/3] 清理旧构建...
    rmdir /s /q build
)
if exist dist (
    rmdir /s /q dist
)

echo [2/3] 开始 PyInstaller 打包（需要几分钟）...
echo.
python -m PyInstaller app.spec

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ========================================
    echo   构建失败！请检查错误信息。
    echo ========================================
    pause
    exit /b 1
)

echo.
echo [3/3] 创建分发包...
powershell -Command "Compress-Archive -Path 'dist\dist\AI-PhotoCull.exe' -DestinationPath 'AI智能筛图_v2.0_portable.zip' -Force"

echo.
echo ========================================
echo   构建成功！
echo   输出: dist\dist\AI-PhotoCull.exe
echo   分发包: AI智能筛图_v2.0_portable.zip
echo ========================================
echo.
echo 使用方法: 将 AI智能筛图_v2.0_portable.zip 发给其他人，
echo 解压后双击 AI-PhotoCull.exe 即可使用。
echo.
pause
