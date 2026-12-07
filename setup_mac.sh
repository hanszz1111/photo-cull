#!/bin/bash
# AI 智能筛图工具 v2.0 — macOS 一键安装脚本
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================"
echo "  📸 AI 智能筛图工具 v2.0 — macOS 安装"
echo "========================================"
echo ""

# ---- 检查 Python3 ----
if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN=python3.12
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
else
    echo "❌ 未找到 Python，请先安装 Python 3.12"
    echo "   推荐: brew install python@3.12"
    echo "   或从 https://www.python.org/downloads/ 下载安装"
    exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo "❌ Python 版本过旧，请先安装 Python 3.12"
    exit 1
fi

PYVER=$("$PYTHON_BIN" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✅ Python $PYVER"

# ---- 检查 tkinter（原生文件对话框需要） ----
if ! "$PYTHON_BIN" -c "import tkinter" &>/dev/null; then
    echo "⚠️  tkinter 未安装（原生文件选择对话框需要）"
    echo "   安装方法: brew install python-tk@3.12"
    echo "   或确保使用 python.org 官方安装包（自带 tkinter）"
fi

# ---- 创建虚拟环境 ----
if [ -d "venv" ]; then
    if ! venv/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
        echo "❌ 旧 venv 无法使用。请将它改名后重新运行安装脚本。"
        exit 1
    fi
    echo "⚠️  虚拟环境已存在，跳过创建"
else
    echo ""
    echo "📦 创建虚拟环境..."
    "$PYTHON_BIN" -m venv venv
    echo "✅ 虚拟环境创建完成"
fi

# ---- 激活虚拟环境 ----
source "$SCRIPT_DIR/venv/bin/activate"

# ---- 升级 pip ----
echo ""
echo "📦 升级 pip..."
python -m pip install --upgrade pip -q

# ---- 安装依赖 ----
echo ""
echo "📦 安装依赖包（可能需要几分钟）..."
python -m pip install -r requirements.txt

echo "📦 安装并校验 MediaPipe 与 YuNet 模型..."
python download_runtime_model.py
python install_portrait_model.py

# ---- 验证关键依赖 ----
echo ""
echo "🔍 验证依赖..."
python -c "
import cv2; print(f'  ✅ OpenCV {cv2.__version__}')
import numpy; print(f'  ✅ NumPy {numpy.__version__}')
import flask; print('  ✅ Flask')
import PIL; print(f'  ✅ Pillow {PIL.__version__}')
import exifread; print(f'  ✅ exifread')
import mediapipe; print('  ✅ MediaPipe')
import onnxruntime; print('  ✅ ONNX Runtime')
import rawpy; print('  ✅ RAW 支持')
"

echo ""
echo "========================================"
echo "  ✅ 安装完成！"
echo "========================================"
echo ""
echo "  启动方法:"
echo "    在终端执行: bash run.sh"
echo ""
echo "  首次使用提示:"
echo "    - run.sh 会打开桌面窗口"
echo "    - 点击「选择文件夹」弹出原生 macOS 文件对话框"
echo "    - 也可直接拖拽照片到网页窗口"
echo ""
