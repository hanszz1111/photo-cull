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
if ! command -v python3 &>/dev/null; then
    echo "❌ 未找到 python3，请先安装 Python 3.10+"
    echo "   推荐: brew install python@3.12"
    echo "   或从 https://www.python.org/downloads/ 下载安装"
    exit 1
fi

PYVER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✅ Python $PYVER"

# ---- 检查 tkinter（原生文件对话框需要） ----
if ! python3 -c "import tkinter" &>/dev/null; then
    echo "⚠️  tkinter 未安装（原生文件选择对话框需要）"
    echo "   安装方法: brew install python-tk@3.12"
    echo "   或确保使用 python.org 官方安装包（自带 tkinter）"
fi

# ---- 创建虚拟环境 ----
if [ -d "venv" ]; then
    echo "⚠️  虚拟环境已存在，跳过创建"
else
    echo ""
    echo "📦 创建虚拟环境..."
    python3 -m venv venv
    echo "✅ 虚拟环境创建完成"
fi

# ---- 激活虚拟环境 ----
source "$SCRIPT_DIR/venv/bin/activate"

# ---- 升级 pip ----
echo ""
echo "📦 升级 pip..."
pip install --upgrade pip -q

# ---- 安装依赖 ----
echo ""
echo "📦 安装依赖包（可能需要几分钟）..."
pip install -r requirements.txt

# ---- 验证关键依赖 ----
echo ""
echo "🔍 验证依赖..."
python3 -c "
import cv2; print(f'  ✅ OpenCV {cv2.__version__}')
import numpy; print(f'  ✅ NumPy {numpy.__version__}')
import flask; print(f'  ✅ Flask {flask.__version__}')
import PIL; print(f'  ✅ Pillow {PIL.__version__}')
import exifread; print(f'  ✅ exifread')
"

# mediapipe 和 rawpy 是可工作但非必需的
python3 -c "import mediapipe; print('  ✅ MediaPipe')" 2>/dev/null || \
    echo "  ⚠️  MediaPipe 未安装（人脸检测功能降级，不影响基本使用）"

python3 -c "import rawpy; print('  ✅ rawpy')" 2>/dev/null || \
    echo "  ⚠️  rawpy 未安装（RAW 格式支持受限）"

echo ""
echo "========================================"
echo "  ✅ 安装完成！"
echo "========================================"
echo ""
echo "  启动方法:"
echo "    1. 双击 run.sh（需要在终端中打开）"
echo "    2. 或在终端执行: bash $(basename "$0" | sed 's/setup/run/')"
echo ""
echo "  首次使用提示:"
echo "    - 浏览器会自动打开 http://127.0.0.1:8765"
echo "    - 点击「选择文件夹」弹出原生 macOS 文件对话框"
echo "    - 也可直接拖拽照片到网页窗口"
echo ""
