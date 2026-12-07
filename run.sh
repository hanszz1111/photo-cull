#!/bin/bash
# AI 智能筛图工具 v2.0 — macOS 启动脚本
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 检查虚拟环境
if [ ! -d "$SCRIPT_DIR/venv" ]; then
    echo "❌ 未找到虚拟环境，请先运行: bash setup_mac.sh"
    exit 1
fi

# 激活虚拟环境
source "$SCRIPT_DIR/venv/bin/activate"

echo ""
echo "  📸 AI 智能筛图工具 v2.0"
echo "  服务地址: http://127.0.0.1:8765"
echo "  按 Ctrl+C 停止"
echo ""

# 启动桌面应用（含原生文件选择对话框 + 浏览器打开）
python "$SCRIPT_DIR/desktop_app.py"
