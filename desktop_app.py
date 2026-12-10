"""AI 智能筛图工具 v2.0 — 原生桌面版（PyWebView）"""
import argparse
import sys
import os
import threading
import time
import urllib.request

import webview


def _get_base_dir():
    """返回包含 templates/ 和 static/ 的实际目录。"""
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


sys.path.insert(0, _get_base_dir())
from app import ALLOWED_ORIGINS, app

PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}"


class FlaskServer:
    """在后台线程中运行 Flask，提供 API 服务。"""

    def __init__(self):
        self._thread = None

    def start(self):
        self._thread = threading.Thread(
            target=app.run,
            kwargs={
                "host": "127.0.0.1",
                "port": PORT,
                "debug": False,
                "use_reloader": False,
            },
            daemon=True,
        )
        self._thread.start()
        # 等待 Flask 就绪
        for _ in range(50):
            try:
                urllib.request.urlopen(
                    f"{BASE_URL}/api/progress", timeout=0.5
                )
                return
            except Exception:
                time.sleep(0.1)


def main():
    if "--browser" in sys.argv:
        parser = argparse.ArgumentParser(description="Run Photo Cull in browser mode")
        parser.add_argument("--browser", action="store_true")
        parser.add_argument("--port", type=int, default=PORT)
        port = parser.parse_args().port
        ALLOWED_ORIGINS.add(f"http://127.0.0.1:{port}")
        ALLOWED_ORIGINS.add(f"http://localhost:{port}")
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
        return

    print(f"\n  AI 智能筛图 v2.0")
    print(f"  后端服务: {BASE_URL}\n")

    # 启动 Flask
    server = FlaskServer()
    server.start()

    # 原生桌面窗口
    window = webview.create_window(
        title="AI 智能筛图 v2.0",
        url=BASE_URL,
        width=1400,
        height=900,
        min_size=(960, 600),
        resizable=True,
        fullscreen=False,
        confirm_close=True,
        text_select=False,
    )

    webview.start(debug=False, private_mode=False)


if __name__ == "__main__":
    main()
