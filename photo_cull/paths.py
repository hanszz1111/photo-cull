"""Resolve source and bundled paths without relying on the current directory."""
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1]
RESOURCE_ROOT = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else SOURCE_ROOT
WEB_ROOT = RESOURCE_ROOT / "photo_cull" / "web"
