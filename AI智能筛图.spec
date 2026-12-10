# -*- mode: python ; coding: utf-8 -*-
"""Compatibility entry point for the original Chinese executable name."""
from pathlib import Path

CULL_EXE_NAME = "AI智能筛图"
spec = Path(SPECPATH) / "app.spec"
exec(compile(spec.read_bytes(), str(spec), "exec"))
