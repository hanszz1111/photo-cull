# -*- mode: python ; coding: utf-8 -*-
"""Compatibility entry point for the shared PyInstaller configuration."""
from pathlib import Path

CULL_PROJECT_ROOT = Path(SPECPATH)
spec = CULL_PROJECT_ROOT / "packaging" / "app.spec"
exec(compile(spec.read_bytes(), str(spec), "exec"))
