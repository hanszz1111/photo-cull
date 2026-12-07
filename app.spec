# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for AI智能筛图 (Photo Culling Tool v2.0)
Build command:  pyinstaller AI智能筛图.spec
"""
import os
import sys

# Collect native dynamic libs from rawpy (libraw DLLs)
rawpy_datas = []
rawpy_binaries = []
try:
    from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files
    rawpy_binaries = collect_dynamic_libs('rawpy')
    rawpy_datas = collect_data_files('rawpy')
except Exception:
    pass

# Collect cv2 native libs and haarcascade XML files
cv2_binaries = []
cv2_datas = []
try:
    from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files
    cv2_binaries = collect_dynamic_libs('cv2')
    cv2_datas = collect_data_files('cv2')
except Exception:
    pass

# Fallback: manually find cv2 data dir for haarcascade XMLs
try:
    import cv2
    cv2_dir = os.path.dirname(cv2.__file__)
    cv2_data_dir = os.path.join(cv2_dir, 'data')
    if os.path.isdir(cv2_data_dir):
        # Add all haarcascade XML files
        for f in os.listdir(cv2_data_dir):
            if f.endswith('.xml'):
                full = os.path.join(cv2_data_dir, f)
                if os.path.isfile(full):
                    cv2_datas.append((full, os.path.join('cv2', 'data')))
        # Also add dnn models if present
        cv2_dnn_dir = os.path.join(cv2_dir, 'dnn')
        if os.path.isdir(cv2_dnn_dir):
            cv2_datas.append((cv2_dnn_dir, os.path.join('cv2', 'dnn')))
except Exception:
    pass

# Also collect exifread if used
exifread_datas = []
try:
    from PyInstaller.utils.hooks import collect_data_files
    exifread_datas = collect_data_files('exifread')
except Exception:
    pass

hidden_imports = [
    # rawpy / imaging
    'rawpy',
    'rawpy.rawpy',
    'exifread',
    'exifread.utils',
    # OpenCV
    'cv2',
    'cv2.data',
    'cv2.dnn',
    'cv2.ml',
    # numpy internals often missed
    'numpy',
    'numpy._core',
    'numpy.core._methods',
    'numpy.lib.format',
    'numpy.linalg',
    'numpy.linalg._umath_linalg',
    # PIL / Pillow
    'PIL',
    'PIL._imaging',
    'PIL.ExifTags',
    'PIL.Image',
    'PIL.TiffImagePlugin',
    'PIL.JpegImagePlugin',
    'PIL.PngImagePlugin',
    'PIL.WebPImagePlugin',
    # Flask & friends
    'flask',
    'flask.json',
    'werkzeug',
    'werkzeug.debug',
    'werkzeug.serving',
    'werkzeug.datastructures',
    'jinja2',
    'jinja2.ext',
    'jinja2.nodes',
    'markupsafe',
    'click',
    'blinker',
    'itsdangerous',
    # Dynamic imports in app.py routes
    'tkinter',
    'tkinter.filedialog',
    'webbrowser',
    'urllib.request',
    # pywebview desktop dependencies
    'webview',
    'webview.platforms',
    'webview.platforms.winforms',
    'webview.platforms.edge_chromium',
    'webview.js',
    'webview.util',
    'pythonnet',
    'clr_loader',
    'clr_loader.hostfxr',
    'bottle',
    'proxy_tools',
    # Standard library
    'json',
    're',
    'math',
    'shutil',
    'base64',
    'time',
    'collections',
    'pathlib',
    'concurrent.futures',
    'datetime',
    'io',
    'uuid',
    'hashlib',
]

a = Analysis(
    ['desktop_app.py'],
    pathex=[],
    binaries=rawpy_binaries + cv2_binaries,
    datas=[
        ('templates', 'templates'),
        ('static', 'static'),
    ] + rawpy_datas + cv2_datas + exifread_datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter.test',
        'tkinter.test.test_tkinter',
        'unittest',
        'test',
        'setuptools',
        'pip',
        'pkg_resources',
        'distutils',
        'pydoc',
        'lib2to3',
        'multiprocessing',
        'sqlite3',
        'ssl',
        'asyncio',
        'curses',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='AI-PhotoCull',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[
        'rawpy*.pyd',
        'opencv*.pyd',
        'cv2*.pyd',
        'numpy*.pyd',
    ],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
