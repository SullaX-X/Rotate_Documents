# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ArchiveScanPro (Windows 10/11 x64 --onedir portable bundle)."""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files

ROOT = Path(SPECPATH).resolve().parent

datas = []
binaries = []
hiddenimports = [
    "PIL.Image",
    "PIL.ImageOps",
    "img2pdf",
    "cv2",
    "numpy",
]

# Bundle rapid_orientation ONNX model (~6.8 MB) and yaml config
ro_datas, ro_bins, ro_hidden = collect_all("rapid_orientation")
datas += ro_datas
binaries += ro_bins
hiddenimports += ro_hidden

# Bundle onnxruntime native DLLs
ort_datas, ort_bins, ort_hidden = collect_all("onnxruntime")
datas += ort_datas
binaries += ort_bins
hiddenimports += ort_hidden

# Bundle PySide6 core/gui/widgets only via normal analysis + keep Qt tidy
# Bundle local ONNX models (DocAligner FastViT-SA24 ~79 MB) if present
models_dir = ROOT / "models"
if models_dir.is_dir():
    for f in models_dir.glob("*.onnx"):
        if f.is_file():
            datas.append((str(f), "models"))

# Bundle ScanTailor CLI + all DLLs/plugins recursively if present
st_dir = ROOT / "bin" / "scantailor"
if st_dir.is_dir():
    for f in st_dir.rglob("*"):
        if f.is_file():
            rel_parent = f.relative_to(st_dir).parent
            dest = str(Path("bin/scantailor") / rel_parent) if str(rel_parent) != "." else "bin/scantailor"
            datas.append((str(f), dest))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtCharts",
        "PySide6.QtQuick",
        "PySide6.QtQml",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ArchiveScanPro",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="ArchiveScanPro",
)
