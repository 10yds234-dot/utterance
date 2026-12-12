# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building Utterance Studio on macOS and Windows.

Usage:
  pyinstaller --clean --noconfirm packaging/utterance_studio.spec

Environment variables:
  BUILD_ONEFILE=1   Build a single portable executable (Windows/Linux).
                    On macOS, a native .app bundle is always produced.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

PROJECT_ROOT = Path(SPECPATH).resolve().parent
ICON_DIR = PROJECT_ROOT / "packaging" / "icons"
IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform.startswith("win")
ONEFILE = os.environ.get("BUILD_ONEFILE", "0") == "1" and not IS_MAC


def safe_copy_metadata(pkg: str):
    try:
        return copy_metadata(pkg)
    except Exception:
        return []


def safe_collect_data(pkg: str):
    try:
        return collect_data_files(pkg)
    except Exception:
        return []


def safe_collect_submodules(pkg: str):
    try:
        return collect_submodules(pkg)
    except Exception:
        return []


datas = []

# App icon asset for runtime window icon
png_icon = ICON_DIR / "app_icon.png"
if png_icon.exists():
    datas.append((str(png_icon), "packaging/icons"))

# Required package metadata (transformers/datasets check importlib.metadata at import time)
for meta_pkg in (
    "transformers",
    "datasets",
    "accelerate",
    "huggingface-hub",
    "tokenizers",
    "safetensors",
    "torch",
    "tqdm",
    "regex",
    "requests",
    "packaging",
    "filelock",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "pyarrow",
    "xxhash",
    "dill",
    "multiprocess",
    "PySide6",
):
    datas += safe_copy_metadata(meta_pkg)

# Data files (certificates, tokenizers, sklearn/transformers auxiliary assets)
for data_pkg in ("certifi", "transformers", "datasets", "tokenizers"):
    datas += safe_collect_data(data_pkg)

hiddenimports = [
    "sklearn.utils._cython_blas",
    "sklearn.neighbors.typedefs",
    "sklearn.neighbors.quad_tree",
    "sklearn.tree._utils",
    "sklearn.metrics._pairwise_distances_reduction._datasets_pair",
    "sklearn.metrics._pairwise_distances_reduction._middle_term_computer",
    "scipy.special.cython_special",
    "transformers.models.bert",
    "transformers.models.bert.modeling_bert",
    "transformers.models.bert.tokenization_bert",
    "transformers.models.bert.tokenization_bert_fast",
    "transformers.models.electra",
    "transformers.models.electra.modeling_electra",
    "transformers.models.electra.tokenization_electra",
    "transformers.models.electra.tokenization_electra_fast",
    "transformers.models.roberta",
    "transformers.models.xlm_roberta",
    "transformers.data.data_collator",
    "datasets.packaged_modules",
    "pyarrow.vendored.version",
]

excludes = [
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "sphinx",
]

icon_file = None
if IS_MAC and (ICON_DIR / "app_icon.icns").exists():
    icon_file = str(ICON_DIR / "app_icon.icns")
elif IS_WIN and (ICON_DIR / "app_icon.ico").exists():
    icon_file = str(ICON_DIR / "app_icon.ico")

a = Analysis(
    [str(PROJECT_ROOT / "main.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

if ONEFILE:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="UtteranceStudio",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        icon=icon_file,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="UtteranceStudio",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        icon=icon_file,
    )

    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="UtteranceStudio",
    )

    if IS_MAC:
        app = BUNDLE(
            coll,
            name="Utterance Studio.app",
            icon=icon_file,
            bundle_identifier="com.utterance.studio",
            info_plist={
                "CFBundleDisplayName": "Utterance Studio",
                "CFBundleShortVersionString": "0.1.0",
                "CFBundleVersion": "0.1.0",
                "NSHighResolutionCapable": True,
                "LSMinimumSystemVersion": "12.0",
            },
        )
