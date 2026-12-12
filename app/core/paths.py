"""Cross-platform path helpers that work both from source and PyInstaller bundles."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return the read-only resource root (PyInstaller _MEIPASS or repo root)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


def get_resource_path(*parts: str) -> Path:
    """Resolve a bundled asset path safely across source and frozen builds."""
    return get_bundle_root().joinpath(*parts)


def get_user_data_dir() -> Path:
    """Return a persistent, writable application data directory per OS."""
    if not is_frozen():
        return Path(__file__).resolve().parents[2]

    if sys.platform == "darwin":
        base = Path.home() / "Documents" / "UtteranceStudio"
    elif os.name == "nt":
        base = Path.home() / "Documents" / "UtteranceStudio"
    else:
        base = Path.home() / ".local" / "share" / "UtteranceStudio"

    base.mkdir(parents=True, exist_ok=True)
    return base


def get_default_model_save_dir() -> Path:
    """Default directory for saving fine-tuned models."""
    return (get_user_data_dir() / "models" / "kcbert_austerlitz").resolve()


def get_rules_config_path() -> Path:
    """Persistent JSON path for user-customized classification rules."""
    return (get_user_data_dir() / "rules_config.json").resolve()
