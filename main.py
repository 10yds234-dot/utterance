"""Application entry point for Utterance Studio."""

from __future__ import annotations

import multiprocessing
import os
import sys


class _NullStream:
    """Fallback stream when packaged as a windowed app with stdout/stderr=None."""

    encoding = "utf-8"

    def write(self, _data: str) -> int:
        return 0

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def _prepare_runtime() -> None:
    multiprocessing.freeze_support()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if getattr(sys, "frozen", False):
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if sys.stdout is None:
        sys.stdout = _NullStream()
    if sys.stderr is None:
        sys.stderr = _NullStream()


def main() -> int:
    _prepare_runtime()

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from app.core.paths import get_resource_path
    from app.ui.main_window import MainWindow
    from app.ui.styles import APP_STYLESHEET

    app = QApplication(sys.argv)
    app.setApplicationName("Utterance Studio")
    app.setOrganizationName("Utterance")
    app.setStyleSheet(APP_STYLESHEET)

    icon_path = get_resource_path("packaging", "icons", "app_icon.png")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
