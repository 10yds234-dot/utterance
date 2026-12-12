"""Background model loading and batched inference workers for PySide6."""

from __future__ import annotations

import traceback
from typing import List

from PySide6.QtCore import QThread, Signal

from app.core.inference import StyleClassifier


class ModelLoadWorker(QThread):
    """Loads a saved model checkpoint or Hugging Face model off the UI thread."""

    finished_ok = Signal(object)  # StyleClassifier
    failed = Signal(str)

    def __init__(
        self,
        classifier: StyleClassifier,
        model_path: str,
        device_preference: str = "auto",
        max_length: int = 256,
    ) -> None:
        super().__init__()
        self._classifier = classifier
        self._model_path = model_path
        self._device_preference = device_preference
        self._max_length = max_length

    def run(self) -> None:
        try:
            self._classifier.load_model(
                self._model_path,
                device_preference=self._device_preference,
                max_length=self._max_length,
            )
            self.finished_ok.emit(self._classifier)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")


class InferenceWorker(QThread):
    """Runs batched inference off the UI thread."""

    progress = Signal(int, int)
    finished_ok = Signal(list)  # List[PredictionItem]
    failed = Signal(str)

    def __init__(
        self,
        classifier: StyleClassifier,
        texts: List[str],
        threshold: float = 0.5,
        batch_size: int = 32,
    ) -> None:
        super().__init__()
        self._classifier = classifier
        self._texts = texts
        self._threshold = threshold
        self._batch_size = batch_size

    def run(self) -> None:
        try:
            items = self._classifier.predict(
                self._texts,
                threshold=self._threshold,
                batch_size=self._batch_size,
                progress_cb=lambda done, total: self.progress.emit(done, total),
            )
            self.finished_ok.emit(items)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")
