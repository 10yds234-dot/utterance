"""Background model loading, inference, and evaluation workers for PySide6."""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from PySide6.QtCore import QThread, Signal
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

from app.core.inference import StyleClassifier
from app.core.preprocessing import LABEL_NAMES


@dataclass
class EvaluationResult:
    model_name: str
    accuracy: float
    f1: float
    eval_loss: Optional[float]
    confusion_matrix: List[List[int]]
    predictions_df: pd.DataFrame
    summary_line: str
    saved_dir: Optional[str] = None
    split_label: str = "시험 분할"
    class_labels: List[str] = field(default_factory=lambda: ["서술문 (0)", "발화문 (1)"])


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


class EvaluationWorker(QThread):
    """Evaluates an active classifier (neural or rule-based) on a labeled DataFrame."""

    progress = Signal(int, int)
    finished_ok = Signal(object)  # EvaluationResult
    failed = Signal(str)

    def __init__(
        self,
        classifier: StyleClassifier,
        eval_df: pd.DataFrame,
        threshold: float = 0.5,
        split_label: str = "시험 분할",
    ) -> None:
        super().__init__()
        self._classifier = classifier
        self._eval_df = eval_df.copy().reset_index(drop=True)
        self._threshold = threshold
        self._split_label = split_label

    def run(self) -> None:
        try:
            texts = self._eval_df["document"].astype(str).tolist()
            y_true = self._eval_df["label"].astype(int).to_numpy()
            items = self._classifier.predict(
                texts,
                threshold=self._threshold,
                progress_cb=lambda done, total: self.progress.emit(done, total),
            )
            probs = np.array([it.prob_speech for it in items], dtype=float)
            preds = np.array([it.label_id for it in items], dtype=int)

            has_non_sent = bool((y_true == 2).any() or (preds == 2).any())
            label_ids = [0, 1, 2] if has_non_sent else [0, 1]
            class_labels = [f"{LABEL_NAMES[i]} ({i})" for i in label_ids]

            acc = float(accuracy_score(y_true, preds))
            f1 = float(
                f1_score(
                    y_true,
                    preds,
                    average="macro" if has_non_sent else "binary",
                    zero_division=0,
                )
            )
            cm = confusion_matrix(y_true, preds, labels=label_ids).tolist()

            loss_val: Optional[float] = None
            if not has_non_sent:
                clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
                try:
                    loss_val = float(log_loss(y_true, clipped, labels=[0, 1]))
                except ValueError:
                    loss_val = None

            res_df = self._eval_df.copy()
            res_df["pred"] = preds
            res_df["prob_speech"] = np.round(probs, 4)
            res_df["confidence"] = np.round(np.abs(probs - 0.5), 4)
            res_df["is_wrong"] = res_df["pred"] != res_df["label"]

            f1_tag = "macro_f1" if has_non_sent else "f1"
            summary = (
                f"MODEL={self._classifier.model_name} | TARGET={self._split_label} | "
                f"N_EVAL={len(res_df)} | accuracy={acc:.4f} | {f1_tag}={f1:.4f}"
            )
            result = EvaluationResult(
                model_name=self._classifier.model_name,
                accuracy=acc,
                f1=f1,
                eval_loss=loss_val,
                confusion_matrix=cm,
                predictions_df=res_df,
                summary_line=summary,
                saved_dir=self._classifier.model_path,
                split_label=self._split_label,
                class_labels=class_labels,
            )
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")
