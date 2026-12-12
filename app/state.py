"""Centralized reactive application state shared across UI pages."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, Signal

from app.core.device import DeviceInfo, get_device_info
from app.core.inference import StyleClassifier
from app.core.preprocessing import DatasetBundle
from app.core.rules import ClassificationRules, load_rules, save_rules
from app.core.trainer_engine import EvaluationResult


class AppState(QObject):
    """Holds current dataset, classifier, user rules, and evaluation result."""

    dataset_changed = Signal(object)  # Optional[DatasetBundle]
    model_changed = Signal(object)  # StyleClassifier
    eval_changed = Signal(object)  # Optional[EvaluationResult]
    rules_changed = Signal(object)  # ClassificationRules
    status_message = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.device_info: DeviceInfo = get_device_info()
        self.rules: ClassificationRules = load_rules()
        self.dataset: Optional[DatasetBundle] = None
        self.classifier: StyleClassifier = StyleClassifier(rules=self.rules)
        self.eval_result: Optional[EvaluationResult] = None

    def set_dataset(self, bundle: Optional[DatasetBundle]) -> None:
        self.dataset = bundle
        self.dataset_changed.emit(bundle)
        if bundle is not None:
            self.status_message.emit(
                f"데이터셋 로드됨: {len(bundle.full_df):,}개 항목 "
                f"(발화문 {bundle.speech_count:,} / 서술문 {bundle.narration_count:,} / 비문장 {bundle.non_sentence_count:,})"
            )

    def notify_model_changed(self) -> None:
        self.model_changed.emit(self.classifier)
        mode_str = (
            f"모델 로드됨: {self.classifier.model_name} ({self.classifier.device.upper()})"
            if self.classifier.is_neural
            else "규칙 기반 분석 모드"
        )
        self.status_message.emit(mode_str)

    def set_eval_result(self, result: Optional[EvaluationResult]) -> None:
        self.eval_result = result
        self.eval_changed.emit(result)
        if result is not None:
            self.status_message.emit(
                f"평가 완료 — Accuracy {result.accuracy:.4f} / F1 {result.f1:.4f}"
            )

    def update_rules(self, rules: ClassificationRules, *, persist: bool = True) -> None:
        self.rules = rules
        self.classifier.set_rules(rules)
        if persist:
            saved_path = save_rules(rules)
            self.status_message.emit(f"분류 규칙이 저장 및 적용되었습니다: {saved_path}")
        else:
            self.status_message.emit("분류 규칙이 적용되었습니다.")
        self.rules_changed.emit(rules)
