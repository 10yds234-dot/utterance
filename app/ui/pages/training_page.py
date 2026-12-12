"""Fine-tuning workbench page (모델 학습)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.core.paths import get_default_model_save_dir
from app.core.preprocessing import DatasetBundle
from app.core.trainer_engine import (
    EvaluationResult,
    ModelMetadata,
    TrainingConfig,
    TrainingWorker,
)
from app.state import AppState
from app.ui.styles import COLORS
from app.ui.widgets.cards import SectionCard
from app.ui.widgets.charts import TrainingCurveWidget


class TrainingPage(QWidget):
    """Configure hyperparameters, launch HF Trainer fine-tuning, and monitor live curves."""

    request_open_data_page = Signal()
    request_open_eval_page = Signal()
    model_saved_ready = Signal(str)  # emits saved_dir when auto-load is enabled

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._worker: Optional[TrainingWorker] = None

        self._build_ui()
        self.state.dataset_changed.connect(self._sync_dataset_banner)
        self._sync_dataset_banner(self.state.dataset)

    @property
    def is_training(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header
        header = QVBoxLayout()
        header.setSpacing(3)
        title = QLabel("모델 학습 (KcBERT / BERT 파인튜닝)")
        title.setProperty("class", "page-title")
        desc = QLabel(
            "전처리된 데이터셋으로 사전학습 한국어 언어모델을 파인튜닝하고, 실시간 손실·F1 곡선과 로그를 확인합니다."
        )
        desc.setProperty("class", "page-desc")
        header.addWidget(title)
        header.addWidget(desc)
        root.addLayout(header)

        # Dataset readiness banner
        banner_card = SectionCard()
        banner_row = QHBoxLayout()
        banner_row.setSpacing(10)
        self.dataset_banner_lbl = QLabel()
        self.goto_data_btn = QPushButton("데이터 전처리로 이동")
        self.goto_data_btn.setProperty("class", "ghost")
        self.goto_data_btn.clicked.connect(self.request_open_data_page.emit)
        banner_row.addWidget(self.dataset_banner_lbl, 1)
        banner_row.addWidget(self.goto_data_btn)
        banner_card.root_layout.addLayout(banner_row)
        root.addWidget(banner_card)

        # Hyperparameters Card
        hp_card = SectionCard("학습 하이퍼파라미터")
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(
            [
                "beomi/kcbert-base",
                "klue/bert-base",
                "beomi/kcbert-large",
                "monologg/koelectra-base-v3-discriminator",
            ]
        )

        self.max_len_spin = QSpinBox()
        self.max_len_spin.setRange(32, 512)
        self.max_len_spin.setSingleStep(32)
        self.max_len_spin.setValue(256)
        self.max_len_spin.setToolTip("만연체 문장 길이를 고려해 기본 256 (비교 실험 시 64 추천)")

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 30)
        self.epochs_spin.setValue(4)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(16)
        self.batch_spin.setToolTip("large 모델이나 메모리 부족 시 8 이하 권장")

        self.lr_edit = QLineEdit("2e-5")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "mps", "cuda", "cpu"])

        default_save = str(get_default_model_save_dir())
        self.save_dir_edit = QLineEdit(default_save)
        self.browse_save_btn = QPushButton("폴더...")
        self.browse_save_btn.clicked.connect(self._browse_save_dir)
        save_row = QHBoxLayout()
        save_row.setSpacing(6)
        save_row.addWidget(self.save_dir_edit, 1)
        save_row.addWidget(self.browse_save_btn)

        grid.addWidget(QLabel("사전학습 모델"), 0, 0)
        grid.addWidget(self.model_combo, 0, 1, 1, 3)
        grid.addWidget(QLabel("연산 장치"), 0, 4)
        grid.addWidget(self.device_combo, 0, 5)

        grid.addWidget(QLabel("MAX_LEN"), 1, 0)
        grid.addWidget(self.max_len_spin, 1, 1)
        grid.addWidget(QLabel("EPOCHS"), 1, 2)
        grid.addWidget(self.epochs_spin, 1, 3)
        grid.addWidget(QLabel("BATCH"), 1, 4)
        grid.addWidget(self.batch_spin, 1, 5)

        grid.addWidget(QLabel("학습률 (LR)"), 2, 0)
        grid.addWidget(self.lr_edit, 2, 1)
        grid.addWidget(QLabel("시드 (SEED)"), 2, 2)
        grid.addWidget(self.seed_spin, 2, 3)
        grid.addWidget(QLabel("저장 경로"), 2, 4)
        grid.addLayout(save_row, 2, 5)

        grid.setColumnStretch(1, 2)
        grid.setColumnStretch(3, 2)
        grid.setColumnStretch(5, 3)
        hp_card.root_layout.addLayout(grid)

        # Action row
        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.autoload_cb = QCheckBox("학습 완료 후 저장된 모델을 문체 분석기에 자동 로드")
        self.autoload_cb.setChecked(True)

        self.start_btn = QPushButton("학습 시작")
        self.start_btn.setProperty("class", "primary")
        self.start_btn.setMinimumWidth(130)
        self.start_btn.clicked.connect(self._start_training)

        self.stop_btn = QPushButton("학습 중단")
        self.stop_btn.setProperty("class", "danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_training)

        action_row.addWidget(self.autoload_cb)
        action_row.addStretch(1)
        action_row.addWidget(self.stop_btn)
        action_row.addWidget(self.start_btn)
        hp_card.root_layout.addLayout(action_row)
        root.addWidget(hp_card)

        # Progress & Model Meta Card
        prog_card = SectionCard("진행 상태 및 모델 요약")
        prog_top = QHBoxLayout()
        self.stage_lbl = QLabel("대기 중")
        self.stage_lbl.setStyleSheet("font-weight: 600; color: #0F172A;")
        self.step_lbl = QLabel("0 / 0 step")
        self.step_lbl.setStyleSheet("color: #64748B; font-size: 12px;")
        prog_top.addWidget(self.stage_lbl, 1)
        prog_top.addWidget(self.step_lbl)
        prog_card.root_layout.addLayout(prog_top)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_card.root_layout.addWidget(self.progress_bar)

        self.meta_lbl = QLabel(
            "학습을 시작하면 모델 파라미터 수, 구조(층·은닉 크기·어텐션 헤드), 평균 토큰 길이가 표시됩니다."
        )
        self.meta_lbl.setStyleSheet("font-size: 12px; color: #475569;")
        self.meta_lbl.setWordWrap(True)
        prog_card.root_layout.addWidget(self.meta_lbl)
        root.addWidget(prog_card)

        # Bottom splitter: Left = live curve, Right = log console
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        chart_card = SectionCard("실시간 학습 곡선")
        self.curve_widget = TrainingCurveWidget()
        chart_card.root_layout.addWidget(self.curve_widget, 1)
        splitter.addWidget(chart_card)

        log_card = SectionCard("학습 로그")
        clear_log_btn = QPushButton("로그 지우기")
        clear_log_btn.clicked.connect(self._clear_logs)
        log_card.header_row.addWidget(clear_log_btn)

        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        log_card.root_layout.addWidget(self.log_console, 1)
        splitter.addWidget(log_card)

        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 5)
        root.addWidget(splitter, 1)

    def _sync_dataset_banner(self, bundle: Optional[DatasetBundle]) -> None:
        if bundle is None or bundle.train_df.empty:
            self.dataset_banner_lbl.setText(
                "● 준비된 데이터셋이 없습니다. 먼저 '데이터 전처리' 탭에서 JSON/TXT/CSV 코퍼스를 불러오세요."
            )
            self.dataset_banner_lbl.setStyleSheet(
                f"font-size: 12.5px; font-weight: 600; color: {COLORS['warning_fg']};"
            )
            self.start_btn.setEnabled(False)
        else:
            self.dataset_banner_lbl.setText(
                f"● 학습 데이터 준비됨: 학습 {len(bundle.train_df):,}건 / 시험 {len(bundle.test_df):,}건 "
                f"(발화문 비율 {bundle.speech_ratio * 100:.1f}%) — {Path(bundle.source_path).name}"
            )
            self.dataset_banner_lbl.setStyleSheet(
                f"font-size: 12.5px; font-weight: 600; color: {COLORS['success_fg']};"
            )
            if not self.is_training:
                self.start_btn.setEnabled(True)

    def _browse_save_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "모델을 저장할 폴더 선택")
        if folder:
            self.save_dir_edit.setText(folder)

    def _clear_logs(self) -> None:
        self.log_console.clear()

    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_console.appendPlainText(f"[{ts}] {msg}")

    def _start_training(self) -> None:
        bundle = self.state.dataset
        if bundle is None or bundle.train_df.empty:
            QMessageBox.warning(self, "데이터셋 필요", "먼저 데이터 전처리 탭에서 데이터를 불러오세요.")
            return

        if not self.state.device_info.torch_available:
            QMessageBox.critical(
                self,
                "PyTorch 미설치",
                "모델 학습을 위해서는 torch, transformers, datasets, accelerate 패키지가 설치되어 있어야 합니다.",
            )
            return

        try:
            lr = float(self.lr_edit.text().strip())
            if lr <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "학습률 오류", "유효한 학습률을 입력하세요 (예: 2e-5).")
            return

        cfg = TrainingConfig(
            model_name=self.model_combo.currentText().strip(),
            max_len=int(self.max_len_spin.value()),
            epochs=int(self.epochs_spin.value()),
            batch_size=int(self.batch_spin.value()),
            learning_rate=lr,
            seed=int(self.seed_spin.value()),
            save_dir=self.save_dir_edit.text().strip() or "models/kcbert_austerlitz",
            device_preference=self.device_combo.currentText(),
        )

        self.curve_widget.clear()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.step_lbl.setText("준비 중...")
        self._set_running_ui(True)
        self._append_log("학습 파이프라인을 시작합니다...")

        self._worker = TrainingWorker(bundle, cfg)
        self._worker.log_message.connect(self._append_log)
        self._worker.stage_changed.connect(self.stage_lbl.setText)
        self._worker.metadata_ready.connect(self._on_metadata_ready)
        self._worker.step_progress.connect(self._on_step_progress)
        self._worker.metric_logged.connect(self.curve_widget.add_metric)
        self._worker.finished_ok.connect(self._on_train_finished)
        self._worker.cancelled.connect(self._on_train_cancelled)
        self._worker.failed.connect(self._on_train_failed)
        self._worker.start()

    def _stop_training(self) -> None:
        if self._worker and self._worker.isRunning():
            self.stop_btn.setEnabled(False)
            self._worker.request_stop()

    def _set_running_ui(self, running: bool) -> None:
        self.start_btn.setEnabled(not running and self.state.dataset is not None)
        self.stop_btn.setEnabled(running)
        for widget in (
            self.model_combo,
            self.max_len_spin,
            self.epochs_spin,
            self.batch_spin,
            self.lr_edit,
            self.seed_spin,
            self.device_combo,
            self.save_dir_edit,
            self.browse_save_btn,
        ):
            widget.setEnabled(not running)

    def _on_metadata_ready(self, meta: ModelMetadata) -> None:
        self.meta_lbl.setText(
            f"모델: {meta.model_name}  |  구조: {meta.num_layers}층, 은닉 {meta.hidden_size}, "
            f"어텐션 헤드 {meta.num_attention_heads}개, 어휘 {meta.vocab_size:,}  |  "
            f"파라미터: {meta.total_params_m:.1f}M (약 {meta.approx_size_mb:.0f}MB)  |  "
            f"평균 토큰 길이: {meta.mean_token_len:.1f} (절삭률 {meta.truncated_ratio * 100:.1f}%)"
        )

    def _on_step_progress(self, step: int, total: int, epoch: float, elapsed: float) -> None:
        pct = int(round((step / max(1, total)) * 100))
        self.progress_bar.setValue(min(100, pct))
        eta_str = ""
        if step > 0 and total > step:
            eta_sec = (elapsed / step) * (total - step)
            eta_str = f" · 남은 시간 약 {eta_sec / 60:.1f}분"
        self.step_lbl.setText(
            f"step {step:,} / {total:,} ({pct}%) · epoch {epoch:.2f} · 경과 {elapsed / 60:.1f}분{eta_str}"
        )

    def _on_train_finished(self, result: EvaluationResult) -> None:
        self._set_running_ui(False)
        self.progress_bar.setValue(100)
        self.state.set_eval_result(result)

        if self.autoload_cb.isChecked() and result.saved_dir:
            self.model_saved_ready.emit(result.saved_dir)

        reply = QMessageBox.information(
            self,
            "학습 완료",
            f"모델 학습 및 저장이 완료되었습니다.\n\n"
            f"• Accuracy: {result.accuracy:.4f}\n"
            f"• F1 Score: {result.f1:.4f}\n"
            f"• 저장 경로: {result.saved_dir}\n\n"
            f"평가 · 오류 분석 탭에서 혼동 행렬과 오분류 문장을 확인하세요.",
        )
        _ = reply
        self.request_open_eval_page.emit()

    def _on_train_cancelled(self, msg: str) -> None:
        self._set_running_ui(False)
        self.stage_lbl.setText("중단됨")
        self._append_log(msg)
        self.state.status_message.emit(msg)

    def _on_train_failed(self, err: str) -> None:
        self._set_running_ui(False)
        self.stage_lbl.setText("오류 발생")
        self._append_log(f"ERROR: {err}")
        QMessageBox.critical(self, "학습 오류", f"학습 중 오류가 발생했습니다.\n\n{err}")
