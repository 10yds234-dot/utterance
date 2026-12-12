"""Evaluation metrics, confusion matrix, and high-confidence error analysis page."""

from __future__ import annotations

from typing import Optional

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.preprocessing import LABEL_NAMES
from app.core.trainer_engine import EvaluationResult, EvaluationWorker
from app.state import AppState
from app.ui.styles import COLORS
from app.ui.widgets.cards import SectionCard, StatCard
from app.ui.widgets.charts import ConfusionMatrixWidget

MAX_ERROR_ROWS = 2000


class EvaluationPage(QWidget):
    """Displays accuracy/F1, confusion matrix, wrong/high-confidence predictions, and CSV export."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._eval_worker: Optional[EvaluationWorker] = None

        self._build_ui()
        self.state.eval_changed.connect(self._render_result)
        self.state.dataset_changed.connect(self._sync_eval_button)
        self.state.model_changed.connect(self._sync_eval_button)
        self._sync_eval_button()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header + quick evaluate bar
        header_row = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        title = QLabel("평가 · 오류 분석")
        title.setProperty("class", "page-title")
        desc = QLabel(
            "혼동 행렬(Confusion Matrix), 오분류 문장 및 고확신 오분류(Sure Wrong) 사례를 점검하고 CSV로 내보냅니다."
        )
        desc.setProperty("class", "page-desc")
        title_col.addWidget(title)
        title_col.addWidget(desc)
        header_row.addLayout(title_col, 1)

        self.target_combo = QComboBox()
        self.target_combo.addItems(["시험 분할셋", "전체 데이터셋"])
        self.target_combo.setToolTip("평가에 사용할 데이터 범위")

        self.eval_progress = QProgressBar()
        self.eval_progress.setVisible(False)
        self.eval_progress.setFixedWidth(150)

        self.run_eval_btn = QPushButton("현재 모델로 평가 실행")
        self.run_eval_btn.setProperty("class", "primary")
        self.run_eval_btn.clicked.connect(self._run_eval_current)

        header_row.addWidget(self.target_combo)
        header_row.addWidget(self.eval_progress)
        header_row.addWidget(self.run_eval_btn)
        root.addLayout(header_row)

        # KPI Row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.stat_acc = StatCard("Accuracy", "—", "정확도", accent_color=COLORS["accent"])
        self.stat_f1 = StatCard("F1 Score", "—", "발화문 기준", accent_color=COLORS["speech_fg"])
        self.stat_loss = StatCard("Eval Loss", "—", "Cross-Entropy")
        self.stat_wrong = StatCard("오분류 문장", "—", "0 / 0", accent_color=COLORS["danger_fg"])
        self.stat_total = StatCard("평가 대상", "—", "문장 수")
        for c in (
            self.stat_acc,
            self.stat_f1,
            self.stat_loss,
            self.stat_wrong,
            self.stat_total,
        ):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # Middle section: Confusion Matrix + Summary
        mid_row = QHBoxLayout()
        mid_row.setSpacing(14)

        cm_card = SectionCard("혼동 행렬 (Confusion Matrix)")
        self.cm_widget = ConfusionMatrixWidget()
        cm_card.root_layout.addWidget(self.cm_widget, 1)
        mid_row.addWidget(cm_card, 5)

        summary_card = SectionCard("실험 요약 및 분석 팁")
        self.copy_summary_btn = QPushButton("요약 복사")
        self.copy_summary_btn.setEnabled(False)
        self.copy_summary_btn.clicked.connect(self._copy_summary)
        summary_card.header_row.addWidget(self.copy_summary_btn)

        self.summary_lbl = QLabel("평가 결과가 아직 없습니다.")
        self.summary_lbl.setWordWrap(True)
        self.summary_lbl.setStyleSheet(
            "background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; "
            "padding: 10px; font-family: 'SF Mono', 'Menlo', monospace; font-size: 11.5px; color: #1E293B;"
        )
        summary_card.root_layout.addWidget(self.summary_lbl)

        tip_lbl = QLabel(
            "오류 분석 가이드:\n"
            "• '고확신 오분류 순'에서 확률이 0.0 또는 1.0에 가까운데 틀린 문장은 모델 오류보다 자동 라벨링 규칙이나 문장 분리 오류일 가능성이 높습니다.\n"
            "• 예: [되었지요.—이렇게]처럼 줄표 앞 공백 누락으로 병합된 문장은 '2. 데이터 추론' 탭의 줄표 보정 옵션으로 해결됩니다.\n"
            "• '오분류 CSV 저장'은 Excel·Numbers에서 한글이 깨지지 않도록 UTF-8-SIG로 저장됩니다."
        )
        tip_lbl.setWordWrap(True)
        tip_lbl.setStyleSheet("font-size: 12px; color: #475569; line-height: 1.5;")
        summary_card.root_layout.addWidget(tip_lbl)
        summary_card.root_layout.addStretch(1)
        mid_row.addWidget(summary_card, 4)

        root.addLayout(mid_row)

        # Bottom Error Analysis Table Card
        err_card = SectionCard("오분류 · 예측 상세 분석")

        self.export_wrong_btn = QPushButton("오분류 CSV 저장")
        self.export_wrong_btn.setProperty("class", "ghost")
        self.export_wrong_btn.setEnabled(False)
        self.export_wrong_btn.clicked.connect(self._export_wrong_csv)

        self.export_all_btn = QPushButton("전체 시험 결과 CSV")
        self.export_all_btn.setEnabled(False)
        self.export_all_btn.clicked.connect(self._export_all_csv)

        err_card.header_row.addWidget(self.export_wrong_btn)
        err_card.header_row.addWidget(self.export_all_btn)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(
            [
                "고확신 오분류 순 (Sure Wrong)",
                "오분류 문장 전체 (Wrong)",
                "전체 시험 문장 (All Test)",
            ]
        )
        self.view_mode_combo.currentIndexChanged.connect(self._refresh_table)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("문장 내용 검색...")
        self.search_edit.textChanged.connect(self._refresh_table)

        self.count_lbl = QLabel("0건")
        self.count_lbl.setStyleSheet("font-size: 12px; color: #64748B;")

        filter_row.addWidget(self.view_mode_combo)
        filter_row.addWidget(self.search_edit, 1)
        filter_row.addWidget(self.count_lbl)
        err_card.root_layout.addLayout(filter_row)

        self.err_table = QTableWidget(0, 6)
        self.err_table.setHorizontalHeaderLabels(
            ["결과", "실제 라벨", "예측 라벨", "발화 확률", "확신도 (|p-0.5|)", "문장"]
        )
        self.err_table.setAlternatingRowColors(True)
        self.err_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.err_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.err_table.verticalHeader().setVisible(False)
        hdr = self.err_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)

        err_card.root_layout.addWidget(self.err_table, 1)
        root.addWidget(err_card, 1)

    def _sync_eval_button(self, *_args) -> None:
        has_data = self.state.dataset is not None and not self.state.dataset.full_df.empty
        running = self._eval_worker is not None and self._eval_worker.isRunning()
        self.run_eval_btn.setEnabled(has_data and not running)

    def _run_eval_current(self) -> None:
        bundle = self.state.dataset
        if bundle is None or bundle.full_df.empty:
            QMessageBox.warning(self, "데이터 없음", "먼저 '2. 데이터 추론' 탭에서 데이터 파일을 불러오세요.")
            return

        use_full = self.target_combo.currentIndex() == 1
        target_df = bundle.full_df if use_full or bundle.test_df.empty else bundle.test_df
        split_label = "전체 데이터" if (use_full or bundle.test_df.empty) else "시험 분할"

        self.run_eval_btn.setEnabled(False)
        self.eval_progress.setVisible(True)
        self.eval_progress.setRange(0, len(target_df))
        self.eval_progress.setValue(0)
        self.state.status_message.emit(
            f"'{self.state.classifier.model_name}' 모델로 {split_label}({len(target_df):,}건) 평가 중..."
        )

        self._eval_worker = EvaluationWorker(
            self.state.classifier, target_df, split_label=split_label
        )
        self._eval_worker.progress.connect(self._on_eval_progress)
        self._eval_worker.finished_ok.connect(self._on_eval_done)
        self._eval_worker.failed.connect(self._on_eval_failed)
        self._eval_worker.start()

    def _on_eval_progress(self, done: int, total: int) -> None:
        self.eval_progress.setMaximum(max(1, total))
        self.eval_progress.setValue(done)

    def _on_eval_done(self, result: EvaluationResult) -> None:
        self.eval_progress.setVisible(False)
        self._sync_eval_button()
        self.state.set_eval_result(result)

    def _on_eval_failed(self, err: str) -> None:
        self.eval_progress.setVisible(False)
        self._sync_eval_button()
        QMessageBox.critical(self, "평가 오류", f"평가 중 오류가 발생했습니다.\n\n{err}")

    def _render_result(self, result: Optional[EvaluationResult]) -> None:
        if result is None:
            self.cm_widget.clear()
            self.err_table.setRowCount(0)
            self.export_wrong_btn.setEnabled(False)
            self.export_all_btn.setEnabled(False)
            self.copy_summary_btn.setEnabled(False)
            return

        df = result.predictions_df
        wrong_cnt = int(df["is_wrong"].sum()) if not df.empty else 0
        total_cnt = len(df)
        err_rate = (wrong_cnt / total_cnt * 100.0) if total_cnt else 0.0

        self.stat_acc.set_value(f"{result.accuracy * 100:.2f}%", f"{result.accuracy:.4f}")
        self.stat_f1.set_value(f"{result.f1 * 100:.2f}%", f"{result.f1:.4f}")
        self.stat_loss.set_value(
            f"{result.eval_loss:.4f}" if result.eval_loss is not None else "—",
            "Cross-Entropy",
        )
        self.stat_wrong.set_value(f"{wrong_cnt:,}", f"/ {total_cnt:,} ({err_rate:.1f}%)")
        self.stat_total.set_value(f"{total_cnt:,}", result.split_label)

        self.cm_widget.set_matrix(result.confusion_matrix, result.class_labels)
        self.summary_lbl.setText(result.summary_line)
        self.copy_summary_btn.setEnabled(True)
        self.export_wrong_btn.setEnabled(wrong_cnt > 0)
        self.export_all_btn.setEnabled(total_cnt > 0)
        self._refresh_table()

    def _refresh_table(self) -> None:
        result = self.state.eval_result
        if result is None or result.predictions_df.empty:
            self.err_table.setRowCount(0)
            self.count_lbl.setText("0건")
            return

        df = result.predictions_df
        mode = self.view_mode_combo.currentIndex()
        if mode == 0:
            view = df[df["is_wrong"]].sort_values("confidence", ascending=False)
        elif mode == 1:
            view = df[df["is_wrong"]]
        else:
            view = df

        query = self.search_edit.text().strip().lower()
        if query:
            view = view[view["document"].astype(str).str.lower().str.contains(query, regex=False)]

        total = len(view)
        preview = view.head(MAX_ERROR_ROWS)

        self.err_table.setRowCount(len(preview))
        for row_idx, (_, rec) in enumerate(preview.iterrows()):
            is_wrong = bool(rec["is_wrong"])
            status_item = QTableWidgetItem("오분류" if is_wrong else "정답")
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if is_wrong:
                status_item.setBackground(QColor(COLORS["danger_bg"]))
                status_item.setForeground(QColor(COLORS["danger_fg"]))
            else:
                status_item.setBackground(QColor(COLORS["success_bg"]))
                status_item.setForeground(QColor(COLORS["success_fg"]))

            true_lbl = int(rec["label"])
            pred_lbl = int(rec["pred"])
            true_item = QTableWidgetItem(f"{LABEL_NAMES.get(true_lbl, str(true_lbl))} ({true_lbl})")
            true_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            pred_item = QTableWidgetItem(f"{LABEL_NAMES.get(pred_lbl, str(pred_lbl))} ({pred_lbl})")
            pred_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            prob_item = QTableWidgetItem(f"{float(rec['prob_speech']):.3f}")
            prob_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            conf_item = QTableWidgetItem(f"{float(rec['confidence']):.3f}")
            conf_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            doc_item = QTableWidgetItem(str(rec["document"]))

            self.err_table.setItem(row_idx, 0, status_item)
            self.err_table.setItem(row_idx, 1, true_item)
            self.err_table.setItem(row_idx, 2, pred_item)
            self.err_table.setItem(row_idx, 3, prob_item)
            self.err_table.setItem(row_idx, 4, conf_item)
            self.err_table.setItem(row_idx, 5, doc_item)

        self.err_table.resizeRowsToContents()
        self.count_lbl.setText(f"{total:,}건" if total <= MAX_ERROR_ROWS else f"{total:,}건 중 {MAX_ERROR_ROWS:,}건")

    def _copy_summary(self) -> None:
        if self.state.eval_result:
            QGuiApplication.clipboard().setText(self.state.eval_result.summary_line)
            self.state.status_message.emit("실험 요약 문자열이 클립보드에 복사되었습니다.")

    def _export_wrong_csv(self) -> None:
        result = self.state.eval_result
        if result is None:
            return
        wrong = result.predictions_df[result.predictions_df["is_wrong"]].sort_values(
            "confidence", ascending=False
        )
        save_path, _ = QFileDialog.getSaveFileName(
            self, "오분류 문장 CSV 저장", "wrong_predictions_austerlitz.csv", "CSV (*.csv)"
        )
        if not save_path:
            return
        wrong.to_csv(save_path, index=False, encoding="utf-8-sig")
        self.state.status_message.emit(f"오분류 CSV 저장 완료: {save_path}")

    def _export_all_csv(self) -> None:
        result = self.state.eval_result
        if result is None:
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "전체 시험 예측 CSV 저장", "evaluation_predictions.csv", "CSV (*.csv)"
        )
        if not save_path:
            return
        result.predictions_df.to_csv(save_path, index=False, encoding="utf-8-sig")
        self.state.status_message.emit(f"전체 시험 결과 CSV 저장 완료: {save_path}")
