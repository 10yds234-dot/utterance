"""Inference & Document Style Analysis page (문체 분석)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from app.core.inference import PredictionItem
from app.core.preprocessing import (
    SAMPLE_SENTENCES,
    extract_paragraphs_from_file,
    split_sentences,
)
from app.core.trainer_engine import InferenceWorker, ModelLoadWorker
from app.state import AppState
from app.ui.styles import COLORS
from app.ui.widgets.cards import ProportionBar, SectionCard, StatCard


class InferencePage(QWidget):
    """Classify sentences or full documents into 발화문(1) vs 서술문(0)."""

    request_open_rules_page = Signal()

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._results: List[PredictionItem] = []
        self._load_worker: Optional[ModelLoadWorker] = None
        self._infer_worker: Optional[InferenceWorker] = None

        self._build_ui()
        self.state.model_changed.connect(self._sync_model_status)
        self._sync_model_status(self.state.classifier)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Page header
        header = QVBoxLayout()
        header.setSpacing(3)
        title = QLabel("문장 추론 (발화문 · 서술문 · 비문장)")
        title.setProperty("class", "page-title")
        desc = QLabel(
            "저장된 KcBERT 모델 또는 규칙 기반 분석기로 입력한 문장·본문을 발화문(1)·서술문(0)·비문장(2)으로 판별합니다."
        )
        desc.setProperty("class", "page-desc")
        header.addWidget(title)
        header.addWidget(desc)
        root.addLayout(header)

        # 1. Model loader bar
        model_card = SectionCard("모델 설정")
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText(
            "저장된 모델 폴더 경로 (예: models/kcbert_austerlitz) 또는 Hugging Face 모델 ID"
        )
        self.browse_model_btn = QPushButton("폴더 선택...")
        self.browse_model_btn.clicked.connect(self._browse_model_dir)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "mps", "cuda", "cpu"])
        self.device_combo.setToolTip("추론 연산 장치")
        self.device_combo.setFixedWidth(90)

        self.load_model_btn = QPushButton("모델 불러오기")
        self.load_model_btn.setProperty("class", "ghost")
        self.load_model_btn.clicked.connect(self._load_model)

        self.rule_mode_btn = QPushButton("규칙 기반 모드")
        self.rule_mode_btn.clicked.connect(self._switch_to_rule_mode)

        self.open_rules_btn = QPushButton("분류 기준 보기/수정")
        self.open_rules_btn.clicked.connect(self.request_open_rules_page.emit)

        row1.addWidget(self.model_path_edit, 1)
        row1.addWidget(self.browse_model_btn)
        row1.addWidget(self.device_combo)
        row1.addWidget(self.load_model_btn)
        row1.addWidget(self.rule_mode_btn)
        row1.addWidget(self.open_rules_btn)
        model_card.root_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(14)
        self.model_status_label = QLabel()
        self.model_status_label.setStyleSheet("font-size: 12px; color: #475569;")

        thresh_label = QLabel("발화문 판정 임계값:")
        thresh_label.setStyleSheet("font-size: 12px; color: #475569;")
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.05, 0.95)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(0.50)
        self.threshold_spin.setFixedWidth(82)

        row2.addWidget(self.model_status_label, 1)
        row2.addWidget(thresh_label)
        row2.addWidget(self.threshold_spin)
        model_card.root_layout.addLayout(row2)
        root.addWidget(model_card)

        # 2. Main vertical splitter: Input (top) + Results (bottom)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)

        # Input card
        input_card = SectionCard("텍스트 입력")
        self.sample_btn = QPushButton("예시 문장 넣기")
        self.sample_btn.clicked.connect(self._fill_samples)
        self.import_file_btn = QPushButton("파일 불러오기 (.txt / .json)")
        self.import_file_btn.clicked.connect(self._import_text_file)
        self.clear_btn = QPushButton("지우기")
        self.clear_btn.clicked.connect(self._clear_input)

        input_card.header_row.addWidget(self.sample_btn)
        input_card.header_row.addWidget(self.import_file_btn)
        input_card.header_row.addWidget(self.clear_btn)

        self.text_input = QPlainTextEdit()
        self.text_input.setPlaceholderText(
            "분석할 한국어 문장이나 본문을 입력하세요.\n"
            "• 줄바꿈으로 문장을 구분하거나, '자동 문장 분리'를 체크해 긴 문단을 한 번에 분석할 수 있습니다."
        )
        self.text_input.setMinimumHeight(115)
        input_card.root_layout.addWidget(self.text_input)

        action_row = QHBoxLayout()
        self.auto_split_cb = QCheckBox("자동 문장 분리 (마침표·물음표·느낌표 및 줄표 보정)")
        self.auto_split_cb.setChecked(True)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedWidth(180)

        self.run_btn = QPushButton("문장 추론 실행")
        self.run_btn.setProperty("class", "primary")
        self.run_btn.setMinimumWidth(140)
        self.run_btn.clicked.connect(self._run_inference)

        action_row.addWidget(self.auto_split_cb)
        action_row.addStretch(1)
        action_row.addWidget(self.progress_bar)
        action_row.addWidget(self.run_btn)
        input_card.root_layout.addLayout(action_row)

        splitter.addWidget(input_card)

        # Results card
        result_card = SectionCard("분석 결과")
        self.export_csv_btn = QPushButton("CSV 저장")
        self.export_csv_btn.setEnabled(False)
        self.export_csv_btn.clicked.connect(self._export_csv)
        self.export_json_btn = QPushButton("JSON 저장")
        self.export_json_btn.setEnabled(False)
        self.export_json_btn.clicked.connect(self._export_json)
        result_card.header_row.addWidget(self.export_csv_btn)
        result_card.header_row.addWidget(self.export_json_btn)

        # KPI strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.stat_total = StatCard("분석 항목", "0", "총 추출")
        self.stat_speech = StatCard(
            "발화문 (1)", "0", "0.0%", accent_color=COLORS["speech_fg"]
        )
        self.stat_narr = StatCard(
            "서술문 (0)", "0", "0.0%", accent_color=COLORS["narration_fg"]
        )
        self.stat_nonsent = StatCard(
            "비문장 (2)", "0", "0.0%", accent_color=COLORS["non_sent_fg"]
        )
        self.stat_mean = StatCard(
            "평균 발화 확률", "—", "P(발화문)", accent_color=COLORS["accent"]
        )
        for card in (
            self.stat_total,
            self.stat_speech,
            self.stat_narr,
            self.stat_nonsent,
            self.stat_mean,
        ):
            kpi_row.addWidget(card)
        result_card.root_layout.addLayout(kpi_row)

        # Proportion bar + legend
        prop_row = QHBoxLayout()
        prop_row.setSpacing(10)
        self.prop_left_lbl = QLabel("발화문 0%")
        self.prop_left_lbl.setStyleSheet(
            f"font-size: 11.5px; font-weight: 600; color: {COLORS['speech_fg']};"
        )
        self.prop_bar = ProportionBar()
        self.prop_mid_lbl = QLabel("서술문 0%")
        self.prop_mid_lbl.setStyleSheet(
            f"font-size: 11.5px; font-weight: 600; color: {COLORS['narration_fg']};"
        )
        self.prop_right_lbl = QLabel("비문장 0%")
        self.prop_right_lbl.setStyleSheet(
            f"font-size: 11.5px; font-weight: 600; color: {COLORS['non_sent_fg']};"
        )
        prop_row.addWidget(self.prop_left_lbl)
        prop_row.addWidget(self.prop_bar, 1)
        prop_row.addWidget(self.prop_mid_lbl)
        prop_row.addWidget(self.prop_right_lbl)
        result_card.root_layout.addLayout(prop_row)

        # Tabs: Table & Highlighted Document View
        self.view_tabs = QTabWidget()

        self.result_table = QTableWidget(0, 6)
        self.result_table.setHorizontalHeaderLabels(
            ["#", "분류", "발화 확률", "확신도", "문장", "분석 근거"]
        )
        self.result_table.setAlternatingRowColors(True)
        self.result_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.result_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.result_table.verticalHeader().setVisible(False)
        hdr = self.result_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.view_tabs.addTab(self.result_table, "표 보기")

        self.highlight_view = QTextBrowser()
        self.highlight_view.setOpenExternalLinks(False)
        self.highlight_view.setPlaceholderText(
            "분석 결과가 여기에 발화문(청록) / 서술문(남색) 하이라이트로 표시됩니다."
        )
        self.view_tabs.addTab(self.highlight_view, "문서 하이라이트 보기")

        result_card.root_layout.addWidget(self.view_tabs, 1)
        splitter.addWidget(result_card)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)

        root.addWidget(splitter, 1)

    def _sync_model_status(self, classifier) -> None:
        if classifier.is_neural:
            self.model_status_label.setText(
                f"● 활성 모델: {classifier.model_name}  |  장치: {classifier.device.upper()}  |  경로: {classifier.model_path}"
            )
            self.model_status_label.setStyleSheet(
                f"font-size: 12px; font-weight: 600; color: {COLORS['success_fg']};"
            )
            if classifier.model_path and not self.model_path_edit.text().strip():
                self.model_path_edit.setText(classifier.model_path)
        else:
            self.model_status_label.setText(
                "● 현재 규칙 기반 분석 모드입니다. 학습된 모델 폴더(예: kcbert_austerlitz)를 불러오면 신경망 추론을 사용할 수 있습니다."
            )
            self.model_status_label.setStyleSheet(
                f"font-size: 12px; color: {COLORS['warning_fg']};"
            )

    def _browse_model_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "저장된 모델 폴더 선택")
        if folder:
            self.model_path_edit.setText(folder)

    def load_model_from_path(self, path: str) -> None:
        """Public helper called after training finishes to load the newly saved model."""
        self.model_path_edit.setText(path)
        self._load_model()

    def _load_model(self) -> None:
        target = self.model_path_edit.text().strip()
        if not target:
            QMessageBox.warning(self, "모델 경로 필요", "불러올 모델 폴더 경로 또는 모델 ID를 입력하세요.")
            return

        self.load_model_btn.setEnabled(False)
        self.run_btn.setEnabled(False)
        self.load_model_btn.setText("불러오는 중...")
        self.state.status_message.emit(f"모델 불러오는 중: {target}")

        self._load_worker = ModelLoadWorker(
            self.state.classifier,
            target,
            device_preference=self.device_combo.currentText(),
        )
        self._load_worker.finished_ok.connect(self._on_model_loaded)
        self._load_worker.failed.connect(self._on_model_load_failed)
        self._load_worker.start()

    def _on_model_loaded(self, _classifier) -> None:
        self.load_model_btn.setEnabled(True)
        self.run_btn.setEnabled(True)
        self.load_model_btn.setText("모델 불러오기")
        self.state.notify_model_changed()

    def _on_model_load_failed(self, err: str) -> None:
        self.load_model_btn.setEnabled(True)
        self.run_btn.setEnabled(True)
        self.load_model_btn.setText("모델 불러오기")
        QMessageBox.critical(self, "모델 불러오기 실패", f"모델을 불러올 수 없습니다.\n\n{err}")

    def _switch_to_rule_mode(self) -> None:
        self.state.classifier.use_rule_mode()
        self.state.notify_model_changed()

    def _fill_samples(self) -> None:
        self.text_input.setPlainText("\n".join(SAMPLE_SENTENCES))

    def _clear_input(self) -> None:
        self.text_input.clear()

    def _import_text_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "분석할 텍스트/JSON 파일 선택",
            "",
            "지원 파일 (*.txt *.json *.md);;텍스트 파일 (*.txt);;JSON 파일 (*.json);;모든 파일 (*)",
        )
        if not file_path:
            return
        try:
            paragraphs = extract_paragraphs_from_file(file_path)
            self.text_input.setPlainText("\n".join(paragraphs))
            self.state.status_message.emit(
                f"파일 불러오기 완료: {Path(file_path).name} ({len(paragraphs):,}개 문단)"
            )
        except Exception as exc:
            QMessageBox.critical(self, "파일 읽기 오류", str(exc))

    def _run_inference(self) -> None:
        raw = self.text_input.toPlainText().strip()
        if not raw:
            QMessageBox.information(self, "입력 필요", "분석할 문장을 입력하거나 예시 문장을 넣어주세요.")
            return

        if self.auto_split_cb.isChecked():
            sentences = split_sentences(raw, fix_dash_split=True, min_length=1)
        else:
            sentences = [line.strip() for line in raw.splitlines() if line.strip()]

        if not sentences:
            QMessageBox.information(self, "문장 없음", "추출된 문장이 없습니다.")
            return

        self.run_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(sentences))
        self.progress_bar.setValue(0)
        self.state.status_message.emit(f"{len(sentences):,}개 문장 분석 중...")

        self._infer_worker = InferenceWorker(
            self.state.classifier,
            sentences,
            threshold=float(self.threshold_spin.value()),
        )
        self._infer_worker.progress.connect(self._on_infer_progress)
        self._infer_worker.finished_ok.connect(self._on_infer_done)
        self._infer_worker.failed.connect(self._on_infer_failed)
        self._infer_worker.start()

    def _on_infer_progress(self, done: int, total: int) -> None:
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(done)

    def _on_infer_done(self, items: List[PredictionItem]) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self._results = items
        self._render_results(items)
        self.export_csv_btn.setEnabled(bool(items))
        self.export_json_btn.setEnabled(bool(items))
        self.state.status_message.emit(f"문체 분석 완료: {len(items):,}개 문장")

    def _on_infer_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "추론 오류", f"분석 중 오류가 발생했습니다.\n\n{err}")

    def _render_results(self, items: List[PredictionItem]) -> None:
        total = len(items)
        speech_cnt = sum(1 for it in items if it.label_id == 1 and it.label_name == "발화문")
        narr_cnt = sum(1 for it in items if it.label_id == 0 and it.label_name == "서술문")
        nonsent_cnt = sum(1 for it in items if it.label_id == 2 or it.label_name == "비문장")
        speech_ratio = (speech_cnt / total) if total else 0.0
        narr_ratio = (narr_cnt / total) if total else 0.0
        nonsent_ratio = (nonsent_cnt / total) if total else 0.0
        mean_prob = (sum(it.prob_speech for it in items) / total) if total else 0.0

        self.stat_total.set_value(f"{total:,}", "총 추출")
        self.stat_speech.set_value(f"{speech_cnt:,}", f"{speech_ratio * 100:.1f}%")
        self.stat_narr.set_value(f"{narr_cnt:,}", f"{narr_ratio * 100:.1f}%")
        self.stat_nonsent.set_value(f"{nonsent_cnt:,}", f"{nonsent_ratio * 100:.1f}%")
        self.stat_mean.set_value(f"{mean_prob:.3f}", "평균 P(발화문)")

        self.prop_left_lbl.setText(f"발화문 {speech_ratio * 100:.1f}%")
        self.prop_mid_lbl.setText(f"서술문 {narr_ratio * 100:.1f}%")
        self.prop_right_lbl.setText(f"비문장 {nonsent_ratio * 100:.1f}%")
        self.prop_bar.set_ratios(
            speech_ratio, narr_ratio, nonsent_ratio, has_data=total > 0
        )

        # Populate table
        self.result_table.setRowCount(total)
        for row, it in enumerate(items):
            idx_item = QTableWidgetItem(str(it.index))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            lbl_item = QTableWidgetItem(it.label_name)
            lbl_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if it.label_name == "발화문":
                lbl_item.setBackground(QColor(COLORS["speech_bg"]))
                lbl_item.setForeground(QColor(COLORS["speech_fg"]))
            elif it.label_name == "서술문":
                lbl_item.setBackground(QColor(COLORS["narration_bg"]))
                lbl_item.setForeground(QColor(COLORS["narration_fg"]))
            elif it.label_name == "비문장":
                lbl_item.setBackground(QColor(COLORS["non_sent_bg"]))
                lbl_item.setForeground(QColor(COLORS["non_sent_fg"]))
            else:
                lbl_item.setBackground(QColor("#F1F5F9"))
                lbl_item.setForeground(QColor("#475569"))

            prob_text = "—" if it.label_name == "비문장" else f"{it.prob_speech:.3f}"
            prob_item = QTableWidgetItem(prob_text)
            prob_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            conf_item = QTableWidgetItem(f"{it.confidence * 100:.1f}%")
            conf_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            text_item = QTableWidgetItem(it.text)
            src_item = QTableWidgetItem(it.source)
            src_item.setForeground(QColor("#64748B"))

            self.result_table.setItem(row, 0, idx_item)
            self.result_table.setItem(row, 1, lbl_item)
            self.result_table.setItem(row, 2, prob_item)
            self.result_table.setItem(row, 3, conf_item)
            self.result_table.setItem(row, 4, text_item)
            self.result_table.setItem(row, 5, src_item)

        self.result_table.resizeRowsToContents()

        # Populate highlighted document view
        blocks: List[str] = [
            """
            <style>
                body { font-family: "Apple SD Gothic Neo", "Pretendard", sans-serif; line-height: 1.85; font-size: 13.5px; color: #0F172A; padding: 8px; }
                .sent { display: inline; padding: 2px 6px; border-radius: 5px; margin-right: 4px; }
                .speech { background-color: #CCFBF1; color: #115E59; }
                .narr { background-color: #EEF2FF; color: #312E81; }
                .nonsent { background-color: #FEF3C7; color: #92400E; }
                .unk { background-color: #F1F5F9; color: #475569; }
                .tag { font-size: 10.5px; font-weight: 700; opacity: 0.78; margin-left: 4px; }
                .row { margin-bottom: 8px; }
            </style>
            <div style="margin-bottom: 12px; font-size: 12px; color: #475569;">
                <span class="sent speech">발화문 (1)</span>
                <span class="sent narr">서술문 (0)</span>
                <span class="sent nonsent">비문장 (2)</span>
            </div>
            """
        ]
        for it in items:
            if it.label_name == "발화문":
                cls, tag = "speech", f"[{it.label_name} {it.prob_speech:.2f}]"
            elif it.label_name == "서술문":
                cls, tag = "narr", f"[{it.label_name} {it.prob_speech:.2f}]"
            elif it.label_name == "비문장":
                cls, tag = "nonsent", f"[{it.label_name}]"
            else:
                cls, tag = "unk", f"[{it.label_name}]"
            safe_text = html.escape(it.text)
            blocks.append(
                f'<div class="row">'
                f'<span class="sent {cls}" title="{html.escape(it.source)}">'
                f'{safe_text}<span class="tag">{tag}</span>'
                f'</span></div>'
            )
        self.highlight_view.setHtml("".join(blocks))

    def _export_csv(self) -> None:
        if not self._results:
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "분석 결과 CSV 저장", "utterance_predictions.csv", "CSV (*.csv)"
        )
        if not save_path:
            return
        df = pd.DataFrame(
            [
                {
                    "index": it.index,
                    "document": it.text,
                    "label_id": it.label_id,
                    "label": it.label_name,
                    "prob_speech": round(it.prob_speech, 4),
                    "confidence": round(it.confidence, 4),
                    "source": it.source,
                }
                for it in self._results
            ]
        )
        df.to_csv(save_path, index=False, encoding="utf-8-sig")
        self.state.status_message.emit(f"CSV 저장 완료: {save_path}")

    def _export_json(self) -> None:
        if not self._results:
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "분석 결과 JSON 저장", "utterance_predictions.json", "JSON (*.json)"
        )
        if not save_path:
            return
        payload = [
            {
                "index": it.index,
                "document": it.text,
                "label_id": it.label_id,
                "label": it.label_name,
                "prob_speech": round(it.prob_speech, 4),
                "confidence": round(it.confidence, 4),
                "source": it.source,
            }
            for it in self._results
        ]
        Path(save_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.state.status_message.emit(f"JSON 저장 완료: {save_path}")
