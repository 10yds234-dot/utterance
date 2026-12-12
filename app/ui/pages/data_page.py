"""Dataset loading, preprocessing, auto-labeling, and interactive review page."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd
from PySide6.QtCore import Qt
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
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.preprocessing import (
    LABEL_NAMES,
    DatasetBundle,
    PreprocessConfig,
    load_and_preprocess,
    resplit_dataset,
)
from app.state import AppState
from app.ui.styles import COLORS
from app.ui.widgets.cards import ProportionBar, SectionCard, StatCard

MAX_PREVIEW_ROWS = 1500


class DataPage(QWidget):
    """Load corpus files, run auto-labeling, inspect/edit labels, and export splits."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self._row_index_map: List[int] = []  # visible table row -> full_df index

        self._build_ui()
        self._sync_rule_toggles(self.state.rules)
        self.state.rules_changed.connect(self._sync_rule_toggles)

    def _sync_rule_toggles(self, rules) -> None:
        self.strip_report_cb.setChecked(rules.enable_reporting_clause)
        self.noun_speech_cb.setChecked(rules.enable_noun_sentence_split)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header
        header = QVBoxLayout()
        header.setSpacing(3)
        title = QLabel("데이터 추론 (파일 일괄 분류 · 검수)")
        title.setProperty("class", "page-title")
        desc = QLabel(
            "국립국어원 JSON(WARW 등), TXT, CSV 파일을 불러와 문장 분리 및 발화문/서술문 일괄 추론·라벨 검수를 수행합니다."
        )
        desc.setProperty("class", "page-desc")
        header.addWidget(title)
        header.addWidget(desc)
        root.addLayout(header)

        # 1. File & Preprocessing options card
        cfg_card = SectionCard("데이터 파일 및 분류 규칙")

        file_row = QHBoxLayout()
        file_row.setSpacing(8)
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("JSON (예: WARW2500010210.json), TXT, 또는 CSV 파일 경로")
        self.browse_btn = QPushButton("파일 선택...")
        self.browse_btn.clicked.connect(self._browse_file)
        self.run_btn = QPushButton("데이터 추론 실행")
        self.run_btn.setProperty("class", "primary")
        self.run_btn.clicked.connect(self._run_preprocess)
        file_row.addWidget(self.file_path_edit, 1)
        file_row.addWidget(self.browse_btn)
        file_row.addWidget(self.run_btn)
        cfg_card.root_layout.addLayout(file_row)

        opts_row1 = QHBoxLayout()
        opts_row1.setSpacing(16)

        self.fix_dash_cb = QCheckBox("줄표(—) 앞 공백 누락 보정 ([.?!]— 분리)")
        self.fix_dash_cb.setChecked(True)
        self.fix_dash_cb.setToolTip(
            "원본 노트북 오류 분석에서 발견된 '되었지요.—이렇게' 문장 병합 오류를 방지합니다."
        )

        self.strip_report_cb = QCheckBox("인용 전달절 제거 후 발화문 라벨링")
        self.strip_report_cb.setChecked(True)

        self.noun_speech_cb = QCheckBox("명사·단어 문장 자동 구분 (대화→발화 / 일반→서술)")
        self.noun_speech_cb.setChecked(True)
        self.noun_speech_cb.setToolTip(
            "문장부호가 있는 명사·단어 문장을 대화 단서 유무에 따라 발화문('네 그림.')과 서술문('침묵.', '정리함.')으로 자동 구분합니다."
        )

        self.dedup_cb = QCheckBox("중복 문장 제거")
        self.dedup_cb.setChecked(True)

        opts_row1.addWidget(self.fix_dash_cb)
        opts_row1.addWidget(self.strip_report_cb)
        opts_row1.addWidget(self.noun_speech_cb)
        opts_row1.addWidget(self.dedup_cb)
        opts_row1.addStretch(1)
        cfg_card.root_layout.addLayout(opts_row1)

        opts_row2 = QHBoxLayout()
        opts_row2.setSpacing(14)

        self.min_len_spin = QSpinBox()
        self.min_len_spin.setRange(1, 200)
        self.min_len_spin.setValue(10)
        self.min_len_spin.setFixedWidth(74)

        self.test_ratio_spin = QDoubleSpinBox()
        self.test_ratio_spin.setRange(0.05, 0.50)
        self.test_ratio_spin.setSingleStep(0.05)
        self.test_ratio_spin.setDecimals(2)
        self.test_ratio_spin.setValue(0.20)
        self.test_ratio_spin.setFixedWidth(78)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        self.seed_spin.setFixedWidth(84)

        opts_row2.addWidget(QLabel("최소 문장 길이:"))
        opts_row2.addWidget(self.min_len_spin)
        opts_row2.addWidget(QLabel("시험 분할 비율:"))
        opts_row2.addWidget(self.test_ratio_spin)
        opts_row2.addWidget(QLabel("시드(Seed):"))
        opts_row2.addWidget(self.seed_spin)
        opts_row2.addStretch(1)
        cfg_card.root_layout.addLayout(opts_row2)

        root.addWidget(cfg_card)

        # 2. Statistics KPI strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.stat_para = StatCard("전체 문단", "—", "원본 문단")
        self.stat_extracted = StatCard("추출 항목", "—", "중복 제거 후")
        self.stat_narr = StatCard(
            "서술문 (0)", "—", "0.0%", accent_color=COLORS["narration_fg"]
        )
        self.stat_speech = StatCard(
            "발화문 (1)", "—", "0.0%", accent_color=COLORS["speech_fg"]
        )
        self.stat_nonsent = StatCard(
            "비문장 (2)", "—", "0.0%", accent_color=COLORS["non_sent_fg"]
        )
        self.stat_excluded = StatCard("제외 · 미분류", "—", "규칙 미일치")
        for c in (
            self.stat_para,
            self.stat_extracted,
            self.stat_narr,
            self.stat_speech,
            self.stat_nonsent,
            self.stat_excluded,
        ):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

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
        root.addLayout(prop_row)

        # 3. Interactive Dataset Table Card
        table_card = SectionCard(
            "데이터셋 미리보기 및 라벨 검수",
            "행을 선택한 뒤 '라벨 전환' 버튼을 누르거나 더블클릭하면 서술문(0) → 발화문(1) → 비문장(2) 순으로 직접 수정할 수 있습니다.",
        )

        self.toggle_label_btn = QPushButton("선택 행 라벨 전환 (0 → 1 → 2)")
        self.toggle_label_btn.setProperty("class", "ghost")
        self.toggle_label_btn.setEnabled(False)
        self.toggle_label_btn.clicked.connect(self._toggle_selected_label)

        self.export_csv_btn = QPushButton("전체 CSV 내보내기")
        self.export_csv_btn.setEnabled(False)
        self.export_csv_btn.clicked.connect(self._export_full_csv)

        table_card.header_row.addWidget(self.toggle_label_btn)
        table_card.header_row.addWidget(self.export_csv_btn)

        # Filter bar
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(
            [
                "전체 추출 항목",
                "서술문 (0)만",
                "발화문 (1)만",
                "비문장 (2)만",
                "인용 전달절 제거됨",
                "제외 · 미분류",
            ]
        )
        self.filter_combo.currentIndexChanged.connect(self._refresh_table)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("문장 키워드 검색...")
        self.search_edit.textChanged.connect(self._refresh_table)

        self.showing_lbl = QLabel("0건 표시")
        self.showing_lbl.setStyleSheet("font-size: 12px; color: #64748B;")

        filter_row.addWidget(self.filter_combo)
        filter_row.addWidget(self.search_edit, 1)
        filter_row.addWidget(self.showing_lbl)
        table_card.root_layout.addLayout(filter_row)

        self.data_table = QTableWidget(0, 4)
        self.data_table.setHorizontalHeaderLabels(["#", "라벨", "추출 근거", "문장"])
        self.data_table.setAlternatingRowColors(True)
        self.data_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.data_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.data_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.data_table.verticalHeader().setVisible(False)
        self.data_table.cellDoubleClicked.connect(self._on_cell_double_clicked)

        hdr = self.data_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)

        table_card.root_layout.addWidget(self.data_table, 1)
        root.addWidget(table_card, 1)

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "코퍼스 파일 선택",
            "",
            "지원 파일 (*.json *.txt *.csv);;JSON 파일 (*.json);;텍스트 파일 (*.txt);;CSV 파일 (*.csv);;모든 파일 (*)",
        )
        if path:
            self.file_path_edit.setText(path)

    def _run_preprocess(self) -> None:
        path = self.file_path_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "파일 필요", "전처리할 JSON, TXT 또는 CSV 파일을 선택하세요.")
            return
        if not Path(path).exists():
            QMessageBox.warning(self, "파일 없음", f"파일을 찾을 수 없습니다:\n{path}")
            return

        cfg = PreprocessConfig(
            min_length=int(self.min_len_spin.value()),
            fix_dash_split=self.fix_dash_cb.isChecked(),
            strip_reporting_clause=self.strip_report_cb.isChecked(),
            label_noun_ending_as_speech=self.noun_speech_cb.isChecked(),
            deduplicate=self.dedup_cb.isChecked(),
            test_size=float(self.test_ratio_spin.value()),
            seed=int(self.seed_spin.value()),
            rules=self.state.rules,
        )
        try:
            bundle = load_and_preprocess(path, cfg)
        except Exception as exc:
            QMessageBox.critical(self, "전처리 오류", str(exc))
            return

        self.state.set_dataset(bundle)
        self._update_stats(bundle)
        self._refresh_table()
        self.export_csv_btn.setEnabled(not bundle.full_df.empty)

    def _update_stats(self, bundle: DatasetBundle) -> None:
        total = len(bundle.full_df)
        speech = bundle.speech_count
        narr = bundle.narration_count
        nonsent = bundle.non_sentence_count
        sr = bundle.speech_ratio
        nr = bundle.narration_ratio
        nsr = bundle.non_sentence_ratio

        self.stat_para.set_value(f"{bundle.paragraph_count:,}", f"원시 항목 {bundle.raw_sentence_count:,}")
        self.stat_extracted.set_value(
            f"{total:,}", f"시험 {len(bundle.test_df):,} · 중복 -{bundle.duplicates_removed:,}"
        )
        self.stat_narr.set_value(f"{narr:,}", f"{nr * 100:.1f}%" if total else "0.0%")
        self.stat_speech.set_value(f"{speech:,}", f"{sr * 100:.1f}%" if total else "0.0%")
        self.stat_nonsent.set_value(f"{nonsent:,}", f"{nsr * 100:.1f}%" if total else "0.0%")
        self.stat_excluded.set_value(f"{len(bundle.excluded_df):,}", "규칙 미일치")

        self.prop_left_lbl.setText(f"발화문 {sr * 100:.1f}%")
        self.prop_mid_lbl.setText(f"서술문 {nr * 100:.1f}%")
        self.prop_right_lbl.setText(f"비문장 {nsr * 100:.1f}%")
        self.prop_bar.set_ratios(sr, nr, nsr, has_data=total > 0)

    def _refresh_table(self) -> None:
        bundle: Optional[DatasetBundle] = self.state.dataset
        if bundle is None:
            self.data_table.setRowCount(0)
            self._row_index_map.clear()
            self.toggle_label_btn.setEnabled(False)
            self.showing_lbl.setText("0건 표시")
            return

        mode = self.filter_combo.currentIndex()
        query = self.search_edit.text().strip().lower()
        is_excluded_mode = mode == 5

        if is_excluded_mode:
            df = bundle.excluded_df
            self.toggle_label_btn.setEnabled(False)
        else:
            df = bundle.full_df
            if mode == 1:
                df = df[df["label"] == 0]
            elif mode == 2:
                df = df[df["label"] == 1]
            elif mode == 3:
                df = df[df["label"] == 2]
            elif mode == 4:
                df = df[df["rule_source"] == "인용 전달절 제거"]
            self.toggle_label_btn.setEnabled(True)

        if query and not df.empty:
            df = df[df["document"].astype(str).str.lower().str.contains(query, regex=False)]

        total_matches = len(df)
        preview = df.head(MAX_PREVIEW_ROWS)
        self._row_index_map = list(preview.index)

        self.data_table.setRowCount(len(preview))
        for row_pos, (orig_idx, rec) in enumerate(preview.iterrows()):
            idx_item = QTableWidgetItem(str(orig_idx + 1))
            idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            if is_excluded_mode:
                lbl_item = QTableWidgetItem("제외")
                lbl_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl_item.setBackground(QColor("#F1F5F9"))
                lbl_item.setForeground(QColor("#64748B"))
            else:
                lbl_val = int(rec["label"])
                lbl_text = f"{LABEL_NAMES.get(lbl_val, str(lbl_val))} ({lbl_val})"
                lbl_item = QTableWidgetItem(lbl_text)
                lbl_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if lbl_val == 1:
                    lbl_item.setBackground(QColor(COLORS["speech_bg"]))
                    lbl_item.setForeground(QColor(COLORS["speech_fg"]))
                elif lbl_val == 2:
                    lbl_item.setBackground(QColor(COLORS["non_sent_bg"]))
                    lbl_item.setForeground(QColor(COLORS["non_sent_fg"]))
                else:
                    lbl_item.setBackground(QColor(COLORS["narration_bg"]))
                    lbl_item.setForeground(QColor(COLORS["narration_fg"]))

            rule_item = QTableWidgetItem(str(rec.get("rule_source", "")))
            rule_item.setForeground(QColor("#64748B"))
            doc_item = QTableWidgetItem(str(rec["document"]))

            self.data_table.setItem(row_pos, 0, idx_item)
            self.data_table.setItem(row_pos, 1, lbl_item)
            self.data_table.setItem(row_pos, 2, rule_item)
            self.data_table.setItem(row_pos, 3, doc_item)

        if total_matches > MAX_PREVIEW_ROWS:
            self.showing_lbl.setText(
                f"총 {total_matches:,}건 중 상위 {MAX_PREVIEW_ROWS:,}건 표시"
            )
        else:
            self.showing_lbl.setText(f"{total_matches:,}건 표시")

    def _on_cell_double_clicked(self, row: int, _col: int) -> None:
        if self.filter_combo.currentIndex() != 5:
            self._flip_row_label(row)

    def _toggle_selected_label(self) -> None:
        row = self.data_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "행 선택", "라벨을 변경할 문장 행을 먼저 선택하세요.")
            return
        self._flip_row_label(row)

    def _flip_row_label(self, visible_row: int) -> None:
        bundle = self.state.dataset
        if bundle is None or visible_row >= len(self._row_index_map):
            return
        orig_idx = self._row_index_map[visible_row]
        old_val = int(bundle.full_df.at[orig_idx, "label"])
        new_val = (old_val + 1) % 3
        bundle.full_df.at[orig_idx, "label"] = new_val
        bundle.full_df.at[orig_idx, "rule_source"] = "수동 수정"

        train_df, test_df = resplit_dataset(
            bundle.full_df, bundle.config.test_size, bundle.config.seed
        )
        bundle.train_df = train_df
        bundle.test_df = test_df

        self.state.set_dataset(bundle)
        self._update_stats(bundle)
        self._refresh_table()

    def _export_full_csv(self) -> None:
        bundle = self.state.dataset
        if bundle is None or bundle.full_df.empty:
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "전처리 데이터셋 CSV 저장", "preprocessed_utterance.csv", "CSV (*.csv)"
        )
        if not save_path:
            return
        bundle.full_df.to_csv(save_path, index=False, encoding="utf-8-sig")
        self.state.status_message.emit(f"데이터셋 CSV 저장 완료: {save_path}")
