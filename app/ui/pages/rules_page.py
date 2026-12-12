"""Classification rules guide, interactive rule editor, and live test sandbox."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.core.paths import get_rules_config_path
from app.core.preprocessing import LABEL_NAMES, auto_label_sentence
from app.core.rules import (
    ClassificationRules,
    format_token_list,
    parse_token_list,
)
from app.state import AppState
from app.ui.styles import COLORS
from app.ui.widgets.cards import SectionCard


class RulesPage(QWidget):
    """Explains 발화문/서술문 classification criteria and lets users customize & test rules."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state

        self._build_ui()
        self._load_rules_into_form(self.state.rules)
        self.state.rules_changed.connect(self._load_rules_into_form)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(14)

        # Page header
        header = QVBoxLayout()
        header.setSpacing(3)
        title = QLabel("분류 기준 안내 · 사용자 규칙 설정")
        title.setProperty("class", "page-title")
        desc = QLabel(
            "서술문(0)과 발화문(1)을 판별하는 우선순위 기준을 확인하고, 원하는 종결어미·추임새·예외 규칙을 직접 수정할 수 있습니다."
        )
        desc.setProperty("class", "page-desc")
        header.addWidget(title)
        header.addWidget(desc)
        root.addLayout(header)

        # 1. Classification Guide Card
        guide_card = SectionCard(
            "발화문 · 서술문 판별 원리 및 우선순위",
            "규칙 기반 추론과 '2. 데이터 추론'의 자동 분류는 아래 1 → 6단계 순서대로 검사합니다. "
            "(KcBERT 모델을 불러온 경우에는 신경망이 문맥 전체를 보고 0.00~1.00 확률로 직접 판별합니다.)",
        )

        steps_grid = QGridLayout()
        steps_grid.setHorizontalSpacing(12)
        steps_grid.setVerticalSpacing(8)

        step_rows = [
            ("1단계", "발화문 (1)", COLORS["speech_bg"], COLORS["speech_fg"], "인용 전달절 제거",
             "\"~라고 말했다 / 물었다 / 대답했다\"처럼 전달절이 붙은 문장은 전달절을 제거하고 발화문으로 분류합니다."),
            ("2단계", "발화문 (1)", COLORS["speech_bg"], COLORS["speech_fg"], "단독 추임새 · 감탄사",
             "\"음?\", \"음.\", \"흠...\", \"응\", \"글쎄\", \"어머\", \"아이고\" 같은 단독 추임새·감탄사를 발화문으로 분류합니다."),
            ("3단계", "발화문 (1)", COLORS["speech_bg"], COLORS["speech_fg"], "물음표(?) 의문문",
             "끝에 물음표(?)가 붙은 문장(예: \"정말?\", \"벌써 끝났다?\")을 발화문으로 분류합니다."),
            ("4단계", "발화문 (1)", COLORS["speech_bg"], COLORS["speech_fg"], "합쇼체 · 발화 종결어미",
             "해요체·합쇼체(-습니다/-ㅂ니다)·해체·구어 축약형(\"기억나요.\", \"보여줘.\", \"하면서\", \"~고.\", \"~라.\")을 발화문으로 분류합니다. ('아니다/다니다'는 서술문으로 보존)"),
            ("5단계", "서술문 (0)", COLORS["narration_bg"], COLORS["narration_fg"], "서술문 종결어미",
             "기본 해라체 평서문(\"보았다.\", \"사안이다.\", \"사실이 아니다.\") 등 서술문 종결어미로 끝나는 문장을 서술문으로 분류합니다."),
            ("6단계", "발화문 (1)", COLORS["speech_bg"], COLORS["speech_fg"], "명사/체언 종결",
             "1~5단계에 해당하지 않는 한국어 명사 종결 문장(\"네 그림.\", \"정말 좋은 생각.\")을 발화문으로 분류합니다. (끄면 미확정 처리)"),
        ]

        for row_idx, (step_no, badge_txt, bg, fg, name, detail) in enumerate(step_rows):
            step_lbl = QLabel(step_no)
            step_lbl.setStyleSheet("font-weight: 700; color: #334155; font-size: 12px;")
            step_lbl.setFixedWidth(44)

            badge = QLabel(badge_txt)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedWidth(78)
            badge.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border-radius: 6px; "
                f"padding: 3px 6px; font-size: 11.5px; font-weight: 700;"
            )

            name_lbl = QLabel(name)
            name_lbl.setStyleSheet("font-weight: 600; color: #0F172A; font-size: 12.5px;")
            name_lbl.setFixedWidth(150)

            desc_lbl = QLabel(detail)
            desc_lbl.setWordWrap(True)
            desc_lbl.setStyleSheet("color: #475569; font-size: 12px;")

            steps_grid.addWidget(step_lbl, row_idx, 0)
            steps_grid.addWidget(badge, row_idx, 1)
            steps_grid.addWidget(name_lbl, row_idx, 2)
            steps_grid.addWidget(desc_lbl, row_idx, 3)

        steps_grid.setColumnStretch(3, 1)
        guide_card.root_layout.addLayout(steps_grid)
        root.addWidget(guide_card)

        # 2. Live Sandbox Card
        test_card = SectionCard(
            "규칙 즉시 테스트",
            "아래 편집 중인 규칙으로 문장이 어떻게 분류되는지 저장 전에도 바로 시험해 볼 수 있습니다.",
        )
        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        self.test_input = QLineEdit()
        self.test_input.setPlaceholderText(
            "테스트할 문장을 입력하세요 (예: 됐어, 네 그림이나 보여줘. / 음? / 그것은 사실이 아니다.)"
        )
        self.test_input.returnPressed.connect(self._run_live_test)
        self.test_input.textChanged.connect(self._run_live_test)

        self.test_btn = QPushButton("판별 테스트")
        self.test_btn.setProperty("class", "ghost")
        self.test_btn.clicked.connect(self._run_live_test)

        test_row.addWidget(self.test_input, 1)
        test_row.addWidget(self.test_btn)
        test_card.root_layout.addLayout(test_row)

        self.test_result_lbl = QLabel("문장을 입력하면 판별 결과와 적용된 규칙이 즉시 표시됩니다.")
        self.test_result_lbl.setWordWrap(True)
        self.test_result_lbl.setStyleSheet(
            "background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; "
            "padding: 9px 12px; font-size: 12.5px; color: #475569;"
        )
        test_card.root_layout.addWidget(self.test_result_lbl)
        root.addWidget(test_card)

        # 3. Editable Rules Card
        edit_card = SectionCard(
            "사용자 정의 규칙 편집",
            "목록의 항목은 쉼표(,)로 구분해 자유롭게 추가하거나 삭제할 수 있습니다. 수정 후 '규칙 적용 및 저장'을 누르면 모든 탭에 반영됩니다.",
        )

        self.reset_btn = QPushButton("기본값 복원")
        self.reset_btn.clicked.connect(self._reset_defaults)
        self.save_btn = QPushButton("규칙 적용 및 저장")
        self.save_btn.setProperty("class", "primary")
        self.save_btn.clicked.connect(self._save_and_apply)
        edit_card.header_row.addWidget(self.reset_btn)
        edit_card.header_row.addWidget(self.save_btn)

        # Feature toggles
        toggles_grid = QGridLayout()
        toggles_grid.setHorizontalSpacing(18)
        toggles_grid.setVerticalSpacing(6)

        self.cb_report = QCheckBox("1단계: 인용 전달절 제거 후 발화문 분류")
        self.cb_interj = QCheckBox("2단계: 단독 추임새 · 감탄사 발화문 분류")
        self.cb_question = QCheckBox("3단계: 물음표(?) 의문문 발화문 분류")
        self.cb_hapsyo = QCheckBox("4단계: 합쇼체(-습니다/-ㅂ니다) 자동 감지 ('아니다/다니다' 제외)")
        self.cb_noun = QCheckBox("6단계: 서술문이 아닌 한국어 명사/체언 종결 발화문 분류")

        for cb in (self.cb_report, self.cb_interj, self.cb_question, self.cb_hapsyo, self.cb_noun):
            cb.toggled.connect(self._run_live_test)

        toggles_grid.addWidget(self.cb_report, 0, 0)
        toggles_grid.addWidget(self.cb_interj, 0, 1)
        toggles_grid.addWidget(self.cb_question, 1, 0)
        toggles_grid.addWidget(self.cb_hapsyo, 1, 1)
        toggles_grid.addWidget(self.cb_noun, 2, 0, 1, 2)
        edit_card.root_layout.addLayout(toggles_grid)

        # Speech endings
        self.speech_hdr_lbl = QLabel("4단계 · 발화문 종결어미 목록 (쉼표 구분)")
        self.speech_hdr_lbl.setStyleSheet("font-weight: 600; color: #0F172A; font-size: 12.5px; margin-top: 6px;")
        self.speech_edit = QPlainTextEdit()
        self.speech_edit.setFixedHeight(86)
        self.speech_edit.textChanged.connect(self._on_draft_changed)
        edit_card.root_layout.addWidget(self.speech_hdr_lbl)
        edit_card.root_layout.addWidget(self.speech_edit)

        # Narration endings
        self.narr_hdr_lbl = QLabel("5단계 · 서술문 종결어미 목록 (쉼표 구분 — 예: 다, 함, 임)")
        self.narr_hdr_lbl.setStyleSheet("font-weight: 600; color: #0F172A; font-size: 12.5px; margin-top: 4px;")
        self.narr_edit = QLineEdit()
        self.narr_edit.textChanged.connect(self._on_draft_changed)
        edit_card.root_layout.addWidget(self.narr_hdr_lbl)
        edit_card.root_layout.addWidget(self.narr_edit)

        # Interjections
        self.interj_hdr_lbl = QLabel("2단계 · 단독 추임새 · 감탄사 목록 (쉼표 구분)")
        self.interj_hdr_lbl.setStyleSheet("font-weight: 600; color: #0F172A; font-size: 12.5px; margin-top: 4px;")
        self.interj_edit = QPlainTextEdit()
        self.interj_edit.setFixedHeight(74)
        self.interj_edit.textChanged.connect(self._on_draft_changed)
        edit_card.root_layout.addWidget(self.interj_hdr_lbl)
        edit_card.root_layout.addWidget(self.interj_edit)

        # Reporting verbs
        self.report_hdr_lbl = QLabel("1단계 · 인용 전달 동사 목록 (쉼표 구분)")
        self.report_hdr_lbl.setStyleSheet("font-weight: 600; color: #0F172A; font-size: 12.5px; margin-top: 4px;")
        self.report_edit = QLineEdit()
        self.report_edit.textChanged.connect(self._on_draft_changed)
        edit_card.root_layout.addWidget(self.report_hdr_lbl)
        edit_card.root_layout.addWidget(self.report_edit)

        path_lbl = QLabel(f"규칙 설정 저장 위치: {get_rules_config_path()}")
        path_lbl.setStyleSheet("font-size: 11px; color: #64748B;")
        path_lbl.setWordWrap(True)
        edit_card.root_layout.addWidget(path_lbl)

        root.addWidget(edit_card)
        root.addStretch(1)

        scroll.setWidget(container)
        outer.addWidget(scroll)

    def _load_rules_into_form(self, rules: ClassificationRules) -> None:
        self.cb_report.setChecked(rules.enable_reporting_clause)
        self.cb_interj.setChecked(rules.enable_interjection)
        self.cb_question.setChecked(rules.enable_question_mark)
        self.cb_hapsyo.setChecked(rules.enable_hapsyo_nida)
        self.cb_noun.setChecked(rules.enable_noun_ending_as_speech)

        self.speech_edit.setPlainText(format_token_list(rules.speech_endings))
        self.narr_edit.setText(format_token_list(rules.narration_endings))
        self.interj_edit.setPlainText(format_token_list(rules.interjections))
        self.report_edit.setText(format_token_list(rules.reporting_verbs))
        self._update_counts()
        self._run_live_test()

    def _build_draft_rules(self) -> ClassificationRules:
        return ClassificationRules(
            enable_reporting_clause=self.cb_report.isChecked(),
            enable_interjection=self.cb_interj.isChecked(),
            enable_question_mark=self.cb_question.isChecked(),
            enable_hapsyo_nida=self.cb_hapsyo.isChecked(),
            enable_noun_ending_as_speech=self.cb_noun.isChecked(),
            reporting_verbs=parse_token_list(self.report_edit.text()),
            interjections=parse_token_list(self.interj_edit.toPlainText()),
            speech_endings=parse_token_list(self.speech_edit.toPlainText()),
            narration_endings=parse_token_list(self.narr_edit.text()),
        )

    def _on_draft_changed(self) -> None:
        self._update_counts()
        self._run_live_test()

    def _update_counts(self) -> None:
        sp_n = len(parse_token_list(self.speech_edit.toPlainText()))
        na_n = len(parse_token_list(self.narr_edit.text()))
        in_n = len(parse_token_list(self.interj_edit.toPlainText()))
        rp_n = len(parse_token_list(self.report_edit.text()))
        self.speech_hdr_lbl.setText(f"4단계 · 발화문 종결어미 목록 ({sp_n}개, 쉼표 구분)")
        self.narr_hdr_lbl.setText(f"5단계 · 서술문 종결어미 목록 ({na_n}개, 쉼표 구분 — 예: 다, 함, 임)")
        self.interj_hdr_lbl.setText(f"2단계 · 단독 추임새 · 감탄사 목록 ({in_n}개, 쉼표 구분)")
        self.report_hdr_lbl.setText(f"1단계 · 인용 전달 동사 목록 ({rp_n}개, 쉼표 구분)")

    def _run_live_test(self) -> None:
        text = self.test_input.text().strip()
        if not text:
            self.test_result_lbl.setText("문장을 입력하면 판별 결과와 적용된 규칙이 즉시 표시됩니다.")
            self.test_result_lbl.setStyleSheet(
                "background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; "
                "padding: 9px 12px; font-size: 12.5px; color: #475569;"
            )
            return

        draft = self._build_draft_rules()
        label, processed, reason = auto_label_sentence(text, min_length=1, rules=draft)

        if label == 1:
            bg, fg, border = COLORS["speech_bg"], COLORS["speech_fg"], COLORS["speech_bar"]
            badge = f"{LABEL_NAMES[1]} (1)"
        elif label == 0:
            bg, fg, border = COLORS["narration_bg"], COLORS["narration_fg"], COLORS["narration_bar"]
            badge = f"{LABEL_NAMES[0]} (0)"
        else:
            bg, fg, border = COLORS["warning_bg"], COLORS["warning_fg"], "#F59E0B"
            badge = "미확정"

        extra = f"  |  정제 문장: {processed}" if processed != text else ""
        self.test_result_lbl.setText(f"판별 결과: {badge}   ·   적용 기준: {reason}{extra}")
        self.test_result_lbl.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {border}; border-radius: 8px; "
            f"padding: 9px 12px; font-size: 12.5px; font-weight: 600; color: {fg};"
        )

    def _save_and_apply(self) -> None:
        draft = self._build_draft_rules()
        if not draft.speech_endings and not draft.narration_endings:
            QMessageBox.warning(
                self,
                "규칙 비어 있음",
                "발화문 또는 서술문 종결어미 목록 중 하나 이상은 비어 있지 않아야 합니다.",
            )
            return
        self.state.update_rules(draft, persist=True)
        QMessageBox.information(
            self,
            "규칙 저장 완료",
            "분류 기준이 저장되고 '1. 문장 추론', '2. 데이터 추론', '3. 평가 · 오류 분석'에 즉시 적용되었습니다.",
        )

    def _reset_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "기본값 복원",
            "모든 분류 기준을 기본 설정으로 되돌리고 저장할까요?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            defaults = ClassificationRules()
            self.state.update_rules(defaults, persist=True)
