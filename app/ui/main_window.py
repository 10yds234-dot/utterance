"""Main desktop application window with 3-tab sidebar navigation."""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from app.core.preprocessing import DatasetBundle
from app.state import AppState
from app.ui.pages.data_page import DataPage
from app.ui.pages.evaluation_page import EvaluationPage
from app.ui.pages.inference_page import InferencePage
from app.ui.pages.rules_page import RulesPage


class MainWindow(QMainWindow):
    """Utterance Studio main window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Utterance Studio — 발화문 · 서술문 · 비문장 추론 분석기")
        self.resize(1280, 840)
        self.setMinimumSize(1020, 680)

        self.state = AppState()
        self._nav_buttons: List[QPushButton] = []

        self._build_ui()
        self._connect_signals()
        self._select_page(0)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Left sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(232)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 20, 16, 16)
        side_layout.setSpacing(8)

        # Brand header
        brand_title = QLabel("Utterance Studio")
        brand_title.setObjectName("AppTitle")
        brand_sub = QLabel("발화문 · 서술문 · 비문장 분석기")
        brand_sub.setObjectName("AppSubtitle")
        side_layout.addWidget(brand_title)
        side_layout.addWidget(brand_sub)
        side_layout.addSpacing(18)

        # Navigation buttons
        nav_specs = [
            ("1. 문장 추론", 0),
            ("2. 데이터 추론", 1),
            ("3. 평가 · 오류 분석", 2),
            ("4. 분류 기준 설정", 3),
        ]
        for label, idx in nav_specs:
            btn = QPushButton(label)
            btn.setProperty("class", "nav-btn")
            btn.setProperty("active", "false")
            btn.clicked.connect(lambda _checked=False, i=idx: self._select_page(i))
            side_layout.addWidget(btn)
            self._nav_buttons.append(btn)

        side_layout.addStretch(1)

        # Live workspace status card in sidebar footer
        status_card = QFrame()
        status_card.setObjectName("SidebarStatusCard")
        sc_layout = QVBoxLayout(status_card)
        sc_layout.setContentsMargins(12, 12, 12, 12)
        sc_layout.setSpacing(8)

        dev_title = QLabel("연산 장치")
        dev_title.setProperty("class", "sidebar-meta-title")
        self.side_device_lbl = QLabel(self.state.device_info.display_name)
        self.side_device_lbl.setProperty("class", "sidebar-meta-value")
        self.side_device_lbl.setWordWrap(True)

        model_title = QLabel("활성 모델")
        model_title.setProperty("class", "sidebar-meta-title")
        self.side_model_lbl = QLabel(self.state.classifier.model_name)
        self.side_model_lbl.setProperty("class", "sidebar-meta-value")
        self.side_model_lbl.setWordWrap(True)

        data_title = QLabel("데이터셋")
        data_title.setProperty("class", "sidebar-meta-title")
        self.side_data_lbl = QLabel("미로드")
        self.side_data_lbl.setProperty("class", "sidebar-meta-value")
        self.side_data_lbl.setWordWrap(True)

        sc_layout.addWidget(dev_title)
        sc_layout.addWidget(self.side_device_lbl)
        sc_layout.addWidget(model_title)
        sc_layout.addWidget(self.side_model_lbl)
        sc_layout.addWidget(data_title)
        sc_layout.addWidget(self.side_data_lbl)

        side_layout.addWidget(status_card)
        layout.addWidget(sidebar)

        # Right content stack
        self.stack = QStackedWidget()
        self.inference_page = InferencePage(self.state)
        self.data_page = DataPage(self.state)
        self.eval_page = EvaluationPage(self.state)
        self.rules_page = RulesPage(self.state)

        self.stack.addWidget(self.inference_page)
        self.stack.addWidget(self.data_page)
        self.stack.addWidget(self.eval_page)
        self.stack.addWidget(self.rules_page)

        layout.addWidget(self.stack, 1)

        # Bottom status bar
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        status_bar.showMessage("준비 완료 — 문장을 입력하거나 데이터 파일을 불러오세요.")

    def _connect_signals(self) -> None:
        self.state.status_message.connect(self.statusBar().showMessage)
        self.state.model_changed.connect(self._on_model_changed)
        self.state.dataset_changed.connect(self._on_dataset_changed)
        self.inference_page.request_open_rules_page.connect(lambda: self._select_page(3))

    def _select_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _on_model_changed(self, classifier) -> None:
        if classifier.is_neural:
            self.side_model_lbl.setText(f"{classifier.model_name}\n({classifier.device.upper()})")
        else:
            self.side_model_lbl.setText("규칙 기반 (기본)")

    def _on_dataset_changed(self, bundle: Optional[DatasetBundle]) -> None:
        if bundle is None or bundle.full_df.empty:
            self.side_data_lbl.setText("미로드")
        else:
            self.side_data_lbl.setText(
                f"{len(bundle.full_df):,}건 (시험 {len(bundle.test_df):,}건)"
            )
