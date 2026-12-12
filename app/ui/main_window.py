"""Main desktop application window with sidebar navigation and stacked pages."""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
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
from app.ui.pages.training_page import TrainingPage


class MainWindow(QMainWindow):
    """Utterance Studio main window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Utterance Studio — 발화문 · 서술문 문체 분석 워크벤치")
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
        brand_sub = QLabel("발화문 · 서술문 KcBERT 워크벤치")
        brand_sub.setObjectName("AppSubtitle")
        side_layout.addWidget(brand_title)
        side_layout.addWidget(brand_sub)
        side_layout.addSpacing(18)

        # Navigation buttons
        nav_specs = [
            ("1. 문체 분석 (추론)", 0),
            ("2. 데이터 전처리", 1),
            ("3. 모델 학습", 2),
            ("4. 평가 · 오류 분석", 3),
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
        self.training_page = TrainingPage(self.state)
        self.eval_page = EvaluationPage(self.state)

        self.stack.addWidget(self.inference_page)
        self.stack.addWidget(self.data_page)
        self.stack.addWidget(self.training_page)
        self.stack.addWidget(self.eval_page)

        layout.addWidget(self.stack, 1)

        # Bottom status bar
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        status_bar.showMessage("준비 완료 — 문장을 입력하거나 데이터셋을 불러오세요.")

    def _connect_signals(self) -> None:
        self.state.status_message.connect(self.statusBar().showMessage)
        self.state.model_changed.connect(self._on_model_changed)
        self.state.dataset_changed.connect(self._on_dataset_changed)

        self.training_page.request_open_data_page.connect(lambda: self._select_page(1))
        self.training_page.request_open_eval_page.connect(lambda: self._select_page(3))
        self.training_page.model_saved_ready.connect(self.inference_page.load_model_from_path)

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
                f"{len(bundle.full_df):,}건 (학습 {len(bundle.train_df):,} / 시험 {len(bundle.test_df):,})"
            )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.training_page.is_training:
            reply = QMessageBox.question(
                self,
                "학습 진행 중",
                "현재 모델 학습이 진행 중입니다. 정말 앱을 종료하시겠습니까?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        event.accept()
