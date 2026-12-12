"""Reusable card and indicator widgets."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.ui.styles import COLORS


class SectionCard(QFrame):
    """White rounded container card with an optional title and header actions."""

    def __init__(
        self,
        title: str = "",
        subtitle: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("class", "card")
        self.setFrameShape(QFrame.Shape.StyledPanel)

        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(16, 14, 16, 16)
        self.root_layout.setSpacing(12)

        if title:
            self.header_row = QHBoxLayout()
            self.header_row.setContentsMargins(0, 0, 0, 0)
            self.header_row.setSpacing(8)

            title_col = QVBoxLayout()
            title_col.setContentsMargins(0, 0, 0, 0)
            title_col.setSpacing(2)

            self.title_label = QLabel(title)
            self.title_label.setProperty("class", "card-title")
            title_col.addWidget(self.title_label)

            if subtitle:
                self.subtitle_label = QLabel(subtitle)
                self.subtitle_label.setStyleSheet("color: #64748B; font-size: 12px;")
                title_col.addWidget(self.subtitle_label)

            self.header_row.addLayout(title_col)
            self.header_row.addStretch(1)
            self.root_layout.addLayout(self.header_row)


class StatCard(QFrame):
    """Compact KPI statistic card."""

    def __init__(
        self,
        label: str,
        value: str = "—",
        subtext: str = "",
        accent_color: str = COLORS["text_primary"],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("class", "card")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(3)

        self.label_widget = QLabel(label)
        self.label_widget.setProperty("class", "stat-label")

        self.value_widget = QLabel(value)
        self.value_widget.setProperty("class", "stat-value")
        self.value_widget.setStyleSheet(
            f"font-size: 21px; font-weight: 700; color: {accent_color};"
        )

        self.sub_widget = QLabel(subtext)
        self.sub_widget.setProperty("class", "stat-sub")

        layout.addWidget(self.label_widget)
        layout.addWidget(self.value_widget)
        layout.addWidget(self.sub_widget)

    def set_value(self, value: str, subtext: str = "") -> None:
        self.value_widget.setText(value)
        if subtext is not None:
            self.sub_widget.setText(subtext)


class ProportionBar(QWidget):
    """Horizontal stacked bar visualizing 발화문 / 서술문 / 비문장 proportions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._speech_ratio: float = 0.0
        self._narration_ratio: float = 0.0
        self._non_sent_ratio: float = 0.0
        self._has_data: bool = False
        self.setMinimumHeight(14)
        self.setMaximumHeight(16)

    def set_ratio(self, speech_ratio: float, has_data: bool = True) -> None:
        sr = max(0.0, min(1.0, float(speech_ratio)))
        self.set_ratios(sr, 1.0 - sr, 0.0, has_data=has_data)

    def set_ratios(
        self,
        speech_ratio: float,
        narration_ratio: float,
        non_sent_ratio: float = 0.0,
        has_data: bool = True,
    ) -> None:
        total = max(1e-9, speech_ratio + narration_ratio + non_sent_ratio)
        self._speech_ratio = max(0.0, float(speech_ratio)) / total
        self._narration_ratio = max(0.0, float(narration_ratio)) / total
        self._non_sent_ratio = max(0.0, float(non_sent_ratio)) / total
        self._has_data = has_data
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        radius = rect.height() / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        if not self._has_data:
            painter.setBrush(QColor("#E2E8F0"))
            painter.drawRoundedRect(rect, radius, radius)
            return

        # Clip to pill shape so multi-segment bars stay cleanly rounded
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPainterPath

        clip = QPainterPath()
        clip.addRoundedRect(QRectF(rect), radius, radius)
        painter.setClipPath(clip)

        w = rect.width()
        h = rect.height()
        x = 0

        speech_w = int(round(w * self._speech_ratio))
        if speech_w > 0:
            painter.setBrush(QColor(COLORS["speech_bar"]))
            painter.drawRect(x, 0, speech_w, h)
            x += speech_w

        narr_w = int(round(w * self._narration_ratio))
        if narr_w > 0:
            painter.setBrush(QColor(COLORS["narration_bar"]))
            painter.drawRect(x, 0, narr_w, h)
            x += narr_w

        rem_w = w - x
        if rem_w > 0:
            color = COLORS["non_sent_bar"] if self._non_sent_ratio > 0 else COLORS["narration_bar"]
            painter.setBrush(QColor(color))
            painter.drawRect(x, 0, rem_w, h)
