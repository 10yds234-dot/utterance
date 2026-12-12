"""Lightweight native QPainter charts for training curves and confusion matrix."""

from __future__ import annotations

from typing import List, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from app.ui.styles import COLORS


class TrainingCurveWidget(QWidget):
    """Draws live training loss, eval loss, and eval F1 curves."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.train_losses: List[Tuple[float, float]] = []  # (step, loss)
        self.eval_losses: List[Tuple[float, float]] = []  # (step, eval_loss)
        self.eval_f1s: List[Tuple[float, float]] = []  # (step, eval_f1)
        self.setMinimumHeight(210)

    def clear(self) -> None:
        self.train_losses.clear()
        self.eval_losses.clear()
        self.eval_f1s.clear()
        self.update()

    def add_metric(self, entry: dict) -> None:
        step = float(entry.get("step", 0))
        if "loss" in entry:
            self.train_losses.append((step, float(entry["loss"])))
        if "eval_loss" in entry:
            self.eval_losses.append((step, float(entry["eval_loss"])))
        if "eval_f1" in entry:
            self.eval_f1s.append((step, float(entry["eval_f1"])))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        p.fillRect(rect, QColor("#FFFFFF"))

        left, top, right, bottom = 46, 30, 18, 28
        plot = QRectF(
            left,
            top,
            max(10, rect.width() - left - right),
            max(10, rect.height() - top - bottom),
        )

        # Legend
        legend_items = [
            ("Train Loss", QColor("#4F46E5")),
            ("Eval Loss", QColor("#E11D48")),
            ("Eval F1", QColor("#0D9488")),
        ]
        lx = left
        font_small = QFont(self.font())
        font_small.setPointSize(10)
        p.setFont(font_small)
        for name, color in legend_items:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawEllipse(QPointF(lx + 4, 14), 4, 4)
            p.setPen(QColor("#475569"))
            p.drawText(int(lx + 12), 18, name)
            lx += 88

        # Empty state
        if not self.train_losses and not self.eval_losses and not self.eval_f1s:
            p.setPen(QColor("#CBD5E1"))
            p.drawRect(plot)
            p.setPen(QColor("#94A3B8"))
            p.drawText(
                plot,
                Qt.AlignmentFlag.AlignCenter,
                "학습을 시작하면 실시간 손실(Loss) 및 F1 곡선이 표시됩니다.",
            )
            return

        all_steps = [s for s, _ in self.train_losses + self.eval_losses + self.eval_f1s]
        min_x = min(all_steps)
        max_x = max(all_steps)
        if max_x <= min_x:
            max_x = min_x + 1.0

        all_vals = [v for _, v in self.train_losses + self.eval_losses + self.eval_f1s]
        max_y = max(1.0, max(all_vals) * 1.1)
        min_y = 0.0

        # Gridlines
        grid_pen = QPen(QColor("#F1F5F9"), 1, Qt.PenStyle.SolidLine)
        axis_pen = QPen(QColor("#CBD5E1"), 1, Qt.PenStyle.SolidLine)
        for i in range(5):
            frac = i / 4.0
            y = plot.bottom() - frac * plot.height()
            p.setPen(grid_pen if i > 0 else axis_pen)
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            val = min_y + frac * (max_y - min_y)
            p.setPen(QColor("#64748B"))
            p.drawText(
                QRectF(4, y - 8, left - 8, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{val:.2f}",
            )

        # X axis labels
        p.setPen(QColor("#64748B"))
        p.drawText(
            QRectF(plot.left(), plot.bottom() + 4, 80, 18),
            Qt.AlignmentFlag.AlignLeft,
            f"step {int(min_x)}",
        )
        p.drawText(
            QRectF(plot.right() - 80, plot.bottom() + 4, 80, 18),
            Qt.AlignmentFlag.AlignRight,
            f"step {int(max_x)}",
        )

        def to_pt(step: float, val: float) -> QPointF:
            x = plot.left() + ((step - min_x) / (max_x - min_x)) * plot.width()
            y = plot.bottom() - ((val - min_y) / (max_y - min_y)) * plot.height()
            return QPointF(x, y)

        def draw_series(points: List[Tuple[float, float]], color: QColor, show_dots: bool) -> None:
            if not points:
                return
            pen = QPen(color, 2.2)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if len(points) >= 2:
                path = QPainterPath(to_pt(*points[0]))
                for pt in points[1:]:
                    path.lineTo(to_pt(*pt))
                p.drawPath(path)
            if show_dots or len(points) == 1:
                p.setBrush(color)
                for pt in points:
                    p.drawEllipse(to_pt(*pt), 3.5, 3.5)

        draw_series(self.train_losses, QColor("#4F46E5"), show_dots=False)
        draw_series(self.eval_losses, QColor("#E11D48"), show_dots=True)
        draw_series(self.eval_f1s, QColor("#0D9488"), show_dots=True)


class ConfusionMatrixWidget(QWidget):
    """Visual NxN confusion matrix supporting 2-class (서술문/발화문) and 3-class (+비문장)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._matrix: List[List[int]] = [[0, 0], [0, 0]]
        self._labels: List[str] = ["서술문 (0)", "발화문 (1)"]
        self._has_data: bool = False
        self.setMinimumSize(320, 220)

    def set_matrix(
        self,
        matrix: List[List[int]],
        labels: List[str] | None = None,
    ) -> None:
        self._matrix = matrix
        n = len(matrix)
        if labels and len(labels) == n:
            self._labels = list(labels)
        elif n == 3:
            self._labels = ["서술문 (0)", "발화문 (1)", "비문장 (2)"]
        else:
            self._labels = ["서술문 (0)", "발화문 (1)"]
        self._has_data = True
        self.update()

    def clear(self) -> None:
        self._matrix = [[0, 0], [0, 0]]
        self._labels = ["서술문 (0)", "발화문 (1)"]
        self._has_data = False
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        p.fillRect(rect, QColor("#FFFFFF"))

        if not self._has_data or not self._matrix:
            p.setPen(QColor("#94A3B8"))
            p.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                "평가 결과가 없습니다.\n'2. 데이터 추론'에서 데이터를 불러온 뒤 평가를 실행하세요.",
            )
            return

        n = len(self._matrix)
        left_pad = 92
        top_pad = 34
        gap = 7
        grid_w = max(120, rect.width() - left_pad - 14)
        grid_h = max(110, rect.height() - top_pad - 14)
        cell_w = (grid_w - gap * (n - 1)) / float(n)
        cell_h = (grid_h - gap * (n - 1)) / float(n)

        header_font = QFont(self.font())
        header_font.setPointSize(10 if n >= 3 else 11)
        header_font.setBold(True)
        p.setFont(header_font)
        p.setPen(QColor("#475569"))

        for c in range(n):
            cx = left_pad + c * (cell_w + gap)
            p.drawText(
                QRectF(cx, 4, cell_w, top_pad - 8),
                Qt.AlignmentFlag.AlignCenter,
                f"예측 {self._labels[c]}",
            )

        for r in range(n):
            cy = top_pad + r * (cell_h + gap)
            p.drawText(
                QRectF(4, cy, left_pad - 10, cell_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"실제 {self._labels[r]}",
            )

        total = sum(sum(row) for row in self._matrix) or 1
        val_font = QFont(self.font())
        val_font.setPointSize(15 if n >= 3 else 18)
        val_font.setBold(True)
        pct_font = QFont(self.font())
        pct_font.setPointSize(10 if n >= 3 else 11)

        diag_palettes = [
            (COLORS["narration_bg"], COLORS["narration_fg"], COLORS["narration_bar"]),
            (COLORS["speech_bg"], COLORS["speech_fg"], COLORS["speech_bar"]),
            (COLORS["non_sent_bg"], COLORS["non_sent_fg"], COLORS["non_sent_bar"]),
        ]

        for r in range(n):
            row_total = sum(self._matrix[r]) or 1
            for c in range(n):
                count = int(self._matrix[r][c])
                row_pct = (count / row_total) * 100.0
                total_pct = (count / total) * 100.0
                cx = left_pad + c * (cell_w + gap)
                cy = top_pad + r * (cell_h + gap)
                cell_rect = QRectF(cx, cy, cell_w, cell_h)

                is_diag = r == c
                intensity = min(1.0, max(0.18, count / row_total))
                if is_diag:
                    bg_hex, fg_hex, bd_hex = diag_palettes[r % len(diag_palettes)]
                    bg = QColor(bg_hex)
                    bg.setAlpha(int(120 + 135 * intensity))
                    fg = QColor(fg_hex)
                    border = QColor(bd_hex)
                else:
                    bg = QColor(COLORS["danger_bg"])
                    bg.setAlpha(int(90 + 165 * intensity))
                    fg = QColor(COLORS["danger_fg"])
                    border = QColor("#FDA4AF")

                p.setPen(QPen(border, 1.2))
                p.setBrush(bg)
                p.drawRoundedRect(cell_rect, 9, 9)

                p.setPen(fg)
                p.setFont(val_font)
                p.drawText(
                    QRectF(cx, cy + cell_h * 0.14, cell_w, cell_h * 0.44),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{count:,}",
                )

                p.setFont(pct_font)
                sub_text = f"{row_pct:.1f}%" if n >= 3 else f"행 {row_pct:.1f}% · 전체 {total_pct:.1f}%"
                p.drawText(
                    QRectF(cx, cy + cell_h * 0.56, cell_w, cell_h * 0.30),
                    Qt.AlignmentFlag.AlignCenter,
                    sub_text,
                )
