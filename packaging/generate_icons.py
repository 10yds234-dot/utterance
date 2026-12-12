"""Generate crisp cross-platform app icons (.png, .ico, .icns) using PySide6."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)

ICON_DIR = Path(__file__).resolve().parent / "icons"


def render_icon_image(size: int) -> QImage:
    """Render the Utterance Studio app icon at the requested pixel size."""
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    s = float(size)
    margin = s * 0.06
    card_rect = QRectF(margin, margin, s - 2 * margin, s - 2 * margin)
    radius = s * 0.22

    # Background rounded squircle with deep indigo/slate gradient
    grad = QLinearGradient(0, 0, s, s)
    grad.setColorAt(0.0, QColor("#312E81"))
    grad.setColorAt(0.55, QColor("#4F46E5"))
    grad.setColorAt(1.0, QColor("#0F766E"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(grad)
    p.drawRoundedRect(card_rect, radius, radius)

    # Subtle inner border highlight
    p.setPen(QPen(QColor(255, 255, 255, 45), max(1.0, s * 0.014)))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(card_rect.adjusted(s * 0.01, s * 0.01, -s * 0.01, -s * 0.01), radius, radius)

    # Back card: Narration document motif (soft indigo-white)
    doc_rect = QRectF(s * 0.20, s * 0.22, s * 0.44, s * 0.50)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(238, 242, 255, 235))
    p.drawRoundedRect(doc_rect, s * 0.07, s * 0.07)

    # Document text lines
    line_pen = QPen(QColor("#6366F1"), max(1.5, s * 0.036), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    p.setPen(line_pen)
    for idx, frac_w in enumerate((0.26, 0.20, 0.16)):
        y = s * (0.34 + idx * 0.09)
        p.drawLine(QPointF(s * 0.28, y), QPointF(s * (0.28 + frac_w), y))

    # Front foreground: Utterance speech bubble (teal accent)
    bubble_rect = QRectF(s * 0.36, s * 0.40, s * 0.44, s * 0.34)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#14B8A6"))
    p.drawRoundedRect(bubble_rect, s * 0.09, s * 0.09)

    # Speech bubble tail
    tail = QPainterPath()
    tail.moveTo(s * 0.62, s * 0.72)
    tail.lineTo(s * 0.76, s * 0.82)
    tail.lineTo(s * 0.73, s * 0.70)
    tail.closeSubpath()
    p.drawPath(tail)

    # Three crisp white speech dots inside bubble
    p.setBrush(QColor("#FFFFFF"))
    dot_r = s * 0.034
    for dx in (0.48, 0.58, 0.68):
        p.drawEllipse(QPointF(s * dx, s * 0.57), dot_r, dot_r)

    p.end()
    return img


def qimage_to_png_bytes(img: QImage) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


def write_ico(path: Path, sizes: List[int]) -> None:
    """Write a standard multi-size Windows .ico containing PNG frames."""
    entries: List[Tuple[int, bytes]] = []
    for sz in sizes:
        entries.append((sz, qimage_to_png_bytes(render_icon_image(sz))))

    header = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    dir_chunks = []
    img_chunks = []
    for sz, png_data in entries:
        dim = 0 if sz >= 256 else sz
        dir_chunks.append(
            struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_data), offset)
        )
        img_chunks.append(png_data)
        offset += len(png_data)

    path.write_bytes(header + b"".join(dir_chunks) + b"".join(img_chunks))


def write_icns_macos(path: Path) -> None:
    """Generate a macOS .icns bundle using Apple's iconutil."""
    iconset_dir = path.parent / "app_icon.iconset"
    if iconset_dir.exists():
        shutil.rmtree(iconset_dir)
    iconset_dir.mkdir(parents=True, exist_ok=True)

    iconset_specs = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    for filename, px in iconset_specs:
        render_icon_image(px).save(str(iconset_dir / filename), "PNG")

    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(path)],
        check=True,
    )
    shutil.rmtree(iconset_dir, ignore_errors=True)


def main() -> int:
    _app = QGuiApplication(sys.argv)
    ICON_DIR.mkdir(parents=True, exist_ok=True)

    png_path = ICON_DIR / "app_icon.png"
    render_icon_image(1024).save(str(png_path), "PNG")
    print(f"Generated {png_path}")

    ico_path = ICON_DIR / "app_icon.ico"
    write_ico(ico_path, [16, 32, 48, 64, 128, 256])
    print(f"Generated {ico_path}")

    if sys.platform == "darwin" and shutil.which("iconutil"):
        icns_path = ICON_DIR / "app_icon.icns"
        write_icns_macos(icns_path)
        print(f"Generated {icns_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
