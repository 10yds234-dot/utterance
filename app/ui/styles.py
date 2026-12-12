"""Application theme palette and Qt StyleSheet (QSS)."""

from __future__ import annotations

# Semantic color palette
COLORS = {
    "bg_canvas": "#F4F6FA",
    "bg_surface": "#FFFFFF",
    "bg_sidebar": "#0F172A",
    "bg_sidebar_hover": "#1E293B",
    "bg_sidebar_active": "#312E81",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#64748B",
    "accent": "#4F46E5",
    "accent_hover": "#4338CA",
    "accent_soft": "#EEF2FF",
    "speech_fg": "#0F766E",
    "speech_bg": "#CCFBF1",
    "speech_bar": "#14B8A6",
    "narration_fg": "#3730A3",
    "narration_bg": "#E0E7FF",
    "narration_bar": "#6366F1",
    "non_sent_fg": "#92400E",
    "non_sent_bg": "#FEF3C7",
    "non_sent_bar": "#F59E0B",
    "danger_fg": "#BE123C",
    "danger_bg": "#FFE4E6",
    "danger_solid": "#E11D48",
    "warning_fg": "#B45309",
    "warning_bg": "#FEF3C7",
    "success_fg": "#15803D",
    "success_bg": "#DCFCE7",
}

APP_STYLESHEET = """
* {
    font-family: "Apple SD Gothic Neo", "Pretendard", "Noto Sans KR", "Malgun Gothic", -apple-system, BlinkMacSystemFont, sans-serif;
}

QMainWindow, QWidget#CentralRoot {
    background-color: #F4F6FA;
    color: #0F172A;
}

/* Sidebar */
QFrame#Sidebar {
    background-color: #0F172A;
    border: none;
}

QLabel#AppTitle {
    color: #F8FAFC;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.3px;
}

QLabel#AppSubtitle {
    color: #94A3B8;
    font-size: 11px;
}

QPushButton[class="nav-btn"] {
    text-align: left;
    padding: 11px 14px;
    border-radius: 9px;
    border: none;
    background-color: transparent;
    color: #CBD5E1;
    font-size: 13px;
    font-weight: 500;
}

QPushButton[class="nav-btn"]:hover {
    background-color: #1E293B;
    color: #F8FAFC;
}

QPushButton[class="nav-btn"][active="true"] {
    background-color: #4F46E5;
    color: #FFFFFF;
    font-weight: 600;
}

QFrame#SidebarStatusCard {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
}

QLabel[class="sidebar-meta-title"] {
    color: #94A3B8;
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
}

QLabel[class="sidebar-meta-value"] {
    color: #F1F5F9;
    font-size: 12px;
    font-weight: 500;
}

/* Page headers */
QLabel[class="page-title"] {
    font-size: 21px;
    font-weight: 700;
    color: #0F172A;
}

QLabel[class="page-desc"] {
    font-size: 13px;
    color: #475569;
}

/* Cards */
QFrame[class="card"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

QLabel[class="card-title"] {
    font-size: 14px;
    font-weight: 700;
    color: #0F172A;
}

QLabel[class="stat-label"] {
    font-size: 11px;
    font-weight: 600;
    color: #64748B;
}

QLabel[class="stat-value"] {
    font-size: 22px;
    font-weight: 700;
    color: #0F172A;
}

QLabel[class="stat-sub"] {
    font-size: 11px;
    color: #64748B;
}

/* Buttons */
QPushButton {
    background-color: #FFFFFF;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #F8FAFC;
    border-color: #94A3B8;
}

QPushButton:pressed {
    background-color: #F1F5F9;
}

QPushButton:disabled {
    background-color: #F1F5F9;
    color: #94A3B8;
    border-color: #E2E8F0;
}

QPushButton[class="primary"] {
    background-color: #4F46E5;
    color: #FFFFFF;
    border: 1px solid #4F46E5;
    font-weight: 600;
}

QPushButton[class="primary"]:hover {
    background-color: #4338CA;
    border-color: #4338CA;
}

QPushButton[class="primary"]:disabled {
    background-color: #A5B4FC;
    border-color: #A5B4FC;
    color: #FFFFFF;
}

QPushButton[class="danger"] {
    background-color: #E11D48;
    color: #FFFFFF;
    border: 1px solid #E11D48;
    font-weight: 600;
}

QPushButton[class="danger"]:hover {
    background-color: #BE123C;
    border-color: #BE123C;
}

QPushButton[class="ghost"] {
    background-color: #EEF2FF;
    color: #4338CA;
    border: 1px solid #C7D2FE;
    font-weight: 600;
}

QPushButton[class="ghost"]:hover {
    background-color: #E0E7FF;
}

/* Inputs */
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
    selection-background-color: #C7D2FE;
    selection-color: #0F172A;
}

QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1.5px solid #4F46E5;
}

QPlainTextEdit#LogConsole {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #1E293B;
    border-radius: 8px;
    font-family: "SF Mono", "Menlo", "Consolas", monospace;
    font-size: 12px;
    padding: 10px;
}

/* Tables */
QTableWidget {
    background-color: #FFFFFF;
    alternate-background-color: #F8FAFC;
    gridline-color: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    font-size: 12.5px;
    color: #0F172A;
}

QTableWidget::item {
    padding: 5px 8px;
}

QTableWidget::item:selected {
    background-color: #EEF2FF;
    color: #0F172A;
}

QHeaderView::section {
    background-color: #F8FAFC;
    color: #475569;
    font-size: 12px;
    font-weight: 600;
    padding: 8px 10px;
    border: none;
    border-bottom: 1px solid #E2E8F0;
    border-right: 1px solid #F1F5F9;
}

/* Tabs inside pages */
QTabWidget::pane {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    background-color: #FFFFFF;
    top: -1px;
}

QTabBar::tab {
    background-color: #F1F5F9;
    color: #475569;
    padding: 8px 16px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
    font-size: 12.5px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #FFFFFF;
    color: #4F46E5;
    border: 1px solid #E2E8F0;
    border-bottom-color: #FFFFFF;
}

/* Progress bar */
QProgressBar {
    background-color: #E2E8F0;
    border: none;
    border-radius: 6px;
    height: 10px;
    text-align: center;
    font-size: 10px;
    color: transparent;
}

QProgressBar::chunk {
    background-color: #4F46E5;
    border-radius: 6px;
}

/* Scrollbar */
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: #CBD5E1;
    border-radius: 5px;
    min-height: 28px;
}

QScrollBar::handle:vertical:hover {
    background: #94A3B8;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QStatusBar {
    background-color: #FFFFFF;
    border-top: 1px solid #E2E8F0;
    color: #475569;
    font-size: 12px;
}
"""
