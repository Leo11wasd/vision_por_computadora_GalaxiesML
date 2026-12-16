"""Estilos QSS modernos (Observatory Dark) para PySide6."""

from config import PALETTE


def get_stylesheet() -> str:
    p = PALETTE
    return f"""
    QMainWindow, QWidget {{
        background-color: {p.bg_main};
        color: {p.text_primary};
        font-family: "Inter", "Segoe UI", "SF Pro Display", "Helvetica Neue", sans-serif;
        font-size: 13px;
    }}
    QGroupBox {{
        background-color: {p.bg_panel};
        border: 1px solid {p.border};
        border-radius: 10px;
        margin-top: 14px;
        padding: 12px 10px 10px 10px;
        font-weight: 600;
        color: {p.accent_blue};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
    }}
    QPushButton {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: #334155;
        border-color: {p.accent_blue};
    }}
    QPushButton:disabled {{
        color: #64748B;
        background-color: #1E293B;
    }}
    QPushButton#primaryBtn {{
        background-color: {p.accent_blue};
        color: #FFFFFF;
        border: none;
        padding: 9px 16px;
    }}
    QPushButton#primaryBtn:hover {{
        background-color: #4682CC;
    }}
    QPushButton#dangerBtn {{
        background-color: {p.accent_red};
        color: #FFFFFF;
        border: none;
    }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {p.bg_main};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 5px 8px;
    }}
    QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{
        border-color: {p.accent_blue};
    }}
    QTabWidget::pane {{
        border: 1px solid {p.border};
        border-radius: 10px;
        background-color: {p.bg_panel};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {p.bg_card};
        color: {p.text_secondary};
        padding: 9px 18px;
        margin-right: 4px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        background-color: {p.accent_blue};
        color: #FFFFFF;
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        background: {p.bg_main};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {p.accent_blue};
        width: 16px;
        height: 16px;
        margin: -5px 0;
        border-radius: 8px;
    }}
    QProgressBar {{
        background-color: {p.bg_main};
        border: 1px solid {p.border};
        border-radius: 6px;
        text-align: center;
        color: {p.text_primary};
    }}
    QProgressBar::chunk {{
        background-color: {p.accent_cyan};
        border-radius: 5px;
    }}
    QTableWidget {{
        background-color: {p.bg_main};
        gridline-color: {p.border};
        border: 1px solid {p.border};
        border-radius: 6px;
    }}
    QHeaderView::section {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        padding: 5px;
        border: none;
        font-weight: 600;
    }}
    QFrame#metricCard {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 9px;
        padding: 8px;
    }}
    """