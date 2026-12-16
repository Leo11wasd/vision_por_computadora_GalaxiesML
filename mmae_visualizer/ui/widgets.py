"""Widgets reutilizables para toda la aplicación."""

from __future__ import annotations

import sys
import matplotlib.backends.backend_qt as backend_qt
from matplotlib.backend_bases import cursors as mpl_cursors
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config import PALETTE

# Protección global en macOS (Qt 6.11 + ARM64):
# En QCocoaCursor::convertCursor, solo un subconjunto de Qt.CursorShape usa NSCursor nativo.
# Cualquier otro shape (BitmapCursor, SizeAllCursor, WaitCursor, BusyCursor, SizeBDiagCursor,
# SizeFDiagCursor, UpArrowCursor, WhatsThisCursor) pasa por createCursorData -> QImage::toCGImage
# -> CGImageCreate, abortando en CGColorSpaceGetType con pantallas múltiples.
if sys.platform == "darwin":
    _MACOS_NATIVE_SHAPES = frozenset(
        {
            Qt.CursorShape.ArrowCursor,
            Qt.CursorShape.CrossCursor,
            Qt.CursorShape.IBeamCursor,
            Qt.CursorShape.PointingHandCursor,
            Qt.CursorShape.OpenHandCursor,
            Qt.CursorShape.ClosedHandCursor,
            Qt.CursorShape.SizeHorCursor,
            Qt.CursorShape.SizeVerCursor,
            Qt.CursorShape.SplitHCursor,
            Qt.CursorShape.SplitVCursor,
            Qt.CursorShape.ForbiddenCursor,
            Qt.CursorShape.DragCopyCursor,
            Qt.CursorShape.DragLinkCursor,
        }
    )

    _MACOS_SHAPE_FALLBACKS = {
        Qt.CursorShape.SizeAllCursor: Qt.CursorShape.OpenHandCursor,
        Qt.CursorShape.SizeBDiagCursor: Qt.CursorShape.CrossCursor,
        Qt.CursorShape.SizeFDiagCursor: Qt.CursorShape.CrossCursor,
    }

    def _sanitize_macos_cursor(cursor) -> QCursor:
        shape = cursor.shape() if isinstance(cursor, QCursor) else QCursor(cursor).shape()
        if shape in _MACOS_NATIVE_SHAPES:
            return cursor if isinstance(cursor, QCursor) else QCursor(shape)
        safe_shape = _MACOS_SHAPE_FALLBACKS.get(shape, Qt.CursorShape.ArrowCursor)
        return QCursor(safe_shape)

    _orig_widget_set_cursor = QWidget.setCursor

    def _safe_widget_set_cursor(self, cursor):
        safe_cur = _sanitize_macos_cursor(cursor)
        if self.cursor().shape() == safe_cur.shape():
            return
        return _orig_widget_set_cursor(self, safe_cur)

    QWidget.setCursor = _safe_widget_set_cursor  # type: ignore[method-assign]

    _orig_set_override_cursor = QGuiApplication.setOverrideCursor

    @staticmethod
    def _safe_set_override_cursor(cursor):
        return _orig_set_override_cursor(_sanitize_macos_cursor(cursor))

    QGuiApplication.setOverrideCursor = _safe_set_override_cursor  # type: ignore[method-assign]

    # Parchar también el diccionario global de cursores de Matplotlib
    backend_qt.cursord[mpl_cursors.MOVE] = Qt.CursorShape.OpenHandCursor
    backend_qt.cursord[mpl_cursors.WAIT] = Qt.CursorShape.ArrowCursor


class SafeFigureCanvas(FigureCanvasQTAgg):
    """Canvas Qt que mapea los cursores de Matplotlib a cursores nativos en macOS."""

    def set_cursor(self, cursor):
        if sys.platform == "darwin":
            mapping = {
                mpl_cursors.POINTER: Qt.CursorShape.ArrowCursor,
                mpl_cursors.HAND: Qt.CursorShape.PointingHandCursor,
                mpl_cursors.MOVE: Qt.CursorShape.OpenHandCursor,
                mpl_cursors.SELECT_REGION: Qt.CursorShape.CrossCursor,
                mpl_cursors.WAIT: Qt.CursorShape.ArrowCursor,
            }
            if hasattr(mpl_cursors, "RESIZE_HORIZONTAL"):
                mapping[mpl_cursors.RESIZE_HORIZONTAL] = Qt.CursorShape.SizeHorCursor
            if hasattr(mpl_cursors, "RESIZE_VERTICAL"):
                mapping[mpl_cursors.RESIZE_VERTICAL] = Qt.CursorShape.SizeVerCursor

            shape = mapping.get(cursor, Qt.CursorShape.ArrowCursor)
            self.setCursor(QCursor(shape))
            return
        super().set_cursor(cursor)


class MplCanvasWidget(QWidget):
    """Canvas de Matplotlib embebido con barra interactiva de zoom y paneo."""

    def __init__(self, figsize=(10, 6), dpi=110, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, dpi=dpi)
        self.figure.patch.set_facecolor(PALETTE.bg_main)
        self.canvas = SafeFigureCanvas(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

    def refresh(self):
        self.canvas.draw_idle()


class MetricCard(QFrame):
    """Tarjeta KPI moderna para mostrar redshift, error o MSE en tiempo real."""

    def __init__(self, title: str, accent: str = PALETTE.accent_blue, parent=None):
        super().__init__(parent)
        self.setObjectName("metricCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(2)

        lbl_title = QLabel(title)
        lbl_title.setStyleSheet(f"color: {PALETTE.text_secondary}; font-size: 11px; font-weight: 600;")

        self.lbl_value = QLabel("—")
        self.lbl_value.setStyleSheet(f"color: {accent}; font-size: 18px; font-weight: 700;")

        layout.addWidget(lbl_title)
        layout.addWidget(self.lbl_value)

    def set_value(self, text: str):
        self.lbl_value.setText(text)


class MaskSliderControl(QWidget):
    """Slider de porcentaje de enmascaramiento (0% a 100%) con etiqueta sincronizada."""

    valueChanged = Signal(float)  # Emite valor en [0.0, 1.0]

    def __init__(self, label: str, initial_pct: int = 75, accent: str = PALETTE.accent_blue, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)

        top = QHBoxLayout()
        self.lbl_name = QLabel(label)
        self.lbl_name.setStyleSheet("font-weight: 600;")
        self.lbl_pct = QLabel(f"{initial_pct}%")
        self.lbl_pct.setStyleSheet(f"color: {accent}; font-weight: 700;")
        top.addWidget(self.lbl_name)
        top.addStretch()
        top.addWidget(self.lbl_pct)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(initial_pct)
        self.slider.valueChanged.connect(self._on_changed)

        layout.addLayout(top)
        layout.addWidget(self.slider)

    def _on_changed(self, pct: int):
        self.lbl_pct.setText(f"{pct}%")
        self.valueChanged.emit(pct / 100.0)

    def ratio(self) -> float:
        return self.slider.value() / 100.0

    def set_ratio(self, r: float):
        self.slider.setValue(int(round(r * 100)))