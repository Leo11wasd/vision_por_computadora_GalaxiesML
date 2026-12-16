"""Punto de entrada de MMAE AstroViewer."""

import sys
import traceback
from PySide6.QtWidgets import QApplication, QMessageBox

import ui.widgets
from ui.main_window import MainWindow
from ui.theme import get_stylesheet


def _install_exception_hook():
    def handle_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        print(tb_text, file=sys.stderr)
        if QApplication.instance() is not None:
            QMessageBox.critical(None, "Error inesperado", tb_text[-1500:])

    sys.excepthook = handle_exception


def main():
    app = QApplication(sys.argv)
    _install_exception_hook()
    app.setStyle("Fusion")
    app.setStyleSheet(get_stylesheet())

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()