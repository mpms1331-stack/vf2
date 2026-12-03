"""
Ponto de entrada oficial do VISION FABRIC AI (v0.1.0).
Execução desktop local para Windows 10 e Windows 11.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Garante resolução correta de imports tanto em execução direta quanto em executável PyInstaller
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtWidgets import QApplication

from config.constants import APP_NAME, APP_VERSION, ensure_directories
from core.database import DatabaseManager
from interface.main_window import MainWindow
from interface.theme import INDUSTRIAL_DARK_QSS


def main() -> int:
    ensure_directories()

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyleSheet(INDUSTRIAL_DARK_QSS)

    db = DatabaseManager()
    window = MainWindow(db)
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
