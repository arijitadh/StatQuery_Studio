# main.py
"""Entry point for the Local Statistical Analysis Workbench pilot."""

import sys
from PySide6.QtWidgets import QApplication

from stat_workbench.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("StatQuery Studio")
    app.setOrganizationName("StatQuery Studio")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
