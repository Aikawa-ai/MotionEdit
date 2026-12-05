"""QApplication の起動。"""
from __future__ import annotations

import os
import sys

ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "motionedit.ico")


def _set_app_user_model_id() -> None:
    """タスクバーに python ではなく MotionEdit のアイコンを出す(Windows)。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MotionEdit.App")
    except (AttributeError, OSError):
        pass


def run(files: list[str] | None = None) -> int:
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    _set_app_user_model_id()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("MotionEdit")
    app.setOrganizationName("MotionEdit")
    if os.path.exists(ICON_PATH):
        app.setWindowIcon(QIcon(ICON_PATH))
    w = MainWindow()
    w.show()
    for f in files or []:
        w.add_file(f)
    return app.exec()
