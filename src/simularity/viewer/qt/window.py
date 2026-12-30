"""Qt main window with Load and Setup modes."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from simularity.viewer.qt.load import LoadPanel
from simularity.viewer.qt.setup import SetupPanel
from simularity.viewer.qt.experiments import ExperimentPanel
from simularity.viewer.qt.skirt import SkirtPanel


class ViewerWindow(QMainWindow):
    """Desktop shell built on the headless viewer registry and inspector."""

    def __init__(self, path: str | Path | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("viewerWindow")
        self.setWindowTitle("Simularity viewer")
        self.resize(1100, 720)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("modeTabs")
        self.load_panel = LoadPanel()
        self.setup_panel = SetupPanel()
        self.tabs.addTab(self.load_panel, "Load")
        self.tabs.addTab(self.setup_panel, "Setup")
        self.experiment_panel = ExperimentPanel()
        self.tabs.addTab(self.experiment_panel, "GRITE experiment designer")
        self.skirt_panel = SkirtPanel()
        self.tabs.addTab(self.skirt_panel, "SKIRT experiment designer")
        self.setCentralWidget(self.tabs)
        if path is not None:
            self.load_path(path)

    def load_path(self, path: str | Path) -> None:
        self.tabs.setCurrentWidget(self.load_panel)
        self.load_panel.load_path(path)


def launch_app(path: str | Path | None = None) -> int:
    """Create the Qt application and show the viewer window."""
    app = QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = QApplication([])
    window = ViewerWindow(path)
    window.show()
    if owns_app:
        return int(app.exec())
    return 0
