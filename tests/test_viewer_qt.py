"""Offscreen Qt smoke tests for Load, instruments, ND, inspector and Setup."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from simularity.cli import main
from simularity.launcher import read_run_status
from simularity.viewer.qt.window import ViewerWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


@pytest.fixture
def geodesic_archive(tmp_path):
    directory = tmp_path / "geodesic"
    assert main([
        "run", "--backend", "python", "--size", "4", "--output-dir", str(directory),
    ]) == 0
    return directory


@pytest.fixture
def thin_disc_archive(tmp_path):
    directory = tmp_path / "disc"
    assert main([
        "run", "--backend", "python", "--size", "4", "--disc", "--theta", "60",
        "--output-dir", str(directory),
    ]) == 0
    return directory


def _window(qapp, path=None):
    window = ViewerWindow(path)
    window.show()
    qapp.processEvents()
    return window


def test_load_finished_npz(qapp, geodesic_archive):
    window = _window(qapp, geodesic_archive / "fields.npz")
    panel = window.load_panel
    assert panel.archive is not None
    assert panel.current_rgb is not None
    assert panel.current_rgb.shape[:2] == (4, 4)
    assert panel.instrument_combo.count() > 0
    window.close()


def test_load_browses_detached_run_status_and_logs(qapp, tmp_path):
    directory = tmp_path / "running"
    directory.mkdir()
    (directory / "run_status.json").write_text(
        '{"schema_version": 1, "run_id": "browse", "state": "running", '
        '"output_dir": "%s", "config_path": "", "fields_path": "", '
        '"log_path": "", "pid": 1, "error": null}\n' % directory,
        encoding="utf-8",
    )
    (directory / "run.log").write_text("tracing pixel 0\n", encoding="utf-8")
    window = _window(qapp)
    window.load_panel.load_path(directory)
    qapp.processEvents()
    assert "running" in window.load_panel.status.toPlainText()
    assert "tracing pixel 0" in window.load_panel.log.toPlainText()
    window.close()


def test_instrument_switching(qapp, geodesic_archive):
    window = _window(qapp, geodesic_archive / "fields.npz")
    panel = window.load_panel
    panel.set_instrument("redshift_g")
    qapp.processEvents()
    first = panel.current_rgb.copy()
    assert panel.current_view_id == "redshift_g"
    panel.set_instrument("flux")
    qapp.processEvents()
    assert panel.current_view_id == "flux"
    assert panel.current_rgb is not None
    assert panel.current_rgb.shape == first.shape
    window.close()


def test_nd_slider_updates_human_eye_view(qapp, thin_disc_archive):
    window = _window(qapp, thin_disc_archive / "fields.npz")
    panel = window.load_panel
    panel.set_instrument("human_eye")
    panel.set_nd(0)
    qapp.processEvents()
    bare = panel.current_rgb.copy()
    panel.nd_slider.setValue(80)
    qapp.processEvents()
    assert panel.nd_value() == pytest.approx(8.0)
    assert "ND 8" in panel.nd_label.text()
    assert panel.current_rgb is not None
    assert not (panel.current_rgb == bare).all()
    window.close()


def test_pixel_inspector_click(qapp, geodesic_archive):
    window = _window(qapp, geodesic_archive / "fields.npz")
    panel = window.load_panel
    qapp.processEvents()
    image = panel.image
    image.resize(256, 256)
    qapp.processEvents()
    QTest.mouseClick(image, Qt.MouseButton.LeftButton, pos=QPoint(image.width() // 2, image.height() // 2))
    qapp.processEvents()
    report = panel.inspector.toPlainText()
    assert panel.last_inspection is not None
    assert "ray_class:" in report
    assert f"pixel: ({panel.last_inspection.column}, {panel.last_inspection.row})" in report
    window.close()


def test_setup_detached_launch_survives_window_close(qapp, tmp_path):
    window = _window(qapp)
    window.tabs.setCurrentWidget(window.setup_panel)
    setup = window.setup_panel
    setup.size.setValue(1)
    setup.backend.setCurrentText("python")
    setup.yaw.setValue(180.0)
    setup.output_dir.setText(str(tmp_path / "runs"))
    launched = setup.launch()
    qapp.processEvents()
    assert launched is not None
    assert launched.pid is not None
    window.close()
    qapp.processEvents()
    deadline = time.time() + 30
    status = read_run_status(launched.directory)
    while status["state"] in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.05)
        status = read_run_status(launched.directory)
    log = launched.log_path.read_text(encoding="utf-8")
    assert status["state"] == "completed", log
    assert (launched.directory / "fields.npz").is_file()
    assert status["pid"] == launched.pid
