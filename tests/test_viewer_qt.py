"""Offscreen Qt smoke tests for Load, instruments, ND, inspector and Setup."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from simularity.cli import main
from simularity.launcher import read_run_status
from simularity.manifest import write_archive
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
        json.dumps({
            "schema_version": 1, "run_id": "browse", "state": "running",
            "output_dir": str(directory), "config_path": "", "fields_path": "",
            "log_path": "", "pid": 1, "error": None,
        }) + "\n",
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


def test_inspection_clears_on_archive_change(qapp, geodesic_archive, thin_disc_archive, tmp_path):
    window = _window(qapp, geodesic_archive / "fields.npz")
    panel = window.load_panel

    def inspect_old():
        panel.load_path(geodesic_archive / "fields.npz")
        panel.inspect_at(0, 0)
        assert panel.last_inspection is not None
        assert panel.inspector.toPlainText()

    inspect_old()
    panel.load_path(thin_disc_archive / "fields.npz")
    assert panel.archive.path == thin_disc_archive / "fields.npz"
    assert panel.current_rgb is not None
    assert panel.last_inspection is None
    assert not panel.inspector.toPlainText()

    # Missing archive, truncated ZIP archive and incomplete run directory.
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"PK\x03\x04")
    running = tmp_path / "running"
    running.mkdir()
    for target in (tmp_path / "missing.npz", corrupt, running):
        inspect_old()
        panel.load_path(target)
        assert panel.archive is None
        assert panel.current_view_id is None
        assert panel.current_rgb is None
        assert panel.instrument_combo.count() == 0
        assert panel.last_inspection is None
        assert not panel.inspector.toPlainText()
    window.close()


def _write_uncalibrated_volume(path):
    write_archive(
        path,
        {
            "specific_intensity_cgs": np.linspace(0.0, 1.0e-4, 16).reshape(4, 4),
            "optical_depth": np.full((4, 4), 0.2),
        },
        {
            "schema_version": 1,
            "spin": 0.0,
            "charge": 0.0,
            "r": 1000.0,
            "theta": 90.0,
            "phi": 0.0,
            "observer": "zamo",
            "beta": None,
            "size": 4,
            "fov": 0.01,
            "yaw": 0.0,
            "disc": False,
            "disc_r_out": 20.0,
            "backend": "python",
            "rtol": 1e-8,
            "atol": 1e-10,
            "workers": 1,
            "provenance": {"package": "simularity", "version": "0.3.0", "commit": "abc"},
        },
        capabilities=["volumetric_synchrotron"],
    )


def test_uncalibrated_eht_archive_opens_and_falls_back(qapp, tmp_path):
    path = tmp_path / "uncalibrated.npz"
    _write_uncalibrated_volume(path)
    window = _window(qapp, path)
    panel = window.load_panel
    assert panel.archive is not None
    assert panel.current_rgb is not None
    assert panel.current_view_id != "eht_230ghz"
    panel.set_instrument("optical_depth")
    qapp.processEvents()
    assert panel.current_view_id == "optical_depth"
    assert panel.current_rgb is not None
    panel.set_instrument("eht_230ghz")
    qapp.processEvents()
    assert panel.current_view_id == "eht_230ghz"
    assert panel.current_rgb is None
    assert "calibrated M_solar and distance_pc" in panel.image.text()
    window.close()


def test_ray_class_view_renders_string_labels(qapp, geodesic_archive):
    window = _window(qapp, geodesic_archive / "fields.npz")
    panel = window.load_panel
    labels = np.asarray(panel.archive.arrays["ray_class"])
    assert labels.dtype.kind in {"U", "S", "O"}
    panel.set_instrument("ray_class")
    qapp.processEvents()
    assert panel.current_view_id == "ray_class"
    assert panel.current_rgb is not None
    assert panel.current_rgb.shape == (4, 4, 3)
    assert panel.current_rgb.dtype == np.uint8
    assert "could not convert" not in panel.image.text().lower()
    window.close()


def test_escape_angles_view_renders(qapp, geodesic_archive):
    window = _window(qapp, geodesic_archive / "fields.npz")
    panel = window.load_panel
    panel.set_instrument("escape_angles")
    qapp.processEvents()
    assert panel.current_view_id == "escape_angles"
    assert panel.current_rgb is not None
    assert panel.current_rgb.shape == (4, 4, 3)
    assert "two-dimensional" not in panel.image.text()
    window.close()


@pytest.mark.parametrize(
    ("spin", "charge", "r_out", "message"),
    [(0.0, 0.1, 20.0, "charge == 0"),
     (0.0, 0.0, 3.0, "ISCO"),
     (0.0, 0.0, 6.0, "ISCO"),
     (-0.9, 0.0, 6.0, "ISCO")],
)
def test_setup_rejects_invalid_disc_before_launch(qapp, tmp_path, spin, charge, r_out, message):
    window = _window(qapp)
    setup = window.setup_panel
    setup.output_dir.setText(str(tmp_path / "runs"))
    setup.disc.setChecked(True)
    assert setup.validate() is not None
    setup.spin.setValue(spin)
    setup.charge.setValue(charge)
    setup.disc_r_out.setValue(r_out)
    assert setup.validate() is None
    assert message in setup.status.text()
    assert setup.last_config is None
    assert not setup.preview.toPlainText()
    assert setup.launch() is None
    assert not (tmp_path / "runs").exists()
    window.close()


def test_setup_uses_spin_dependent_disc_and_observer_validation(qapp, tmp_path):
    window = _window(qapp)
    setup = window.setup_panel
    setup.output_dir.setText(str(tmp_path / "runs"))
    setup.disc.setChecked(True)
    setup.spin.setValue(0.9)
    setup.disc_r_out.setValue(3.0)  # Outside prograde ISCO but inside Schwarzschild ISCO.
    assert setup.validate() is not None
    setup.disc.setChecked(False)
    setup.charge.setValue(0.1)
    assert setup.validate() is not None
    setup.observer.setCurrentText("static")
    setup.radius.setValue(1.8)
    assert setup.validate() is None
    assert "static observer" in setup.status.text()
    assert setup.launch() is None
    assert not (tmp_path / "runs").exists()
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



def test_sequence_timeline_scrubs_with_shared_scale_and_nd(qapp, tmp_path, geodesic_archive):
    from tests.sequence_fixture import write_sequence
    from simularity.instruments.eye.vision import retinal_saturation_luminance

    def sky(values):
        luminance = np.asarray(values) * retinal_saturation_luminance()
        xyz = luminance[..., None] * np.array([0.95047, 1.0, 1.08883])
        return {"g_sky": np.ones((2, 2)), "sky_radiance_xyz": xyz}, ["physical_sky"]

    path = write_sequence(tmp_path / "sequence", [
        sky([[0.2, 0.3], [0.0, 0.1]]), sky([[0.2, 0.8], [0.0, 0.1]]),
    ])
    window = _window(qapp, path)
    panel = window.load_panel
    assert panel.timeline_slider.isEnabled()
    assert panel.play_button.isEnabled()
    assert panel.timeline_slider.maximum() == 1
    assert "Frame 1 / 2" in panel.frame_label.text()
    panel.set_instrument("flux")
    first = panel.current_rgb.copy()
    panel.inspector.setPlainText("old frame")
    panel.last_inspection = object()
    panel.timeline_slider.setValue(1)
    second = panel.current_rgb.copy()
    assert "Frame 2 / 2" in panel.frame_label.text()
    assert panel.archive.config["frame_index"] == 1
    assert panel.current_view_id == "flux"
    assert panel.last_inspection is None and not panel.inspector.toPlainText()
    np.testing.assert_array_equal(first[0, 0], second[0, 0])
    assert first[0, 1, 0] < second[0, 1, 0]

    panel.set_instrument("human_eye")
    panel.set_nd(1)
    shaded = panel.current_rgb.copy()
    panel.timeline_slider.setValue(0)
    np.testing.assert_array_equal(panel.current_rgb[0, 0], shaded[0, 0])
    assert panel.nd_value() == pytest.approx(1.0)
    panel.toggle_playback()
    assert panel.playback_timer.isActive()
    panel._advance_sequence()
    assert panel.timeline_slider.value() == 1
    assert not panel.playback_timer.isActive()
    np.testing.assert_array_equal(panel.current_rgb, shaded)
    panel.toggle_playback()
    assert panel.timeline_slider.value() == 0
    assert panel.playback_timer.isActive()
    panel.toggle_playback()
    assert not panel.playback_timer.isActive()
    panel.load_path(geodesic_archive)
    assert panel.sequence is None
    assert not panel.timeline_slider.isEnabled()
    assert not panel.play_button.isEnabled()
    window.close()
