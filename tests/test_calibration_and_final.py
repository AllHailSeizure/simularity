"""Calibration diagnostics and the final-render exit status.

Run from the repository root::

    python3 -m pytest tests/test_calibration_and_final.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from m1 import suite

ROOT = Path(__file__).resolve().parents[1]


def _split_frame(differ: bool):
    """A shadow with an interior pixel that is not on the edge."""
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[:, 2:] = 255
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    if differ:
        rgb = rgb.copy()
        rgb[0, 0] = (9, 0, 0)
    return {"rgb": rgb, "mask": mask}


def _ladder_images(loose_differs: bool, mid_differs: bool) -> dict:
    images = {}
    for name in ("C3", "C4"):
        images[(name, "tight")] = _split_frame(False)
        images[(name, "loose")] = _split_frame(loose_differs)
        images[(name, "mid")] = _split_frame(mid_differs)
    return images


def _row(report, config):
    return next(row for row in report.rows if row["check"] == "render" and row["config"] == config)


def test_rejected_loose_rung_is_not_a_suite_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "REPORTS", tmp_path)
    report = suite.Report()
    chosen = suite._calibrate(report, _ladder_images(loose_differs=True, mid_differs=False))
    assert report.failures() == []
    loose = _row(report, "loose-vs-tight")
    assert loose["diagnostic"] is True
    assert loose["passed"] is None
    assert "rejected candidate" in loose["detail"]
    assert _row(report, "mid-vs-tight")["passed"] is True
    assert _row(report, "calibrated")["passed"] is True
    assert chosen["name"] == "mid"
    settings = json.loads((tmp_path / "calibrated_settings.json").read_text())
    assert settings["cheap"]["name"] == "mid"
    assert settings["cheap"]["rtol"] == 1e-10
    assert settings["tight"]["rtol"] == 1e-13


def test_calibration_fails_when_no_rung_meets_the_pixel_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "REPORTS", tmp_path)
    report = suite.Report()
    chosen = suite._calibrate(report, _ladder_images(loose_differs=True, mid_differs=True))
    assert chosen is None
    failures = report.failures()
    assert len(failures) == 1
    assert failures[0]["check"] == "render"
    assert failures[0]["config"] == "calibrated"
    assert _row(report, "loose-vs-tight")["diagnostic"] is True
    assert _row(report, "mid-vs-tight")["diagnostic"] is True
    settings = json.loads((tmp_path / "calibrated_settings.json").read_text())
    assert settings["cheap"] is None


def _load_render_final():
    path = ROOT / "scripts" / "render_final.py"
    spec = importlib.util.spec_from_file_location("render_final_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_render(differ: bool):
    from m1.settings import VALIDATION_RTOL

    def render(cfg, width, height, rtol, atol, workers=None):
        frame = _split_frame(differ and rtol != VALIDATION_RTOL)
        return {
            "rgb": frame["rgb"],
            "mask": frame["mask"],
            "core_seconds": 0.0,
            "n_captured": 0,
            "n_escaped": 16,
            "n_unresolved": 0,
            "max_h": 0.0,
            "max_k_rel": 0.0,
            "max_k_abs_dimless": 0.0,
            "scipy": "test",
            "rtol_effective": rtol,
        }

    return render


def _run_final(tmp_path, differ: bool) -> tuple[int, list]:
    module = _load_render_final()
    module.ROOT = tmp_path
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "calibrated_settings.json").write_text(json.dumps({
        "cheap": {"rtol": 1e-8, "atol": 1e-10, "name": "loose"},
        "tight": {"rtol": 1e-13, "atol": 1e-14},
    }))
    module.render_configuration = _fake_render(differ)
    code = module.main(["C0", "C1"])
    path = tmp_path / "renders" / "1024" / "comparison.json"
    assert path.exists()
    return code, json.loads(path.read_text())


def test_final_render_exits_nonzero_when_a_comparison_fails(tmp_path):
    code, rows = _run_final(tmp_path, differ=True)
    assert code != 0
    assert rows
    assert any(row["passed"] is False for row in rows)


def test_final_render_exits_zero_when_every_comparison_passes(tmp_path):
    code, rows = _run_final(tmp_path, differ=False)
    assert code == 0
    assert rows
    assert all(row["passed"] is True for row in rows)
