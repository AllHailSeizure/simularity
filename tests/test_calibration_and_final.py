"""Calibration diagnostics and the final-render exit status.

Run from the repository root::

    python3 -m pytest tests/test_calibration_and_final.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dataclasses import replace

from simularity.bl.geodesic import suite
from simularity.bl.geodesic.configs import CONFIGS
from simularity.bl.geodesic import render_identity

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


def _fake_render(differ: bool = False, defect: str | None = None):
    from simularity.bl.geodesic.settings import VALIDATION_RTOL

    def render(cfg, width, height, rtol, atol, workers=None):
        is_cheap = rtol != VALIDATION_RTOL
        frame = _split_frame(differ and is_cheap)
        rgb = frame["rgb"]
        mask = frame["mask"].copy()
        unresolved = []
        n_unresolved = 0
        n_steps = 8
        n_escaped = 16
        if defect == "unresolved":
            rgb = np.zeros(mask.shape + (3,), dtype=np.uint8)
            rgb[:] = (255, 0, 0)
            mask[:] = 128
            unresolved = [(i, j) for j in range(mask.shape[0]) for i in range(mask.shape[1])]
            n_unresolved = len(unresolved)
            n_steps = 0
            n_escaped = 0
        elif defect == "cheap-count" and is_cheap:
            # Pixels and the class mask still match the tight frame.
            n_unresolved = 4
        elif defect == "tight-count" and not is_cheap:
            n_unresolved = 4
        elif defect == "zero-step":
            n_steps = 0
        return {
            "rgb": rgb,
            "mask": mask,
            "core_seconds": 0.0,
            "n_captured": 0,
            "n_escaped": n_escaped,
            "n_unresolved": n_unresolved,
            "unresolved": unresolved,
            "n_steps": n_steps,
            "max_h": 0.0,
            "max_k_rel": 0.0,
            "max_k_abs_dimless": 0.0,
            "scipy": "test",
            "rtol_effective": rtol,
        }

    return render


def _run_final(tmp_path, differ: bool = False, defect: str | None = None) -> tuple[int, list]:
    module = _load_render_final()
    module.ROOT = tmp_path
    reports = tmp_path / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "calibrated_settings.json").write_text(json.dumps({
        "cheap": {"rtol": 1e-8, "atol": 1e-10, "name": "loose"},
        "tight": {"rtol": 1e-13, "atol": 1e-14},
    }))
    module.render_configuration = _fake_render(differ, defect)
    code = module.main(["C0", "C1"])
    path = tmp_path / "renders" / "1024" / "comparison.json"
    assert path.exists()
    payload = json.loads(path.read_text())
    assert isinstance(payload.get("pairs"), list)
    return code, payload["pairs"]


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


def test_identical_unresolved_frames_fail_the_final_render(tmp_path):
    code, rows = _run_final(tmp_path, defect="unresolved")
    assert code != 0
    assert rows
    assert all(row["passed"] is False for row in rows)
    assert all(row["off_edge"] == 0 and row["class_mask_diffs"] == 0 for row in rows)
    assert all(row["frame_problem"] for row in rows)


def test_one_frame_failing_population_validation_fails_the_final_render(tmp_path):
    for defect in ("cheap-count", "tight-count"):
        code, rows = _run_final(tmp_path / defect, defect=defect)
        assert code != 0
        assert all(row["passed"] is False for row in rows)
        assert all(row["off_edge"] == 0 and row["class_mask_diffs"] == 0 for row in rows)
        assert all("unresolved population inconsistent" in row["frame_problem"] for row in rows)


def test_zero_step_final_frames_fail_even_when_pixels_agree(tmp_path):
    code, rows = _run_final(tmp_path, defect="zero-step")
    assert code != 0
    assert all(row["passed"] is False for row in rows)
    assert all(row["off_edge"] == 0 for row in rows)
    assert all("not integrated" in row["frame_problem"] for row in rows)


def _prepare_final(module, root: Path):
    module.ROOT = root
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "calibrated_settings.json").write_text(json.dumps({
        "cheap": {"rtol": 1e-8, "atol": 1e-10, "name": "loose"},
        "tight": {"rtol": 1e-13, "atol": 1e-14},
    }))


def _comparison(root: Path) -> dict:
    return json.loads((root / "renders" / "1024" / "comparison.json").read_text())


def test_retry_reuses_only_the_matching_finished_pair(tmp_path):
    module = _load_render_final()
    _prepare_final(module, tmp_path)
    state = {"fail_c4": True, "calls": []}

    def render(cfg, width, height, rtol, atol, workers=None):
        state["calls"].append(cfg.name)
        if cfg.name == "C4" and state["fail_c4"]:
            raise RuntimeError("interrupted")
        return _fake_render()(cfg, width, height, rtol, atol, workers)

    module.render_configuration = render
    assert module.main(["C3"]) == 0
    with pytest.raises(RuntimeError, match="interrupted"):
        module.main(["C3", "C4"])
    interrupted = _comparison(tmp_path)
    assert interrupted["complete"] is False
    assert [row["config"] for row in interrupted["pairs"]] == ["C3"]
    assert not (tmp_path / "renders" / "1024" / "pairs" / "C4.json").exists()
    pair = json.loads((tmp_path / "renders" / "1024" / "pairs" / "C3.json").read_text())
    assert pair["config"] == "C3"
    assert pair["resolution"] == [1024, 1024]
    assert pair["tolerances"]["cheap"] == {"rtol": 1e-8, "atol": 1e-10}
    assert pair["tolerances"]["tight"] == {"rtol": 1e-13, "atol": 1e-14}
    assert pair["configuration"]["a"] == CONFIGS["C3"].a
    assert pair["code"]
    assert pair["scipy"]
    assert pair["commit"]

    state["fail_c4"] = False
    state["calls"].clear()
    assert module.main(["C3", "C4"]) == 0
    assert state["calls"] == ["C4", "C4"]
    resumed = _comparison(tmp_path)
    assert resumed["complete"] is False
    assert [row["config"] for row in resumed["pairs"]] == ["C3", "C4"]

    # A pair from another commit is not a match, so the retry renders it again.
    c3_path = tmp_path / "renders" / "1024" / "pairs" / "C3.json"
    stale = json.loads(c3_path.read_text())
    stale["commit"] = "other-commit"
    c3_path.write_text(json.dumps(stale))
    state["calls"].clear()
    assert module.main(["C3"]) == 0
    assert state["calls"] == ["C3", "C3"]
    assert _comparison(tmp_path)["pairs"][0]["config"] == "C3"


def test_aggregate_is_complete_only_with_all_ten_pairs(tmp_path):
    module = _load_render_final()
    _prepare_final(module, tmp_path)
    module.render_configuration = _fake_render()
    assert module.main(["C3"]) == 0
    partial = _comparison(tmp_path)
    assert partial["complete"] is False
    assert [row["config"] for row in partial["pairs"]] == ["C3"]
    assert module.main(list(module.CONFIG_ORDER)) == 0
    finished = _comparison(tmp_path)
    assert finished["complete"] is True
    assert [row["config"] for row in finished["pairs"]] == list(module.CONFIG_ORDER)
    assert finished["resolution"] == [1024, 1024]
    assert finished["tolerances"]["cheap"]["rtol"] == 1e-8
    assert finished["tolerances"]["tight"]["atol"] == 1e-14
    assert finished["code"]


def _counting_render(calls):
    def render(cfg, width, height, rtol, atol, workers=None):
        calls.append(cfg.name)
        return _fake_render()(cfg, width, height, rtol, atol, workers)

    return render


def test_final_pair_rerenders_when_source_digest_changes(tmp_path, monkeypatch):
    module = _load_render_final()
    _prepare_final(module, tmp_path)
    calls = []
    module.render_configuration = _counting_render(calls)
    assert module.main(["C3"]) == 0
    head = json.loads((tmp_path / "renders" / "1024" / "pairs" / "C3.json").read_text())["commit"]
    calls.clear()
    assert module.main(["C3"]) == 0
    assert calls == []

    monkeypatch.setattr(render_identity, "code_identity", lambda root=None: "edited-renderer-sources")
    calls.clear()
    assert module.main(["C3"]) == 0
    assert calls == ["C3", "C3"]
    pair = json.loads((tmp_path / "renders" / "1024" / "pairs" / "C3.json").read_text())
    assert pair["commit"] == head
    assert pair["code"] == "edited-renderer-sources"


def test_final_pair_rerenders_when_configuration_parameters_change(tmp_path, monkeypatch):
    module = _load_render_final()
    _prepare_final(module, tmp_path)
    calls = []
    module.render_configuration = _counting_render(calls)
    assert module.main(["C3"]) == 0
    head = json.loads((tmp_path / "renders" / "1024" / "pairs" / "C3.json").read_text())["commit"]
    calls.clear()
    assert module.main(["C3"]) == 0
    assert calls == []

    changed = replace(CONFIGS["C3"], a=0.8)
    monkeypatch.setitem(CONFIGS, "C3", changed)
    calls.clear()
    assert module.main(["C3"]) == 0
    assert calls == ["C3", "C3"]
    pair = json.loads((tmp_path / "renders" / "1024" / "pairs" / "C3.json").read_text())
    assert pair["commit"] == head
    assert pair["configuration"]["a"] == 0.8
    assert pair["config"] == "C3"
