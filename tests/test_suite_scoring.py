"""Scoring must fail a missing or unfinished ray, and still write the report.

Run from the repository root::

    python3 -m tests.test_suite_scoring
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["M1_V4_ANGLES"] = "1"

from types import SimpleNamespace

from simularity.bl.geodesic.configs import CONFIGS
from simularity.bl.geodesic.integrator import TraceDiagnostics, TraceResult
from simularity.bl.geodesic.potentials import RayClass
from simularity.bl.geodesic import suite

ROOT = Path(__file__).resolve().parents[1]


def _trace(**overrides):
    row = {
        "class": "escaped",
        "theta": 1.2,
        "phi": 0.3,
        "failure": None,
        "E": 1.0,
        "L": 0.2,
        "K": 4.0,
        "h": 1e-14,
        "k_rel": 1e-14,
        "k_abs": 1e-14,
        "k0": 4.0,
        "steps": 12,
        "rtol": suite.VALIDATION_RTOL,
        "w_error": 0.0,
    }
    row.update(overrides)
    return row


def _item(identifier, traces, error=None):
    return {"id": identifier, "traces": traces, "reference": None, "error": error, "elliptic": None}


def _c1_samples():
    """One escaped V3 ray plus the captured, V4 and handoff samples V10 scores."""
    pixels = {"pixels": {"C1": [(10, 20)]}, "meta": {}}
    by_id = {
        "v3:C1:10:20": _item("v3:C1:10:20", [_trace()]),
    }
    for n in range(16):
        identifier = f"cap:C1:{n}:0"
        by_id[identifier] = _item(identifier, [_trace(**{"class": "captured", "theta": None, "phi": None})])
    for delta in (0.1, 0.01, 0.001):
        identifier = f"v4:C1:0:{delta}"
        by_id[identifier] = _item(identifier, [
            _trace(rtol=suite.V4_RTOL_LOOSE),
            _trace(rtol=suite.V4_RTOL_TIGHT),
        ])
    cfg = CONFIGS["C1"]
    for radius in (2.0 * cfg.r_o, 5.0 * cfg.r_o, 10.0 * cfg.r_o):
        identifier = f"v13:C1:{radius}"
        by_id[identifier] = _item(identifier, [_trace()])
    return pixels, by_id


def _rows(report, check, config):
    return [row for row in report.rows if row["check"] == check and row["config"] == config]


def test_complete_captured_samples_pass():
    pixels, by_id = _c1_samples()
    report = suite.Report()
    suite._score_v10_sample(report, "C1", pixels, by_id)
    assert _rows(report, "V10", "C1")[0]["passed"] is True
    assert _rows(report, "V11", "C1")[0]["passed"] is True


def test_failed_captured_integration_fails_v10_and_v11():
    pixels, by_id = _c1_samples()
    by_id["cap:C1:0:0"] = _item("cap:C1:0:0", [], error="RuntimeError: captured integration failed")
    report = suite.Report()
    suite._score_v10_sample(report, "C1", pixels, by_id)
    v10 = _rows(report, "V10", "C1")[0]
    v11 = _rows(report, "V11", "C1")[0]
    assert v10["passed"] is False, v10["detail"]
    assert v11["passed"] is False, v11["detail"]
    assert "incomplete=" in v10["detail"]


def test_zero_step_captured_trace_fails_v10_and_v11():
    pixels, by_id = _c1_samples()
    by_id["cap:C1:0:0"] = _item(
        "cap:C1:0:0",
        [_trace(**{"class": "captured", "theta": None, "phi": None, "steps": 0, "h": 0.0, "k_rel": 0.0, "k_abs": 0.0})],
    )
    report = suite.Report()
    suite._score_v10_sample(report, "C1", pixels, by_id)
    assert _rows(report, "V10", "C1")[0]["passed"] is False
    assert _rows(report, "V11", "C1")[0]["passed"] is False


def test_missing_spin_trace_fails_v7_and_writes_report():
    pixels = {"pixels": {"C3": [(4, 5)]}, "meta": {}}
    by_id = {
        "v3:C3:4:5": _item("v3:C3:4:5", [_trace()]),
        "v7:4:5": _item("v7:4:5", [], error="RuntimeError: spin partner failed"),
    }
    report = suite.Report()
    suite._score_v7(report, pixels, by_id)
    row = _rows(report, "V7", "C3/C5")[0]
    assert row["passed"] is False, row["detail"]
    assert "bad=1" in row["detail"]

    old_reports, old_logs = suite.REPORTS, suite.LOGS
    try:
        with tempfile.TemporaryDirectory() as tmp:
            suite.REPORTS = Path(tmp)
            suite.LOGS = Path(tmp)
            suite._write(report, {})
            text = (Path(tmp) / "validation_report.md").read_text(encoding="utf-8")
    finally:
        suite.REPORTS, suite.LOGS = old_reports, old_logs
    assert "→" in text
    assert "Failures: 1" in text
    assert "| V7 | C3/C5 | fail |" in text


def _diagnostics(**overrides):
    row = dict(
        rtol_requested=suite.VALIDATION_RTOL,
        rtol_effective=suite.VALIDATION_RTOL,
        atol=[suite.VALIDATION_ATOL] * 5,
        scipy_version="test",
        n_steps=0,
        samples=0,
        k_max_abs=0.0,
        h_max=0.0,
    )
    row.update(overrides)
    return TraceDiagnostics(**row)


def _c7_rows(report):
    return {
        (row["check"], row["config"]): row
        for row in report.rows
        if row["config"] in ("C7-eta<0", "C7-null")
    }


def _score_null(integrated):
    report = suite.Report()
    inward = SimpleNamespace(eta=-0.8, K=0.0, xi=0.0068, E=1.0)
    outward = SimpleNamespace(eta=-0.8)
    suite._score_c7_null(
        report, inward, outward, RayClass.CAPTURED, RayClass.ESCAPED, integrated,
    )
    return _c7_rows(report)


def test_unfinished_principal_null_fails_both_c7_rows():
    unfinished = [
        TraceResult(
            ray_class="unresolved",
            failure="step size",
            diagnostics=_diagnostics(n_steps=0, samples=1),
        ),
        TraceResult(
            ray_class="unresolved",
            diagnostics=_diagnostics(n_steps=4, samples=4),
        ),
        TraceResult(
            ray_class="captured",
            diagnostics=_diagnostics(n_steps=0, samples=1),
        ),
        TraceResult(
            ray_class="captured",
            diagnostics=_diagnostics(n_steps=0, samples=0),
        ),
        TraceResult(ray_class="captured"),
    ]
    for integrated in unfinished:
        rows = _score_null(integrated)
        eta = rows[("V12", "C7-eta<0")]
        null = rows[("V10", "C7-null")]
        assert eta["passed"] is False, eta["detail"]
        assert null["passed"] is False, null["detail"]
        assert "integration " in eta["detail"]
        assert "integration " in null["detail"]


def test_finished_principal_null_can_pass():
    integrated = TraceResult(
        ray_class="captured",
        diagnostics=_diagnostics(n_steps=6, samples=8, k_max_abs=1e-16, h_max=1e-16),
    )
    rows = _score_null(integrated)
    assert rows[("V12", "C7-eta<0")]["passed"] is True
    assert rows[("V10", "C7-null")]["passed"] is True
    assert "integration " not in rows[("V12", "C7-eta<0")]["detail"]


def test_image_constraints_reject_a_zero_step_frame():
    image = {
        "max_k_rel": 0.0,
        "max_k_abs_dimless": 0.0,
        "max_k_abs_small": 0.0,
        "max_h": 0.0,
        "n_steps": 0,
        "n_escaped": 10,
    }
    report = suite.Report()
    suite._score_image_constraints(report, "C3", image)
    assert [row["passed"] for row in report.rows] == [False, False]
    assert all("no integrated step" in row["detail"] for row in report.rows)


def test_setup_trace_rejects_a_failed_escaped_ray():
    cfg = CONFIGS["C1"]
    failed = TraceResult(
        ray_class="unresolved",
        failure="step size",
        diagnostics=_diagnostics(),
        E=1.0,
        L=0.2,
    )
    assert suite._setup_trace_problem(failed, cfg) is not None
    zero_step = TraceResult(
        ray_class="escaped",
        theta=1.0,
        phi=0.2,
        diagnostics=_diagnostics(samples=1),
        E=1.0,
        L=0.2,
    )
    assert suite._setup_trace_problem(zero_step, cfg) == "zero-step integration"
    captured = TraceResult(ray_class="captured", diagnostics=_diagnostics())
    assert suite._setup_trace_problem(captured, CONFIGS["C2"]) == "zero-step integration"


def main() -> int:
    tests = [
        test_complete_captured_samples_pass,
        test_failed_captured_integration_fails_v10_and_v11,
        test_zero_step_captured_trace_fails_v10_and_v11,
        test_missing_spin_trace_fails_v7_and_writes_report,
        test_unfinished_principal_null_fails_both_c7_rows,
        test_finished_principal_null_can_pass,
        test_image_constraints_reject_a_zero_step_frame,
        test_setup_trace_rejects_a_failed_escaped_ray,
    ]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception as exc:
            failed += 1
            print(f"FAIL  {test.__name__}: {type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"PASS  {test.__name__}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
