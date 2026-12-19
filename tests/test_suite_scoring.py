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

from m1.configs import CONFIGS
from m1 import suite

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
            text = (Path(tmp) / "validation_report.md").read_text()
    finally:
        suite.REPORTS, suite.LOGS = old_reports, old_logs
    assert "Failures: 1" in text
    assert "| V7 | C3/C5 | fail |" in text


def main() -> int:
    tests = [
        test_complete_captured_samples_pass,
        test_failed_captured_integration_fails_v10_and_v11,
        test_zero_step_captured_trace_fails_v10_and_v11,
        test_missing_spin_trace_fails_v7_and_writes_report,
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
