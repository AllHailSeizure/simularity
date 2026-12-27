"""Fast fixtures for the M4 head-to-head benchmark report. No multi-minute renders."""

from __future__ import annotations

import json
from pathlib import Path

from simularity.ks.benchmark import hardware_record, speedup_factor
from simularity.ks.native_benchmark import (
    FIXED_CHEAP,
    fixed_cheap_passed,
    historical_cartesian_summary,
    load_historical_cartesian_timing,
    run_native_benchmark,
    write_markdown,
    write_reports,
)


def test_speedup_factor_uses_measured_ratio():
    assert speedup_factor(10.0, 2.0) == 5.0
    assert speedup_factor(10.0, 0.0) is None
    assert speedup_factor(None, 2.0) is None


def test_hardware_record_includes_core_counts_and_compiler():
    record = hardware_record(2, "cold process start")
    assert record["logical_cores"] >= 1
    assert record["physical_cores"] >= 1
    assert record["physical_cores"] <= record["logical_cores"] or record["physical_cores"] >= 1
    assert record["os"]
    assert "compiler" in record
    assert record["workers"] == 2


def test_fixed_cheap_passed_requires_the_measured_rung():
    calibration = {
        "chosen": {"name": "strict", "rtol": 1e-11, "atol": 1e-13},
        "candidates": [
            {"name": "mid", "passed": False},
            {"name": "strict", "passed": True},
        ],
    }
    assert fixed_cheap_passed(calibration) is False
    calibration["candidates"][0]["passed"] = True
    assert fixed_cheap_passed(calibration) is True
    assert fixed_cheap_passed({"candidates": []}) is False


def test_historical_m3_summary_reads_committed_baseline():
    payload = load_historical_cartesian_timing(Path("reports/m3_timing.json"))
    summary = historical_cartesian_summary(payload)
    assert summary["available"] is True
    assert summary["cheap"]["name"] == "mid"
    assert summary["full_c0_1024"]["wall_seconds"] > 0.0
    missing = historical_cartesian_summary(None)
    assert missing["available"] is False


def test_fast_head_to_head_writes_measured_reports(tmp_path):
    payload = run_native_benchmark(fast=True, workers=1)
    markdown = tmp_path / "m4_native_benchmark.md"
    json_path = tmp_path / "m4_native_benchmark.json"
    write_reports(payload, markdown, json_path)
    text = markdown.read_text(encoding="utf-8")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["issue"] == 44
    assert data["cheap"] == FIXED_CHEAP
    assert data["hardware"]["logical_cores"] >= 1
    assert data["calibration"]["python"]["chosen"] is not None
    assert data["calibration"]["cpp"]["chosen"] is not None
    assert fixed_cheap_passed(data["calibration"]["python"], data["cheap"])
    assert fixed_cheap_passed(data["calibration"]["cpp"], data["cheap"])
    assert data["matched"]["configs"]
    totals = data["matched"]["totals"]
    assert totals["speedup_wall"] == totals["python_wall_seconds"] / totals["cpp_wall_seconds"]
    assert totals["speedup_core"] == totals["python_core_seconds"] / totals["cpp_core_seconds"]
    assert "backend=\"cpp\"" in text or 'backend="cpp"' in text
    assert "≤" in text
    assert "Historical #35 baseline" in text
    assert f"{totals['python_wall_seconds']:.3f}" in text
    assert "python3 -m simularity.ks.native_benchmark" in text
    written = write_markdown(payload)
    wall = payload["matched"]["configs"][0]["python"]["wall_seconds"]
    assert f"{wall:.3f}" in written
    assert payload["m2"]["python"]["n_views"] == 17
    assert payload["projection"]["cpp"]["gate"]["ran_full_two_pass_1024"] is False
