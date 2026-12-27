"""Fast fixtures for the M3 timing CLI. No multi-minute renders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simularity.bl.geodesic.camera import pinhole_xy
from simularity.bl.geodesic.configs import CONFIGS
from simularity.ks.backend import trace_batch
from simularity.ks.benchmark import (
    CHEAP_CANDIDATES,
    HISTORICAL_M1,
    OBSERVER_SAMPLE_NAMES,
    OBSERVER_VIEWS,
    PIXEL_RULE,
    TIGHT,
    UNRESOLVED_ALLOWANCE,
    angular_error,
    calibrate_cheap,
    candidate_meets_rule,
    choose_cheap,
    compare_frames,
    configuration_camera,
    core_hours,
    default_workers,
    estimate_observer_production,
    hardware_record,
    local_direction,
    matched_runs,
    measure_renderer_trace,
    per_escaped,
    per_pixel,
    profile_inner_loop,
    project_full_batch,
    public_metrics,
    render_configuration_frame,
    render_frame,
    run_benchmark,
    write_markdown,
    write_reports,
)


@pytest.mark.parametrize("cpu_delta", [0.0, 0.125])
def test_cpp_core_time_is_not_wall_times_requested_workers(monkeypatch, cpu_delta):
    from types import SimpleNamespace
    from simularity.ks import benchmark

    # The 2x2 render can fit within one Windows process accounting tick,
    # legitimately measuring zero CPU seconds. Exercise both measured
    # values deterministically without changing production timing or
    # multiplying the measured wall interval by requested workers.
    wall_samples = iter((100.0, 100.25))
    cpu_samples = iter((20.0, 20.0 + cpu_delta))
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(
        perf_counter=lambda: next(wall_samples),
        process_time=lambda: next(cpu_samples),
    ))
    size = 2
    workers = 16
    assert workers > size * size
    frame = render_frame(
        chart="kerr-schild",
        size=size,
        fov=1.0,
        rtol=1e-8,
        atol=1e-10,
        workers=workers,
        M=1.0,
        a=0.0,
        r_o=10.0,
        theta_o=1.5707963267948966,
        backend="cpp",
    )
    inflated = frame["wall_seconds"] * workers
    assert frame["wall_seconds"] == pytest.approx(0.25)
    assert frame["core_seconds"] == pytest.approx(cpu_delta)
    assert frame["core_seconds"] < inflated
    assert frame["core_hours"] == pytest.approx(frame["core_seconds"] / 3600.0)


def test_cpp_benchmark_preserves_native_integration_counts():
    cfg = CONFIGS["C1"]
    size = 4
    rtol = 1e-8
    atol = 1e-10
    workers = 2
    frame = render_configuration_frame(
        cfg, size, rtol, atol, workers, "kerr-schild", backend="cpp"
    )
    assert frame["n_escaped"] > 0
    assert frame["n_steps"] > 0
    assert frame["n_eval"] > 0
    assert frame["wall_seconds"] > 0.0
    assert frame["core_seconds"] >= 0.0
    assert frame["core_hours"] == pytest.approx(frame["core_seconds"] / 3600.0)

    camera = configuration_camera(cfg)
    directions = np.empty((size * size, 3), dtype=float)
    index = 0
    for j, i in np.ndindex((size, size)):
        x, y = pinhole_xy(i, j, size, size, cfg.fov)
        direction = np.array([-1.0, -y, x], dtype=float)
        directions[index] = direction / np.linalg.norm(direction)
        index += 1
    batch = trace_batch(
        camera, directions, workers=workers, rtol=rtol, atol=atol, backend="cpp"
    )
    assert frame["n_steps"] == int(np.sum(batch["n_steps"]))
    assert frame["n_eval"] == int(np.sum(batch["n_eval"]))

    metrics = public_metrics(frame)
    assert metrics["n_steps"] == frame["n_steps"]
    assert metrics["n_eval"] == frame["n_eval"]


def test_zero_escaped_division_guard():
    assert per_escaped(1.25, 0) is None
    assert per_escaped(1.25, 5) == pytest.approx(0.25)
    assert per_pixel(2.0, 0) is None
    assert per_pixel(2.0, 4) == pytest.approx(0.5)


def test_core_hour_accounting():
    assert core_hours(3600.0) == pytest.approx(1.0)
    assert core_hours(1800.0) == pytest.approx(0.5)
    assert HISTORICAL_M1["wall_seconds"] == 36985.9
    assert HISTORICAL_M1["cores"] == 4


def test_worker_and_cache_reporting():
    assert default_workers(2) == 2
    with pytest.raises(ValueError):
        default_workers(0)
    record = hardware_record(3, "cold process start; no field-archive resume")
    assert record["workers"] == 3
    assert record["cpu_count"] >= 1
    assert record["logical_cores"] == record["cpu_count"]
    assert record["physical_cores"] >= 1
    assert record["cache_state"].startswith("cold")
    assert "master_commit" in record
    assert record["python"]
    assert record["numpy"]
    assert record["scipy"]
    assert "git_revision" in record
    assert "compiler" in record


def test_choose_cheap_picks_the_loosest_passing_candidate():
    rows = [
        {"name": "loose", "passed": False, "rtol": 1e-6, "atol": 1e-8},
        {"name": "bl-cheap", "passed": True, "rtol": 1e-8, "atol": 1e-10},
        {"name": "mid", "passed": True, "rtol": 1e-10, "atol": 1e-12},
    ]
    chosen = choose_cheap(rows)
    assert chosen["name"] == "bl-cheap"
    assert choose_cheap([{"name": "loose", "passed": False}]) is None


def _solid_frame(kind: str, size: int = 4) -> dict:
    mask_value = {"escaped": 255, "captured": 0, "unresolved": 128, "critical": 64}[kind]
    colour = {"escaped": (230, 230, 230), "captured": (0, 0, 0), "unresolved": (255, 0, 0), "critical": (255, 190, 0)}[kind]
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[:] = colour
    mask = np.full((size, size), mask_value, dtype=np.uint8)
    theta = np.full((size, size), np.nan if kind != "escaped" else 1.2)
    phi = np.full((size, size), np.nan if kind != "escaped" else 0.3)
    return {
        "rgb": rgb,
        "mask": mask,
        "theta": theta,
        "phi": phi,
        "n_unresolved": size * size if kind == "unresolved" else 0,
        "n_escaped": size * size if kind == "escaped" else 0,
    }


def test_compare_frames_and_unresolved_accounting():
    left = _solid_frame("escaped")
    right = _solid_frame("escaped")
    comparison = compare_frames(left, right)
    assert comparison["off_edge"] == 0
    assert comparison["class_mask_diffs"] == 0
    assert comparison["unresolved_a"] == 0
    assert comparison["pixel_rule_ok"] is True
    assert comparison["angular_ok"] is True
    right["rgb"] = right["rgb"].copy()
    right["rgb"][0, 0] = (1, 2, 3)
    changed = compare_frames(left, right)
    assert changed["off_edge"] + changed["on_edge"] == 1
    unresolved = _solid_frame("unresolved")
    captured = _solid_frame("captured")
    mismatch = compare_frames(unresolved, captured)
    assert mismatch["class_mask_diffs"] == 16
    assert mismatch["unresolved_a"] == 16
    assert mismatch["pixel_rule_ok"] is False
    empty = angular_error(_solid_frame("captured"), _solid_frame("captured"))
    assert empty["n"] == 0
    assert empty["max_rad"] is None


def test_calibration_rejects_matching_unresolved_frames():
    unresolved = _solid_frame("unresolved")
    comparison = compare_frames(unresolved, unresolved)
    assert comparison["class_mask_diffs"] == 0
    assert comparison["off_edge"] == 0
    assert comparison["unresolved_a"] == 16
    assert comparison["unresolved_b"] == 16
    assert comparison["angular"]["max_rad"] is None
    assert UNRESOLVED_ALLOWANCE == 0
    assert candidate_meets_rule(comparison) is False


def test_calibration_rejects_empty_escaped_population():
    captured = _solid_frame("captured")
    comparison = compare_frames(captured, captured)
    assert comparison["pixel_rule_ok"] is True
    assert comparison["unresolved_a"] == 0
    assert comparison["angular"]["n"] == 0
    assert comparison["angular"]["max_rad"] is None
    assert candidate_meets_rule(comparison) is False
    escaped = compare_frames(_solid_frame("escaped"), _solid_frame("escaped"))
    assert escaped["angular"]["n"] == 16
    assert candidate_meets_rule(escaped) is True


def test_tiny_matched_c0_frames_are_comparable():
    ks = render_configuration_frame(CONFIGS["C0"], 4, 1e-8, 1e-10, 1, "kerr-schild")
    bl = render_configuration_frame(CONFIGS["C0"], 4, 1e-8, 1e-10, 1, "boyer-lindquist")
    comparison = compare_frames(ks, bl)
    assert ks["n_escaped"] == 16
    assert bl["n_escaped"] == 16
    assert ks["n_unresolved"] == 0
    assert comparison["class_mask_diffs"] == 0
    assert comparison["angular"]["n"] == 16
    metrics = public_metrics(ks)
    assert "rgb" not in metrics
    assert metrics["seconds_per_escaped_core"] is not None
    captured = render_configuration_frame(CONFIGS["C3"], 4, 1e-8, 1e-10, 1, "kerr-schild")
    assert captured["n_escaped"] + captured["n_captured"] + captured["n_unresolved"] + captured["n_critical"] == 16
    if captured["n_escaped"] == 0:
        assert captured["seconds_per_escaped_core"] is None


def test_calibration_and_projection_on_tiny_c3():
    calibration = calibrate_cheap(
        size=4,
        workers=1,
        configs=("C3",),
        candidates=CHEAP_CANDIDATES[2:3],
    )
    assert calibration["rule"] == PIXEL_RULE
    assert calibration["reference"] == TIGHT
    assert calibration["candidates"]
    assert calibration["chosen"]["name"] == "mid"
    matched = matched_runs(size=4, workers=1, rtol=1e-8, atol=1e-10, configs=("C0", "C3"))
    matched["calibration_tight_core_seconds"] = calibration["tight_metrics"]["C3"]["core_seconds"]
    cheap = {"name": "bl-cheap", "rtol": 1e-8, "atol": 1e-10, "core_seconds": 0.01}
    projection = project_full_batch(
        matched, full_size=8, cheap=cheap, tight=TIGHT, workers=1,
    )
    assert projection["from_size"] == 4
    assert projection["pixel_scale"] == pytest.approx(4.0)
    assert projection["gate"]["ran_full_two_pass_1024"] is False
    assert projection["historical_m1"]["wall_hours"] == 10.27
    assert projection["projected_two_pass_core_seconds"] > 0.0


def test_m2_views_include_d10_d11_and_outward_companions():
    names = [view["name"] for view in OBSERVER_VIEWS]
    assert len(OBSERVER_VIEWS) == 17
    assert {"D10", "D11", "D5_outward", "D10_outward", "D11_outward"} <= set(names)
    assert {"D10", "D10_outward", "D11", "D11_outward"} <= set(OBSERVER_SAMPLE_NAMES)
    d10 = next(view for view in OBSERVER_VIEWS if view["name"] == "D10")
    assert d10["a"] == 0.9 and d10["r"] == 1.8 and d10["model"] == "zamo"
    d11 = next(view for view in OBSERVER_VIEWS if view["name"] == "D11_outward")
    assert d11["outward"] is True and d11["model"] == "infall"


def test_cpp_profile_uses_native_engine(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("backend='cpp' profile must not call the Python tracer")

    monkeypatch.setattr("simularity.ks.benchmark.trace_launch", boom)
    monkeypatch.setattr("simularity.ks.trace.trace_launch", boom)
    profile = profile_inner_loop(rtol=1e-8, atol=1e-10, repeats=1, backend="cpp")
    assert profile["backend"] == "cpp"
    assert profile["kind"] == "native-cpp20"
    assert profile["samples"]
    assert profile["batches"]
    assert "native C++20" in " ".join(profile["notes"])
    assert "SciPy DOP853" not in " ".join(profile["notes"])
    totals = profile["component_totals"]
    assert totals["trace_launch_seconds"] > 0.0
    assert totals["trace_batch_seconds"] > 0.0
    assert totals["hamiltonian_rhs_seconds"] > 0.0
    escaped = [sample for sample in profile["samples"] if sample["class"] == "escaped"]
    assert escaped
    for sample in escaped:
        assert sample["n_eval"] > 0
        assert sample["trace_launch_seconds"] > 0.0
        assert "cartesian_rhs_seconds" not in sample
    markdown = write_markdown({
        "backend": "cpp",
        "hardware": {
            "cpu_model": "test",
            "cpu_count": 1,
            "workers": 1,
            "git_revision": "abc",
            "master_commit": "def",
            "python": "3.11",
            "numpy": "1",
            "scipy": "1",
            "cache_state": "cold",
            "platform": "test",
        },
        "calibration": {
            "reference": {"rtol": 1e-10, "atol": 1e-12},
            "rule": PIXEL_RULE,
            "size": 4,
            "configs": ["C3"],
            "chosen": {"name": "mid", "rtol": 1e-10, "atol": 1e-12},
            "candidates": [],
        },
        "matched": {
            "size": 4,
            "rtol": 1e-8,
            "atol": 1e-10,
            "workers": 1,
            "configs": [],
        },
        "projection": {
            "projected_cheap_pass_core_seconds": 1.0,
            "projected_tight_pass_core_seconds": 1.0,
            "projected_two_pass_wall_seconds": 1.0,
            "projected_two_pass_wall_hours": 0.0,
            "workers": 1,
            "projected_two_pass_core_hours": 0.0,
            "wall_seconds_minus_historical_m1": 0.0,
            "gate": {"decision": "run-full-batch", "reason": "fast"},
            "assumptions": [],
        },
        "profile": profile,
        "m2": {
            "sample_names": ["D10"],
            "sample_size": 4,
            "projected_two_pass_wall_hours": 0.0,
            "projected_two_pass_core_hours": 0.0,
            "range_wall_hours": [0.0, 0.0],
            "range_core_hours": [0.0, 0.0],
            "assumptions": [],
            "cheap_sample": [],
            "tight_sample": [],
        },
        "handoff": {
            "optimization_worthwhile": False,
            "assessment": (
                "The projected native C++20 batch already finishes in a few minutes; "
                "#8 may still measure a speed-up, but it is not required to unblock a "
                "short production run."
            ),
            "validation": "native C++20 engine",
            "uncertainty": [],
            "commands": ["python3 -m simularity.ks.benchmark --backend cpp"],
        },
    })
    assert "## Inner-loop profile (native C++20)" in markdown
    assert "Native camera setup" in markdown
    assert "SciPy DOP853" not in markdown
    assert "Same-workload Cartesian RHS" not in markdown


def test_profile_and_m2_estimate_on_tiny_inputs():
    profile = profile_inner_loop(rtol=1e-8, atol=1e-10, repeats=1)
    assert profile["backend"] == "python"
    assert profile["kind"] == "python-reference"
    assert profile["samples"]
    assert "hamiltonian_rhs_seconds" in profile["component_totals"]
    assert "cProfile" in profile["cprofile"] or "function calls" in profile["cprofile"]
    escaped = [sample for sample in profile["samples"] if sample["class"] == "escaped"]
    assert escaped
    for sample in escaped:
        assert sample["cartesian_rhs_evals"] > 0
        assert sample["cartesian_n_eval"] == sample["cartesian_rhs_evals"]
        assert sample["n_eval"] == sample["cartesian_n_eval"] + sample["tail_n_eval"]
        assert sample["cartesian_rhs_seconds"] > 0.0
        assert sample["integrate_hamiltonian_seconds"] > 0.0
        assert sample["rhs_share_of_integrate"] == pytest.approx(
            sample["cartesian_rhs_seconds"] / sample["integrate_hamiltonian_seconds"]
        )
        assert sample["solver_overhead_seconds"] == pytest.approx(
            sample["integrate_hamiltonian_seconds"] - sample["cartesian_rhs_seconds"]
        )
        if sample["tail_n_eval"]:
            assert sample["tail_seconds"] is not None
            assert sample["tail_seconds"] > 0.0
    captured = [sample for sample in profile["samples"] if sample["class"] == "captured"]
    for sample in captured:
        assert sample["cartesian_rhs_evals"] == 0
        assert sample["integrate_hamiltonian_seconds"] is None
        assert sample["rhs_share_of_integrate"] is None


def test_renderer_trace_splits_cartesian_rhs_from_tail():
    camera = configuration_camera(CONFIGS["C0"])
    direction = local_direction(0, 0, 8, CONFIGS["C0"].fov)
    measured = measure_renderer_trace(
        camera, camera.launch(direction).p_cov, rtol=1e-8, atol=1e-10,
    )
    assert measured["class"] == "escaped"
    assert measured["cartesian_rhs_evals"] > 0
    assert measured["cartesian_n_eval"] == measured["cartesian_rhs_evals"]
    assert measured["tail_n_eval"] > 0
    assert measured["n_eval"] == measured["cartesian_n_eval"] + measured["tail_n_eval"]
    assert measured["rhs_share_of_integrate"] == pytest.approx(
        measured["cartesian_rhs_seconds"] / measured["cartesian_integrate_seconds"]
    )
    # The old profiler divided a standalone lam_max=50 integrate by the full
    # renderer n_eval. The share here uses only the Cartesian integration.
    assert measured["n_eval"] > measured["cartesian_rhs_evals"]
    estimate = estimate_observer_production(
        size=4,
        workers=1,
        cheap={"name": "bl-cheap", "rtol": 1e-8, "atol": 1e-10},
        tight=TIGHT,
        sample_names=("D10", "D10_outward"),
        full_size=8,
    )
    assert estimate["n_views"] == 17
    assert estimate["projected_two_pass_core_hours"] >= 0.0
    assert estimate["range_wall_hours"][0] <= estimate["range_wall_hours"][1]


def test_fast_cli_writes_reports_from_measured_payload(tmp_path):
    payload = run_benchmark(fast=True, workers=1)
    markdown = tmp_path / "m3_timing.md"
    json_path = tmp_path / "m3_timing.json"
    write_reports(payload, markdown, json_path)
    text = markdown.read_text(encoding="utf-8")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["hardware"]["workers"] == 1
    assert data["hardware"]["cache_state"]
    assert data["projection"]["gate"]["ran_full_two_pass_1024"] is False
    assert "≤" in text
    assert "Historical Boyer–Lindquist budget" in text
    assert "python3 -m simularity.ks.benchmark" in text
    assert payload["matched"]["configs"]
    written = write_markdown(payload)
    assert "Cartesian cheap calibration" in written
    # Numbers in the report come from the payload, not from placeholders.
    wall = payload["matched"]["configs"][0]["kerr_schild"]["wall_seconds"]
    assert f"{wall:.3f}" in text
    assert payload["backend"] == "python"
    assert payload["profile"]["backend"] == "python"
    assert "SciPy DOP853" in payload["handoff"]["assessment"] or (
        "few minutes" in payload["handoff"]["assessment"]
    )


def test_fast_cpp_benchmark_profiles_native_engine_and_labels_assessment():
    payload = run_benchmark(fast=True, workers=1, backend="cpp")
    assert payload["backend"] == "cpp"
    assert payload["profile"]["backend"] == "cpp"
    assert payload["profile"]["kind"] == "native-cpp20"
    assert payload["matched"]["configs"]
    assert payload["matched"]["configs"][0]["kerr_schild"]["n_eval"] > 0
    assessment = payload["handoff"]["assessment"]
    assert "SciPy DOP853" not in assessment
    if payload["handoff"]["optimization_worthwhile"]:
        assert "native C++20 Hamiltonian RHS and DOP853" in assessment
    else:
        assert "native C++20 batch" in assessment
    markdown = write_markdown(payload)
    assert "Cartesian backend: `cpp`" in markdown
    assert "## Inner-loop profile (native C++20)" in markdown
    assert "python3 -m simularity.ks.benchmark --backend cpp" in markdown
    assert "SciPy DOP853" not in markdown
    assert "Same-workload Cartesian RHS" not in markdown
