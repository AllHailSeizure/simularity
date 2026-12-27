"""Head-to-head timing of ``backend="cpp"`` against ``backend="python"``.

``python3 -m simularity.ks.native_benchmark`` calibrates the Cartesian cheap tolerance
on both backends, runs matched 128² C0–C9 frames, measures 1024² C0, samples
the nine #19 moving-observer views, and writes
a Markdown report and JSON data.

The historical timing baseline is preserved and
cross-referenced. Speedup figures come only from the same-machine runs in
this module.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from simularity.bl.geodesic.configs import CONFIG_ORDER, CONFIGS
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON
from simularity.ks.benchmark import (
    CALIBRATION_CONFIGS,
    CHEAP_CANDIDATES,
    OBSERVER_SAMPLE_NAMES,
    TIGHT,
    calibrate_cheap,
    compare_frames,
    core_hours,
    default_workers,
    estimate_observer_production,
    hardware_record,
    project_full_batch,
    public_metrics,
    rays_per_second,
    render_configuration_frame,
    speedup_factor,
)

ROOT = Path.cwd()
HISTORICAL_M3_JSON = ROOT / "reports" / "m3_timing.json"
HISTORICAL_M3_MD = ROOT / "reports" / "m3_timing.md"

# Fixed #35 cheap setting. Head-to-head speedup uses this tolerance on both
# backends so the comparison is not mixed with a recalibrated cheap rung.
FIXED_CHEAP = {"name": "mid", "rtol": 1e-10, "atol": 1e-12}


def fixed_cheap_passed(calibration: dict, cheap: dict | None = None) -> bool:
    """Return whether the fixed head-to-head cheap rung passed calibration."""
    target = FIXED_CHEAP if cheap is None else cheap
    for row in calibration.get("candidates") or []:
        if row.get("name") == target["name"]:
            return bool(row.get("passed"))
    return False


def load_historical_cartesian_timing(path: Path | None = None) -> dict | None:
    """Load the committed #35 timing JSON when it is present."""
    target = HISTORICAL_M3_JSON if path is None else path
    if not target.is_file():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def historical_cartesian_summary(payload: dict | None) -> dict:
    """Extract the #35 figures that the native benchmark report cross-references."""
    if payload is None:
        return {
            "available": False,
            "source_json": str(HISTORICAL_M3_JSON),
            "source_md": str(HISTORICAL_M3_MD),
        }
    hardware = payload.get("hardware") or {}
    projection = payload.get("projection") or {}
    m2 = payload.get("m2") or {}
    full = payload.get("full_config") or {}
    ks_full = full.get("kerr_schild") or {}
    matched = payload.get("matched") or {}
    c0 = None
    for row in matched.get("configs") or []:
        if row.get("name") == "C0":
            c0 = (row.get("kerr_schild") or {})
            break
    return {
        "available": True,
        "source_json": "reports/m3_timing.json",
        "source_md": "reports/m3_timing.md",
        "issue": payload.get("issue", 35),
        "hardware": {
            "cpu_model": hardware.get("cpu_model"),
            "cpu_count": hardware.get("cpu_count"),
            "workers": hardware.get("workers"),
            "python": hardware.get("python"),
            "platform": hardware.get("platform"),
            "git_revision": hardware.get("git_revision"),
        },
        "cheap": payload.get("cheap") or (payload.get("calibration") or {}).get("chosen"),
        "matched_c0_128": None
        if c0 is None
        else {
            "wall_seconds": c0.get("wall_seconds"),
            "core_hours": c0.get("core_hours"),
            "core_seconds": c0.get("core_seconds"),
        },
        "full_c0_1024": None
        if not ks_full
        else {
            "wall_seconds": ks_full.get("wall_seconds"),
            "core_hours": ks_full.get("core_hours"),
            "core_seconds": ks_full.get("core_seconds"),
        },
        "projection_two_pass_wall_hours": projection.get("projected_two_pass_wall_hours"),
        "projection_two_pass_core_hours": projection.get("projected_two_pass_core_hours"),
        "m2_two_pass_wall_hours": m2.get("projected_two_pass_wall_hours"),
        "m2_two_pass_core_hours": m2.get("projected_two_pass_core_hours"),
        "note": (
            "Historical #35 Python Cartesian baseline. Core-hours in that report "
            "summed band elapsed times. Same-machine Python remeasurements in this "
            "native run use process CPU time and are the speedup denominator."
        ),
    }


def _pair_metrics(python_frame: dict, cpp_frame: dict) -> dict:
    comparison = compare_frames(cpp_frame, python_frame)
    return {
        "python": public_metrics(python_frame),
        "cpp": public_metrics(cpp_frame),
        "comparison": comparison,
        "speedup_wall": speedup_factor(python_frame["wall_seconds"], cpp_frame["wall_seconds"]),
        "speedup_core": speedup_factor(python_frame["core_seconds"], cpp_frame["core_seconds"]),
        "python_rays_per_second": rays_per_second(python_frame["n_pixels"], python_frame["wall_seconds"]),
        "cpp_rays_per_second": rays_per_second(cpp_frame["n_pixels"], cpp_frame["wall_seconds"]),
    }


def matched_backend_runs(
    *,
    size: int,
    workers: int,
    rtol: float,
    atol: float,
    configs: tuple[str, ...] = CONFIG_ORDER,
) -> dict:
    rows = []
    for name in configs:
        cfg = CONFIGS[name]
        python_frame = render_configuration_frame(
            cfg, size, rtol, atol, workers, "kerr-schild", BACKEND_PYTHON
        )
        cpp_frame = render_configuration_frame(
            cfg, size, rtol, atol, workers, "kerr-schild", BACKEND_CPP
        )
        row = _pair_metrics(python_frame, cpp_frame)
        row["name"] = name
        rows.append(row)
    return {
        "size": size,
        "rtol": rtol,
        "atol": atol,
        "workers": workers,
        "configs": rows,
        "totals": _sum_pair_rows(rows),
    }


def _sum_pair_rows(rows: list[dict]) -> dict:
    python_wall = sum(row["python"]["wall_seconds"] for row in rows)
    cpp_wall = sum(row["cpp"]["wall_seconds"] for row in rows)
    python_core = sum(row["python"]["core_seconds"] for row in rows)
    cpp_core = sum(row["cpp"]["core_seconds"] for row in rows)
    python_pixels = sum(row["python"]["n_pixels"] for row in rows)
    cpp_pixels = sum(row["cpp"]["n_pixels"] for row in rows)
    return {
        "python_wall_seconds": python_wall,
        "cpp_wall_seconds": cpp_wall,
        "python_core_seconds": python_core,
        "cpp_core_seconds": cpp_core,
        "python_core_hours": core_hours(python_core),
        "cpp_core_hours": core_hours(cpp_core),
        "speedup_wall": speedup_factor(python_wall, cpp_wall),
        "speedup_core": speedup_factor(python_core, cpp_core),
        "python_rays_per_second": rays_per_second(python_pixels, python_wall),
        "cpp_rays_per_second": rays_per_second(cpp_pixels, cpp_wall),
        "n_configs": len(rows),
    }


def measure_full_config(
    *,
    name: str,
    size: int,
    workers: int,
    rtol: float,
    atol: float,
) -> dict:
    cfg = CONFIGS[name]
    python_frame = render_configuration_frame(
        cfg, size, rtol, atol, workers, "kerr-schild", BACKEND_PYTHON
    )
    cpp_frame = render_configuration_frame(
        cfg, size, rtol, atol, workers, "kerr-schild", BACKEND_CPP
    )
    row = _pair_metrics(python_frame, cpp_frame)
    row["name"] = name
    row["size"] = size
    return row


def sample_observer_backends(
    *,
    size: int,
    workers: int,
    cheap: dict,
    tight: dict,
    sample_names: tuple[str, ...] = OBSERVER_SAMPLE_NAMES,
    full_size: int = 1024,
) -> dict:
    python_est = estimate_observer_production(
        size=size,
        workers=workers,
        cheap=cheap,
        tight=tight,
        sample_names=sample_names,
        full_size=full_size,
        backend=BACKEND_PYTHON,
    )
    cpp_est = estimate_observer_production(
        size=size,
        workers=workers,
        cheap=cheap,
        tight=tight,
        sample_names=sample_names,
        full_size=full_size,
        backend=BACKEND_CPP,
    )
    comparisons = []
    for name in sample_names:
        view_cheap_py = next(row for row in python_est["cheap_sample"] if row["name"] == name)
        view_cheap_cpp = next(row for row in cpp_est["cheap_sample"] if row["name"] == name)
        comparisons.append({
            "name": name,
            "cheap_speedup_wall": speedup_factor(view_cheap_py["wall_seconds"], view_cheap_cpp["wall_seconds"]),
            "cheap_speedup_core": speedup_factor(view_cheap_py["core_seconds"], view_cheap_cpp["core_seconds"]),
        })
    python_sample_wall = sum(row["wall_seconds"] for row in python_est["cheap_sample"]) + sum(
        row["wall_seconds"] for row in python_est["tight_sample"]
    )
    cpp_sample_wall = sum(row["wall_seconds"] for row in cpp_est["cheap_sample"]) + sum(
        row["wall_seconds"] for row in cpp_est["tight_sample"]
    )
    python_sample_core = sum(row["core_seconds"] for row in python_est["cheap_sample"]) + sum(
        row["core_seconds"] for row in python_est["tight_sample"]
    )
    cpp_sample_core = sum(row["core_seconds"] for row in cpp_est["cheap_sample"]) + sum(
        row["core_seconds"] for row in cpp_est["tight_sample"]
    )
    return {
        "python": python_est,
        "cpp": cpp_est,
        "comparisons": comparisons,
        "sample_speedup_wall": speedup_factor(python_sample_wall, cpp_sample_wall),
        "sample_speedup_core": speedup_factor(python_sample_core, cpp_sample_core),
        "python_sample_wall_seconds": python_sample_wall,
        "cpp_sample_wall_seconds": cpp_sample_wall,
        "python_sample_core_seconds": python_sample_core,
        "cpp_sample_core_seconds": cpp_sample_core,
    }


def _matched_as_projection_input(matched: dict, backend_key: str, tight_core: float, tight_wall: float) -> dict:
    """Adapt a head-to-head matched table to ``project_full_batch``."""
    configs = []
    for row in matched["configs"]:
        metrics = row[backend_key]
        configs.append({
            "name": row["name"],
            "kerr_schild": metrics,
            "boyer_lindquist": metrics,
            "comparison": row["comparison"],
        })
    return {
        "size": matched["size"],
        "rtol": matched["rtol"],
        "atol": matched["atol"],
        "workers": matched["workers"],
        "configs": configs,
        "calibration_tight_core_seconds": tight_core,
        "calibration_tight_wall_seconds": tight_wall,
    }


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _calibration_markdown(title: str, calibration: dict) -> list[str]:
    lines = [
        f"### {title}",
        "",
        f"Reference: Cartesian tight `rtol={calibration['reference']['rtol']}`, `atol={calibration['reference']['atol']}`.",
        f"Rule: {calibration['rule']}.",
        f"Calibration resolution: {calibration['size']}² on {', '.join(calibration['configs'])}.",
        "",
    ]
    chosen = calibration["chosen"]
    if chosen is None:
        lines.append("No cheap candidate met the pixel rule.")
    else:
        lines.append(
            f"Chosen cheap tolerance: `{chosen['name']}` "
            f"`rtol={chosen['rtol']}`, `atol={chosen['atol']}`."
        )
    lines.extend(["", "| Candidate | rtol | atol | Pass | Wall (s) |", "|---|---:|---:|---|---:|"])
    for row in calibration["candidates"]:
        lines.append(
            f"| {row['name']} | {row['rtol']:.0e} | {row['atol']:.0e} | "
            f"{'yes' if row['passed'] else 'no'} | {row['wall_seconds']:.3f} |"
        )
        for name, comparison in row["comparisons"].items():
            vs = comparison["vs_tight"]
            ang = vs["angular"]["max_rad"]
            lines.append(
                f"| ↳ {name} vs tight | | | off={vs['off_edge']} on={vs['on_edge']}/{vs['n_edge']} "
                f"class={vs['class_mask_diffs']} unresolved={vs['unresolved_a']}/{vs['unresolved_b']} "
                f"max ang={_fmt(ang, 3)} | |"
            )
    lines.append("")
    return lines


def write_markdown(payload: dict) -> str:
    hw = payload["hardware"]
    compiler = (hw.get("compiler") or {}).get("version") or "n/a"
    historical = payload["historical_m3"]
    lines = [
        "# Native C++20 head-to-head benchmark",
        "",
        "Matched same-machine measurements of `backend=\"cpp\"` against `backend=\"python\"`. "
        "The historical #35 Python baseline is cross-referenced and is not overwritten.",
        "",
        "## Hardware and software",
        "",
        f"- CPU: {hw['cpu_model']}",
        f"- Logical cores: {hw.get('logical_cores', hw['cpu_count'])}",
        f"- Physical cores: {hw.get('physical_cores', hw['cpu_count'])}",
        f"- Workers: {hw['workers']}",
        f"- OS: {hw.get('os', '')} {hw.get('os_release', '')}".rstrip(),
        f"- Platform: {hw['platform']}",
        f"- Compiler: {compiler}",
        f"- Python: {hw['python']}",
        f"- NumPy: {hw['numpy']}",
        f"- SciPy: {hw['scipy']}",
        f"- Git revision: `{hw['git_revision']}`",
        f"- Master commit: `{hw.get('master_commit')}`",
        f"- Cache state: {hw['cache_state']}",
        "- Core-hours: process CPU time. Python pools add parent process time to worker process time. "
        "The C++ path uses parent process time, which already includes native worker threads.",
        "",
        "## Historical #35 baseline",
        "",
    ]
    if not historical.get("available"):
        lines.append("The committed #35 timing JSON was not found.")
    else:
        hist_hw = historical["hardware"]
        lines.extend([
            f"- Source: `{historical['source_md']}` and `{historical['source_json']}`",
            f"- CPU: {hist_hw.get('cpu_model')}, cores {hist_hw.get('cpu_count')}, workers {hist_hw.get('workers')}",
            f"- Platform: {hist_hw.get('platform')}",
            f"- Git revision: `{hist_hw.get('git_revision')}`",
            f"- Chosen cheap: `{((historical.get('cheap') or {}).get('name'))}` "
            f"`rtol={(historical.get('cheap') or {}).get('rtol')}`, "
            f"`atol={(historical.get('cheap') or {}).get('atol')}`",
        ])
        if historical.get("matched_c0_128"):
            row = historical["matched_c0_128"]
            lines.append(
                f"- Historical 128² C0 KS: wall {row['wall_seconds']:.3f} s, "
                f"core-hours {row['core_hours']:.5f}"
            )
        if historical.get("full_c0_1024"):
            row = historical["full_c0_1024"]
            lines.append(
                f"- Historical 1024² C0 KS: wall {row['wall_seconds']:.3f} s, "
                f"core-hours {row['core_hours']:.5f}"
            )
        lines.append(
            f"- Historical projected 1024² two-pass C0–C9: "
            f"{_fmt(historical.get('projection_two_pass_wall_hours'), 4)} h wall, "
            f"{_fmt(historical.get('projection_two_pass_core_hours'), 4)} core-hours"
        )
        lines.append(
            f"- Historical projected 17-view #19 two-pass 1024²: "
            f"{_fmt(historical.get('m2_two_pass_wall_hours'), 4)} h wall, "
            f"{_fmt(historical.get('m2_two_pass_core_hours'), 4)} core-hours"
        )
        lines.append(f"- {historical['note']}")
    lines.extend(["", "## Cheap tolerance verification", ""])
    lines.extend(_calibration_markdown('backend="python"', payload["calibration"]["python"]))
    lines.extend(_calibration_markdown('backend="cpp"', payload["calibration"]["cpp"]))
    cheap = payload["cheap"]
    lines.extend([
        "## Fixed-tolerance matched runs",
        "",
        f"Both backends used the #35 cheap setting `{cheap['name']}` "
        f"`rtol={cheap['rtol']}`, `atol={cheap['atol']}` on the same cameras, "
        f"worker count and cache state.",
        "",
        f"Resolution {payload['matched']['size']}² on "
        f"{', '.join(row['name'] for row in payload['matched']['configs'])}.",
        "",
        "| Config | Backend | Wall (s) | Core-hours | rays/s | Escaped | Captured | Unresolved |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in payload["matched"]["configs"]:
        for backend in ("python", "cpp"):
            metrics = row[backend]
            lines.append(
                f"| {row['name']} | {backend} | {metrics['wall_seconds']:.3f} | "
                f"{metrics['core_hours']:.5f} | {_fmt(metrics.get('rays_per_second'), 5)} | "
                f"{metrics['n_escaped']} | {metrics['n_captured']} | {metrics['n_unresolved']} |"
            )
        cmp_ = row["comparison"]
        ang = cmp_["angular"]["max_rad"]
        lines.append(
            f"| {row['name']} | compare | wall speedup {_fmt(row['speedup_wall'], 4)}×, "
            f"core speedup {_fmt(row['speedup_core'], 4)}× | | | "
            f"off={cmp_['off_edge']} on={cmp_['on_edge']}/{cmp_['n_edge']} "
            f"class={cmp_['class_mask_diffs']} max ang={_fmt(ang, 3)} | | |"
        )
    totals = payload["matched"]["totals"]
    lines.extend([
        "",
        f"- {payload['matched']['size']}² matched Python wall {totals['python_wall_seconds']:.3f} s, "
        f"{totals['python_core_hours']:.5f} core-hours, "
        f"{_fmt(totals['python_rays_per_second'], 5)} rays/s",
        f"- {payload['matched']['size']}² matched C++ wall {totals['cpp_wall_seconds']:.3f} s, "
        f"{totals['cpp_core_hours']:.5f} core-hours, "
        f"{_fmt(totals['cpp_rays_per_second'], 5)} rays/s",
        f"- Measured {payload['matched']['size']}² matched speedup: {_fmt(totals['speedup_wall'], 4)}× wall, "
        f"{_fmt(totals['speedup_core'], 4)}× core-hours",
        "",
    ])
    if payload.get("full_config"):
        full = payload["full_config"]
        lines.extend([
            f"## Measured {full['size']}² {full['name']}",
            "",
        ])
        for backend in ("python", "cpp"):
            metrics = full[backend]
            lines.append(
                f"- {backend}: wall {metrics['wall_seconds']:.3f} s, "
                f"core-hours {metrics['core_hours']:.5f}, "
                f"rays/s {_fmt(metrics.get('rays_per_second'), 5)}, "
                f"escaped {metrics['n_escaped']}, captured {metrics['n_captured']}, "
                f"unresolved {metrics['n_unresolved']}, nfev {metrics['n_eval']}"
            )
        cmp_ = full["comparison"]
        lines.append(
            f"- Comparison: off-edge {cmp_['off_edge']}, on-edge {cmp_['on_edge']}/{cmp_['n_edge']}, "
            f"class-mask diffs {cmp_['class_mask_diffs']}, unresolved cpp/python "
            f"{cmp_['unresolved_a']}/{cmp_['unresolved_b']}, "
            f"max angular error {_fmt(cmp_['angular']['max_rad'], 3)} rad"
        )
        lines.append(
            f"- Measured {full['size']}² {full['name']} speedup: "
            f"{_fmt(full['speedup_wall'], 4)}× wall, {_fmt(full['speedup_core'], 4)}× core-hours"
        )
        lines.append("")
    m2 = payload["m2"]
    lines.extend([
        "## #19 moving-observer sample",
        "",
        f"Sampled views: {', '.join(m2['python']['sample_names'])} at {m2['python']['sample_size']}².",
        f"Sample cheap+tight speedup: {_fmt(m2['sample_speedup_wall'], 4)}× wall, "
        f"{_fmt(m2['sample_speedup_core'], 4)}× core-hours.",
        "",
        "| View | Pass | Python wall (s) | C++ wall (s) | Python core-hours | C++ core-hours | Wall speedup |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for pass_name, key in (("cheap", "cheap_sample"), ("tight", "tight_sample")):
        python_rows = {row["name"]: row for row in m2["python"][key]}
        cpp_rows = {row["name"]: row for row in m2["cpp"][key]}
        for name in m2["python"]["sample_names"]:
            py_row = python_rows[name]
            cpp_row = cpp_rows[name]
            lines.append(
                f"| {name} | {pass_name} | {py_row['wall_seconds']:.3f} | {cpp_row['wall_seconds']:.3f} | "
                f"{py_row['core_hours']:.5f} | {cpp_row['core_hours']:.5f} | "
                f"{_fmt(speedup_factor(py_row['wall_seconds'], cpp_row['wall_seconds']), 4)} |"
            )
    py_proj = payload["projection"]["python"]
    cpp_proj = payload["projection"]["cpp"]
    lines.extend([
        "",
        "## Updated 1024² Boyer–Lindquist comparison projection",
        "",
        "Full two-pass 1024² C0–C9 was not run. Wall time is projected from observed wall time; "
        "core-hours are projected from observed process CPU time.",
        "",
        f"- Python projected two-pass: {py_proj['projected_two_pass_wall_seconds']:.1f} s wall "
        f"({py_proj['projected_two_pass_wall_hours']:.2f} h) on {py_proj['workers']} workers, "
        f"{py_proj['projected_two_pass_core_hours']:.2f} core-hours",
        f"- C++ projected two-pass: {cpp_proj['projected_two_pass_wall_seconds']:.1f} s wall "
        f"({cpp_proj['projected_two_pass_wall_hours']:.2f} h) on {cpp_proj['workers']} workers, "
        f"{cpp_proj['projected_two_pass_core_hours']:.2f} core-hours",
        f"- Projected speedup: "
        f"{_fmt(speedup_factor(py_proj['projected_two_pass_wall_seconds'], cpp_proj['projected_two_pass_wall_seconds']), 4)}× wall, "
        f"{_fmt(speedup_factor(py_proj['projected_two_pass_core_hours'], cpp_proj['projected_two_pass_core_hours']), 4)}× core-hours",
        "",
        "Assumptions:",
    ])
    for item in cpp_proj["assumptions"]:
        lines.append(f"- {item}")
    lines.extend([
        "",
        "## Updated #19 production projection",
        "",
        f"- Python projected 17-view two-pass 1024²: {m2['python']['projected_two_pass_wall_hours']:.2f} h wall, "
        f"{m2['python']['projected_two_pass_core_hours']:.2f} core-hours",
        f"- C++ projected 17-view two-pass 1024²: {m2['cpp']['projected_two_pass_wall_hours']:.2f} h wall, "
        f"{m2['cpp']['projected_two_pass_core_hours']:.2f} core-hours",
        f"- Projected #19 speedup: "
        f"{_fmt(speedup_factor(m2['python']['projected_two_pass_wall_hours'], m2['cpp']['projected_two_pass_wall_hours']), 4)}× wall, "
        f"{_fmt(speedup_factor(m2['python']['projected_two_pass_core_hours'], m2['cpp']['projected_two_pass_core_hours']), 4)}× core-hours",
        f"- Python range: {m2['python']['range_wall_hours'][0]:.2f}–{m2['python']['range_wall_hours'][1]:.2f} wall-hours, "
        f"{m2['python']['range_core_hours'][0]:.2f}–{m2['python']['range_core_hours'][1]:.2f} core-hours",
        f"- C++ range: {m2['cpp']['range_wall_hours'][0]:.2f}–{m2['cpp']['range_wall_hours'][1]:.2f} wall-hours, "
        f"{m2['cpp']['range_core_hours'][0]:.2f}–{m2['cpp']['range_core_hours'][1]:.2f} core-hours",
        "",
        "Assumptions:",
    ])
    for item in m2["cpp"]["assumptions"]:
        lines.append(f"- {item}")
    lines.extend([
        "",
        "## Summary",
        "",
        f"- Same-machine {payload['matched']['size']}² matched speedup: {_fmt(totals['speedup_wall'], 4)}× wall, "
        f"{_fmt(totals['speedup_core'], 4)}× core-hours",
    ])
    if payload.get("full_config"):
        full = payload["full_config"]
        lines.append(
            f"- Same-machine {full['size']}² {full['name']} speedup: "
            f"{_fmt(full['speedup_wall'], 4)}× wall, {_fmt(full['speedup_core'], 4)}× core-hours"
        )
    lines.extend([
        f"- Same-machine #19 sample speedup: {_fmt(m2['sample_speedup_wall'], 4)}× wall, "
        f"{_fmt(m2['sample_speedup_core'], 4)}× core-hours",
        "- Every speedup above is a ratio of measured timings from this run.",
        "",
        "Reproducible commands:",
        "",
        "    python3 -m simularity.ks.native_benchmark",
        "    python3 -m simularity.ks.native_benchmark --fast",
        "    python3 -m pytest tests/test_m4_native_benchmark.py",
        "",
    ])
    return "\n".join(lines)


def run_native_benchmark(
    *,
    fast: bool = False,
    workers: int | None = None,
    match_size: int | None = None,
    calibration_size: int | None = None,
    full_size: int = 1024,
    full_config: str = "C0",
    observer_size: int | None = None,
    skip_1024: bool = False,
    historical_path: Path | None = None,
) -> dict:
    workers = default_workers(workers)
    cache_state = (
        "cold process start; no field-archive resume; frames rendered in memory only"
    )
    hardware = hardware_record(workers, cache_state)
    if fast:
        match_size = 8 if match_size is None else match_size
        calibration_size = 8 if calibration_size is None else calibration_size
        observer_size = 8 if observer_size is None else observer_size
        configs = ("C0", "C3")
        calibration_configs = ("C3",)
        candidates = CHEAP_CANDIDATES[2:3]
        sample_names = ("D10", "D10_outward")
        skip_1024 = True
    else:
        match_size = 128 if match_size is None else match_size
        calibration_size = 64 if calibration_size is None else calibration_size
        observer_size = 32 if observer_size is None else observer_size
        configs = CONFIG_ORDER
        calibration_configs = CALIBRATION_CONFIGS
        candidates = CHEAP_CANDIDATES
        sample_names = OBSERVER_SAMPLE_NAMES

    print("calibrating cheap tolerance on backend=python", file=sys.stderr, flush=True)
    python_calibration = calibrate_cheap(
        size=calibration_size,
        workers=workers,
        configs=calibration_configs,
        candidates=candidates,
        backend=BACKEND_PYTHON,
    )
    print("calibrating cheap tolerance on backend=cpp", file=sys.stderr, flush=True)
    cpp_calibration = calibrate_cheap(
        size=calibration_size,
        workers=workers,
        configs=calibration_configs,
        candidates=candidates,
        backend=BACKEND_CPP,
    )
    cheap = dict(FIXED_CHEAP)
    python_tight_core = sum(
        python_calibration["tight_metrics"][name]["core_seconds"] for name in calibration_configs
    )
    python_tight_wall = sum(
        python_calibration["tight_metrics"][name]["wall_seconds"] for name in calibration_configs
    )
    cpp_tight_core = sum(
        cpp_calibration["tight_metrics"][name]["core_seconds"] for name in calibration_configs
    )
    cpp_tight_wall = sum(
        cpp_calibration["tight_metrics"][name]["wall_seconds"] for name in calibration_configs
    )
    python_cheap_row = next(
        (row for row in python_calibration["candidates"] if row["name"] == cheap["name"]),
        None,
    )
    cpp_cheap_row = next(
        (row for row in cpp_calibration["candidates"] if row["name"] == cheap["name"]),
        None,
    )
    python_cheap = cheap | {
        "core_seconds": None if python_cheap_row is None else python_cheap_row["core_seconds"],
        "wall_seconds": None if python_cheap_row is None else python_cheap_row["wall_seconds"],
    }
    cpp_cheap = cheap | {
        "core_seconds": None if cpp_cheap_row is None else cpp_cheap_row["core_seconds"],
        "wall_seconds": None if cpp_cheap_row is None else cpp_cheap_row["wall_seconds"],
    }

    print(
        f"running matched {match_size}² frames on both backends",
        file=sys.stderr,
        flush=True,
    )
    matched = matched_backend_runs(
        size=match_size,
        workers=workers,
        rtol=cheap["rtol"],
        atol=cheap["atol"],
        configs=configs,
    )

    measured_full = None
    if not skip_1024:
        print(f"rendering measured {full_size}² {full_config} on both backends", file=sys.stderr, flush=True)
        measured_full = measure_full_config(
            name=full_config,
            size=full_size,
            workers=workers,
            rtol=cheap["rtol"],
            atol=cheap["atol"],
        )

    python_projection = project_full_batch(
        _matched_as_projection_input(matched, "python", python_tight_core, python_tight_wall),
        full_size=full_size,
        measured_full=None
        if measured_full is None
        else {
            "name": measured_full["name"],
            "size": measured_full["size"],
            "kerr_schild": measured_full["python"],
            "boyer_lindquist": measured_full["python"],
            "comparison": measured_full["comparison"],
        },
        cheap=python_cheap,
        tight=TIGHT,
        workers=workers,
    )
    cpp_projection = project_full_batch(
        _matched_as_projection_input(matched, "cpp", cpp_tight_core, cpp_tight_wall),
        full_size=full_size,
        measured_full=None
        if measured_full is None
        else {
            "name": measured_full["name"],
            "size": measured_full["size"],
            "kerr_schild": measured_full["cpp"],
            "boyer_lindquist": measured_full["cpp"],
            "comparison": measured_full["comparison"],
        },
        cheap=cpp_cheap,
        tight=TIGHT,
        workers=workers,
    )
    print("sampling #19 moving-observer views on both backends", file=sys.stderr, flush=True)
    m2 = sample_observer_backends(
        size=observer_size,
        workers=workers,
        cheap=cheap,
        tight=TIGHT,
        sample_names=sample_names,
        full_size=full_size,
    )
    historical = historical_cartesian_summary(load_historical_cartesian_timing(historical_path))
    return {
        "issue": 44,
        "hardware": hardware,
        "historical_m3": historical,
        "calibration": {"python": python_calibration, "cpp": cpp_calibration},
        "cheap": cheap,
        "tight": TIGHT,
        "matched": matched,
        "full_config": measured_full,
        "projection": {"python": python_projection, "cpp": cpp_projection},
        "m2": m2,
        "commands": [
            "python3 -m simularity.ks.native_benchmark",
            "python3 -m simularity.ks.native_benchmark --fast",
            "python3 -m pytest tests/test_m4_native_benchmark.py",
        ],
    }


def write_reports(payload: dict, markdown: Path, json_path: Path) -> None:
    markdown.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(write_markdown(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="tiny grids for CI-sized smoke runs")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--match-size", type=int, default=None)
    parser.add_argument("--calibration-size", type=int, default=None)
    parser.add_argument("--observer-size", type=int, default=None)
    parser.add_argument("--full-size", type=int, default=1024)
    parser.add_argument("--full-config", default="C0")
    parser.add_argument("--skip-1024", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "m4_native_benchmark.md")
    parser.add_argument("--json", type=Path, default=ROOT / "reports" / "m4_native_benchmark.json")
    args = parser.parse_args(argv)
    payload = run_native_benchmark(
        fast=args.fast,
        workers=args.workers,
        match_size=args.match_size,
        calibration_size=args.calibration_size,
        full_size=args.full_size,
        full_config=args.full_config,
        observer_size=args.observer_size,
        skip_1024=args.skip_1024,
    )
    write_reports(payload, args.output, args.json)
    print(write_markdown(payload), end="")
    python_ok = fixed_cheap_passed(payload["calibration"]["python"], payload["cheap"])
    cpp_ok = fixed_cheap_passed(payload["calibration"]["cpp"], payload["cheap"])
    return 0 if python_ok and cpp_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
