"""Moving-observer production renders.

``python3 -m simularity.bl.observer.production`` runs the frozen 17-view table with
``backend="cpp"``: a 512² cheap-versus-tight validation pass, a 1024²
publication pass, and the #18 analytic moving-observer checks. Full-precision
float64 archives stay in the render output directory locally and are not required in Git.

Regenerate the float64 fields after ``pip install simularity``::

    python3 -m simularity.bl.observer.production --fields-only --size 1024 --pass cheap

From an installed wheel this writes ``renders/``, ``reports/`` and ``logs/``
in the current directory. ``--output-dir`` selects another writable directory.
A Git checkout of this repository still defaults to the repository root.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image

from simularity.bl.geodesic.render_identity import cache_provenance, repository_root, source_commit
from simularity.bl.geodesic.settings import V3_ANGLE, V5_ANGLE
from simularity.bl.observer.configs import (
    CHARGE,
    CHEAP,
    OBSERVER_FOV,
    PHI_O,
    TIGHT,
    VIEW_ORDER,
    configuration_record,
    view_by_name,
)
from simularity.bl.observer.critical import aberrate, shell
from simularity.bl.observer.observer import Event, Observer
from simularity.bl.observer.validate import validate as _validate_observer
from simularity.ks.backend import BACKEND_CPP, default_workers
from simularity.ks.camera import CartesianObserver
from simularity.ks.render import FIELDS, export


def package_location() -> Path:
    """Checkout root or directory containing the installed package."""
    return repository_root()


def default_output_root() -> Path:
    """Where generated renders, reports and logs are written.

    A checkout of this repository keeps the historical layout under the
    repository root. An installed wheel has no checkout there, so output goes
    to the current working directory instead of ``site-packages``.
    """
    location = package_location()
    if source_commit(location) is not None:
        return location
    return Path.cwd().resolve()


def resolve_output_root(root: Path | None = None) -> Path:
    if root is None:
        return default_output_root()
    return Path(root).expanduser().resolve()


def _renders_dir(root: Path) -> Path:
    return root / "renders" / "m2"


def _reports_dir(root: Path) -> Path:
    return root / "reports"


def _logs_dir(root: Path) -> Path:
    return root / "logs"


NEAR_EDGE_DEG = 0.1
ORDINARY_SKY_LIMIT = V3_ANGLE
SKY_LIMIT = V5_ANGLE
PASSES = {"cheap": CHEAP, "tight": TIGHT}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def camera_for(view: dict) -> tuple[CartesianObserver, Observer]:
    """Cartesian production camera and the matching Boyer–Lindquist observer."""
    event = Event(view["M"], view["a"], view["r"], view["theta"], PHI_O, CHARGE)
    model = view["model"]
    if view["M"] == 0.0 and model == "static":
        model = "zamo"
    beta = view["beta"]
    bl = Observer(event, model, beta)
    camera = CartesianObserver.from_bl(event, model, beta)
    return camera, bl


def frame_directory(size: int, name: str, rung: str, root: Path | None = None) -> Path:
    """Archive directory for one view. ``root`` defaults to a writable output root."""
    return _renders_dir(resolve_output_root(root)) / f"{size}" / f"{name}_{rung}"


def publication_stem(name: str, rung: str = "cheap", root: Path | None = None) -> Path:
    return _renders_dir(resolve_output_root(root)) / "1024" / f"{name}_{rung}"


def _counts(classes: np.ndarray) -> dict[str, int]:
    return {
        kind: int(np.sum(classes == kind))
        for kind in ("escaped", "captured", "critical", "unresolved")
    }


def _edge_clipping(classes: np.ndarray) -> dict[str, bool | int]:
    border = np.concatenate(
        [classes[0, :], classes[-1, :], classes[1:-1, 0], classes[1:-1, -1]]
    )
    captured_edge = int(np.sum(border == "captured"))
    escaped_edge = int(np.sum(border == "escaped"))
    return {
        "captured_edge_pixels": captured_edge,
        "escaped_edge_pixels": escaped_edge,
        "shadow_intersects_border": captured_edge > 0 and escaped_edge > 0,
        "fully_captured": int(np.sum(classes == "captured")) == classes.size,
        "fully_escaped": int(np.sum(classes == "escaped")) == classes.size,
    }


def _observer_beta(bl: Observer) -> list[float]:
    return [float(component) for component in bl.beta]


def render_view(
    view: dict,
    size: int,
    rung: str,
    *,
    workers: int,
    resume: bool = True,
    root: Path | None = None,
) -> dict:
    """Export one view and return arrays plus timing."""
    output_root = resolve_output_root(root)
    tolerances = PASSES[rung]
    camera, bl = camera_for(view)
    folder = frame_directory(size, view["name"], rung, output_root)
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    data = export(
        folder,
        camera,
        size,
        OBSERVER_FOV,
        outward=bool(view["outward"]),
        rtol=tolerances["rtol"],
        atol=tolerances["atol"],
        resume=resume,
        backend=BACKEND_CPP,
        workers=workers,
    )
    wall = time.perf_counter() - wall_started
    core = time.process_time() - cpu_started
    classes = data["ray_class"]
    counts = _counts(classes)
    record = {
        "name": view["name"],
        "pass": rung,
        "size": size,
        "rtol": tolerances["rtol"],
        "atol": tolerances["atol"],
        "backend": BACKEND_CPP,
        "workers": workers,
        "wall_seconds": wall,
        "core_seconds": core,
        "core_hours": core / 3600.0,
        "counts": counts,
        "beta": _observer_beta(bl),
        "clipping": _edge_clipping(classes),
        "directory": _relative_to_output(folder, output_root),
        "g_range": _finite_range(data["g"]),
    }
    if size == 1024:
        _write_publication_pngs(view["name"], rung, data, output_root)
    return {"metrics": record, "data": data, "camera": camera, "observer": bl}


def _relative_to_output(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _finite_range(values: np.ndarray) -> list[float] | None:
    mask = np.isfinite(values)
    if not mask.any():
        return None
    return [float(values[mask].min()), float(values[mask].max())]


def _write_publication_pngs(name: str, rung: str, data: dict, root: Path) -> None:
    """Copy the 1024² diagnostic images to stable publication filenames."""
    dest = _renders_dir(root) / "1024"
    dest.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data["rgb"]).save(dest / f"{name}_{rung}.png")
    for field in ("g", "g4", "temperature_ratio"):
        source = frame_directory(1024, name, rung, root) / f"{field}.png"
        if source.exists():
            Image.open(source).save(dest / f"{name}_{rung}_{field}.png")


def _pixel_directions(size: int, outward: bool) -> np.ndarray:
    """Unit camera directions for every pixel, matching ``simularity.ks.render``."""
    half = math.tan(0.5 * OBSERVER_FOV)
    index = np.arange(size)
    x = half * (2 * index + 1 - size) / size
    y = half * (size - 2 * index - 1) / size
    xx, yy = np.meshgrid(x, y)
    sign = 1.0 if outward else -1.0
    directions = np.stack((np.full_like(xx, sign), -yy, -sign * xx), axis=-1)
    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    return (directions / norms).reshape(size * size, 3)


def _near_critical_mask(size: int, outward: bool, curve: np.ndarray, degrees: float = NEAR_EDGE_DEG) -> np.ndarray:
    """True where a pixel lies within ``degrees`` of the critical curve.

    Matches ``simularity.bl.observer.critical.clear``: chord gap must be at least
    ``2 sin(θ/2)`` plus one sample interval of padding.
    """
    directions = _pixel_directions(size, outward)
    spacing = float(np.linalg.norm(curve - np.roll(curve, 1, axis=0), axis=1).max())
    threshold = 2.0 * np.sin(np.deg2rad(degrees) / 2.0) + spacing
    near = np.empty(directions.shape[0], dtype=bool)
    chunk = 2048
    for start in range(0, directions.shape[0], chunk):
        stop = min(start + chunk, directions.shape[0])
        delta = directions[start:stop, None, :] - curve[None, :, :]
        gap = np.linalg.norm(delta, axis=2).min(axis=1)
        near[start:stop] = gap < threshold
    return near.reshape(size, size)


def _sky_angles(cheap: dict, tight: dict, mask: np.ndarray) -> np.ndarray:
    theta1 = cheap["theta"][mask]
    phi1 = cheap["phi"][mask]
    theta2 = tight["theta"][mask]
    phi2 = tight["phi"][mask]
    dth = theta2 - theta1
    dph = phi2 - phi1
    sin_dth = np.sin(0.5 * dth)
    sin_dph = np.sin(0.5 * dph)
    h = sin_dth * sin_dth + np.sin(theta1) * np.sin(theta2) * sin_dph * sin_dph
    h = np.clip(h, 0.0, 1.0)
    return 2.0 * np.arcsin(np.sqrt(h))


def _critical_curve(view: dict, bl: Observer):
    if view["M"] <= 0.0:
        return None
    zamo = Observer(bl.event, "zamo")
    curve = shell(zamo)
    if bl.model != "zamo" or np.any(bl.beta):
        curve, _ = aberrate(curve, bl.beta)
    return curve


def compare_passes(view: dict, cheap: dict, tight: dict, bl: Observer) -> dict:
    """Cheap-versus-tight integrator convergence for one view.

    Frequency agreement is a plumbing check: both passes use ``g = 1 / p.E``
    with the same launch energy. Sky angles on escaped rays carry the
    integrator comparison, after a ≥ 0.1° exclusion from the critical curve.
    """
    cheap_class = cheap["ray_class"]
    tight_class = tight["ray_class"]
    size = cheap_class.shape[0]
    class_mismatch = cheap_class != tight_class
    both_escaped = (cheap_class == "escaped") & (tight_class == "escaped")
    curve = _critical_curve(view, bl)
    near_critical = np.zeros(cheap_class.shape, dtype=bool)
    if curve is not None:
        near_critical = _near_critical_mask(size, bool(view["outward"]), curve)
    compared = both_escaped & ~near_critical
    n_both_escaped = int(np.sum(both_escaped))
    n_excluded = int(np.sum(both_escaped & near_critical))
    n_compared = int(np.sum(compared))
    max_angle = 0.0
    n_over_ordinary = 0
    n_over_shadow = 0
    if n_compared:
        angles = _sky_angles(cheap, tight, compared)
        max_angle = float(angles.max())
        n_over_ordinary = int(np.sum(angles > ORDINARY_SKY_LIMIT))
        n_over_shadow = int(np.sum(angles > SKY_LIMIT))
    g_rel = 0.0
    if n_both_escaped:
        g_cheap = cheap["g"][both_escaped]
        g_tight = tight["g"][both_escaped]
        g_rel = float(np.max(np.abs(g_cheap / g_tight - 1.0)))
    unresolved_cheap = int(np.sum(cheap_class == "unresolved"))
    unresolved_tight = int(np.sum(tight_class == "unresolved"))
    passed = (
        int(np.sum(class_mismatch)) == 0
        and unresolved_cheap == 0
        and unresolved_tight == 0
        and n_over_shadow == 0
        and (n_compared == 0 or max_angle <= SKY_LIMIT)
    )
    # A fully captured frame has an empty escaped population; that is allowed.
    if n_both_escaped == 0:
        passed = (
            int(np.sum(class_mismatch)) == 0
            and unresolved_cheap == 0
            and unresolved_tight == 0
        )
    return {
        "name": view["name"],
        "size": size,
        "class_disagreements": int(np.sum(class_mismatch)),
        "unresolved_cheap": unresolved_cheap,
        "unresolved_tight": unresolved_tight,
        "escaped_intersection": n_both_escaped,
        "excluded_near_critical": n_excluded,
        "compared_after_exclusion": n_compared,
        "near_edge_exclusion_deg": NEAR_EDGE_DEG,
        "max_sky_angle_rad": max_angle,
        "ordinary_sky_limit_rad": ORDINARY_SKY_LIMIT,
        "sky_limit_rad": SKY_LIMIT,
        "n_over_ordinary_limit": n_over_ordinary,
        "n_over_shadow_limit": n_over_shadow,
        "g_plumbing_max_rel": g_rel,
        "g_plumbing_note": (
            "cheap/tight g agreement is a plumbing check because g = 1 / p.E "
            "uses the same launch energy; frequency correctness is scored by "
            "the #18 analytic Doppler checks"
        ),
        "passed": passed,
    }


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware_record(workers: int) -> dict:
    return {
        "cpu": _cpu_model(),
        "logical_cores": os.cpu_count() or 1,
        "workers": workers,
        "os": platform.platform(),
        "python": platform.python_version(),
        "backend": BACKEND_CPP,
        "provenance": cache_provenance(),
    }


def run_issue_18() -> dict:
    """Analytic Doppler, aberration and ZAMO checks, plus the native #18 suite."""
    from simularity.ks.native_validate import run_native_observer_checks

    bl_rows = _validate_observer()
    native_rows = run_native_observer_checks()
    rows = {}
    for prefix, source in (("bl", bl_rows), ("cpp", native_rows)):
        for name, (value, limit) in source.items():
            rows[f"{prefix} {name}"] = {
                "value": float(value),
                "limit": float(limit),
                "passed": bool(value <= limit),
            }
    return {
        "passed": all(item["passed"] for item in rows.values()),
        "checks": rows,
    }


def _markdown_table(record: dict) -> list[str]:
    lines = [
        "| ID | M | a/M | r/M | θ_o | charge | Observer | β (r, θ, φ) | Optical axis | Image axes | Boost vs camera | Stability | FOV clipping |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|",
    ]
    for view in record["views"]:
        a_over = "—" if view["a_over_M"] is None else f"{view['a_over_M']:g}"
        r_over = f"{view['r']:g}" if view["r_over_M"] is None else f"{view['r_over_M']:g}"
        beta = "named model" if view["beta"] is None else "(" + ", ".join(f"{c:g}" for c in view["beta"]) + ")"
        lines.append(
            "| {name} | {M:g} | {a} | {r} | {theta:.4g}° | {charge:g} | {observer} | {beta} | {axis} | {image} | {boost} | {stability} | {clip} |".format(
                name=view["name"],
                M=view["M"],
                a=a_over,
                r=r_over,
                theta=view["theta_o_deg"],
                charge=view["charge"],
                observer=view["observer"],
                beta=beta,
                axis=view["optical_axis"],
                image=view["image_axes"],
                boost=view["boost_relative_to_camera"],
                stability=view["stability"],
                clip=view["fov_clipping"],
            )
        )
    return lines


def write_reports(payload: dict, root: Path | None = None) -> None:
    output_root = resolve_output_root(root)
    reports = _reports_dir(output_root)
    logs = _logs_dir(output_root)
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    record = configuration_record()
    (reports / "m2_configurations.json").write_text(json.dumps(_jsonable(record), indent=2) + "\n", encoding="utf-8")
    (reports / "m2_production.json").write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    (logs / "m2_production.json").write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")

    hardware = payload["hardware"]
    lines = [
        "# Moving-observer production report",
        "",
        "Validated 17-view moving-observer renders for issue #19, using the native C++20 Cartesian Kerr–Schild engine (`backend=\"cpp\"`).",
        "",
        "## Hardware and software",
        "",
        f"- CPU: {hardware['cpu']}",
        f"- Logical cores: {hardware['logical_cores']}",
        f"- Workers: {hardware['workers']}",
        f"- OS: {hardware['os']}",
        f"- Python: {hardware['python']}",
        f"- Backend: `{hardware['backend']}`",
        f"- Package version: {hardware['provenance']['version']}",
        f"- Git revision: `{hardware['provenance']['commit']}`",
        f"- Source digest: `{hardware['provenance']['code']}`",
        "",
        "## Frozen configuration",
        "",
        "Horizontal field of view 100°. Charge 0. Camera convention: inward optical axis `-e_(r)`, image `+x` along `+e_(φ)`, image `+y` along `-e_(θ)`. Outward companions use an exact 180° yaw. Cheap tolerance is the calibrated `mid` rung `rtol=1e-10`, `atol=1e-12`. Tight tolerance is `rtol=1e-13`, `atol=1e-14`.",
        "",
        "D4 sits on the Schwarzschild ISCO and is labeled marginally stable. FOV clipping on D4, D8, D10, D10_outward and D11 is accepted, matching Perturabo's audit. The three outward companions are retained so the escaping sky remains visible even when the shadow is outside the inward frame.",
        "",
    ]
    lines.extend(_markdown_table(record))
    lines.extend(
        [
            "",
            "## Regenerating float64 fields",
            "",
            "Git stores the 1024² PNG diagnostics and this report. Full-precision archives are regenerated locally after `pip install simularity`. An installed wheel writes under the current directory; `--output-dir` selects another writable directory. A checkout of this repository still defaults to the repository root:",
            "",
            "```bash",
            "python3 -m simularity.bl.observer.production --fields-only --size 1024 --pass cheap",
            "python3 -m simularity.bl.observer.production --fields-only --size 1024 --pass tight --output-dir .",
            "```",
            "",
            "Python:",
            "",
            "```python",
            "from simularity.bl.observer.configs import OBSERVER_FOV, OBSERVER_VIEWS, CHEAP",
            "from simularity.bl.observer.production import camera_for, frame_directory",
            "from simularity.ks.render import export",
            "",
            "for view in OBSERVER_VIEWS:",
            "    camera, _ = camera_for(view)",
            "    export(",
            "        frame_directory(1024, view['name'], 'cheap'),",
            "        camera,",
            "        1024,",
            "        OBSERVER_FOV,",
            "        outward=view['outward'],",
            "        rtol=CHEAP['rtol'],",
            "        atol=CHEAP['atol'],",
            "        backend='cpp',",
            "    )",
            "```",
            "",
            "Each export writes `fields.npz` with float64 `theta`, `phi`, `g`, `g4` and `temperature_ratio`, plus `ray_class` and the checkerboard.",
            "",
            "## #18 analytic validation",
            "",
        ]
    )
    issue18 = payload["issue_18"]
    lines.append(f"- Result: {'PASS' if issue18['passed'] else 'FAIL'}")
    lines.append("")
    lines.append("| Check | Value | Limit | Result |")
    lines.append("|---|---:|---:|---|")
    for name, row in issue18["checks"].items():
        lines.append(
            f"| {name} | {row['value']:.6g} | {row['limit']:g} | {'PASS' if row['passed'] else 'FAIL'} |"
        )

    titles = {"512": "512² calibration / validation", "1024": "1024² publication"}
    for size_key, block in payload["passes"].items():
        title = titles.get(size_key, f"{size_key}² renders")
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                f"- Wall time: {block['wall_seconds']:.3f} s ({block['wall_seconds'] / 3600.0:.4f} h)",
                f"- Core-hours: {block['core_hours']:.5f}",
                f"- Workers: {payload['hardware']['workers']}",
                "",
                "| View | Pass | Wall (s) | Core-hours | Escaped | Captured | Critical | Unresolved | g min | g max |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in block["frames"]:
            g_range = row["g_range"] or [None, None]
            g_min = "—" if g_range[0] is None else f"{g_range[0]:.6g}"
            g_max = "—" if g_range[1] is None else f"{g_range[1]:.6g}"
            counts = row["counts"]
            lines.append(
                f"| {row['name']} | {row['pass']} | {row['wall_seconds']:.3f} | {row['core_hours']:.5f} | "
                f"{counts['escaped']} | {counts['captured']} | {counts['critical']} | {counts['unresolved']} | "
                f"{g_min} | {g_max} |"
            )
        lines.extend(
            [
                "",
                "### Cheap versus tight",
                "",
                "Class masks, unresolved counts, and sky-angle differences are the integrator comparison. Sky angles use the intersection of escaped rays after excluding pixels within 0.1° of the critical curve. After that exclusion the compared population is scored at the cross-chart shadow-edge bound of 1e-7 rad; pixels that still exceed the ordinary 1e-8 rad bound are counted separately and lie near the critical curve. Cheap/tight `g` agreement is a plumbing check only.",
                "",
                "| View | Class diffs | Unresolved cheap/tight | Escaped intersection | Excluded ≥0.1° | Compared | Max sky angle (rad) | n > 1e-8 | n > 1e-7 | g plumbing max rel | Result |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in block["comparisons"]:
            lines.append(
                f"| {row['name']} | {row['class_disagreements']} | "
                f"{row['unresolved_cheap']}/{row['unresolved_tight']} | "
                f"{row['escaped_intersection']} | {row['excluded_near_critical']} | "
                f"{row['compared_after_exclusion']} | {row['max_sky_angle_rad']:.3e} | "
                f"{row.get('n_over_ordinary_limit', 0)} | {row.get('n_over_shadow_limit', 0)} | "
                f"{row['g_plumbing_max_rel']:.3e} | {'PASS' if row['passed'] else 'FAIL'} |"
            )

    totals = payload["totals"]
    lines.extend(["", "## Totals", ""])
    for size_key, block in payload["passes"].items():
        lines.append(
            f"- {size_key}² render wall time: {block['wall_seconds']:.3f} s "
            f"({block['wall_seconds'] / 3600.0:.4f} h) on {payload['hardware']['workers']} workers, "
            f"{block['core_hours']:.5f} core-hours"
        )
    lines.extend(
        [
            f"- Combined process wall time, including #18 checks and cheap-versus-tight scoring: "
            f"{totals['wall_seconds']:.3f} s ({totals['wall_hours']:.4f} h)",
            f"- Combined core-hours: {totals['core_hours']:.5f}",
        ]
    )
    if "512" in payload["passes"]:
        lines.append(f"- 512² validation: {'PASS' if payload['passes']['512']['passed'] else 'FAIL'}")
    if "1024" in payload["passes"]:
        lines.append(f"- 1024² publication: {'PASS' if payload['passes']['1024']['passed'] else 'FAIL'}")
    lines.extend(
        [
            f"- #18 analytic checks: {'PASS' if payload['issue_18']['passed'] else 'FAIL'}",
            "",
            "## Publication images",
            "",
            "1024² cheap checkerboards and frequency-shift heatmaps:",
            "",
        ]
    )
    for name in VIEW_ORDER:
        lines.append(
            f"- `{name}`: `renders/m2/1024/{name}_cheap.png`, "
            f"`renders/m2/1024/{name}_cheap_g.png`, "
            f"`renders/m2/1024/{name}_cheap_g4.png`"
        )
    lines.append("")
    (_reports_dir(output_root) / "m2_production.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_cached_frame(size: int, name: str, rung: str, root: Path | None = None) -> dict:
    path = frame_directory(size, name, rung, root) / "fields.npz"
    with np.load(path, allow_pickle=False) as cached:
        return {key: cached[key] for key in (*FIELDS, "rgb", "ray_class")}


def _recorded_view_names(frames: list[dict]) -> list[str]:
    """View names in the order they first appear in a production block."""
    names = []
    seen = set()
    for frame in frames:
        name = frame["name"]
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _recorded_rungs(frames: list[dict], view_name: str) -> set[str]:
    return {frame["pass"] for frame in frames if frame["name"] == view_name}


def _frames_resolved(frames: list[dict]) -> bool:
    """True when every recorded frame has a zero unresolved-pixel count."""
    return all(int(frame["counts"]["unresolved"]) == 0 for frame in frames)


def _block_passed(frames: list[dict], comparisons: list[dict], *, rungs_complete: bool = True) -> bool:
    comparisons_ok = all(row["passed"] for row in comparisons)
    return _frames_resolved(frames) and rungs_complete and comparisons_ok


def rescore_production(payload: dict | None = None, root: Path | None = None) -> dict:
    """Recompute cheap-versus-tight comparisons from cached local archives."""
    output_root = resolve_output_root(root)
    if payload is None:
        payload = json.loads((_reports_dir(output_root) / "m2_production.json").read_text(encoding="utf-8"))
    payload["hardware"]["cpu"] = _cpu_model()
    for size_key, block in payload["passes"].items():
        size = int(size_key)
        comparisons = []
        rungs_complete = True
        for view_name in _recorded_view_names(block["frames"]):
            recorded = _recorded_rungs(block["frames"], view_name)
            if recorded != {"cheap", "tight"}:
                rungs_complete = False
                print(
                    f"FAIL  {size}² {view_name} missing cheap/tight archives "
                    f"(recorded {', '.join(sorted(recorded)) or 'none'})",
                    flush=True,
                )
                continue
            view = view_by_name(view_name)
            cheap = _load_cached_frame(size, view_name, "cheap", output_root)
            tight = _load_cached_frame(size, view_name, "tight", output_root)
            comparison = compare_passes(view, cheap, tight, camera_for(view)[1])
            comparisons.append(comparison)
            flag = "PASS" if comparison["passed"] else "FAIL"
            print(
                f"{flag}  {size}² {view_name} class={comparison['class_disagreements']} "
                f"compared={comparison['compared_after_exclusion']} "
                f"maxang={comparison['max_sky_angle_rad']:.3e} "
                f"n>1e-8={comparison['n_over_ordinary_limit']}",
                flush=True,
            )
        block["comparisons"] = comparisons
        block["passed"] = _block_passed(
            block["frames"], comparisons, rungs_complete=rungs_complete
        )
    write_reports(payload, output_root)
    return payload


def run_production(
    *,
    sizes: tuple[int, ...] = (512, 1024),
    rungs: tuple[str, ...] = ("cheap", "tight"),
    views: tuple[str, ...] | None = None,
    workers: int | None = None,
    resume: bool = True,
    fields_only: bool = False,
    skip_issue_18: bool = False,
    root: Path | None = None,
) -> dict:
    output_root = resolve_output_root(root)
    workers = default_workers(workers)
    selected = [view_by_name(name) for name in (views or VIEW_ORDER)]
    payload = {
        "hardware": hardware_record(workers),
        "configuration": configuration_record(),
        "issue_18": {"passed": True, "checks": {}},
        "passes": {},
        "totals": {},
    }
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    if not fields_only and not skip_issue_18:
        print("running #18 analytic moving-observer checks", flush=True)
        payload["issue_18"] = run_issue_18()
        if not payload["issue_18"]["passed"]:
            print("FAIL  #18 analytic checks", flush=True)

    compare = "cheap" in rungs and "tight" in rungs
    for size in sizes:
        frames = []
        comparisons = []
        for view in selected:
            pair: dict[str, dict] = {}
            observer = None
            for rung in rungs:
                print(f"render {size}² {view['name']} {rung} backend=cpp", flush=True)
                result = render_view(
                    view, size, rung, workers=workers, resume=resume, root=output_root
                )
                frames.append(result["metrics"])
                if compare:
                    pair[rung] = result["data"]
                    observer = result["observer"]
                del result
            if compare:
                comparison = compare_passes(view, pair["cheap"], pair["tight"], observer)
                comparisons.append(comparison)
                flag = "PASS" if comparison["passed"] else "FAIL"
                print(
                    f"{flag}  {size}² {view['name']} class={comparison['class_disagreements']} "
                    f"compared={comparison['compared_after_exclusion']} "
                    f"maxang={comparison['max_sky_angle_rad']:.3e} "
                    f"n>1e-8={comparison['n_over_ordinary_limit']}",
                    flush=True,
                )
                pair.clear()
        wall = sum(row["wall_seconds"] for row in frames)
        core = sum(row["core_seconds"] for row in frames)
        payload["passes"][str(size)] = {
            "frames": frames,
            "comparisons": comparisons,
            "wall_seconds": wall,
            "core_seconds": core,
            "core_hours": core / 3600.0,
            "passed": _block_passed(frames, comparisons),
        }

    payload["totals"] = {
        "wall_seconds": time.perf_counter() - wall_started,
        "core_seconds": time.process_time() - cpu_started,
        "wall_hours": (time.perf_counter() - wall_started) / 3600.0,
        "core_hours": (time.process_time() - cpu_started) / 3600.0,
    }
    if not fields_only:
        write_reports(payload, output_root)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, action="append", dest="sizes")
    parser.add_argument("--pass", dest="rungs", action="append", choices=("cheap", "tight"))
    parser.add_argument("--view", dest="views", action="append")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--fields-only", action="store_true")
    parser.add_argument("--skip-issue-18", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Writable directory for renders/, reports/ and logs/. "
            "Defaults to this repository when the package is a Git checkout, "
            "otherwise the current working directory."
        ),
    )
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args(argv)
    if args.rescore:
        payload = rescore_production(root=args.output_dir)
        ok = payload["issue_18"]["passed"] and all(
            block["passed"] for block in payload["passes"].values()
        )
        return 0 if ok else 1
    payload = run_production(
        sizes=tuple(args.sizes) if args.sizes else (512, 1024),
        rungs=tuple(args.rungs) if args.rungs else ("cheap", "tight"),
        views=tuple(args.views) if args.views else None,
        workers=args.workers,
        resume=not args.no_resume,
        fields_only=args.fields_only,
        skip_issue_18=args.skip_issue_18,
        root=args.output_dir,
    )
    ok = payload["issue_18"]["passed"] and all(
        block["passed"] for block in payload["passes"].values()
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
