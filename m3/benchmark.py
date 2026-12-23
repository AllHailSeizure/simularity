"""Time the Cartesian Kerr–Schild renderer against the M1 Boyer–Lindquist path.

``python3 -m m3.benchmark`` runs the short matched workload, calibrates the
Cartesian ``cheap`` tolerance, profiles the inner loop, estimates the gated
1024² batch and the 17-view M2 production cost, and writes
``reports/m3_timing.md`` plus ``reports/m3_timing.json``.

The full two-pass 1024² C0–C9 Cartesian batch is intentionally not run here.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import math
import os
import platform
import pstats
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy import __version__ as NUMPY_VERSION
from scipy import __version__ as SCIPY_VERSION

from m1.angles import great_circle
from m1.board import class_value, sky_colour
from m1.camera import pinhole_xy
from m1.configs import CONFIG_ORDER, CONFIGS, Configuration
from m1.render import colour_difference, shadow_edge
from m1.render_identity import source_commit
from m1.settings import V3_ANGLE, VALIDATION_ATOL, VALIDATION_RTOL
from m1.trace import trace_pinhole
from m2.observer import Event
from m3.backend import (
    BACKEND_CPP,
    BACKEND_PYTHON,
    native_module,
    require_backend,
)
from m3.camera import CartesianObserver
from m3.geometry import inverse_metric_and_derivatives, kerr_radius
from m3.integrator import hamiltonian_rhs
from m3.render import render as ks_render
from m3.render import trace as ks_trace
from m3.trace import constants_from_ks, trace_launch
import m3.integrator as ks_integrator
import m3.trace as ks_trace_mod

ROOT = Path.cwd()

# Historical M1 two-pass 1024² C0–C9 measurement. Distinct from this run.
HISTORICAL_M1 = {
    "source": "reports/validation_report.md",
    "wall_seconds": 36985.9,
    "wall_hours": 10.27,
    "cores": 4,
    "core_hours": 36985.9 * 4 / 3600.0,
    "note": (
        "Historical M1 Boyer–Lindquist two-pass 1024² C0–C9 wall time on four "
        "cores. Not a same-machine measurement from this timing run."
    ),
}

# Pixel rule carried forward from M1 calibration, plus the ordinary-sky
# angular bound. A checkerboard match alone can hide a 1e-5 rad error.
# Calibration rejects unresolved rays: matching red pixels would otherwise
# pass while those rays are excluded from the angular comparison.
UNRESOLVED_ALLOWANCE = 0
PIXEL_RULE = (
    "zero off-edge colour differences and at most 1% of shadow-edge pixels; "
    "class masks compared separately and required to match; "
    f"at most {UNRESOLVED_ALLOWANCE} unresolved rays in each cheap and tight frame; "
    "a non-empty escaped comparison population; "
    f"escaped-ray sky error versus the Cartesian tight reference ≤ {V3_ANGLE:.0e} rad"
)
ANGULAR_LIMIT = V3_ANGLE

# Cartesian cheap candidates, loosest first. BL's rtol=1e-8 is one candidate,
# not an assumption that it transfers unchanged.
CHEAP_CANDIDATES = (
    {"name": "loose", "rtol": 1e-6, "atol": 1e-8},
    {"name": "bl-cheap", "rtol": 1e-8, "atol": 1e-10},
    {"name": "mid", "rtol": 1e-10, "atol": 1e-12},
    {"name": "strict", "rtol": 1e-11, "atol": 1e-13},
)

TIGHT = {"name": "tight", "rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL}

# Representative subset for Cartesian cheap calibration.
CALIBRATION_CONFIGS = ("C3", "C4", "C7")

# Issue #19 production table. m2/ has no frozen D0–D11 module; these names
# and parameters are taken from the issue body, with the audit additions
# that make 17 views: three flat controls, three outward companions, and
# one off-equatorial view. Flat r_o = 10 matches m2.validate's Minkowski
# cameras. FOV is the planned 100° horizontal field.
M2_FOV = math.radians(100.0)
M2_VIEWS = (
    {"name": "D0", "M": 0.0, "a": 0.0, "r": 10.0, "theta": math.pi / 2, "model": "static", "beta": None, "outward": False, "note": "flat static control"},
    {"name": "D1", "M": 0.0, "a": 0.0, "r": 10.0, "theta": math.pi / 2, "model": "boost", "beta": (0.8, 0.0, 0.0), "outward": False, "note": "flat transverse boost β=0.8"},
    {"name": "D_flat_longitudinal", "M": 0.0, "a": 0.0, "r": 10.0, "theta": math.pi / 2, "model": "boost", "beta": (0.0, 0.0, 0.8), "outward": False, "note": "third flat control; longitudinal boost, inferred from the 17-view count"},
    {"name": "D2", "M": 1.0, "a": 0.0, "r": 10.0, "theta": math.pi / 2, "model": "static", "beta": None, "outward": False, "note": "Schwarzschild static"},
    {"name": "D3", "M": 1.0, "a": 0.0, "r": 10.0, "theta": math.pi / 2, "model": "infall", "beta": None, "outward": False, "note": "Schwarzschild radial infall"},
    {"name": "D4", "M": 1.0, "a": 0.0, "r": 6.0, "theta": math.pi / 2, "model": "prograde", "beta": None, "outward": False, "note": "Schwarzschild circular at ISCO"},
    {"name": "D5", "M": 1.0, "a": 0.0, "r": 2.5, "theta": math.pi / 2, "model": "infall", "beta": None, "outward": False, "note": "radial infall inside photon sphere"},
    {"name": "D5_outward", "M": 1.0, "a": 0.0, "r": 2.5, "theta": math.pi / 2, "model": "infall", "beta": None, "outward": True, "note": "D5 outward companion"},
    {"name": "D6", "M": 1.0, "a": 0.9, "r": 10.0, "theta": math.pi / 2, "model": "static", "beta": None, "outward": False, "note": "Kerr static"},
    {"name": "D7", "M": 1.0, "a": 0.9, "r": 10.0, "theta": math.pi / 2, "model": "zamo", "beta": None, "outward": False, "note": "Kerr ZAMO"},
    {"name": "D8", "M": 1.0, "a": 0.9, "r": 3.0, "theta": math.pi / 2, "model": "prograde", "beta": None, "outward": False, "note": "Kerr prograde circular"},
    {"name": "D9", "M": 1.0, "a": 0.9, "r": 10.0, "theta": math.pi / 2, "model": "retrograde", "beta": None, "outward": False, "note": "Kerr retrograde circular"},
    {"name": "D10", "M": 1.0, "a": 0.9, "r": 1.8, "theta": math.pi / 2, "model": "zamo", "beta": None, "outward": False, "note": "ZAMO inside ergosphere"},
    {"name": "D10_outward", "M": 1.0, "a": 0.9, "r": 1.8, "theta": math.pi / 2, "model": "zamo", "beta": None, "outward": True, "note": "D10 outward companion"},
    {"name": "D11", "M": 1.0, "a": 0.9, "r": 1.8, "theta": math.pi / 2, "model": "infall", "beta": None, "outward": False, "note": "radial infall inside ergosphere"},
    {"name": "D11_outward", "M": 1.0, "a": 0.9, "r": 1.8, "theta": math.pi / 2, "model": "infall", "beta": None, "outward": True, "note": "D11 outward companion"},
    {"name": "D_off_equatorial", "M": 1.0, "a": 0.9, "r": 10.0, "theta": math.radians(60.0), "model": "zamo", "beta": None, "outward": False, "note": "off-equatorial Kerr ZAMO from the #19 audit"},
)

M2_SAMPLE_NAMES = (
    "D0",
    "D5",
    "D5_outward",
    "D8",
    "D10",
    "D10_outward",
    "D11",
    "D11_outward",
    "D_off_equatorial",
)


def per_escaped(seconds: float, n_escaped: int) -> float | None:
    """Seconds per escaped ray, or None when no ray escaped."""
    if n_escaped <= 0:
        return None
    return float(seconds) / float(n_escaped)


def per_pixel(seconds: float, n_pixels: int) -> float | None:
    if n_pixels <= 0:
        return None
    return float(seconds) / float(n_pixels)


def core_hours(core_seconds: float) -> float:
    return float(core_seconds) / 3600.0


def default_workers(requested: int | None = None) -> int:
    if requested is not None:
        if requested < 1:
            raise ValueError("workers must be at least 1")
        return int(requested)
    return os.cpu_count() or 1


def _git_rev(name: str) -> str | None:
    try:
        value = subprocess.check_output(
            ["git", "rev-parse", name],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return value or None


def logical_cpu_count() -> int:
    return os.cpu_count() or 1


def physical_cpu_count() -> int:
    """Best-effort physical core count. Falls back to the logical count."""
    logical = logical_cpu_count()
    try:
        cores: set[tuple[str, str]] = set()
        physical_id = core_id = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            lowered = line.lower()
            if lowered.startswith("physical id"):
                physical_id = line.split(":", 1)[1].strip()
            elif lowered.startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
            elif not line.strip():
                if physical_id is not None and core_id is not None:
                    cores.add((physical_id, core_id))
                physical_id = core_id = None
        if physical_id is not None and core_id is not None:
            cores.add((physical_id, core_id))
        if cores:
            return len(cores)
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            value = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if value:
                return max(int(value), 1)
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass
    if sys.platform == "win32":
        try:
            value = subprocess.check_output(
                ["wmic", "cpu", "get", "NumberOfCores"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            counts = [int(part) for part in value.split() if part.isdigit()]
            if counts:
                return max(sum(counts), 1)
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass
    return logical


def compiler_record() -> dict:
    """Record the C++ compiler used for the native engine, when available."""
    candidates: list[str] = []
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        candidates.append(env_cxx)
    candidates.extend(["g++", "clang++", "c++", "cl"])
    seen: set[str] = set()
    for command in candidates:
        if command in seen:
            continue
        seen.add(command)
        version_args = [command] if command == "cl" or command.endswith("\\cl.exe") else [command, "--version"]
        try:
            output = subprocess.check_output(
                version_args,
                text=True,
                stderr=subprocess.STDOUT,
            )
        except (OSError, subprocess.CalledProcessError):
            continue
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if not lines:
            continue
        return {
            "command": command,
            "version": lines[0],
            "detail": "\n".join(lines[:4]),
        }
    return {"command": None, "version": None, "detail": None}


def hardware_record(workers: int, cache_state: str) -> dict:
    cpu_model = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    logical = logical_cpu_count()
    physical = physical_cpu_count()
    compiler = compiler_record()
    return {
        "cpu_model": cpu_model,
        "cpu_count": logical,
        "logical_cores": logical,
        "physical_cores": physical,
        "workers": workers,
        "platform": platform.platform(),
        "os": platform.system(),
        "os_release": platform.release(),
        "python": sys.version.split()[0],
        "numpy": NUMPY_VERSION,
        "scipy": SCIPY_VERSION,
        "compiler": compiler,
        "git_revision": source_commit(),
        "master_commit": _git_rev("origin/master") or _git_rev("master"),
        "cache_state": cache_state,
        "hostname": platform.node(),
    }


def rays_per_second(n_rays: int, wall_seconds: float) -> float | None:
    if n_rays <= 0 or wall_seconds <= 0.0:
        return None
    return float(n_rays) / float(wall_seconds)


def speedup_factor(baseline: float | None, candidate: float | None) -> float | None:
    """Return baseline/candidate, or None when either timing is missing."""
    if baseline is None or candidate is None:
        return None
    if candidate <= 0.0:
        return None
    return float(baseline) / float(candidate)


def _camera_model(cfg: Configuration) -> str:
    return "zamo" if cfg.flat else "static"


def configuration_camera(cfg: Configuration) -> CartesianObserver:
    event = Event(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.phi_o, cfg.charge)
    return CartesianObserver.from_bl(event, _camera_model(cfg))


def native_configuration_camera(cfg: Configuration):
    """Native C++ camera for a milestone configuration."""
    native = native_module()
    return native.CartesianObserver.from_bl(
        cfg.M,
        cfg.a,
        cfg.r_o,
        cfg.theta_o,
        cfg.phi_o,
        cfg.charge,
        _camera_model(cfg),
    )


def local_direction(i: int, j: int, size: int, fov: float, *, outward: bool = False) -> np.ndarray:
    x, y = pinhole_xy(i, j, size, size, fov)
    sign = 1.0 if outward else -1.0
    direction = np.array([sign, -y, -sign * x], dtype=float)
    return direction / np.linalg.norm(direction)


def _empty_totals() -> dict:
    return {
        "n_captured": 0,
        "n_critical": 0,
        "n_escaped": 0,
        "n_unresolved": 0,
        "n_steps": 0,
        "n_eval": 0,
        "core_seconds": 0.0,
        "unresolved": [],
    }


def render_band(payload: dict) -> dict:
    """Trace one horizontal band on the requested chart."""
    started = time.perf_counter()
    cpu_started = time.process_time()
    size = payload["size"]
    j0 = payload["j0"]
    j1 = payload["j1"]
    rows = j1 - j0
    rgb = np.empty((rows, size, 3), dtype=np.uint8)
    mask = np.empty((rows, size), dtype=np.uint8)
    theta = np.full((rows, size), np.nan)
    phi = np.full((rows, size), np.nan)
    totals = _empty_totals()
    chart = payload["chart"]
    camera = None
    if chart == "kerr-schild":
        event = Event(
            payload["M"], payload["a"], payload["r_o"], payload["theta_o"],
            payload["phi_o"], payload["charge"],
        )
        camera = CartesianObserver.from_bl(event, payload["model"], payload.get("beta"))
    for j in range(j0, j1):
        row = j - j0
        for i in range(size):
            x, y = pinhole_xy(i, j, size, size, payload["fov"])
            if chart == "boyer-lindquist":
                try:
                    result = trace_pinhole(
                        payload["M"], payload["a"], payload["r_o"], payload["theta_o"],
                        payload["phi_o"], x, y, rtol=payload["rtol"], atol=payload["atol"],
                        charge=payload["charge"],
                    )
                except Exception as err:  # a failed ray is data
                    result = None
                    failure = str(err)
                else:
                    failure = result.failure
            else:
                direction = local_direction(i, j, size, payload["fov"], outward=payload.get("outward", False))
                result, _g = ks_trace(
                    camera,
                    direction,
                    payload["rtol"],
                    payload["atol"],
                    chart="kerr-schild",
                    backend=payload.get("backend", BACKEND_PYTHON),
                )
                failure = result.failure
            if result is None or failure or result.ray_class == "unresolved":
                kind = "unresolved"
                th = ph = None
                totals["n_unresolved"] += 1
                totals["unresolved"].append((i, j))
            else:
                kind = result.ray_class
                th, ph = result.theta, result.phi
                if kind == "captured":
                    totals["n_captured"] += 1
                elif kind == "critical":
                    totals["n_critical"] += 1
                else:
                    totals["n_escaped"] += 1
                    if th is not None and ph is not None:
                        theta[row, i] = th
                        phi[row, i] = ph
            rgb[row, i] = sky_colour(th, ph, kind)
            mask[row, i] = class_value(kind)
            if result is not None and result.diagnostics is not None:
                totals["n_steps"] += int(result.diagnostics.n_steps)
                totals["n_eval"] += int(getattr(result.diagnostics, "n_eval", 0))
    totals.update({
        "j0": j0,
        "rgb": rgb,
        "mask": mask,
        "theta": theta,
        "phi": phi,
        "seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started,
    })
    return totals


def render_frame(
    *,
    chart: str,
    size: int,
    fov: float,
    rtol: float,
    atol: float,
    workers: int,
    M: float,
    a: float,
    r_o: float,
    theta_o: float,
    phi_o: float = 0.0,
    charge: float = 0.0,
    model: str = "static",
    beta=None,
    outward: bool = False,
    band_rows: int = 8,
    backend: str = BACKEND_PYTHON,
) -> dict:
    """Render one square frame and return arrays plus timing metrics."""
    if chart not in ("kerr-schild", "boyer-lindquist"):
        raise ValueError("chart must be 'kerr-schild' or 'boyer-lindquist'")
    backend = require_backend(backend)
    if size < 1:
        raise ValueError("size must be positive")
    bands = []
    for j0 in range(0, size, band_rows):
        bands.append({
            "chart": chart,
            "size": size,
            "fov": fov,
            "rtol": rtol,
            "atol": atol,
            "M": M,
            "a": a,
            "r_o": r_o,
            "theta_o": theta_o,
            "phi_o": phi_o,
            "charge": charge,
            "model": model,
            "beta": beta,
            "outward": outward,
            "backend": backend,
            "j0": j0,
            "j1": min(size, j0 + band_rows),
        })
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    theta = np.full((size, size), np.nan)
    phi = np.full((size, size), np.nan)
    totals = _empty_totals()
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    if backend == "cpp" and chart == "kerr-schild":
        event = Event(M, a, r_o, theta_o, phi_o, charge)
        camera = CartesianObserver.from_bl(event, model, beta)
        data = ks_render(
            camera,
            size,
            fov,
            chart="kerr-schild",
            outward=outward,
            rtol=rtol,
            atol=atol,
            backend="cpp",
            workers=workers,
        )
        wall = time.perf_counter() - wall_started
        # process_time sums CPU across threads, so serial work and idle
        # workers are not charged as wall * requested workers.
        core = time.process_time() - cpu_started
        pixels = size * size
        classes = data["ray_class"]
        n_escaped = int(np.sum(classes == "escaped"))
        n_captured = int(np.sum(classes == "captured"))
        n_critical = int(np.sum(classes == "critical"))
        n_unresolved = int(np.sum(classes == "unresolved"))
        unresolved = [(int(i), int(j)) for j, i in np.argwhere(classes == "unresolved")]
        # Match the Python band path: sum every ray's measured steps and RHS
        # evaluations. Missing diagnostics contribute 0 in the batch arrays.
        n_steps = int(np.sum(np.asarray(data["n_steps"], dtype=np.int64)))
        n_eval = int(np.sum(np.asarray(data["n_eval"], dtype=np.int64)))
        return {
            "chart": chart,
            "backend": backend,
            "size": size,
            "rtol": rtol,
            "atol": atol,
            "workers": workers,
            "rgb": data["rgb"],
            "mask": np.array([[class_value(kind) for kind in row] for row in classes], dtype=np.uint8),
            "theta": data["theta"],
            "phi": data["phi"],
            "wall_seconds": wall,
            "core_seconds": core,
            "core_hours": core_hours(core),
            "n_pixels": pixels,
            "n_captured": n_captured,
            "n_critical": n_critical,
            "n_escaped": n_escaped,
            "n_unresolved": n_unresolved,
            "n_steps": n_steps,
            "n_eval": n_eval,
            "seconds_per_pixel_wall": per_pixel(wall, pixels),
            "seconds_per_pixel_core": per_pixel(core, pixels),
            "seconds_per_escaped_wall": per_escaped(wall, n_escaped),
            "seconds_per_escaped_core": per_escaped(core, n_escaped),
            "rays_per_second": rays_per_second(pixels, wall),
            "core_seconds_method": "process_time of the parent process, including C++ worker threads",
            "unresolved": unresolved,
            "ray_mix": {
                "escaped": n_escaped,
                "captured": n_captured,
                "critical": n_critical,
                "unresolved": n_unresolved,
            },
        }
    worker_cpu = 0.0
    if workers == 1:
        iterator = (render_band(band) for band in bands)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        iterator = pool.map(render_band, bands, chunksize=1)
    try:
        for band in iterator:
            j0 = band["j0"]
            rows = band["mask"].shape[0]
            rgb[j0:j0 + rows] = band["rgb"]
            mask[j0:j0 + rows] = band["mask"]
            theta[j0:j0 + rows] = band["theta"]
            phi[j0:j0 + rows] = band["phi"]
            for key in ("n_captured", "n_critical", "n_escaped", "n_unresolved", "n_steps", "n_eval"):
                totals[key] += band[key]
            worker_cpu += float(band.get("cpu_seconds", band["seconds"]))
            totals["unresolved"].extend(band["unresolved"])
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    wall = time.perf_counter() - wall_started
    parent_cpu = time.process_time() - cpu_started
    # workers=1 runs bands in the parent, so parent process_time already
    # includes the ray loop. workers>1 adds worker process CPU to parent
    # orchestration CPU and does not charge idle cores as wall * workers.
    core = parent_cpu if workers == 1 else parent_cpu + worker_cpu
    pixels = size * size
    n_escaped = totals["n_escaped"]
    return {
        "chart": chart,
        "backend": backend,
        "size": size,
        "rtol": rtol,
        "atol": atol,
        "workers": workers,
        "rgb": rgb,
        "mask": mask,
        "theta": theta,
        "phi": phi,
        "wall_seconds": wall,
        "core_seconds": core,
        "core_hours": core_hours(core),
        "n_pixels": pixels,
        "n_captured": totals["n_captured"],
        "n_critical": totals["n_critical"],
        "n_escaped": n_escaped,
        "n_unresolved": totals["n_unresolved"],
        "n_steps": totals["n_steps"],
        "n_eval": totals["n_eval"],
        "seconds_per_pixel_wall": per_pixel(wall, pixels),
        "seconds_per_pixel_core": per_pixel(core, pixels),
        "seconds_per_escaped_wall": per_escaped(wall, n_escaped),
        "seconds_per_escaped_core": per_escaped(core, n_escaped),
        "rays_per_second": rays_per_second(pixels, wall),
        "core_seconds_method": (
            "parent process_time"
            if workers == 1
            else "parent process_time plus worker process_time"
        ),
        "unresolved": totals["unresolved"],
        "ray_mix": {
            "escaped": n_escaped,
            "captured": totals["n_captured"],
            "critical": totals["n_critical"],
            "unresolved": totals["n_unresolved"],
        },
    }


def render_configuration_frame(
    cfg: Configuration,
    size: int,
    rtol: float,
    atol: float,
    workers: int,
    chart: str,
    backend: str = BACKEND_PYTHON,
) -> dict:
    frame = render_frame(
        chart=chart,
        size=size,
        fov=cfg.fov,
        rtol=rtol,
        atol=atol,
        workers=workers,
        M=cfg.M,
        a=cfg.a,
        r_o=cfg.r_o,
        theta_o=cfg.theta_o,
        phi_o=cfg.phi_o,
        charge=cfg.charge,
        model=_camera_model(cfg),
        backend=backend,
    )
    frame["name"] = cfg.name
    return frame


def angular_error(frame_a: dict, frame_b: dict) -> dict:
    """Max/mean sky error on pixels escaped in both frames."""
    both = np.isfinite(frame_a["theta"]) & np.isfinite(frame_b["theta"])
    errors = []
    for j, i in np.argwhere(both):
        errors.append(
            great_circle(
                float(frame_a["theta"][j, i]),
                float(frame_a["phi"][j, i]),
                float(frame_b["theta"][j, i]),
                float(frame_b["phi"][j, i]),
            )
        )
    if not errors:
        return {"n": 0, "max_rad": None, "mean_rad": None}
    return {
        "n": len(errors),
        "max_rad": float(max(errors)),
        "mean_rad": float(sum(errors) / len(errors)),
    }


def compare_frames(frame_a: dict, frame_b: dict) -> dict:
    edge = shadow_edge(frame_b["mask"])
    diff = colour_difference(frame_a["rgb"], frame_b["rgb"], edge)
    class_diff = int(np.count_nonzero(frame_a["mask"] != frame_b["mask"]))
    limit = 0.01 * diff["n_edge"]
    pixel_ok = diff["off_edge"] == 0 and diff["on_edge"] <= limit and class_diff == 0
    return {
        "off_edge": diff["off_edge"],
        "on_edge": diff["on_edge"],
        "n_edge": diff["n_edge"],
        "on_edge_limit": limit,
        "class_mask_diffs": class_diff,
        "unresolved_a": frame_a["n_unresolved"],
        "unresolved_b": frame_b["n_unresolved"],
        "angular": angular_error(frame_a, frame_b),
        "pixel_rule_ok": pixel_ok,
        "angular_ok": (
            angular_error(frame_a, frame_b)["max_rad"] is None
            or angular_error(frame_a, frame_b)["max_rad"] <= ANGULAR_LIMIT
        ),
    }


def public_metrics(frame: dict) -> dict:
    """JSON-safe metrics without image arrays."""
    keys = (
        "name", "chart", "backend", "size", "rtol", "atol", "workers", "wall_seconds",
        "core_seconds", "core_hours", "n_pixels", "n_captured", "n_critical",
        "n_escaped", "n_unresolved", "n_steps", "n_eval",
        "seconds_per_pixel_wall", "seconds_per_pixel_core",
        "seconds_per_escaped_wall", "seconds_per_escaped_core",
        "rays_per_second", "core_seconds_method", "ray_mix",
    )
    return {key: frame[key] for key in keys if key in frame}


def candidate_meets_rule(
    comparison: dict,
    *,
    unresolved_allowance: int = UNRESOLVED_ALLOWANCE,
) -> bool:
    """Pixel rule, unresolved allowance, and a non-empty escaped sky comparison."""
    if comparison["unresolved_a"] > unresolved_allowance:
        return False
    if comparison["unresolved_b"] > unresolved_allowance:
        return False
    angular = comparison["angular"]
    if angular["n"] <= 0 or angular["max_rad"] is None:
        return False
    return bool(comparison["pixel_rule_ok"] and angular["max_rad"] <= ANGULAR_LIMIT)


def choose_cheap(candidate_rows: list[dict]) -> dict | None:
    """Return the first (loosest) candidate that met the calibration rule."""
    for row in candidate_rows:
        if row.get("passed"):
            return row
    return None


def calibrate_cheap(
    *,
    size: int,
    workers: int,
    configs: tuple[str, ...] = CALIBRATION_CONFIGS,
    candidates: tuple[dict, ...] = CHEAP_CANDIDATES,
    backend: str = BACKEND_PYTHON,
) -> dict:
    """Sweep Cartesian cheap candidates against the Cartesian tight reference."""
    tight_frames = {}
    tight_metrics = {}
    for name in configs:
        frame = render_configuration_frame(
            CONFIGS[name], size, TIGHT["rtol"], TIGHT["atol"], workers, "kerr-schild", backend
        )
        tight_frames[name] = frame
        tight_metrics[name] = public_metrics(frame)
    rows = []
    for candidate in candidates:
        comparisons = {}
        passed = True
        wall = 0.0
        core = 0.0
        for name in configs:
            cheap = render_configuration_frame(
                CONFIGS[name], size, candidate["rtol"], candidate["atol"], workers, "kerr-schild", backend
            )
            comparison = compare_frames(cheap, tight_frames[name])
            comparisons[name] = {
                "metrics": public_metrics(cheap),
                "vs_tight": comparison,
            }
            passed = passed and candidate_meets_rule(comparison)
            wall += cheap["wall_seconds"]
            core += cheap["core_seconds"]
        rows.append({
            "name": candidate["name"],
            "rtol": candidate["rtol"],
            "atol": candidate["atol"],
            "passed": passed,
            "wall_seconds": wall,
            "core_seconds": core,
            "comparisons": comparisons,
        })
        if passed:
            # Keep evaluating remaining candidates so the report shows the sweep,
            # but the chosen cheap setting is the first passing rung.
            continue
    chosen = choose_cheap(rows)
    return {
        "size": size,
        "configs": list(configs),
        "rule": PIXEL_RULE,
        "reference": TIGHT,
        "candidates": rows,
        "tight_metrics": tight_metrics,
        "chosen": None if chosen is None else {
            "name": chosen["name"],
            "rtol": chosen["rtol"],
            "atol": chosen["atol"],
        },
    }


def matched_runs(
    *,
    size: int,
    workers: int,
    rtol: float,
    atol: float,
    configs: tuple[str, ...] = CONFIG_ORDER,
    backend: str = BACKEND_PYTHON,
) -> dict:
    rows = []
    for name in configs:
        cfg = CONFIGS[name]
        ks = render_configuration_frame(cfg, size, rtol, atol, workers, "kerr-schild", backend)
        bl = render_configuration_frame(cfg, size, rtol, atol, workers, "boyer-lindquist")
        comparison = compare_frames(ks, bl)
        rows.append({
            "name": name,
            "kerr_schild": public_metrics(ks),
            "boyer_lindquist": public_metrics(bl),
            "comparison": comparison,
        })
    return {"size": size, "rtol": rtol, "atol": atol, "workers": workers, "configs": rows}


def project_full_batch(
    matched: dict,
    *,
    full_size: int = 1024,
    measured_full: dict | None = None,
    cheap: dict,
    tight: dict,
    workers: int,
) -> dict:
    """Estimate the two-pass 1024² C0–C9 Cartesian cost from short runs."""
    size = matched["size"]
    scale = (full_size / size) ** 2
    ks_core = 0.0
    ks_wall = 0.0
    bl_core = 0.0
    per_config = []
    for row in matched["configs"]:
        ks = row["kerr_schild"]
        bl = row["boyer_lindquist"]
        ks_core += ks["core_seconds"] * scale
        ks_wall += ks["wall_seconds"] * scale
        bl_core += bl["core_seconds"] * scale
        per_config.append({
            "name": row["name"],
            "projected_ks_core_seconds": ks["core_seconds"] * scale,
            "projected_ks_wall_seconds": ks["wall_seconds"] * scale,
            "projected_bl_core_seconds": bl["core_seconds"] * scale,
        })
    # Tight/cheap ratios from calibration if available; otherwise 2× as a bound.
    cheap_tight_ratio = 2.0
    cheap_tight_wall_ratio = 2.0
    ratio_source = "default factor 2 when calibration timings are missing"
    wall_ratio_source = ratio_source
    if cheap.get("core_seconds") and matched.get("calibration_tight_core_seconds"):
        cheap_core = cheap["core_seconds"]
        tight_core = matched["calibration_tight_core_seconds"]
        if cheap_core > 0.0:
            cheap_tight_ratio = tight_core / cheap_core
            ratio_source = "calibration tight/cheap core-second ratio on the representative subset"
    if cheap.get("wall_seconds") and matched.get("calibration_tight_wall_seconds"):
        cheap_wall = cheap["wall_seconds"]
        tight_wall = matched["calibration_tight_wall_seconds"]
        if cheap_wall > 0.0:
            cheap_tight_wall_ratio = tight_wall / cheap_wall
            wall_ratio_source = "calibration tight/cheap wall-time ratio on the representative subset"
    else:
        cheap_tight_wall_ratio = cheap_tight_ratio
        wall_ratio_source = ratio_source
    one_pass_cheap_core = ks_core
    one_pass_tight_core = ks_core * cheap_tight_ratio
    two_pass_core = one_pass_cheap_core + one_pass_tight_core
    one_pass_cheap_wall = ks_wall
    one_pass_tight_wall = ks_wall * cheap_tight_wall_ratio
    two_pass_wall = one_pass_cheap_wall + one_pass_tight_wall
    historical = HISTORICAL_M1["wall_seconds"]
    departure = two_pass_wall - historical
    multi_hour = two_pass_wall >= 2.0 * 3600.0
    few_minutes = two_pass_wall <= 15.0 * 60.0
    if few_minutes:
        decision = "run-full-batch"
        reason = "projected two-pass 1024² Cartesian batch finishes in a few minutes"
    elif multi_hour:
        decision = "defer-until-after-8"
        reason = (
            "projected two-pass 1024² Cartesian batch is a multi-hour inner-loop "
            "workload; defer the full batch until after #8 and hand these numbers to #8"
        )
    else:
        decision = "defer-until-after-8"
        reason = (
            "projected batch is longer than a few minutes; keep the gate closed "
            "and hand the profiled numbers to #8"
        )
    payload = {
        "from_size": size,
        "full_size": full_size,
        "pixel_scale": scale,
        "cheap": cheap,
        "tight": tight,
        "cheap_tight_ratio": cheap_tight_ratio,
        "cheap_tight_wall_ratio": cheap_tight_wall_ratio,
        "ratio_source": ratio_source,
        "wall_ratio_source": wall_ratio_source,
        "projected_cheap_pass_core_seconds": one_pass_cheap_core,
        "projected_tight_pass_core_seconds": one_pass_tight_core,
        "projected_cheap_pass_wall_seconds": one_pass_cheap_wall,
        "projected_tight_pass_wall_seconds": one_pass_tight_wall,
        "projected_two_pass_core_seconds": two_pass_core,
        "projected_two_pass_core_hours": core_hours(two_pass_core),
        "projected_two_pass_wall_seconds": two_pass_wall,
        "projected_two_pass_wall_hours": two_pass_wall / 3600.0,
        "workers": workers,
        "historical_m1": HISTORICAL_M1,
        "wall_seconds_minus_historical_m1": departure,
        "per_config": per_config,
        "gate": {
            "decision": decision,
            "reason": reason,
            "ran_full_two_pass_1024": False,
        },
        "assumptions": [
            f"pixel cost scales with resolution as ({full_size}/{size})² from the short matched cheap runs",
            ratio_source,
            wall_ratio_source,
            "wall time is projected from observed wall time at the same worker count, not from core-seconds divided by workers",
            "core-hours are projected from observed process CPU time",
            "captured pixels remain cheap because classification happens before integration",
            "the same worker count is used for the projection",
            "this projection is not a substitute for a measured full batch",
        ],
    }
    if measured_full is not None:
        payload["measured_full_config"] = measured_full
        measured_core = measured_full["kerr_schild"]["core_seconds"]
        short = next(row for row in matched["configs"] if row["name"] == measured_full["name"])
        projected = short["kerr_schild"]["core_seconds"] * scale
        payload["full_config_projection_ratio"] = (
            None if projected == 0.0 else measured_core / projected
        )
    return payload


def _time_call(fn, repeats: int = 1) -> float:
    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - started) / repeats


def measure_renderer_trace(camera, p_cov, *, rtol: float, atol: float) -> dict:
    """Trace one renderer ray and split Cartesian RHS time from the M1 tail.

    Cartesian RHS calls, Cartesian integration, and the M1 tail are counted
    on the same ``trace_launch`` workload, including handoff events and the
    Carter-conservation callback.
    """
    rhs_seconds = 0.0
    rhs_evals = 0
    integrate_seconds = 0.0
    cartesian_evals = 0
    tail_seconds = 0.0
    tail_evals = 0
    original_rhs = ks_integrator.hamiltonian_rhs
    original_integrate = ks_trace_mod.integrate_hamiltonian
    original_tail = ks_trace_mod.extend_to_infinity

    def counted_rhs(*args, **kwargs):
        nonlocal rhs_seconds, rhs_evals
        started = time.perf_counter()
        try:
            return original_rhs(*args, **kwargs)
        finally:
            rhs_seconds += time.perf_counter() - started
            rhs_evals += 1

    def counted_integrate(*args, **kwargs):
        nonlocal integrate_seconds, cartesian_evals
        started = time.perf_counter()
        result = None
        try:
            result = original_integrate(*args, **kwargs)
            return result
        finally:
            integrate_seconds += time.perf_counter() - started
            if result is not None:
                cartesian_evals += int(result.diagnostics.n_eval)

    def counted_tail(*args, **kwargs):
        nonlocal tail_seconds, tail_evals
        started = time.perf_counter()
        result = None
        try:
            result = original_tail(*args, **kwargs)
            return result
        finally:
            tail_seconds += time.perf_counter() - started
            if result is not None:
                tail_evals += int(result.get("n_eval", 0))

    ks_integrator.hamiltonian_rhs = counted_rhs
    ks_trace_mod.integrate_hamiltonian = counted_integrate
    ks_trace_mod.extend_to_infinity = counted_tail
    started = time.perf_counter()
    try:
        result = trace_launch(camera, p_cov, rtol=rtol, atol=atol)
    finally:
        ks_integrator.hamiltonian_rhs = original_rhs
        ks_trace_mod.integrate_hamiltonian = original_integrate
        ks_trace_mod.extend_to_infinity = original_tail
    trace_seconds = time.perf_counter() - started
    n_eval = 0 if result.diagnostics is None else int(result.diagnostics.n_eval)
    n_steps = 0 if result.diagnostics is None else int(result.diagnostics.n_steps)
    integrate_s = integrate_seconds if cartesian_evals or integrate_seconds else None
    rhs_share = None
    if integrate_s:
        rhs_share = rhs_seconds / integrate_s
    solver_overhead = None if integrate_s is None else integrate_s - rhs_seconds
    return {
        "result": result,
        "class": result.ray_class,
        "n_steps": n_steps,
        "n_eval": n_eval,
        "trace_launch_seconds": trace_seconds,
        "cartesian_integrate_seconds": integrate_s,
        "cartesian_rhs_seconds": rhs_seconds,
        "cartesian_rhs_evals": rhs_evals,
        "cartesian_n_eval": cartesian_evals,
        "tail_seconds": tail_seconds if tail_evals or tail_seconds else None,
        "tail_n_eval": tail_evals,
        "rhs_share_of_integrate": rhs_share,
        "solver_overhead_seconds": solver_overhead,
    }


def _mean_renderer_trace(camera, p_cov, *, rtol: float, atol: float, repeats: int) -> dict:
    records = [
        measure_renderer_trace(camera, p_cov, rtol=rtol, atol=atol)
        for _ in range(max(repeats, 1))
    ]
    last = records[-1]
    timed_keys = (
        "trace_launch_seconds",
        "cartesian_rhs_seconds",
        "tail_seconds",
        "solver_overhead_seconds",
    )
    averaged = dict(last)
    for key in timed_keys:
        values = [row[key] for row in records if row[key] is not None]
        averaged[key] = None if not values else sum(values) / len(values)
    integrate_values = [
        row["cartesian_integrate_seconds"]
        for row in records
        if row["cartesian_integrate_seconds"] is not None
    ]
    averaged["cartesian_integrate_seconds"] = (
        None if not integrate_values else sum(integrate_values) / len(integrate_values)
    )
    if averaged["cartesian_integrate_seconds"]:
        averaged["rhs_share_of_integrate"] = (
            averaged["cartesian_rhs_seconds"] / averaged["cartesian_integrate_seconds"]
        )
        averaged["solver_overhead_seconds"] = (
            averaged["cartesian_integrate_seconds"] - averaged["cartesian_rhs_seconds"]
        )
    else:
        averaged["rhs_share_of_integrate"] = None
        averaged["solver_overhead_seconds"] = None
    return averaged


def _profile_python_inner_loop(*, rtol: float, atol: float, repeats: int = 8) -> dict:
    """Break down Python/SciPy Cartesian cost on representative C0–C9 rays."""
    samples = []
    profile_blob = io.StringIO()
    profiler = cProfile.Profile()
    for name in ("C0", "C3", "C4", "C7"):
        cfg = CONFIGS[name]
        camera = configuration_camera(cfg)
        # Optical-axis pixel and a corner pixel.
        directions = _profile_rays(cfg)
        for label, direction in directions:
            launch = camera.launch(direction)
            geometry = camera.geometry
            x, y, z = camera.event.x, camera.event.y, camera.event.z
            p_cov = np.asarray(launch.p_cov, dtype=float)

            def camera_setup():
                configuration_camera(cfg)

            def launch_setup():
                camera.launch(direction)

            def constants_setup():
                constants_from_ks(geometry, x, y, z, p_cov)

            def rhs_setup():
                hamiltonian_rhs(
                    geometry, x, y, z, float(p_cov[0]), float(p_cov[1]), float(p_cov[2]), float(p_cov[3]),
                )

            def radius_setup():
                kerr_radius(x, y, z, geometry.a)

            def metric_deriv_setup():
                inverse_metric_and_derivatives(geometry, x, y, z)

            camera_s = _time_call(camera_setup, repeats)
            launch_s = _time_call(launch_setup, repeats)
            constants_s = _time_call(constants_setup, repeats)
            rhs_s = _time_call(rhs_setup, max(repeats * 20, 20))
            radius_s = _time_call(radius_setup, max(repeats * 20, 20))
            metric_s = _time_call(metric_deriv_setup, repeats)
            profiler.enable()
            result = trace_launch(camera, p_cov, rtol=rtol, atol=atol)
            profiler.disable()
            measured = _mean_renderer_trace(
                camera, p_cov, rtol=rtol, atol=atol, repeats=max(1, repeats // 2),
            )
            n_eval = measured["n_eval"]
            n_steps = measured["n_steps"]
            samples.append({
                "config": name,
                "ray": label,
                "class": result.ray_class,
                "n_steps": n_steps,
                "n_eval": n_eval,
                "camera_setup_seconds": camera_s,
                "launch_seconds": launch_s,
                "constants_seconds": constants_s,
                "hamiltonian_rhs_seconds": rhs_s,
                "kerr_radius_seconds": radius_s,
                "inverse_metric_and_derivatives_seconds": metric_s,
                "integrate_hamiltonian_seconds": measured["cartesian_integrate_seconds"],
                "trace_launch_seconds": measured["trace_launch_seconds"],
                "cartesian_rhs_seconds": measured["cartesian_rhs_seconds"],
                "cartesian_rhs_evals": measured["cartesian_rhs_evals"],
                "cartesian_n_eval": measured["cartesian_n_eval"],
                "tail_seconds": measured["tail_seconds"],
                "tail_n_eval": measured["tail_n_eval"],
                "rhs_share_of_integrate": measured["rhs_share_of_integrate"],
                "solver_overhead_seconds": measured["solver_overhead_seconds"],
            })
    stats = pstats.Stats(profiler, stream=profile_blob).sort_stats("cumulative")
    stats.print_stats(25)
    escaped = [item for item in samples if item["class"] == "escaped"]
    tail_values = [item["tail_seconds"] for item in escaped if item["tail_seconds"] is not None]
    tail_seconds = None if not tail_values else sum(tail_values) / len(tail_values)
    totals = {
        "hamiltonian_rhs_seconds": sum(item["hamiltonian_rhs_seconds"] for item in samples),
        "kerr_radius_seconds": sum(item["kerr_radius_seconds"] for item in samples),
        "inverse_metric_and_derivatives_seconds": sum(item["inverse_metric_and_derivatives_seconds"] for item in samples),
        "integrate_hamiltonian_seconds": sum(
            item["integrate_hamiltonian_seconds"] or 0.0 for item in samples
        ),
        "cartesian_rhs_seconds": sum(item["cartesian_rhs_seconds"] for item in samples),
        "cartesian_rhs_evals": sum(item["cartesian_rhs_evals"] for item in samples),
        "tail_seconds": sum(item["tail_seconds"] or 0.0 for item in samples),
        "tail_n_eval": sum(item["tail_n_eval"] for item in samples),
        "trace_launch_seconds": sum(item["trace_launch_seconds"] for item in samples),
        "camera_setup_seconds": sum(item["camera_setup_seconds"] for item in samples),
        "launch_seconds": sum(item["launch_seconds"] for item in samples),
        "constants_seconds": sum(item["constants_seconds"] for item in samples),
        "solver_overhead_seconds": sum(item["solver_overhead_seconds"] or 0.0 for item in samples),
    }
    integrate_total = totals["integrate_hamiltonian_seconds"]
    totals["rhs_share_of_integrate"] = (
        None if integrate_total == 0.0 else totals["cartesian_rhs_seconds"] / integrate_total
    )
    return {
        "backend": BACKEND_PYTHON,
        "kind": "python-reference",
        "rtol": rtol,
        "atol": atol,
        "samples": samples,
        "component_totals": totals,
        "tail_seconds": tail_seconds,
        "cprofile": profile_blob.getvalue(),
        "notes": [
            "hamiltonian_rhs micro-timings are isolated scalar-kernel calls",
            "inverse_metric_and_derivatives is the dense algebra path; the integrator uses the scalar kernel",
            "polar-cap / near-axis behaviour is sampled on C7 near-pole",
            "Cartesian RHS time, Cartesian RHS evals, Cartesian integrate time, and tail evals/time are measured on the same renderer trace_launch, including handoff events and the Carter-conservation callback",
            "solver overhead is Cartesian integrate time minus Cartesian RHS time on that same renderer integration",
        ],
    }


def _profile_rays(cfg: Configuration) -> list[tuple[str, np.ndarray]]:
    directions = [
        ("axis", local_direction(16, 16, 32, cfg.fov)),
        ("corner", local_direction(0, 0, 32, cfg.fov)),
    ]
    if cfg.name == "C7":
        directions.append(("near-pole", local_direction(16, 0, 32, cfg.fov)))
    return directions


def _mean_native_trace(native, camera, p_cov, *, rtol: float, atol: float, repeats: int) -> dict:
    records = []
    for _ in range(max(repeats, 1)):
        started = time.perf_counter()
        result = native.trace_launch(camera, p_cov, rtol=rtol, atol=atol)
        elapsed = time.perf_counter() - started
        diagnostics = result.get("diagnostics") or {}
        records.append({
            "result": result,
            "class": result["ray_class"],
            "n_steps": int(diagnostics.get("n_steps") or 0),
            "n_eval": int(diagnostics.get("n_eval") or 0),
            "trace_launch_seconds": elapsed,
        })
    last = dict(records[-1])
    last["trace_launch_seconds"] = sum(row["trace_launch_seconds"] for row in records) / len(records)
    return last


def _profile_native_inner_loop(*, rtol: float, atol: float, repeats: int = 8) -> dict:
    """Break down native C++20 cost on the same representative C0–C9 rays."""
    native = native_module()
    samples = []
    profile_blob = io.StringIO()
    profiler = cProfile.Profile()
    batch_seconds = []
    for name in ("C0", "C3", "C4", "C7"):
        cfg = CONFIGS[name]
        camera = native_configuration_camera(cfg)
        directions = _profile_rays(cfg)
        packed_directions = np.stack([direction for _label, direction in directions])
        packed_launches = np.stack([
            np.asarray(camera.launch(direction)["p_cov"], dtype=float)
            for _label, direction in directions
        ])

        def batch_setup():
            native.trace_batch(
                camera, packed_directions, workers=1, rtol=rtol, atol=atol,
            )

        def launch_batch_setup():
            native.trace_launch_batch(
                camera, packed_launches, workers=1, rtol=rtol, atol=atol,
            )

        batch_s = _time_call(batch_setup, max(1, repeats // 2))
        launch_batch_s = _time_call(launch_batch_setup, max(1, repeats // 2))
        batch_seconds.append({
            "config": name,
            "n_rays": len(directions),
            "trace_batch_seconds": batch_s,
            "trace_launch_batch_seconds": launch_batch_s,
        })
        for label, direction in directions:
            launch = camera.launch(direction)
            geometry = camera.geometry
            x, y, z = camera.event.x, camera.event.y, camera.event.z
            p_cov = np.asarray(launch["p_cov"], dtype=float)

            def camera_setup():
                native_configuration_camera(cfg)

            def launch_setup():
                camera.launch(direction)

            def constants_setup():
                native.constants_from_ks(geometry, x, y, z, p_cov)

            def rhs_setup():
                native.hamiltonian_rhs(geometry, x, y, z, p_cov)

            def radius_setup():
                native.kerr_radius(x, y, z, geometry.a)

            def metric_deriv_setup():
                native.inverse_metric_and_derivatives(geometry, x, y, z)

            camera_s = _time_call(camera_setup, repeats)
            launch_s = _time_call(launch_setup, repeats)
            constants_s = _time_call(constants_setup, repeats)
            rhs_s = _time_call(rhs_setup, max(repeats * 20, 20))
            radius_s = _time_call(radius_setup, max(repeats * 20, 20))
            metric_s = _time_call(metric_deriv_setup, repeats)
            profiler.enable()
            result = native.trace_launch(camera, p_cov, rtol=rtol, atol=atol)
            profiler.disable()
            measured = _mean_native_trace(
                native, camera, p_cov, rtol=rtol, atol=atol, repeats=max(1, repeats // 2),
            )
            samples.append({
                "config": name,
                "ray": label,
                "class": result["ray_class"],
                "n_steps": measured["n_steps"],
                "n_eval": measured["n_eval"],
                "camera_setup_seconds": camera_s,
                "launch_seconds": launch_s,
                "constants_seconds": constants_s,
                "hamiltonian_rhs_seconds": rhs_s,
                "kerr_radius_seconds": radius_s,
                "inverse_metric_and_derivatives_seconds": metric_s,
                "trace_launch_seconds": measured["trace_launch_seconds"],
            })
    stats = pstats.Stats(profiler, stream=profile_blob).sort_stats("cumulative")
    stats.print_stats(25)
    totals = {
        "hamiltonian_rhs_seconds": sum(item["hamiltonian_rhs_seconds"] for item in samples),
        "kerr_radius_seconds": sum(item["kerr_radius_seconds"] for item in samples),
        "inverse_metric_and_derivatives_seconds": sum(
            item["inverse_metric_and_derivatives_seconds"] for item in samples
        ),
        "trace_launch_seconds": sum(item["trace_launch_seconds"] for item in samples),
        "camera_setup_seconds": sum(item["camera_setup_seconds"] for item in samples),
        "launch_seconds": sum(item["launch_seconds"] for item in samples),
        "constants_seconds": sum(item["constants_seconds"] for item in samples),
        "trace_batch_seconds": sum(item["trace_batch_seconds"] for item in batch_seconds),
        "trace_launch_batch_seconds": sum(
            item["trace_launch_batch_seconds"] for item in batch_seconds
        ),
    }
    return {
        "backend": BACKEND_CPP,
        "kind": "native-cpp20",
        "rtol": rtol,
        "atol": atol,
        "samples": samples,
        "batches": batch_seconds,
        "component_totals": totals,
        "cprofile": profile_blob.getvalue(),
        "notes": [
            "native C++20 camera, launch, constants, Hamiltonian RHS, and DOP853 traces",
            "hamiltonian_rhs micro-timings are isolated native scalar-kernel calls",
            "inverse_metric_and_derivatives is the native dense algebra path",
            "polar-cap / near-axis behaviour is sampled on C7 near-pole",
            "full-trace timings call native trace_launch; batch timings call native trace_batch and trace_launch_batch",
            "this profile instruments the C++20 engine used by backend='cpp'",
        ],
    }


def profile_inner_loop(
    *, rtol: float, atol: float, repeats: int = 8, backend: str = BACKEND_PYTHON
) -> dict:
    """Break down Cartesian cost on representative C0–C9 rays."""
    backend = require_backend(backend)
    if backend == BACKEND_CPP:
        return _profile_native_inner_loop(rtol=rtol, atol=atol, repeats=repeats)
    return _profile_python_inner_loop(rtol=rtol, atol=atol, repeats=repeats)


def _m2_view(name: str) -> dict:
    for view in M2_VIEWS:
        if view["name"] == name:
            return view
    raise KeyError(name)


def render_m2_view(
    view: dict, size: int, rtol: float, atol: float, workers: int, backend: str = BACKEND_PYTHON
) -> dict:
    frame = render_frame(
        chart="kerr-schild",
        size=size,
        fov=M2_FOV,
        rtol=rtol,
        atol=atol,
        workers=workers,
        backend=backend,
        M=view["M"],
        a=view["a"],
        r_o=view["r"],
        theta_o=view["theta"],
        model=view["model"] if not (view["M"] == 0.0 and view["model"] == "static") else "zamo",
        beta=view["beta"],
        outward=view["outward"],
    )
    frame["name"] = view["name"]
    frame["note"] = view["note"]
    frame["outward"] = view["outward"]
    return frame


def estimate_m2_production(
    *,
    size: int,
    workers: int,
    cheap: dict,
    tight: dict,
    sample_names: tuple[str, ...] = M2_SAMPLE_NAMES,
    full_size: int = 1024,
    backend: str = BACKEND_PYTHON,
) -> dict:
    """Estimate the 17-view #19 production cost from a representative sample."""
    cheap_rows = []
    tight_rows = []
    for name in sample_names:
        view = _m2_view(name)
        cheap_frame = render_m2_view(view, size, cheap["rtol"], cheap["atol"], workers, backend)
        tight_frame = render_m2_view(view, size, tight["rtol"], tight["atol"], workers, backend)
        cheap_rows.append(public_metrics(cheap_frame) | {"note": view["note"], "outward": view["outward"]})
        tight_rows.append(public_metrics(tight_frame) | {"note": view["note"], "outward": view["outward"]})
    scale = (full_size / size) ** 2
    cheap_core_sample = sum(row["core_seconds"] for row in cheap_rows)
    tight_core_sample = sum(row["core_seconds"] for row in tight_rows)
    cheap_wall_sample = sum(row["wall_seconds"] for row in cheap_rows)
    tight_wall_sample = sum(row["wall_seconds"] for row in tight_rows)
    n_sample = max(len(sample_names), 1)
    n_views = len(M2_VIEWS)
    # Scale sample mean to 17 views, then to 1024², then both passes.
    cheap_mean = cheap_core_sample / n_sample
    tight_mean = tight_core_sample / n_sample
    cheap_wall_mean = cheap_wall_sample / n_sample
    tight_wall_mean = tight_wall_sample / n_sample
    cheap_min = min(row["core_seconds"] for row in cheap_rows)
    cheap_max = max(row["core_seconds"] for row in cheap_rows)
    cheap_wall_min = min(row["wall_seconds"] for row in cheap_rows)
    cheap_wall_max = max(row["wall_seconds"] for row in cheap_rows)
    projected_cheap = cheap_mean * n_views * scale
    projected_tight = tight_mean * n_views * scale
    projected_two = projected_cheap + projected_tight
    projected_cheap_wall = cheap_wall_mean * n_views * scale
    projected_tight_wall = tight_wall_mean * n_views * scale
    projected_two_wall = projected_cheap_wall + projected_tight_wall
    tight_cheap_core = tight_core_sample / max(cheap_core_sample, 1e-30)
    tight_cheap_wall = tight_wall_sample / max(cheap_wall_sample, 1e-30)
    low = (cheap_min * n_views * scale) * (1.0 + tight_cheap_core)
    high = (cheap_max * n_views * scale) * (1.0 + tight_cheap_core)
    low_wall = (cheap_wall_min * n_views * scale) * (1.0 + tight_cheap_wall)
    high_wall = (cheap_wall_max * n_views * scale) * (1.0 + tight_cheap_wall)
    return {
        "sample_size": size,
        "full_size": full_size,
        "n_views": n_views,
        "views": [view["name"] for view in M2_VIEWS],
        "sample_names": list(sample_names),
        "cheap": cheap,
        "tight": tight,
        "cheap_sample": cheap_rows,
        "tight_sample": tight_rows,
        "pixel_scale": scale,
        "projected_cheap_core_seconds": projected_cheap,
        "projected_tight_core_seconds": projected_tight,
        "projected_two_pass_core_seconds": projected_two,
        "projected_two_pass_core_hours": core_hours(projected_two),
        "projected_cheap_wall_seconds": projected_cheap_wall,
        "projected_tight_wall_seconds": projected_tight_wall,
        "projected_two_pass_wall_seconds": projected_two_wall,
        "projected_two_pass_wall_hours": projected_two_wall / 3600.0,
        "range_core_hours": [core_hours(low), core_hours(high)],
        "range_wall_hours": [low_wall / 3600.0, high_wall / 3600.0],
        "workers": workers,
        "assumptions": [
            "m2/ has no frozen D0–D11 table; views follow issue #19 plus the audit additions that make 17 frames",
            "flat controls use r_o = 10, matching m2.validate Minkowski cameras",
            "production resolution is 1024² with cheap and tight passes, matching the #19 plan",
            f"sample mean core-seconds and wall seconds at {size}² scale by ({full_size}/{size})²",
            "wall time is projected from observed wall time, not from core-seconds divided by workers",
            "the range uses the cheapest and dearest sampled views as per-view bounds",
            "D10 inward is capture-dominated; D10_outward and D11 carry the escaped near-horizon cost",
            "this estimate does not start the #19 production batch",
        ],
    }


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _append_python_profile(lines: list[str], profile: dict) -> None:
    """Write the Python/SciPy inner-loop breakdown."""
    totals = profile["component_totals"]
    lines.append(
        f"Camera setup {totals['camera_setup_seconds']:.4e} s, launch {totals['launch_seconds']:.4e} s, "
        f"constants {totals['constants_seconds']:.4e} s, scalar RHS kernel {totals['hamiltonian_rhs_seconds']:.4e} s, "
        f"kerr_radius {totals['kerr_radius_seconds']:.4e} s, dense metric derivatives "
        f"{totals['inverse_metric_and_derivatives_seconds']:.4e} s, Cartesian integrate "
        f"{totals['integrate_hamiltonian_seconds']:.4e} s, full trace {totals['trace_launch_seconds']:.4e} s."
    )
    if totals.get("cartesian_rhs_seconds") is not None:
        lines.append(
            f"Same-workload Cartesian RHS {totals['cartesian_rhs_seconds']:.4e} s "
            f"({totals.get('cartesian_rhs_evals', 0)} evals), "
            f"Cartesian integrate {totals['integrate_hamiltonian_seconds']:.4e} s, "
            f"RHS share {_fmt(totals.get('rhs_share_of_integrate'), 4)}, "
            f"solver overhead {_fmt(totals.get('solver_overhead_seconds'), 4)} s, "
            f"M1 tail {totals.get('tail_seconds', 0.0):.4e} s "
            f"({totals.get('tail_n_eval', 0)} evals)."
        )
    if profile.get("tail_seconds") is not None:
        lines.append(
            f"Mean M1 tail on escaped profiled rays, from the same renderer traces: "
            f"{profile['tail_seconds']:.4e} s."
        )
    for note in profile.get("notes", []):
        lines.append(f"- {note}")
    if profile.get("remeasured_git_revision"):
        lines.append(
            f"- Profile remeasured at `{profile['remeasured_git_revision']}` after the "
            "same-workload RHS/tail instrumentation fix. Other sections keep the original short-run measurements."
        )
    lines.extend([
        "",
        "| Config | Ray | Class | Steps | nfev | Cartesian RHS evals | Tail evals | Trace (s) | Integrate (s) | Cartesian RHS (s) | Tail (s) | RHS share |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sample in profile["samples"]:
        lines.append(
            f"| {sample['config']} | {sample['ray']} | {sample['class']} | {sample['n_steps']} | "
            f"{sample['n_eval']} | {sample.get('cartesian_rhs_evals', 0)} | {sample.get('tail_n_eval', 0)} | "
            f"{sample['trace_launch_seconds']:.4e} | "
            f"{_fmt(sample['integrate_hamiltonian_seconds'], 4)} | "
            f"{_fmt(sample.get('cartesian_rhs_seconds'), 4)} | "
            f"{_fmt(sample.get('tail_seconds'), 4)} | "
            f"{_fmt(sample.get('rhs_share_of_integrate'), 4)} |"
        )
    lines.extend(["", "cProfile cumulative top entries:", "", "```", profile["cprofile"].rstrip(), "```"])


def write_markdown(payload: dict) -> str:
    hw = payload["hardware"]
    lines = [
        "# M3.4 Cartesian timing baseline",
        "",
        "Short matched measurements of the Boyer–Lindquist M1 path and the validated Cartesian Kerr–Schild path. Historical M1 numbers are labelled separately.",
        f"Cartesian backend: `{payload.get('backend', BACKEND_PYTHON)}`.",
        "",
        "## Hardware and software",
        "",
        f"- CPU: {hw['cpu_model']}",
        f"- Logical cores: {hw.get('logical_cores', hw['cpu_count'])}",
        f"- Physical cores: {hw.get('physical_cores', hw['cpu_count'])}",
        f"- Workers: {hw['workers']}",
        f"- Git revision: `{hw['git_revision']}`",
        f"- Master commit: `{hw.get('master_commit')}`",
        f"- Python: {hw['python']}",
        f"- NumPy: {hw['numpy']}",
        f"- SciPy: {hw['scipy']}",
        f"- Compiler: {(hw.get('compiler') or {}).get('version') or 'n/a'}",
        f"- Backend: {payload.get('backend', BACKEND_PYTHON)}",
        f"- Cache state: {hw['cache_state']}",
        f"- Platform: {hw['platform']}",
        "",
        "## Cartesian cheap calibration",
        "",
        f"Reference: Cartesian tight `rtol={payload['calibration']['reference']['rtol']}`, `atol={payload['calibration']['reference']['atol']}`.",
        f"Rule: {payload['calibration']['rule']}.",
        f"Calibration resolution: {payload['calibration']['size']}² on {', '.join(payload['calibration']['configs'])}.",
        "",
    ]
    chosen = payload["calibration"]["chosen"]
    if chosen is None:
        lines.append("No cheap candidate met the pixel rule.")
    else:
        lines.append(
            f"Chosen Cartesian cheap tolerance: `{chosen['name']}` "
            f"`rtol={chosen['rtol']}`, `atol={chosen['atol']}`."
        )
    lines.extend(["", "| Candidate | rtol | atol | Pass | Wall (s) |", "|---|---:|---:|---|---:|"])
    for row in payload["calibration"]["candidates"]:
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
    lines.extend(["", "## Short matched runs", ""])
    matched = payload["matched"]
    lines.append(
        f"Resolution {matched['size']}², cheap `rtol={matched['rtol']}`, `atol={matched['atol']}`, "
        f"{matched['workers']} workers. Both paths traced the same C0–C9 cameras."
    )
    lines.extend([
        "",
        "| Config | Path | Wall (s) | Core-hours | ms/pixel | ms/escaped | Steps | nfev | Escaped | Captured | Unresolved |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in matched["configs"]:
        for path, key in (("KS", "kerr_schild"), ("BL", "boyer_lindquist")):
            metrics = row[key]
            per_pix = None if metrics["seconds_per_pixel_core"] is None else 1e3 * metrics["seconds_per_pixel_core"]
            per_esc = None if metrics["seconds_per_escaped_core"] is None else 1e3 * metrics["seconds_per_escaped_core"]
            lines.append(
                f"| {row['name']} | {path} | {metrics['wall_seconds']:.3f} | {metrics['core_hours']:.5f} | "
                f"{_fmt(per_pix, 4)} | {_fmt(per_esc, 4)} | {metrics['n_steps']} | {metrics['n_eval']} | "
                f"{metrics['n_escaped']} | {metrics['n_captured']} | {metrics['n_unresolved']} |"
            )
        cmp_ = row["comparison"]
        ang = cmp_["angular"]["max_rad"]
        lines.append(
            f"| {row['name']} | compare | | | | | | | off={cmp_['off_edge']} on={cmp_['on_edge']}/{cmp_['n_edge']} "
            f"class={cmp_['class_mask_diffs']} max ang={_fmt(ang, 3)} | | |"
        )
    if payload.get("full_config"):
        full = payload["full_config"]
        lines.extend(["", f"## Measured {full['size']}² {full['name']}", ""])
        for path, key in (("KS", "kerr_schild"), ("BL", "boyer_lindquist")):
            metrics = full[key]
            lines.append(
                f"- {path}: wall {metrics['wall_seconds']:.3f} s, core-hours {metrics['core_hours']:.5f}, "
                f"escaped {metrics['n_escaped']}, captured {metrics['n_captured']}, "
                f"unresolved {metrics['n_unresolved']}, nfev {metrics['n_eval']}"
            )
        cmp_ = full["comparison"]
        lines.append(
            f"- Comparison: off-edge {cmp_['off_edge']}, on-edge {cmp_['on_edge']}/{cmp_['n_edge']}, "
            f"class-mask diffs {cmp_['class_mask_diffs']}, unresolved KS/BL "
            f"{cmp_['unresolved_a']}/{cmp_['unresolved_b']}, max angular error {_fmt(cmp_['angular']['max_rad'], 3)} rad"
        )
    proj = payload["projection"]
    lines.extend([
        "",
        "## Gate for the full 1024² two-pass batch",
        "",
        f"- Projected Cartesian cheap pass: {proj['projected_cheap_pass_core_seconds']:.1f} core-seconds",
        f"- Projected Cartesian tight pass: {proj['projected_tight_pass_core_seconds']:.1f} core-seconds",
        f"- Projected two-pass total: {proj['projected_two_pass_wall_seconds']:.1f} s wall "
        f"({proj['projected_two_pass_wall_hours']:.2f} h) on {proj['workers']} workers, "
        f"{proj['projected_two_pass_core_hours']:.2f} core-hours",
        f"- Historical M1 budget: {HISTORICAL_M1['wall_seconds']} s / {HISTORICAL_M1['wall_hours']} h on {HISTORICAL_M1['cores']} cores",
        f"- Departure from historical M1 wall time: {proj['wall_seconds_minus_historical_m1']:.1f} s",
        f"- Gate decision: **{proj['gate']['decision']}**",
        f"- {proj['gate']['reason']}",
        "- Full two-pass 1024² C0–C9 Cartesian batch was not run in this report.",
        "",
        "Assumptions:",
    ])
    for item in proj["assumptions"]:
        lines.append(f"- {item}")
    profile = payload["profile"]
    profile_backend = profile.get("backend", payload.get("backend", BACKEND_PYTHON))
    if profile_backend == BACKEND_CPP:
        lines.extend(["", "## Inner-loop profile (native C++20)", ""])
        totals = profile["component_totals"]
        lines.append(
            f"Native camera setup {totals['camera_setup_seconds']:.4e} s, launch "
            f"{totals['launch_seconds']:.4e} s, constants {totals['constants_seconds']:.4e} s, "
            f"scalar RHS kernel {totals['hamiltonian_rhs_seconds']:.4e} s, kerr_radius "
            f"{totals['kerr_radius_seconds']:.4e} s, dense metric derivatives "
            f"{totals['inverse_metric_and_derivatives_seconds']:.4e} s, full native trace "
            f"{totals['trace_launch_seconds']:.4e} s, native trace_batch "
            f"{totals.get('trace_batch_seconds', 0.0):.4e} s, native trace_launch_batch "
            f"{totals.get('trace_launch_batch_seconds', 0.0):.4e} s."
        )
        for note in profile.get("notes", []):
            lines.append(f"- {note}")
        lines.extend([
            "",
            "| Config | Ray | Class | Steps | nfev | Native trace (s) | Launch (s) | RHS kernel (s) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for sample in profile["samples"]:
            lines.append(
                f"| {sample['config']} | {sample['ray']} | {sample['class']} | {sample['n_steps']} | "
                f"{sample['n_eval']} | {sample['trace_launch_seconds']:.4e} | "
                f"{sample['launch_seconds']:.4e} | {sample['hamiltonian_rhs_seconds']:.4e} |"
            )
        if profile.get("batches"):
            lines.extend([
                "",
                "| Config | Rays | Native trace_batch (s) | Native trace_launch_batch (s) |",
                "|---|---:|---:|---:|",
            ])
            for row in profile["batches"]:
                lines.append(
                    f"| {row['config']} | {row['n_rays']} | {row['trace_batch_seconds']:.4e} | "
                    f"{row['trace_launch_batch_seconds']:.4e} |"
                )
        lines.extend([
            "",
            "cProfile cumulative top entries for native C++20 traces:",
            "",
            "```",
            profile["cprofile"].rstrip(),
            "```",
        ])
        python_reference = payload.get("python_reference_profile")
        if python_reference is not None:
            lines.extend(["", "## Python-reference inner-loop profile", ""])
            lines.append(
                "Python/SciPy reference profile, labelled separately from the native C++20 run."
            )
            _append_python_profile(lines, python_reference)
    else:
        lines.extend(["", "## Inner-loop profile", ""])
        _append_python_profile(lines, profile)
    m2 = payload["m2"]
    lines.extend([
        "",
        "## M2 #19 cost estimate",
        "",
        f"Sampled views: {', '.join(m2['sample_names'])} at {m2['sample_size']}².",
        f"Projected 17-view two-pass 1024² cost: {m2['projected_two_pass_wall_hours']:.2f} h wall, "
        f"{m2['projected_two_pass_core_hours']:.2f} core-hours.",
        f"Range: {m2['range_wall_hours'][0]:.2f}–{m2['range_wall_hours'][1]:.2f} wall-hours, "
        f"{m2['range_core_hours'][0]:.2f}–{m2['range_core_hours'][1]:.2f} core-hours.",
        "",
        "Assumptions:",
    ])
    for item in m2["assumptions"]:
        lines.append(f"- {item}")
    lines.extend(["", "| View | Pass | Wall (s) | Core-hours | Escaped | Captured | Unresolved |", "|---|---|---:|---:|---:|---:|---:|"])
    for row in m2["cheap_sample"]:
        lines.append(
            f"| {row['name']} | cheap | {row['wall_seconds']:.3f} | {row['core_hours']:.5f} | "
            f"{row['n_escaped']} | {row['n_captured']} | {row['n_unresolved']} |"
        )
    for row in m2["tight_sample"]:
        lines.append(
            f"| {row['name']} | tight | {row['wall_seconds']:.3f} | {row['core_hours']:.5f} | "
            f"{row['n_escaped']} | {row['n_captured']} | {row['n_unresolved']} |"
        )
    handoff = payload["handoff"]
    lines.extend([
        "",
        "## Handoff to #8",
        "",
        f"- Optimization worthwhile: {handoff['optimization_worthwhile']}",
        f"- Assessment: {handoff['assessment']}",
        f"- Validation: {handoff['validation']}",
        "- Remaining uncertainty:",
    ])
    for item in handoff["uncertainty"]:
        lines.append(f"  - {item}")
    lines.extend(["", "Reproducible commands:", ""])
    for command in handoff["commands"]:
        lines.append(f"    {command}")
    lines.append("")
    return "\n".join(lines)


def json_ready(payload: dict) -> dict:
    """Drop non-serialisable leftovers; the payload is already metrics-only."""
    return payload


def run_benchmark(
    *,
    fast: bool = False,
    workers: int | None = None,
    match_size: int | None = None,
    calibration_size: int | None = None,
    full_size: int = 1024,
    full_config: str = "C0",
    m2_size: int | None = None,
    skip_1024: bool = False,
    backend: str = BACKEND_PYTHON,
) -> dict:
    backend = require_backend(backend)
    workers = default_workers(workers)
    cache_state = (
        "cold process start; no field-archive resume; frames rendered in memory only"
    )
    hardware = hardware_record(workers, cache_state)
    if fast:
        match_size = 8 if match_size is None else match_size
        calibration_size = 8 if calibration_size is None else calibration_size
        m2_size = 8 if m2_size is None else m2_size
        configs = ("C0", "C3")
        calibration_configs = ("C3",)
        candidates = CHEAP_CANDIDATES[1:3]
        sample_names = ("D10", "D10_outward")
        skip_1024 = True
        profile_repeats = 2
    else:
        match_size = 128 if match_size is None else match_size
        calibration_size = 64 if calibration_size is None else calibration_size
        m2_size = 32 if m2_size is None else m2_size
        configs = CONFIG_ORDER
        calibration_configs = CALIBRATION_CONFIGS
        candidates = CHEAP_CANDIDATES
        sample_names = M2_SAMPLE_NAMES
        profile_repeats = 6

    print("calibrating Cartesian cheap tolerance", file=sys.stderr, flush=True)
    calibration = calibrate_cheap(
        size=calibration_size,
        workers=workers,
        configs=calibration_configs,
        candidates=candidates,
        backend=backend,
    )
    if calibration["chosen"] is None:
        cheap = {"name": "tight-fallback", "rtol": TIGHT["rtol"], "atol": TIGHT["atol"]}
    else:
        cheap = calibration["chosen"]
    tight_core = sum(
        calibration["tight_metrics"][name]["core_seconds"] for name in calibration_configs
    )
    tight_wall = sum(
        calibration["tight_metrics"][name]["wall_seconds"] for name in calibration_configs
    )
    cheap_core = None
    if calibration["chosen"] is not None:
        chosen_row = next(row for row in calibration["candidates"] if row["name"] == calibration["chosen"]["name"])
        cheap_core = chosen_row["core_seconds"]
        cheap = cheap | {"core_seconds": cheap_core, "wall_seconds": chosen_row["wall_seconds"]}

    print("running short matched C0–C9 frames", file=sys.stderr, flush=True)
    matched = matched_runs(
        size=match_size,
        workers=workers,
        rtol=cheap["rtol"],
        atol=cheap["atol"],
        configs=configs,
        backend=backend,
    )
    matched["calibration_tight_core_seconds"] = tight_core
    matched["calibration_tight_wall_seconds"] = tight_wall

    measured_full = None
    if not skip_1024:
        print(f"rendering measured {full_size}² {full_config}", file=sys.stderr, flush=True)
        cfg = CONFIGS[full_config]
        ks = render_configuration_frame(cfg, full_size, cheap["rtol"], cheap["atol"], workers, "kerr-schild", backend)
        bl = render_configuration_frame(cfg, full_size, cheap["rtol"], cheap["atol"], workers, "boyer-lindquist")
        measured_full = {
            "name": full_config,
            "size": full_size,
            "kerr_schild": public_metrics(ks),
            "boyer_lindquist": public_metrics(bl),
            "comparison": compare_frames(ks, bl),
        }

    projection = project_full_batch(
        matched,
        full_size=full_size,
        measured_full=measured_full,
        cheap=cheap,
        tight=TIGHT,
        workers=workers,
    )
    print(f"profiling Cartesian inner loop ({backend})", file=sys.stderr, flush=True)
    profile = profile_inner_loop(
        rtol=cheap["rtol"], atol=cheap["atol"], repeats=profile_repeats, backend=backend
    )
    print("sampling M2 production views", file=sys.stderr, flush=True)
    m2 = estimate_m2_production(
        size=m2_size,
        workers=workers,
        cheap=cheap,
        tight=TIGHT,
        sample_names=sample_names,
        full_size=full_size,
        backend=backend,
    )
    ks_slower = []
    for row in matched["configs"]:
        ks_wall = row["kerr_schild"]["wall_seconds"]
        bl_wall = row["boyer_lindquist"]["wall_seconds"]
        if bl_wall > 0.0:
            ks_slower.append(ks_wall / bl_wall)
    ratio = None if not ks_slower else sum(ks_slower) / len(ks_slower)
    worthwhile = projection["gate"]["decision"] != "run-full-batch"
    assessment = _handoff_assessment(backend, worthwhile)
    if ratio is not None:
        assessment += f" Mean KS/BL wall-time ratio on the short matched runs is {ratio:.3f}."
    payload = {
        "issue": 35,
        "backend": backend,
        "hardware": hardware,
        "calibration": calibration,
        "cheap": cheap,
        "tight": TIGHT,
        "matched": matched,
        "full_config": measured_full,
        "projection": projection,
        "profile": profile,
        "m2": m2,
        "handoff": {
            "optimization_worthwhile": worthwhile,
            "assessment": assessment,
            "validation": _handoff_validation(backend),
            "uncertainty": [
                "1024² cost is projected from 128² (or the fast size) plus one measured 1024² config when that run is enabled",
                "tight/cheap ratio is taken from the calibration subset, not from a full C0–C9 tight pass",
                "M2 production views are not frozen in m2/; the 17-view table is reconstructed from #19",
                "near-horizon D10/D11 costs can move if unresolved or whirling rays appear at 1024²",
                "this machine's CPU and 4-worker pool may differ from the historical M1 host",
            ],
            "commands": _handoff_commands(backend),
        },
    }
    return payload


def _handoff_assessment(backend: str, worthwhile: bool) -> str:
    if backend == BACKEND_CPP:
        if worthwhile:
            return (
                "The projected Cartesian 1024² two-pass C0–C9 batch is a multi-hour inner-loop "
                "workload on this machine, so a faster integrator in #8 looks worthwhile before "
                "#19. The native C++20 Hamiltonian RHS and DOP853 integrator dominate the Cartesian trace."
            )
        return (
            "The projected native C++20 batch already finishes in a few minutes; #8 may still "
            "measure a speed-up, but it is not required to unblock a short production run."
        )
    if worthwhile:
        return (
            "The projected Cartesian 1024² two-pass C0–C9 batch is a multi-hour inner-loop "
            "workload on this machine, so a faster integrator in #8 looks worthwhile before "
            "#19. The scalar Hamiltonian RHS and SciPy DOP853 dominate the Cartesian trace."
        )
    return (
        "The projected batch already finishes in a few minutes; #8 may still measure a "
        "speed-up, but it is not required to unblock a short production run."
    )


def _handoff_validation(backend: str) -> str:
    if backend == BACKEND_CPP:
        return (
            "Any #8 fast path must keep the native C++20 engine comparable to the plain "
            "NumPy/SciPy Cartesian reference, match ray classes away from the shadow edge, "
            "and pass the frozen #34 suite (`python3 -m m3.validate --backend cpp`) plus "
            "M1 R1–R5 / V1–V13 and #18. Independent physical accuracy is required; uniform "
            "1e-12 rad matching near the shadow edge is not."
        )
    return (
        "Any #8 fast path must keep the plain NumPy/SciPy Cartesian integrator as "
        "the reference, match ray classes away from the shadow edge, and pass the "
        "frozen #34 suite (`python3 -m m3.validate`) plus M1 R1–R5 / V1–V13 and #18. "
        "Independent physical accuracy is required; uniform 1e-12 rad matching near "
        "the shadow edge is not."
    )


def _handoff_commands(backend: str) -> list[str]:
    if backend == BACKEND_CPP:
        return [
            "python3 -m m3.benchmark --backend cpp",
            "python3 -m m3.benchmark --fast --backend cpp",
            "python3 -m m3.validate --backend cpp",
            "python3 -m pytest tests/test_m3_benchmark.py",
        ]
    return [
        "python3 -m m3.benchmark",
        "python3 -m m3.benchmark --fast",
        "python3 -m m3.validate",
        "python3 -m pytest tests/test_m3_benchmark.py",
    ]


def write_reports(payload: dict, markdown: Path, json_path: Path) -> None:
    markdown.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(write_markdown(payload))
    json_path.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="tiny grids for CI-sized smoke runs")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--match-size", type=int, default=None)
    parser.add_argument("--calibration-size", type=int, default=None)
    parser.add_argument("--m2-size", type=int, default=None)
    parser.add_argument("--full-size", type=int, default=1024)
    parser.add_argument("--full-config", default="C0")
    parser.add_argument("--skip-1024", action="store_true")
    parser.add_argument("--backend", choices=("python", "cpp"), default="python")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "m3_timing.md")
    parser.add_argument("--json", type=Path, default=ROOT / "reports" / "m3_timing.json")
    args = parser.parse_args(argv)
    payload = run_benchmark(
        fast=args.fast,
        workers=args.workers,
        match_size=args.match_size,
        calibration_size=args.calibration_size,
        full_size=args.full_size,
        full_config=args.full_config,
        m2_size=args.m2_size,
        skip_1024=args.skip_1024,
        backend=args.backend,
    )
    write_reports(payload, args.output, args.json)
    print(write_markdown(payload), end="")
    return 0 if payload["calibration"]["chosen"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
