"""Wall-time benchmark for physical-sky sampling and star-quad projection.

``python3 -m simularity.sky --benchmark --size 512`` times the Python
reference against the C++20 helpers on an offline synthetic sky. Automated
pytest keeps a smaller grid so the unit suite stays fast.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from simularity.sky.backend import BACKEND_CPP, BACKEND_PYTHON, native_available
from simularity.sky.milkyway import synthetic_marker_map
from simularity.sky.render import render_physical_sky


def synthetic_star_field(n_stars: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(int(n_stars), 3))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    flux = rng.uniform(0.05, 1.0, size=int(n_stars))
    return vectors, flux


def _time_render(size: int, backend: str, workers: int, n_stars: int) -> dict:
    sky = synthetic_marker_map(180.0, 0.0, width=256, height=128, peak=1.5)
    stars, flux = synthetic_star_field(n_stars)
    start = time.perf_counter()
    payload = render_physical_sky(
        size,
        math.radians(40.0),
        sky,
        stars,
        flux,
        g_sky=1.15,
        background_teff_k=4500.0,
        backend=backend,
        workers=workers,
        lens="unlensed",
    )
    elapsed = time.perf_counter() - start
    return {
        "backend": backend,
        "size": int(size),
        "workers": int(workers),
        "n_stars": int(n_stars),
        "wall_time_s": float(elapsed),
        "integrated_star_flux": float(payload["integrated_star_flux"]),
        "peak_star_pixel": list(payload["peak_star_pixel"]),
        "background_y_sum": float(np.sum(payload["background_xyz"][..., 1])),
    }


def run_benchmark(
    *,
    size: int = 512,
    n_stars: int = 20000,
    workers: int | None = None,
    include_python: bool = True,
) -> dict:
    workers = 1 if workers is None else int(workers)
    cpp = None
    python = None
    if native_available():
        cpp = _time_render(size, BACKEND_CPP, workers, n_stars)
    if include_python:
        python = _time_render(size, BACKEND_PYTHON, 1, n_stars)
    speedup = None
    if cpp is not None and python is not None and cpp["wall_time_s"] > 0.0:
        speedup = python["wall_time_s"] / cpp["wall_time_s"]
    return {
        "size": int(size),
        "n_stars": int(n_stars),
        "workers": workers,
        "python": python,
        "cpp": cpp,
        "speedup": speedup,
        "native_available": native_available(),
    }


def format_report(payload: dict) -> str:
    lines = [
        f"physical-sky render benchmark {payload['size']}x{payload['size']}",
        f"stars: {payload['n_stars']}",
        f"workers: {payload['workers']}",
    ]
    if payload.get("python"):
        lines.append(f"python wall time: {payload['python']['wall_time_s']:.4f} s")
        lines.append(
            f"python integrated star flux: {payload['python']['integrated_star_flux']:.8g}"
        )
    if payload.get("cpp"):
        lines.append(f"cpp wall time: {payload['cpp']['wall_time_s']:.4f} s")
        lines.append(f"cpp integrated star flux: {payload['cpp']['integrated_star_flux']:.8g}")
    if payload.get("speedup") is not None:
        lines.append(f"speedup: {payload['speedup']:.2f}x")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m simularity.sky",
        description="Physical-sky sampling benchmark and native fast-path timing",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="time a synthetic physical-sky render on the Python and C++ backends",
    )
    parser.add_argument("--size", type=int, default=512, help="square frame width in pixels")
    parser.add_argument("--stars", type=int, default=20000, help="synthetic catalog size")
    parser.add_argument("--workers", type=int, default=1, help="native worker count")
    parser.add_argument(
        "--cpp-only",
        action="store_true",
        help="skip the Python reference timing",
    )
    parser.add_argument("--json", type=Path, help="optional JSON output path")
    args = parser.parse_args(argv)
    if not args.benchmark:
        parser.error("pass --benchmark to run the physical-sky timing helper")
    if args.size < 1 or args.stars < 0 or args.workers < 1:
        parser.error("size and workers must be positive and stars must be non-negative")
    payload = run_benchmark(
        size=args.size,
        n_stars=args.stars,
        workers=args.workers,
        include_python=not args.cpp_only,
    )
    text = format_report(payload)
    sys.stdout.write(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0
