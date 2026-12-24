"""Parallel 8-bit renders of one configuration.

Captured pixels are not integrated: their class comes from Carter's radial
potential inside ``trace_pinhole``. Escaped pixels are integrated at the
requested tolerance and coloured from the asymptotic sky.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from simularity.bl.geodesic.board import class_value
from simularity.bl.geodesic.camera import build_tetrad
from simularity.bl.geodesic.configs import Configuration
from simularity.bl.geodesic.workers import render_band

# Same unresolved-population rule as V12. A flat frame has no critical curve,
# so any unresolved pixel fails. These limits are the plan's, not a tighter bar.
UNRESOLVED_FRACTION = 1e-4
UNRESOLVED_CURVE_RAD = 1e-6
UNRESOLVED_CLASS = class_value("unresolved")


def render_configuration(
    cfg: Configuration,
    width: int,
    height: int,
    rtol: float,
    atol: float,
    workers: int | None = None,
    band_rows: int = 8,
) -> dict:
    # Invalid black-hole or camera parameters are not unresolved pixels.
    build_tetrad(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
    if workers is None:
        workers = os.cpu_count() or 1
    bands = []
    for j0 in range(0, height, band_rows):
        bands.append({
            "M": cfg.M,
            "a": cfg.a,
            "charge": cfg.charge,
            "r_o": cfg.r_o,
            "theta": cfg.theta_o,
            "phi": cfg.phi_o,
            "fov": cfg.fov,
            "flat": cfg.flat,
            "width": width,
            "height": height,
            "j0": j0,
            "j1": min(height, j0 + band_rows),
            "rtol": rtol,
            "atol": atol,
        })
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    totals = {
        "n_captured": 0,
        "n_critical": 0,
        "n_escaped": 0,
        "n_unresolved": 0,
        "max_h": 0.0,
        "max_k_rel": 0.0,
        "max_k_abs_dimless": 0.0,
        "max_k_abs_small": 0.0,
        "max_flat": 0.0,
        "n_steps": 0,
        "seconds": 0.0,
        "scipy": None,
        "rtol_effective": None,
        "unresolved": [],
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for band in pool.map(render_band, bands, chunksize=1):
            j0 = band["j0"]
            rows = band["j1"] - j0 if "j1" in band else len(band["mask"]) // width
            # The worker does not return j1. Recover the row count from the mask.
            rows = len(band["mask"]) // width
            block_rgb = np.frombuffer(band["rgb"], dtype=np.uint8).reshape(rows, width, 3)
            block_mask = np.frombuffer(band["mask"], dtype=np.uint8).reshape(rows, width)
            rgb[j0:j0 + rows] = block_rgb
            mask[j0:j0 + rows] = block_mask
            totals["n_captured"] += band["n_captured"]
            totals["n_critical"] += band["n_critical"]
            totals["n_escaped"] += band["n_escaped"]
            totals["n_unresolved"] += band["n_unresolved"]
            totals["max_h"] = max(totals["max_h"], band["max_h"])
            totals["max_k_rel"] = max(totals["max_k_rel"], band["max_k_rel"])
            totals["max_k_abs_dimless"] = max(totals["max_k_abs_dimless"], band["max_k_abs_dimless"])
            totals["max_k_abs_small"] = max(totals["max_k_abs_small"], band.get("max_k_abs_small", 0.0))
            if band["max_flat"] is not None:
                totals["max_flat"] = max(totals["max_flat"], band["max_flat"])
            totals["n_steps"] += band["n_steps"]
            totals["seconds"] += band["seconds"]
            totals["unresolved"].extend(band["unresolved"])
            totals["scipy"] = band["scipy"] or totals["scipy"]
            totals["rtol_effective"] = band["rtol_effective"]
    totals["rgb"] = rgb
    totals["mask"] = mask
    totals["rtol_requested"] = rtol
    totals["atol"] = atol
    # seconds above is the sum of worker times (core-seconds). Wall time is
    # recorded by the caller.
    totals["core_seconds"] = totals["seconds"]
    return totals


def shadow_edge(mask: np.ndarray) -> np.ndarray:
    """Pixels with an 8-neighbour of a different capture/escape class.

    Unresolved (128) counts as its own class, so a failed pixel next to an
    ordinary one is on the edge set used by the render comparison.
    """
    edge = np.zeros(mask.shape, dtype=bool)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            shifted = np.zeros_like(mask)
            src_j = slice(max(0, -dj), mask.shape[0] - max(0, dj))
            src_i = slice(max(0, -di), mask.shape[1] - max(0, di))
            dst_j = slice(max(0, dj), max(0, dj) + (src_j.stop - src_j.start))
            dst_i = slice(max(0, di), max(0, di) + (src_i.stop - src_i.start))
            shifted[dst_j, dst_i] = mask[src_j, src_i]
            present = np.zeros(mask.shape, dtype=bool)
            present[dst_j, dst_i] = True
            edge |= present & (shifted != mask)
    return edge


def colour_difference(rgb_a: np.ndarray, rgb_b: np.ndarray, edge: np.ndarray) -> dict:
    differ = np.any(rgb_a != rgb_b, axis=2)
    off = int(np.count_nonzero(differ & ~edge))
    on = int(np.count_nonzero(differ & edge))
    n_edge = int(np.count_nonzero(edge))
    return {"off_edge": off, "on_edge": on, "n_edge": n_edge}


def unresolved_population(cfg: Configuration, image: dict) -> dict:
    """V12 unresolved-population check for one finished frame.

    ``problem`` is None only when the recorded count, the class mask and the
    listed pixels are the same set, that count is at most 1e-4 of the frame,
    and every unresolved pixel lies within 1e-6 rad of the critical curve.
    A flat configuration has no curve, so any unresolved pixel is too far.
    """
    mask = np.asarray(image["mask"])
    height, width = mask.shape[:2]
    listed = [(int(i), int(j)) for i, j in (image.get("unresolved") or [])]
    n_field = int(image.get("n_unresolved") or 0)
    mask_pixels = [(int(i), int(j)) for j, i in np.argwhere(mask == UNRESOLVED_CLASS)]
    pixels = width * height
    fraction = n_field / pixels if pixels else 1.0
    far = 0
    if listed and not cfg.flat:
        from simularity.bl.geodesic.camera import pinhole_xy
        from simularity.bl.geodesic.critical import build_curve

        curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, charge=cfg.charge)
        for i, j in listed:
            x, y = pinhole_xy(i, j, width, height, cfg.fov)
            alpha = math.atan2(math.hypot(x, y), 1.0)
            psi = math.atan2(y, x)
            if abs(alpha - curve.alpha_at(psi)) > UNRESOLVED_CURVE_RAD:
                far += 1
    elif listed and cfg.flat:
        far = len(listed)
    problem = None
    if n_field != len(mask_pixels) or len(listed) != n_field or set(listed) != set(mask_pixels):
        problem = (
            f"unresolved population inconsistent: field={n_field} "
            f"mask={len(mask_pixels)} listed={len(listed)}"
        )
    elif fraction > UNRESOLVED_FRACTION:
        problem = f"unresolved fraction {fraction:.3e} exceeds 1e-4"
    elif far:
        if cfg.flat:
            problem = "unresolved pixels in a flat configuration"
        else:
            problem = f"{far} unresolved pixels farther than 1e-6 rad from the critical curve"
    return {"fraction": fraction, "far": far, "problem": problem}
