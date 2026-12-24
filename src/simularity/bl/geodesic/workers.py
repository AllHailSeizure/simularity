"""Process-pool tasks for tracing, the reference, and image bands.

Each function is defined at module level so it can be pickled. One task
does the renderer and, when asked, the reference, so a worker never shares
mpmath's global precision with another task.
"""

from __future__ import annotations

import math
import time

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.board import class_value, sky_colour
from simularity.bl.geodesic.camera import pinhole_xy
from simularity.bl.geodesic.flatsky import flat_sky
from simularity.bl.geodesic.integrator import effective_rtol
from simularity.bl.geodesic.trace import trace_pinhole


def _pack_trace(result) -> dict:
    diag = result.diagnostics
    return {
        "class": result.ray_class,
        "theta": result.theta,
        "phi": result.phi,
        "failure": result.failure,
        "E": result.E,
        "L": result.L,
        "K": result.K,
        "h": None if diag is None else diag.h_max,
        "k_rel": None if diag is None else diag.k_max_rel,
        "k_abs": None if diag is None else diag.k_max_abs,
        "k0": None if diag is None else diag.k0,
        "steps": 0 if diag is None else diag.n_steps,
        "rtol_requested": None if diag is None else diag.rtol_requested,
        "rtol_effective": None if diag is None else diag.rtol_effective,
        "atol": None if diag is None else diag.atol,
        "scipy": None if diag is None else diag.scipy_version,
        "w_error": result.w_error,
        "poles": 0 if diag is None else diag.pole_crossings,
        "handoff_r": result.handoff_r,
    }


def run_spec(spec: dict) -> dict:
    """Trace one direction at each requested tolerance and optionally the reference."""
    out = {"id": spec["id"], "traces": [], "reference": None, "error": None}
    try:
        for rtol in spec["rtols"]:
            result = trace_pinhole(
                spec["M"], spec["a"], spec["r_o"], spec["theta"], spec["phi"],
                spec["x"], spec["y"],
                rtol=rtol, atol=spec["atol"],
                handoff_r=spec.get("handoff"),
                sample_captured=spec.get("sample_captured", False),
                charge=spec.get("charge", 0.0),
            )
            packed = _pack_trace(result)
            packed["rtol"] = rtol
            out["traces"].append(packed)
        if spec.get("reference"):
            if spec["M"] == 0.0 and spec["a"] == 0.0:
                # Minkowski is the straight line. The Kerr quadrature does not
                # apply at M = a = 0.
                from simularity.bl.geodesic.flatsky import flat_sky

                theta_f, phi_f = flat_sky(spec["x"], spec["y"], spec["theta"], spec["phi"])
                out["reference"] = {"class": "escaped", "theta": theta_f, "phi": phi_f}
            elif spec["a"] == 0.0 and not spec.get("charge"):
                # At zero spin and charge the certified sky is the Schwarzschild elliptic
                # integral. The Kerr quadrature mis-branches some near-edge
                # equatorial azimuths (it returned −3π against a sweep of 6.75).
                from simularity.reference.schwarzschild import sky_direction

                alpha = math.atan2(math.hypot(spec["x"], spec["y"]), 1.0)
                beta = math.atan2(spec["y"], spec["x"])
                theta_e, phi_e = sky_direction(
                    alpha, beta, r_o=spec["r_o"], M=spec["M"], dps=spec.get("dps", 25),
                )
                out["reference"] = {
                    "class": "escaped",
                    "theta": float(theta_e),
                    "phi": float(phi_e),
                }
            else:
                from simularity.reference.kerr import sky_pinhole

                ref = sky_pinhole(
                    spec["M_text"], spec["a_text"], spec["r_o"], spec["theta"], spec["phi"],
                    spec["x"], spec["y"], dps=spec.get("dps", 20),
                    charge=spec.get("charge", 0.0),
                )
                if ref["class"] == "escaped":
                    out["reference"] = {
                        "class": "escaped",
                        "theta": float(ref["theta"]),
                        "phi": float(ref["phi"]),
                    }
                else:
                    out["reference"] = {"class": ref["class"], "theta": None, "phi": None}
        if spec.get("elliptic"):
            if spec.get("charge"):
                raise ValueError("the Schwarzschild elliptic reference requires zero charge")
            from simularity.reference.schwarzschild import sky_direction

            alpha = math.atan2(math.hypot(spec["x"], spec["y"]), 1.0)
            beta = math.atan2(spec["y"], spec["x"])
            theta_e, phi_e = sky_direction(
                alpha, beta, r_o=spec["r_o"], M=spec["M"], dps=spec.get("dps", 20),
            )
            out["elliptic"] = {"theta": float(theta_e), "phi": float(phi_e)}
    except Exception as exc:  # a failed ray is data, not a pool crash
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def render_band(payload: dict) -> dict:
    """Integrate and colour a horizontal band of one image."""
    started = time.perf_counter()
    width = payload["width"]
    height = payload["height"]
    j0 = payload["j0"]
    j1 = payload["j1"]
    rows = j1 - j0
    rgb = bytearray(rows * width * 3)
    mask = bytearray(rows * width)
    n_cap = n_esc = n_unres = n_critical = 0
    max_h = 0.0
    max_k_rel = 0.0
    max_k_abs_dimless = 0.0
    max_k_abs_small = 0.0
    max_flat = 0.0
    from simularity.bl.geodesic.settings import K_SWITCH

    ell = payload["r_o"] if payload["flat"] else payload["M"]
    ell2 = ell * ell if ell != 0.0 else 1.0
    n_steps = 0
    unresolved = []
    scipy = None
    rtol_eff = effective_rtol(payload["rtol"])
    flat = payload["flat"]
    for j in range(j0, j1):
        row = j - j0
        for i in range(width):
            x, y = pinhole_xy(i, j, width, height, payload["fov"])
            try:
                result = trace_pinhole(
                    payload["M"], payload["a"], payload["r_o"], payload["theta"], payload["phi"],
                    x, y, rtol=payload["rtol"], atol=payload["atol"],
                    charge=payload.get("charge", 0.0),
                )
            except Exception:
                result = None
            if result is None or result.failure or result.ray_class == "unresolved":
                kind = "unresolved"
                theta = phi = None
                n_unres += 1
                unresolved.append((i, j))
            else:
                kind = result.ray_class
                theta, phi = result.theta, result.phi
                if kind == "captured":
                    n_cap += 1
                elif kind == "critical":
                    n_critical += 1
                else:
                    n_esc += 1
                    if flat and theta is not None:
                        ref_th, ref_ph = flat_sky(x, y, payload["theta"], payload["phi"])
                        max_flat = max(max_flat, great_circle(theta, phi, ref_th, ref_ph))
            colour = sky_colour(theta, phi, kind)
            base = (row * width + i) * 3
            rgb[base] = colour[0]
            rgb[base + 1] = colour[1]
            rgb[base + 2] = colour[2]
            mask[row * width + i] = class_value(kind)
            if result is not None and result.diagnostics is not None and result.diagnostics.n_steps > 0:
                diag = result.diagnostics
                max_h = max(max_h, diag.h_max)
                energy = result.E if result.E != 0.0 else 1.0
                kappa = abs(diag.k0) / (ell2 * energy * energy)
                dimless = diag.k_max_abs / (ell2 * energy * energy)
                max_k_abs_dimless = max(max_k_abs_dimless, dimless)
                if kappa >= K_SWITCH:
                    max_k_rel = max(max_k_rel, diag.k_max_rel)
                else:
                    # Absolute Carter test applies only for zero or very small K.
                    max_k_abs_small = max(max_k_abs_small, dimless)
                n_steps += diag.n_steps
                scipy = diag.scipy_version
    return {
        "j0": j0,
        "rgb": bytes(rgb),
        "mask": bytes(mask),
        "n_captured": n_cap,
        "n_critical": n_critical,
        "n_escaped": n_esc,
        "n_unresolved": n_unres,
        "unresolved": unresolved,
        "max_h": max_h,
        "max_k_rel": max_k_rel,
        "max_k_abs_dimless": max_k_abs_dimless,
        "max_k_abs_small": max_k_abs_small,
        "max_flat": max_flat if flat else None,
        "n_steps": n_steps,
        "seconds": time.perf_counter() - started,
        "scipy": scipy,
        "rtol_effective": rtol_eff,
    }


def compare_masks(payload: dict) -> dict:
    """Pixelwise Carter class against the projected critical curve."""
    from simularity.bl.geodesic.camera import launch_from_pinhole, pinhole_xy
    from simularity.bl.geodesic.critical import build_curve, capture_mask_curve
    from simularity.bl.geodesic.potentials import RayClass, classify_radial

    width = payload["width"]
    height = payload["height"]
    if payload["flat"]:
        return {
            "name": payload["name"],
            "width": width,
            "curve": 0,
            "potential": 0,
            "disagree": 0,
        }
    charge = payload.get("charge", 0.0)
    curve = build_curve(payload["M"], payload["a"], payload["r_o"], payload["theta"], charge)
    cmask = capture_mask_curve(curve, width, height, payload["fov"])
    potential = 0
    disagree = 0
    for j in range(height):
        for i in range(width):
            x, y = pinhole_xy(i, j, width, height, payload["fov"])
            photon = launch_from_pinhole(payload["M"], payload["a"], payload["r_o"], payload["theta"], x, y, charge)
            kind, _turn = classify_radial(
                payload["M"], payload["a"], payload["r_o"],
                photon.p_r, photon.E, photon.L, photon.Q, charge,
            )
            cap = kind is RayClass.CAPTURED
            if cap:
                potential += 1
            if cap != bool(cmask[j, i]):
                disagree += 1
    return {
        "name": payload["name"],
        "width": width,
        "curve": int(cmask.sum()),
        "potential": potential,
        "disagree": disagree,
    }


def time_rays(payload: dict) -> dict:
    """Wall time for a list of pinhole pixels at the requested tolerance."""
    started = time.perf_counter()
    n = 0
    for i, j in payload["pixels"]:
        x, y = pinhole_xy(i, j, payload["width"], payload["height"], payload["fov"])
        trace_pinhole(
            payload["M"], payload["a"], payload["r_o"], payload["theta"], payload["phi"],
            x, y, rtol=payload["rtol"], atol=payload["atol"],
            charge=payload.get("charge", 0.0),
        )
        n += 1
    return {"seconds": time.perf_counter() - started, "n": n}


