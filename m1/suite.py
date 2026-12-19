"""One command for R1–R5 and V1–V13.

Prints a pass/fail line per check and configuration and writes
``reports/validation_report.md``. Reference checks run first. The reference
is not asked to certify a renderer ray until those checks have been executed;
their results are in the report either way.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from m1.angles import great_circle
from m1.camera import (
    alpha_of,
    direction_scale,
    launch_from_local,
    launch_from_pinhole,
    pinhole_xy,
    schwarzschild_b,
)
from m1.configs import (
    CHECKERBOARD,
    CONFIG_ORDER,
    CONFIGS,
    CRITICAL_EXTENTS_DEG,
    GEOMETRIC_CAPTURE,
)
from m1.critical import (
    build_curve,
    capture_mask_curve,
    equatorial_photon_radius,
    horizontal_extents_deg,
    shell_constants,
)
from m1.hamiltonian import hamiltonian_contraction
from m1.identities import run_identities
from m1.integrator import RTOL_FLOOR, SCIPY_VERSION, effective_rtol
from m1.metric import metric_at, outer_horizon
from m1.camera import build_tetrad, trig_from_theta
from m1.potentials import RayClass, classify_radial, shadow_b_critical_schwarzschild
from tests.test_r1_r5 import run_reference
from m1.render import colour_difference, render_configuration, shadow_edge, unresolved_population
from m1.settings import (
    H_TOL,
    K_ABS_TOL,
    K_REL_TOL,
    K_SWITCH,
    LADDER,
    V1_ANGLE,
    V3_ANGLE,
    V4_ANGLE_AT_0_1_DEG,
    V4_RTOL_LOOSE,
    V4_RTOL_TIGHT,
    V5_ANGLE,
    V5_BISECT,
    VALIDATION_ATOL,
    VALIDATION_RTOL,
)
from m1.workers import compare_masks, run_spec

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
RENDERS = ROOT / "renders" / "512"

# Image-axis horizontal edges in degrees, (left, right, tolerance).
# Tolerances are half a unit of the last digit printed in the plan.
PRINTED_IMAGE_DEG = {
    "C1": (-5.8441783, 5.8441783, 5e-8),
    "C2": (-27.694561, 27.694561, 5e-7),
    "C3": (-3.2368915, 7.6503999, 5e-8),
    "C4": (-15.852274, 36.015728, 5e-7),
    "C5": (-7.6503999, 3.2368915, 5e-8),
    "C8": (-4.6273, 6.8845, 5e-5),
}

A_TEXT = {
    "C0": "0", "C1": "0", "C2": "0",
    "C3": "0.9", "C4": "0.9", "C5": "-0.9", "C6": "0.9", "C7": "0.9",
    "C8": "0.5", "C9": "0.5",
}


def _workers() -> int:
    return int(os.environ.get("M1_WORKERS", os.cpu_count() or 1))


def _v3_count() -> int:
    return int(os.environ.get("M1_V3_COUNT", "1000"))


def _v4_angles() -> int:
    return int(os.environ.get("M1_V4_ANGLES", "64"))


class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, check: str, config: str, passed: bool | None, detail: str):
        row = {"check": check, "config": config, "passed": passed, "detail": detail}
        self.rows.append(row)
        if passed is None:
            flag = "N/A "
        elif passed:
            flag = "PASS"
        else:
            flag = "FAIL"
        print(f"{flag}  {check:4}  {config:12}  {detail}", flush=True)

    def note(self, check: str, config: str, detail: str):
        """Record a measurement that is not a suite pass or failure."""
        row = {
            "check": check,
            "config": config,
            "passed": None,
            "detail": detail,
            "diagnostic": True,
        }
        self.rows.append(row)
        print(f"NOTE  {check:4}  {config:12}  {detail}", flush=True)

    def failures(self) -> list[dict]:
        return [row for row in self.rows if row["passed"] is False]


def _spec(identifier, cfg, x, y, rtols, reference=False, elliptic=False, handoff=None,
          sample_captured=False, dps=25):
    return {
        "id": identifier,
        "M": cfg.M,
        "a": cfg.a,
        "M_text": "0" if cfg.flat else "1",
        "a_text": A_TEXT[cfg.name],
        "r_o": cfg.r_o,
        "theta": cfg.theta_o,
        "phi": cfg.phi_o,
        "x": x,
        "y": y,
        "rtols": list(rtols),
        "atol": VALIDATION_ATOL,
        "reference": reference,
        "elliptic": elliptic,
        "handoff": handoff,
        "sample_captured": sample_captured,
        "dps": dps,
    }


def _separation(curve, x, y) -> float:
    alpha = math.atan2(math.hypot(x, y), 1.0)
    psi = math.atan2(y, x)
    return alpha - curve.alpha_at(psi)


def _freeze_v3(width: int = 512) -> dict:
    """Choose the V3 pixels from geometry only, and write them before any trace."""
    count = _v3_count()
    minimum = math.radians(0.1)
    chosen = {}
    meta = {}
    for index, name in enumerate(CONFIG_ORDER):
        if name == "C0":
            continue
        cfg = CONFIGS[name]
        curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o)
        rng = __import__("random").Random(20261217 + index)
        picked = []
        seen = set()
        if name == "C9":
            i, j = 219, 243
            x, y = pinhole_xy(i, j, width, width, cfg.fov)
            sep = _separation(curve, x, y)
            meta["C9_pixel_219_243_deg"] = math.degrees(sep)
            if sep >= minimum:
                picked.append((i, j))
                seen.add((i, j))
        guard = 0
        while len(picked) < count and guard < 5_000_000:
            guard += 1
            i = rng.randrange(width)
            j = rng.randrange(width)
            if (i, j) in seen:
                continue
            seen.add((i, j))
            x, y = pinhole_xy(i, j, width, width, cfg.fov)
            if _separation(curve, x, y) >= minimum:
                picked.append((i, j))
        chosen[name] = picked
        meta[name] = {"n": len(picked), "draws": guard}
    # Index 51 is not in the repository. The stand-in is a C9 direction whose
    # radial separation from the curve is the published 0.16564°, at image
    # azimuth 51°. It is scored separately from the integer-pixel sample.
    cfg = CONFIGS["C9"]
    curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o)
    psi = math.radians(51.0)
    alpha = curve.alpha_at(psi) + math.radians(0.16564)
    meta["synthetic_index51"] = {
        "config": "C9",
        "psi_deg": 51.0,
        "radial_separation_deg": 0.16564,
        "x": math.tan(alpha) * math.cos(psi),
        "y": math.tan(alpha) * math.sin(psi),
        "note": (
            "The original RNG draw is not in the repository. This direction is a "
            "deterministic stand-in at the published radial separation, not a claim "
            "to have reproduced that draw."
        ),
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    payload = {"pixels": {k: v for k, v in chosen.items()}, "meta": meta}
    (LOGS / "v3_pixels.json").write_text(json.dumps(payload))
    return payload


def _angle(trace, reference) -> float:
    if trace["theta"] is None or reference["theta"] is None:
        return math.inf
    return great_circle(trace["theta"], trace["phi"], reference["theta"], reference["phi"])


def _worker_trace(by_id: dict, identifier: str):
    """Return ``(trace, reason)``. ``trace`` is None when the result cannot be scored."""
    item = by_id.get(identifier)
    if item is None:
        return None, f"{identifier} missing"
    if item.get("error"):
        return None, f"{identifier} error={item['error']}"
    traces = item.get("traces") or []
    if not traces:
        return None, f"{identifier} missing trace"
    return traces[0], ""


def _finished_integration_problem(result) -> str | None:
    """Why an integration that was supposed to finish cannot be scored.

    A launch classification and a zero diagnostic maximum are not a finished
    ray. The initial sample is taken before the first step, so a result that
    stops immediately can still report ``samples >= 1`` and maxima of zero.
    """
    if result is None:
        return "missing integration"
    if result.failure:
        return f"failure={result.failure}"
    if result.ray_class == "unresolved":
        return "unresolved"
    diag = result.diagnostics
    if diag is None:
        return "missing diagnostics"
    if diag.n_steps <= 0:
        return "zero-step integration"
    if diag.samples <= 0:
        return "no constraint sample"
    return None


def _setup_trace_problem(result, cfg) -> str | None:
    """The setup ray is integrated, including a captured ray.

    ``sample_captured`` is set on that trace, so a captured ray that stops
    before a step is unfinished. The flat radial shortcut is the straight-line
    map and records no DOP853 step.
    """
    if result is None:
        return "missing integration"
    steps = 0 if result.diagnostics is None else result.diagnostics.n_steps
    flat_shortcut = (
        cfg.flat and result.ray_class == "escaped"
        and result.theta is not None and not result.failure and steps <= 0
    )
    if flat_shortcut:
        return None
    return _finished_integration_problem(result)


def _constraint_sample_problem(trace, cfg) -> str | None:
    """Why a requested constraint sample cannot be scored, or None if it can."""
    if trace.get("failure"):
        return f"failure={trace['failure']}"
    if trace.get("class") == "unresolved":
        return "unresolved"
    steps = trace.get("steps") or 0
    # The flat radial shortcut finishes without an integrator step. Every other
    # requested sample, including a captured ray traced up to the horizon, must
    # record at least one step and the constraint measurements.
    flat_shortcut = (
        cfg.flat and trace.get("class") == "escaped"
        and trace.get("theta") is not None and not trace.get("failure")
    )
    if steps <= 0 and not flat_shortcut:
        return "zero-step integration"
    if any(trace.get(key) is None for key in ("h", "k_rel", "k_abs", "k0")):
        return "missing constraint measurement"
    return None


def _constraint_ok(trace, cfg) -> tuple[bool, bool, str]:
    """Return ``(carter_ok, hamiltonian_ok, note)``."""
    if trace["h"] is None:
        return False, False, "no constraint sample"
    ell = cfg.r_o if cfg.flat else cfg.M
    energy = trace["E"] if trace["E"] else 1.0
    kappa = abs(trace["k0"]) / (ell * ell * energy * energy)
    dimless = trace["k_abs"] / (ell * ell * energy * energy)
    h_ok = trace["h"] <= H_TOL
    if kappa < K_SWITCH:
        k_ok = dimless <= K_ABS_TOL
        mode = f"absolute |ΔK|/(ℓ²E²)={dimless:.3e} (κ={kappa:.3e})"
    else:
        k_ok = trace["k_rel"] <= K_REL_TOL
        mode = f"relative |ΔK|/K={trace['k_rel']:.3e} (κ={kappa:.3e})"
    return k_ok, h_ok, f"{mode}; |g p p|/E²={trace['h']:.3e}"


def run_suite() -> Report:
    report = Report()
    print("Reference checks R1–R5", flush=True)
    for row in run_reference():
        report.add(row["check"], row["config"], row["passed"], row["detail"])
    _setup(report)
    pixels = _freeze_v3()
    print(
        f"V3 inclusion frozen: C9 (219,243) radial separation "
        f"{pixels['meta'].get('C9_pixel_219_243_deg')}°",
        flush=True,
    )
    specs = _build_specs(pixels)
    print(f"Tracing {len(specs)} validation rays on {_workers()} cores", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=_workers()) as pool:
        results = list(pool.map(run_spec, specs, chunksize=4))
    print(f"Validation rays finished in {time.perf_counter() - started:.1f}s", flush=True)
    by_id = {item["id"]: item for item in results}
    images = {}
    try:
        if len(by_id) != len(specs):
            report.add(
                "suite", "results", False,
                f"worker results {len(by_id)} != requested rays {len(specs)}",
            )
        _score_samples(report, pixels, by_id)
        _score_edges(report)
        _masks(report)
        _principal_and_eta(report)
        if os.environ.get("M1_SKIP_RENDERS"):
            report.add("V1", "C0", None, "renders skipped by M1_SKIP_RENDERS")
            _write(report, {})
            return report
        images = _renders(report)
        _score_images(report, images)
        _timing(report, images)
    except Exception as exc:
        # A scorer crash must not leave the previous all-pass report in place.
        report.add("suite", "scoring", False, f"{type(exc).__name__}: {exc}")
    _write(report, images)
    return report


def _setup(report: Report):
    import mpmath as mp

    high = outer_horizon_high = None
    mp.mp.dps = 40
    a = mp.mpf("0.9")
    r_plus = 1 + mp.sqrt(1 - a * a)
    got = outer_horizon(1.0, 0.9)
    err = abs(got - float(r_plus))
    report.add("setup", "r+", err <= 1e-15, f"|r+ − high|={err:.3e} (limit 1e-15); r+={r_plus}")
    identities = run_identities()
    failed = [item["name"] for item in identities if not item["passed"]]
    report.add(
        "setup", "sympy", not failed,
        "all identities" if not failed else "failed: " + "; ".join(failed),
    )
    # Tetrad, null condition, normalisation, ergosphere, on every configuration.
    worst_norm = 0.0
    worst_null = 0.0
    worst_tetrad = 0.0
    erg_ok = True
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        sin_th, cos_th = trig_from_theta(cfg.theta_o)
        g = metric_at(cfg.M, cfg.a, cfg.r_o, sin_th, cos_th)
        if not g.g_tt < 0.0:
            erg_ok = False
        frame = build_tetrad(cfg.M, cfg.a, cfg.r_o, cfg.theta_o)
        photon = launch_from_pinhole(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, 0.2, -0.1)
        # -p·u = E / sqrt(-g_tt) = E * u^t.
        norm = abs(photon.E * frame.e_t_t - 1.0)
        null = abs(hamiltonian_contraction(
            cfg.M, cfg.a, cfg.r_o, sin_th, cos_th,
            photon.E, photon.L, photon.p_r, photon.p_theta,
        )) / (photon.E ** 2)
        worst_norm = max(worst_norm, norm)
        worst_null = max(worst_null, null)
        worst_tetrad = max(worst_tetrad, _tetrad_error(frame))
        # E and L are not evolved. A traced ray must hand them back bitwise.
        from m1.trace import trace_pinhole
        traced = trace_pinhole(
            cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.phi_o, 0.2, -0.1,
            rtol=1e-8, atol=1e-10, sample_captured=True,
        )
        bitwise = traced.E == photon.E and traced.L == photon.L
        # E and L are copied onto the result before the step loop, so a failed
        # or zero-step trace still matches the launch constants.
        problem = _setup_trace_problem(traced, cfg)
        if problem or not bitwise:
            reason = problem or "E or L changed along the Hamiltonian ray"
            if problem and not bitwise:
                reason = f"{problem}; E or L changed along the Hamiltonian ray"
            report.add("setup", name, False, reason)
    report.add("setup", "normalisation", worst_norm <= 1e-14, f"max |-p·u − 1|={worst_norm:.3e}")
    report.add("setup", "null0", worst_null <= 1e-14, f"max |g p p|/E² at launch={worst_null:.3e}")
    report.add("setup", "tetrad", worst_tetrad <= 1e-14, f"max |g(e_a,e_b)−η|={worst_tetrad:.3e}")
    report.add("setup", "ergosphere", erg_ok, "g_tt < 0 at every observer" if erg_ok else "an observer is inside the ergosphere")
    report.add(
        "setup", "rtol-floor",
        effective_rtol(VALIDATION_RTOL) == VALIDATION_RTOL and abs(RTOL_FLOOR - 2.220446049250313e-14) < 1e-18,
        f"validation rtol {VALIDATION_RTOL} is above the SciPy floor {RTOL_FLOOR:.6e}; "
        f"effective={effective_rtol(VALIDATION_RTOL)}",
    )
    _ = high, outer_horizon_high


def _tetrad_error(frame) -> float:
    ut = frame.e_t_t
    # η = diag(-1, 1, 1, 1). Orientations were already required positive.
    g_tt, g_tphi, g_rr, g_thth, g_phph = (
        frame.g_tt, frame.g_tphi, frame.g_rr, frame.g_thth, frame.g_phph,
    )
    pairs = [
        g_tt * ut * ut + 1.0,
        g_rr * frame.e_r_r ** 2 - 1.0,
        g_thth * frame.e_th_th ** 2 - 1.0,
        (
            g_tt * frame.e_ph_t ** 2
            + 2 * g_tphi * frame.e_ph_t * frame.e_ph_ph
            + g_phph * frame.e_ph_ph ** 2
            - 1.0
        ),
        g_tt * ut * frame.e_ph_t + g_tphi * ut * frame.e_ph_ph,
    ]
    return max(abs(value) for value in pairs)


def _build_specs(pixels: dict) -> list[dict]:
    specs = []
    count_note = pixels["meta"]
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        if name != "C0":
            for i, j in pixels["pixels"][name]:
                x, y = pinhole_xy(i, j, 512, 512, cfg.fov)
                specs.append(_spec(
                    f"v3:{name}:{i}:{j}", cfg, x, y, [VALIDATION_RTOL],
                    reference=True, elliptic=name in ("C1", "C2"),
                ))
            if name in ("C0", "C1", "C2", "C3", "C4", "C5", "C8"):
                pass
        if name in ("C0", "C1", "C2", "C3", "C4", "C5", "C8"):
            # Equatorial reflection on the V3 sample, or a frozen C0 sample.
            pairs = pixels["pixels"].get(name)
            if pairs is None:
                rng = __import__("random").Random(20261217)
                pairs = []
                seen = set()
                while len(pairs) < _v3_count():
                    ij = (rng.randrange(512), rng.randrange(512))
                    if ij in seen:
                        continue
                    seen.add(ij)
                    pairs.append(ij)
                pixels["c0_pairs"] = pairs
            for i, j in pairs:
                x, y = pinhole_xy(i, j, 512, 512, cfg.fov)
                if name == "C0":
                    specs.append(_spec(f"v8a:{name}:{i}:{j}", cfg, x, y, [VALIDATION_RTOL]))
                specs.append(_spec(f"v8b:{name}:{i}:{j}", cfg, x, -y, [VALIDATION_RTOL]))
        if name in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"):
            curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o)
            n_psi = _v4_angles()
            for k in range(n_psi):
                psi = (2.0 * math.pi * k) / n_psi
                # Stay on the exact meridian. Wrapping through atan2 moves the
                # vertical axis by an ulp, and L ~ 1e-16 then spoils φ at the pole.
                cos_psi = math.cos(psi)
                sin_psi = math.sin(psi)
                if abs(cos_psi) <= 1e-15:
                    cos_psi = 0.0
                if abs(sin_psi) <= 1e-15:
                    sin_psi = 0.0
                psi = math.atan2(sin_psi, cos_psi)
                edge = curve.alpha_at(psi)
                for delta_deg in (0.1, 0.01, 0.001):
                    alpha = edge + math.radians(delta_deg)
                    x = math.tan(alpha) * cos_psi
                    y = math.tan(alpha) * sin_psi
                    specs.append(_spec(
                        f"v4:{name}:{k}:{delta_deg}", cfg, x, y,
                        [V4_RTOL_LOOSE, V4_RTOL_TIGHT], reference=True, dps=30,
                    ))
            # A few captured pixels, integrated only up to the horizon stop.
            rng = __import__("random").Random(1000 + CONFIG_ORDER.index(name))
            taken = 0
            guard = 0
            while taken < 16 and guard < 100000:
                guard += 1
                i = rng.randrange(512)
                j = rng.randrange(512)
                x, y = pinhole_xy(i, j, 512, 512, cfg.fov)
                if _separation(curve, x, y) < -math.radians(0.05):
                    specs.append(_spec(
                        f"cap:{name}:{i}:{j}", cfg, x, y, [VALIDATION_RTOL],
                        sample_captured=True,
                    ))
                    taken += 1
    # Spin reversal: C5 at (-x, y) for every C3 V3 pixel. The C3 ray is already specced.
    cfg5 = CONFIGS["C5"]
    for i, j in pixels["pixels"]["C3"]:
        x, y = pinhole_xy(i, j, 512, 512, CONFIGS["C3"].fov)
        specs.append(_spec(f"v7:{i}:{j}", cfg5, -x, y, [VALIDATION_RTOL]))
    syn = pixels["meta"]["synthetic_index51"]
    specs.append(_spec(
        "synthetic:C9", CONFIGS["C9"], syn["x"], syn["y"], [VALIDATION_RTOL], reference=True,
    ))
    # Tail regression: one clearly exterior ray per configuration, three handoffs.
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        x, y = _exterior_pinhole(cfg)
        for radius in (2.0 * cfg.r_o, 5.0 * cfg.r_o, 10.0 * cfg.r_o):
            specs.append(_spec(
                f"v13:{name}:{radius}", cfg, x, y, [VALIDATION_RTOL],
                reference=(radius == 5.0 * cfg.r_o),
                handoff=radius,
            ))
    _ = count_note
    return specs


def _exterior_pinhole(cfg):
    if cfg.flat:
        return 0.3, 0.15
    curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o)
    psi = 0.4
    alpha = curve.alpha_at(psi) + math.radians(1.0)
    return math.tan(alpha) * math.cos(psi), math.tan(alpha) * math.sin(psi)


def _score_samples(report: Report, pixels: dict, by_id: dict):
    # V2, from launches only (no pool).
    _v2(report)
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        if name == "C0":
            report.add("V3", name, None, "flat identity is V1, not the curved reference")
            report.add("V4", name, None, "no shadow edge")
            report.add("V9", name, None, "zero-spin limit is C1 and C2")
            continue
        angles = []
        class_bad = 0
        missing = 0
        for i, j in pixels["pixels"][name]:
            item = by_id.get(f"v3:{name}:{i}:{j}")
            trace, _reason = _worker_trace(by_id, f"v3:{name}:{i}:{j}")
            if item is None or trace is None:
                missing += 1
                continue
            ref = item["reference"]
            if ref is None or trace["class"] != ref["class"] or trace["class"] != "escaped":
                class_bad += 1
                continue
            if trace["steps"] <= 0 or not math.isfinite(trace["theta"] or math.nan):
                missing += 1
                continue
            angles.append(_angle(trace, ref))
        eligible = len(pixels["pixels"][name])
        worst = max(angles) if angles else math.inf
        passed = (
            missing == 0 and class_bad == 0 and len(angles) == eligible and worst <= V3_ANGLE
        )
        report.add(
            "V3", name, passed,
            f"n={len(angles)}/{eligible} missing={missing} class_bad={class_bad} "
            f"max ang={worst:.3e} (limit {V3_ANGLE:.0e})",
        )
        if name == "C9":
            item = by_id.get("v3:C9:219:243")
            sep = pixels["meta"].get("C9_pixel_219_243_deg")
            trace, reason = _worker_trace(by_id, "v3:C9:219:243")
            if item is None or trace is None or item.get("reference") is None:
                report.add("V3", "C9-pixel-219-243", False, f"regression failed to run ({reason})")
            else:
                trace = item["traces"][0]
                ang = _angle(trace, item["reference"]) if trace["class"] == "escaped" else math.inf
                report.add(
                    "V3", "C9-pixel-219-243",
                    trace["class"] == item["reference"]["class"] == "escaped" and ang <= V3_ANGLE,
                    f"integer pixel (219, 243) radial separation {sep}°; ang={ang:.3e}",
                )
        if name in ("C1", "C2"):
            elliptic_angles = []
            elliptic_bad = 0
            for i, j in pixels["pixels"][name]:
                item = by_id.get(f"v3:{name}:{i}:{j}")
                trace, _reason = _worker_trace(by_id, f"v3:{name}:{i}:{j}")
                ell = None if item is None else item.get("elliptic")
                if ell is None or trace is None or trace["class"] != "escaped" or trace["steps"] <= 0:
                    elliptic_bad += 1
                    continue
                elliptic_angles.append(great_circle(
                    trace["theta"], trace["phi"], ell["theta"], ell["phi"],
                ))
            eworst = max(elliptic_angles) if elliptic_angles else math.inf
            report.add(
                "V9", name,
                elliptic_bad == 0 and eworst <= V3_ANGLE and len(elliptic_angles) == eligible,
                f"vs elliptic n={len(elliptic_angles)} bad={elliptic_bad} max ang={eworst:.3e}",
            )
        else:
            report.add("V9", name, None, "zero-spin limit is C1 and C2")
        _score_v4(report, name, by_id)
        _score_v8(report, name, pixels, by_id)
        _score_v10_sample(report, name, pixels, by_id)
        _score_v13(report, name, by_id)
    _score_v7(report, pixels, by_id)
    _score_synthetic(report, by_id)
    for name in ("C0",):
        _score_v8(report, name, pixels, by_id)
        _score_v10_sample(report, name, pixels, by_id)
        _score_v13(report, name, by_id)
        report.add("V12", name, None, "class mask is scored with the renders and the flat count")


def _v2(report: Report):
    cfg = CONFIGS["C1"]
    alpha = math.radians(10.0)
    target = 8.861446459336184
    cases = {
        "up": (0.0, math.tan(alpha), 0.0, target),
        "right": (math.tan(alpha), 0.0, -target, None),
        "left": (-math.tan(alpha), 0.0, target, None),
    }
    worst = 0.0
    notes = []
    ok = True
    for label, (x, y, xi_target, pth_target) in cases.items():
        photon = launch_from_pinhole(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, x, y)
        _rho, sin_alpha, _norm = direction_scale(x, y)
        # α = atan2(ρ, 1) and sin α = ρ/hypot(1, ρ). The printed 10° ray uses that α.
        b_formula = schwarzschild_b(cfg.r_o, cfg.M, sin_alpha)
        b = photon.b_total
        rel_b = abs(b - target) / target
        rel_formula = abs(b_formula - target) / target
        rel_xi = abs(photon.xi - xi_target) / abs(xi_target) if xi_target else abs(photon.xi)
        worst = max(worst, rel_b, rel_formula, rel_xi)
        note = f"{label} α={alpha_of(x, y):.6e} sinα={sin_alpha:.6e} b={b:.16e} ξ={photon.xi:.16e}"
        if pth_target is not None:
            rel_p = abs(photon.p_theta / photon.E - pth_target) / target
            worst = max(worst, rel_p)
            note += f" pθ/E={photon.p_theta / photon.E:.16e}"
            ok = ok and rel_p <= 1e-14
        notes.append(note)
        ok = ok and rel_b <= 1e-14 and rel_xi <= 1e-14 and rel_formula <= 1e-14
    radial = launch_from_pinhole(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, 0.0, 0.0)
    b_rad = math.sqrt(max(0.0, radial.xi * radial.xi + radial.eta))
    ok = ok and abs(b_rad) <= 1e-14
    report.add(
        "V2", "C1", ok,
        f"hypot/atan2 max relative={worst:.3e}; radial |b/M|={b_rad:.3e}; " + "; ".join(notes),
    )
    # The same Schwarzschild formula at C2's radius, 10° off axis. Not a second
    # published constant: the target is the formula itself.
    cfg2 = CONFIGS["C2"]
    x2, y2 = 0.0, math.tan(alpha)
    photon = launch_from_pinhole(cfg2.M, cfg2.a, cfg2.r_o, cfg2.theta_o, x2, y2)
    _rho, sin_alpha, _norm = direction_scale(x2, y2)
    formula = schwarzschild_b(cfg2.r_o, cfg2.M, sin_alpha)
    b = photon.b_total
    rel = abs(b - formula) / formula
    report.add(
        "V2", "C2", rel <= 1e-14,
        f"hypot/atan2 |b − formula|/formula={rel:.3e} α={alpha_of(x2, y2):.6e}",
    )
    for name in CONFIG_ORDER:
        if name not in ("C1", "C2"):
            report.add("V2", name, None, "Schwarzschild impact-parameter regression is C1 and C2")


def _score_v4(report, name, by_id):
    misses = []
    worst_ratio = 0.0
    n = 0
    for k in range(_v4_angles()):
        for delta_deg in (0.1, 0.01, 0.001):
            item = by_id.get(f"v4:{name}:{k}:{delta_deg}")
            n += 1
            bound = V4_ANGLE_AT_0_1_DEG * (0.1 / delta_deg)
            if (
                item is None or item.get("error") or item.get("reference") is None
                or len(item.get("traces") or []) < 2
            ):
                misses.append(f"k={k} δ={delta_deg} failed to run")
                continue
            loose = next((t for t in item["traces"] if t["rtol"] == V4_RTOL_LOOSE), None)
            tight = next((t for t in item["traces"] if t["rtol"] == V4_RTOL_TIGHT), None)
            if loose is None or tight is None:
                misses.append(f"k={k} δ={delta_deg} missing tolerance trace")
                continue
            if loose["class"] != "escaped" or tight["class"] != "escaped":
                misses.append(f"k={k} δ={delta_deg} class {tight['class']}")
                continue
            if loose["steps"] <= 0 or tight["steps"] <= 0:
                misses.append(f"k={k} δ={delta_deg} zero-step integration")
                continue
            err_l = _angle(loose, item["reference"])
            err_t = _angle(tight, item["reference"])
            if err_l > bound or err_t > bound:
                misses.append(f"k={k} δ={delta_deg} err {err_l:.3e}/{err_t:.3e} bound {bound:.3e}")
                continue
            if err_t < bound / 100.0:
                continue
            if err_t == 0.0 or err_l >= 10.0 * err_t:
                continue
            misses.append(
                f"k={k} δ={delta_deg} shrink {err_l:.3e} → {err_t:.3e} "
                f"(bound {bound:.3e}, exemption {bound/100:.3e})"
            )
    report.add(
        "V4", name, not misses,
        f"n={n} misses={len(misses)}" + ("" if not misses else "; " + "; ".join(misses[:6])),
    )


def _score_v8(report, name, pixels, by_id):
    if name not in ("C0", "C1", "C2", "C3", "C4", "C5", "C8"):
        report.add("V8", name, None, "not an equatorial configuration")
        return
    pairs = pixels["pixels"].get(name) or pixels.get("c0_pairs") or []
    worst = 0.0
    bad = 0
    for i, j in pairs:
        if name == "C0":
            first_id = f"v8a:{name}:{i}:{j}"
        else:
            first_id = f"v3:{name}:{i}:{j}"
        a, _reason_a = _worker_trace(by_id, first_id)
        b, _reason_b = _worker_trace(by_id, f"v8b:{name}:{i}:{j}")
        if a is None or b is None:
            bad += 1
            continue
        if a["class"] != b["class"]:
            bad += 1
            continue
        if a["class"] != "escaped":
            continue
        if a["theta"] is None or b["theta"] is None or a["steps"] <= 0 or (
            b["steps"] <= 0 and not CONFIGS[name].flat
        ):
            bad += 1
            continue
        err = great_circle(b["theta"], b["phi"], math.pi - a["theta"], a["phi"])
        worst = max(worst, err)
        if err > 1e-8:
            bad += 1
    report.add("V8", name, bad == 0, f"n={len(pairs)} bad={bad} max ang={worst:.3e}")


def _score_v7(report, pixels, by_id):
    worst = 0.0
    bad = 0
    n = 0
    for i, j in pixels["pixels"]["C3"]:
        n += 1
        left, _left_reason = _worker_trace(by_id, f"v3:C3:{i}:{j}")
        right, _right_reason = _worker_trace(by_id, f"v7:{i}:{j}")
        if left is None or right is None:
            bad += 1
            continue
        if left["class"] != right["class"]:
            bad += 1
            continue
        if left["class"] != "escaped":
            continue
        if (
            left["theta"] is None or right["theta"] is None
            or left["steps"] <= 0 or right["steps"] <= 0
        ):
            bad += 1
            continue
        err = great_circle(right["theta"], right["phi"], left["theta"], -left["phi"])
        worst = max(worst, err)
        if err > 1e-8:
            bad += 1
    report.add("V7", "C3/C5", bad == 0, f"n={n} bad={bad} max ang={worst:.3e}")
    for name in CONFIG_ORDER:
        if name not in ("C3", "C5"):
            report.add("V7", name, None, "spin reversal is the C3/C5 pair")


def _score_v10_sample(report, name, pixels, by_id):
    cfg = CONFIGS[name]
    worst_h = 0.0
    worst_note = ""
    k_bad = 0
    h_bad = 0
    n = 0
    ids = []
    if name != "C0":
        ids.extend(f"v3:{name}:{i}:{j}" for i, j in pixels["pixels"][name])
    else:
        ids.extend(f"v8a:{name}:{i}:{j}" for i, j in pixels.get("c0_pairs", []))
    # Captured samples and the three handoff rays are requested explicitly.
    # A missing id is a failure, not an absent contribution.
    prefix_cap = f"cap:{name}:"
    incomplete_caps = 0
    if name != "C0":
        cap_ids = [identifier for identifier in by_id if identifier.startswith(prefix_cap)]
        ids.extend(cap_ids)
        if len(cap_ids) != 16:
            incomplete_caps = abs(16 - len(cap_ids))
        for k in range(_v4_angles()):
            for delta_deg in (0.1, 0.01, 0.001):
                ids.append(f"v4:{name}:{k}:{delta_deg}")
    cfg_for_handoff = CONFIGS[name]
    for radius in (2.0 * cfg_for_handoff.r_o, 5.0 * cfg_for_handoff.r_o, 10.0 * cfg_for_handoff.r_o):
        ids.append(f"v13:{name}:{radius}")
    seen = set()
    incomplete = incomplete_caps
    incomplete_note = ""
    if incomplete_caps:
        incomplete_note = f"captured samples present={16 - incomplete_caps}/16"
    for identifier in ids:
        if identifier in seen:
            continue
        seen.add(identifier)
        item = by_id.get(identifier)
        if item is None or item.get("error") or not item.get("traces"):
            incomplete += 1
            if not incomplete_note:
                reason = "missing" if item is None else (item.get("error") or "missing trace")
                incomplete_note = f"{identifier} {reason}"
            continue
        traces = item["traces"]
        if identifier.startswith("v4:"):
            traces = [t for t in traces if t["rtol"] == V4_RTOL_TIGHT]
            if len(traces) != 1:
                incomplete += 1
                if not incomplete_note:
                    incomplete_note = f"{identifier} missing tight trace"
                continue
        for trace in traces:
            problem = _constraint_sample_problem(trace, cfg)
            if problem is not None:
                incomplete += 1
                if not incomplete_note:
                    incomplete_note = f"{identifier} {problem}"
                continue
            n += 1
            k_ok, h_ok, note = _constraint_ok(trace, cfg)
            worst_h = max(worst_h, trace["h"] or 0.0)
            if not h_ok:
                h_bad += 1
            if not k_ok:
                k_bad += 1
                worst_note = note
    report.add(
        "V10", name, k_bad == 0 and incomplete == 0 and n > 0,
        f"sampled rays={n} failures={k_bad} incomplete={incomplete} "
        f"max |gpp|/E²={worst_h:.3e} {worst_note} {incomplete_note}".rstrip(),
    )
    report.add(
        "V11", name, h_bad == 0 and incomplete == 0 and n > 0 and worst_h <= H_TOL,
        f"max |g p p|/E²={worst_h:.3e} (limit {H_TOL:.0e}) on {n} rays; "
        f"h failures={h_bad} incomplete={incomplete}",
    )


def _score_v13(report, name, by_id):
    cfg = CONFIGS[name]
    radii = (2.0 * cfg.r_o, 5.0 * cfg.r_o, 10.0 * cfg.r_o)
    traces = []
    ref = None
    for radius in radii:
        trace, reason = _worker_trace(by_id, f"v13:{name}:{radius}")
        item = by_id.get(f"v13:{name}:{radius}")
        if trace is None:
            report.add("V13", name, False, f"handoff {radius} {reason}")
            return
        if trace["class"] != "escaped" or trace["theta"] is None:
            report.add("V13", name, False, f"handoff {radius} class {trace['class']} failure={trace['failure']}")
            return
        if trace["steps"] <= 0 and not cfg.flat:
            report.add("V13", name, False, f"handoff {radius} zero-step integration")
            return
        traces.append(trace)
        if item.get("reference"):
            ref = item["reference"]
    if ref is None or ref.get("theta") is None:
        report.add("V13", name, False, "reference at 5 r_o did not return a sky direction")
        return
    angles = [_angle(trace, ref) for trace in traces]
    thetas = [trace["theta"] for trace in traces]
    phis = [trace["phi"] for trace in traces]
    spread = max(
        great_circle(thetas[i], phis[i], thetas[j], phis[j])
        for i in range(3) for j in range(i + 1, 3)
    )
    worst = max(angles)
    werr = max(
        math.inf if by_id[f"v13:{name}:{radius}"]["traces"][0]["w_error"] is None
        else by_id[f"v13:{name}:{radius}"]["traces"][0]["w_error"]
        for radius in (2.0 * cfg.r_o, 5.0 * cfg.r_o, 10.0 * cfg.r_o)
    )
    passed = worst <= V3_ANGLE and spread <= V3_ANGLE and werr <= 1e-8
    report.add(
        "V13", name, passed,
        f"max vs reference={worst:.3e} spread={spread:.3e} max |w+E|={werr:.3e}",
    )


def _score_synthetic(report, by_id):
    trace, reason = _worker_trace(by_id, "synthetic:C9")
    item = by_id.get("synthetic:C9")
    ref = None if item is None else item.get("reference")
    if trace is None or ref is None or trace["class"] != "escaped" or trace["steps"] <= 0:
        klass = None if trace is None else trace["class"]
        report.add("V3", "C9-synthetic", False, f"{reason or 'trace unusable'} class={klass}")
        return
    ang = _angle(trace, ref)
    report.add(
        "V3", "C9-synthetic", ang <= V3_ANGLE,
        f"index-51 stand-in radial sep 0.16564° at ψ=51°; ang={ang:.3e}",
    )


def _score_edges(report: Report):
    """V5 bisection and V6 signs. Analytic, so they do not use the pool."""
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        if name == "C0":
            report.add("V5", name, None, "no critical curve")
            report.add("V6", name, None, "no critical curve")
            continue
        curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o)
        worst = 0.0
        for k in range(256):
            psi = -math.pi + (2.0 * math.pi * k) / 256.0
            found = _bisect(cfg, psi)
            worst = max(worst, abs(found - curve.alpha_at(psi)))
        extent_ok = True
        extent_note = ""
        if name in CRITICAL_EXTENTS_DEG:
            stored = CRITICAL_EXTENTS_DEG[name]
            neg = -math.degrees(curve.alpha_at(math.pi))
            pos = math.degrees(curve.alpha_at(0.0))
            gap = max(abs(neg - stored["image_x_neg"]), abs(pos - stored["image_x_pos"]))
            # The stored edges are the continuous-bisection values. A coarse
            # azimuth table misses them by far more than this.
            extent_ok = gap <= 1e-9
            extent_note = (
                f" corrected extents ({neg:.6f}, {pos:.6f})° "
                f"|Δ|={gap:.3e}° vs stored"
            )
        report.add(
            "V5", name, worst <= V5_ANGLE and extent_ok,
            f"max |bisect−curve|={worst:.3e} rad (limit {V5_ANGLE:.0e}){extent_note}",
        )
        if name not in ("C1", "C2", "C3", "C4", "C5", "C8"):
            report.add("V6", name, None, "horizontal sign check is C1–C5 and C8")
            continue
        _score_v6(report, cfg, curve)


def _bisect(cfg, psi: float) -> float:
    lo = 0.0
    hi = 1.2

    def captured(alpha: float) -> bool:
        x = math.tan(alpha) * math.cos(psi)
        y = math.tan(alpha) * math.sin(psi)
        photon = launch_from_pinhole(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, x, y)
        kind, _turn = classify_radial(cfg.M, cfg.a, cfg.r_o, photon.p_r, photon.E, photon.L, photon.Q)
        return kind is RayClass.CAPTURED

    if not captured(lo) or captured(hi):
        raise RuntimeError(f"{cfg.name} bisection bracket failed at ψ={psi}")
    while hi - lo > V5_BISECT:
        mid = 0.5 * (lo + hi)
        if captured(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _score_v6(report, cfg, curve):
    name = cfg.name
    left = _bisect(cfg, math.pi)
    right = _bisect(cfg, 0.0)
    curve_err = max(abs(left - curve.alpha_at(math.pi)), abs(right - curve.alpha_at(0.0)))
    left_deg = math.degrees(math.atan2(math.tan(left) * math.cos(math.pi), 1.0))
    right_deg = math.degrees(math.atan2(math.tan(right), 1.0))
    printed_ok = True
    printed_note = ""
    if name in PRINTED_IMAGE_DEG:
        exp_l, exp_r, tol = PRINTED_IMAGE_DEG[name]
        printed_ok = abs(left_deg - exp_l) <= tol and abs(right_deg - exp_r) <= tol
        printed_note = f"printed Δ=({left_deg-exp_l:.3e},{right_deg-exp_r:.3e})°"
    # ξ at the two bisected rays.
    def xi_at(alpha, psi):
        x = math.tan(alpha) * math.cos(psi)
        y = math.tan(alpha) * math.sin(psi)
        return launch_from_pinhole(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, x, y)

    ray_left = xi_at(left, math.pi)
    ray_right = xi_at(right, 0.0)
    if cfg.a == 0.0:
        b_c = shadow_b_critical_schwarzschild(cfg.M)
        # Image −x (left) has ξ = +b_c; image +x has ξ = −b_c.
        rel_l = abs(ray_left.xi - b_c) / b_c
        rel_r = abs(ray_right.xi - (-b_c)) / b_c
        sign_ok = ray_left.xi > 0.0 and ray_right.xi < 0.0
        xi_ok = rel_l <= 1e-7 and rel_r <= 1e-7 and sign_ok
        xi_note = f"ξ left={ray_left.xi:.6e} right={ray_right.xi:.6e} rel=({rel_l:.3e},{rel_r:.3e})"
    else:
        r_pro = equatorial_photon_radius(cfg.M, cfg.a, prograde=True)
        r_retro = equatorial_photon_radius(cfg.M, cfg.a, prograde=False)
        xi_pro, _ = shell_constants(cfg.M, cfg.a, r_pro)
        xi_retro, _ = shell_constants(cfg.M, cfg.a, r_retro)
        # Match each horizontal ray to the shell constant of the same sign.
        rels = []
        sign_ok = True
        for ray, label in ((ray_left, "left"), (ray_right, "right")):
            target = xi_pro if abs(ray.xi - xi_pro) < abs(ray.xi - xi_retro) else xi_retro
            prograde = cfg.a * ray.L > 0.0
            if prograde and target != xi_pro:
                sign_ok = False
            if (not prograde) and target != xi_retro:
                sign_ok = False
            rels.append(abs(ray.xi - target) / abs(target))
        xi_ok = max(rels) <= 1e-7 and sign_ok and (cfg.a * ray_left.L > 0.0) != (cfg.a * ray_right.L > 0.0)
        xi_note = (
            f"ξ left={ray_left.xi:.6e} right={ray_right.xi:.6e} "
            f"pro={xi_pro:.6e} retro={xi_retro:.6e} rel={max(rels):.3e} "
            f"aL left={cfg.a * ray_left.L:.3e} right={cfg.a * ray_right.L:.3e}"
        )
    passed = curve_err <= V5_ANGLE and printed_ok and xi_ok
    report.add(
        "V6", name, passed,
        f"|bisect−curve|={curve_err:.3e} image=({left_deg:.7f},{right_deg:.7f}) {printed_note} {xi_note}",
    )


def _masks(report: Report):
    if os.environ.get("M1_SKIP_MASKS"):
        for name in CONFIG_ORDER:
            report.add("V12", name, None, "masks skipped")
        return
    jobs = []
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        for width in (512, 1024):
            jobs.append({
                "name": name, "width": width, "height": width, "flat": cfg.flat,
                "M": cfg.M, "a": cfg.a, "r_o": cfg.r_o, "theta": cfg.theta_o, "fov": cfg.fov,
            })
    print(f"Class masks at 512 and 1024 ({len(jobs)} images)", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=_workers()) as pool:
        masks = list(pool.map(compare_masks, jobs, chunksize=1))
    print(f"Masks finished in {time.perf_counter() - started:.1f}s", flush=True)
    by = {}
    for item in masks:
        by[(item["name"], item["width"])] = item
    for name in CONFIG_ORDER:
        parts = []
        ok = True
        for width in (512, 1024):
            item = by[(name, width)]
            expect = GEOMETRIC_CAPTURE[name][width]
            match = item["curve"] == expect and item["potential"] == expect and item["disagree"] == 0
            ok = ok and match
            parts.append(
                f"{width}: curve={item['curve']} potential={item['potential']} "
                f"disagree={item['disagree']} fixture={expect}"
            )
        # Unresolved counts are filled in after the renders. This row is the
        # geometric half of V12; the render pass adds the unresolved half.
        report.add("V12", f"{name}-geometry", ok, "; ".join(parts))


def _principal_and_eta(report: Report):
    """C7 principal null, and the η < 0 capture/escape regression."""
    cfg = CONFIGS["C7"]
    # Minimise K at p_θ = 0. The resulting |K| is roundoff.
    lo, hi = 0.0, 0.02

    def quality(n_phi: float, n_r_sign: float) -> float:
        n_r = n_r_sign * math.sqrt(1.0 - n_phi * n_phi)
        return abs(launch_from_local(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, n_r, 0.0, n_phi).K)

    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if quality(mid + 1e-8, 1.0) > quality(mid - 1e-8, 1.0):
            hi = mid
        else:
            lo = mid
    n_phi = 0.5 * (lo + hi)
    n_r = math.sqrt(1.0 - n_phi * n_phi)
    inward = launch_from_local(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, n_r, 0.0, n_phi)
    outward = launch_from_local(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, -n_r, 0.0, n_phi)
    kind_in, _ = classify_radial(cfg.M, cfg.a, cfg.r_o, inward.p_r, inward.E, inward.L, inward.Q)
    kind_out, _ = classify_radial(cfg.M, cfg.a, cfg.r_o, outward.p_r, outward.E, outward.L, outward.Q)
    from m1.integrator import integrate_backward
    integrated = integrate_backward(
        cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.phi_o,
        inward.p_r, inward.p_theta, inward.E, inward.L, inward.Q, inward.K,
        kind_in.value, None, VALIDATION_RTOL, VALIDATION_ATOL, 200.0, sample_captured=True,
    )
    _score_c7_null(report, inward, outward, kind_in, kind_out, integrated)


def _score_c7_null(report: Report, inward, outward, kind_in, kind_out, integrated) -> None:
    """Score both C7 principal-null rows from one finished integration.

    Launch class and a zero drift are not enough. The integration has to
    complete and record a real constraint sample, or both rows fail.
    """
    ell = CONFIGS["C7"].M
    problem = _finished_integration_problem(integrated)
    diag = None if integrated is None else integrated.diagnostics
    if diag is None or not inward.E:
        dimless = math.inf
        h_max = math.inf
    else:
        dimless = diag.k_max_abs / (ell * ell * inward.E ** 2)
        h_max = diag.h_max
    eta_ok = inward.eta < 0.0 and outward.eta < 0.0
    complete = problem is None
    passed = (
        kind_in is RayClass.CAPTURED
        and kind_out is RayClass.ESCAPED
        and eta_ok
        and complete
        and dimless <= K_ABS_TOL
        and h_max <= H_TOL
    )
    detail = (
        f"inward {kind_in.value} outward {kind_out.value} η={inward.eta:.6e} "
        f"|ΔK|/(M²E²)={dimless:.3e} |gpp|/E²={h_max:.3e}"
    )
    if problem:
        detail += f" integration {problem}"
    report.add("V12", "C7-eta<0", passed, detail)
    null_detail = (
        f"principal null K={inward.K:.3e} ξ={inward.xi:.6e} η={inward.eta:.6e} "
        f"|ΔK|/(M²E²)={dimless:.3e}"
    )
    if problem:
        null_detail += f" integration {problem}"
    report.add(
        "V10", "C7-null",
        complete and dimless <= K_ABS_TOL and kind_in is RayClass.CAPTURED,
        null_detail,
    )


def _source_commit() -> str | None:
    """Git commit of this checkout, or None when the source cannot be identified."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit or None


def _code_identity() -> str:
    """Hash of the renderer sources. An uncommitted edit changes this digest."""
    digest = hashlib.sha256()
    for path in sorted((ROOT / "m1").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _render_identity(name: str, rung: dict, width: int = 512, height: int = 512) -> dict | None:
    """Fields a cached frame must match before ``M1_RESUME=1`` may reuse it."""
    commit = _source_commit()
    if commit is None:
        return None
    cfg = CONFIGS[name]
    return {
        "commit": commit,
        "code": _code_identity(),
        "config": name,
        "configuration": {
            "M": cfg.M,
            "a": cfg.a,
            "r_o": cfg.r_o,
            "theta": cfg.theta_o,
            "phi": cfg.phi_o,
            "fov": cfg.fov,
            "flat": cfg.flat,
        },
        "resolution": [width, height],
        "rtol_requested": rung["rtol"],
        "atol": rung["atol"],
        "scipy": SCIPY_VERSION,
    }


def _cached_render_matches(meta, rgb, mask, identity: dict | None) -> bool:
    """True only when the sidecar and the pixels match the current render identity."""
    if identity is None or not isinstance(meta, dict):
        return False
    for key, value in identity.items():
        if key not in meta or meta[key] != value:
            return False
    width, height = identity["resolution"]
    if rgb.shape != (height, width, 3) or mask.shape != (height, width):
        return False
    return True


def _renders(report: Report) -> dict:
    RENDERS.mkdir(parents=True, exist_ok=True)
    images = {}
    resume = os.environ.get("M1_RESUME") == "1"
    for rung in LADDER:
        for name in CONFIG_ORDER:
            cfg = CONFIGS[name]
            stem = RENDERS / f"{name}_{rung['name']}"
            png = stem.with_suffix(".png")
            mask_path = stem.with_name(stem.name + "_class.png")
            sidecar = stem.with_suffix(".json")
            identity = _render_identity(name, rung)
            if resume and png.exists() and mask_path.exists() and sidecar.exists():
                try:
                    meta = json.loads(sidecar.read_text())
                except (OSError, json.JSONDecodeError):
                    meta = None
                rgb = np.array(Image.open(png))
                mask = np.array(Image.open(mask_path))
                if _cached_render_matches(meta, rgb, mask, identity):
                    images[(name, rung["name"])] = {
                        "rgb": rgb,
                        "mask": mask,
                        **{k: meta[k] for k in meta if k not in ("rgb", "mask")},
                    }
                    print(f"resume {name} {rung['name']}", flush=True)
                    continue
                print(f"rerender {name} {rung['name']} cached identity mismatch", flush=True)
            print(f"render {name} {rung['name']} rtol={rung['rtol']} atol={rung['atol']}", flush=True)
            wall0 = time.perf_counter()
            image = render_configuration(cfg, 512, 512, rung["rtol"], rung["atol"], workers=_workers())
            image["wall_seconds"] = time.perf_counter() - wall0
            Image.fromarray(image["rgb"], mode="RGB").save(png)
            Image.fromarray(image["mask"], mode="L").save(mask_path)
            meta = {k: v for k, v in image.items() if k not in ("rgb", "mask", "unresolved")}
            meta["unresolved"] = image["unresolved"]
            if identity is not None:
                meta.update(identity)
            else:
                # A frame written without a source identity must not be resumed later.
                meta["rtol_requested"] = rung["rtol"]
                meta["atol"] = rung["atol"]
            sidecar.write_text(json.dumps(meta))
            images[(name, rung["name"])] = image
            print(
                f"  {image['wall_seconds']:.1f}s wall, core {image['core_seconds']:.1f}s, "
                f"captured {image['n_captured']} escaped {image['n_escaped']} "
                f"unresolved {image['n_unresolved']}",
                flush=True,
            )
    return images


def _score_images(report: Report, images: dict):
    # V1 from the tight C0 render.
    c0 = images[("C0", "tight")]
    c0_integrated = c0.get("n_steps", 0) > 0 or c0.get("n_escaped", 0) == 0
    c0_detail = (
        f"max ang={c0['max_flat']:.3e} escaped={c0['n_escaped']} captured={c0['n_captured']} "
        f"unresolved={c0['n_unresolved']} (limit {V1_ANGLE:.0e}, 512²)"
    )
    if not c0_integrated:
        c0_detail += " no integrated step"
    report.add(
        "V1", "C0",
        c0["n_unresolved"] == 0 and c0["n_captured"] == 0
        and (c0["max_flat"] or 0.0) <= V1_ANGLE and c0_integrated,
        c0_detail,
    )
    for name in CONFIG_ORDER:
        if name != "C0":
            report.add("V1", name, None, "flat identity is C0")
    # Unresolved half of V12, and image-wide constraints, at the validation tolerance.
    for name in CONFIG_ORDER:
        image = images[(name, "tight")]
        population = unresolved_population(CONFIGS[name], image)
        detail = (
            f"unresolved={image['n_unresolved']} fraction={population['fraction']:.3e} "
            f"farther than 1e-6 rad: {population['far']}"
        )
        if population["problem"]:
            detail += f" {population['problem']}"
        report.add("V12", f"{name}-unresolved", population["problem"] is None, detail)
        _score_image_constraints(report, name, image)
    _calibrate(report, images)


def _score_image_constraints(report: Report, name: str, image: dict) -> None:
    """Image-wide V10/V11. Zero maxima with no integrated step are not a pass.

    Relative Carter drift is for well-resolved K. The absolute drift is only
    the small-K population (|K|/(ℓ²E²) < K_SWITCH). A sidecar written before
    that split stores the absolute max over every ray, which is an upper bound
    on the small-K figure.
    """
    if "max_k_abs_small" in image:
        small = image["max_k_abs_small"]
        small_text = f"small-K |ΔK|/(ℓ²E²)={small:.3e}"
    else:
        small = image["max_k_abs_dimless"]
        small_text = f"small-K |ΔK|/(ℓ²E²) ≤ all-ray absolute max {small:.3e}"
    measured = image.get("n_steps", 0) > 0
    k_ok = measured and image["max_k_rel"] <= K_REL_TOL and small <= K_ABS_TOL
    h_ok = measured and image["max_h"] <= H_TOL
    k_detail = (
        f"tight 512² max relative={image['max_k_rel']:.3e} {small_text} "
        f"(all-ray absolute max {image['max_k_abs_dimless']:.3e})"
    )
    h_detail = f"tight 512² max |g p p|/E²={image['max_h']:.3e}"
    if not measured:
        k_detail += " no integrated step"
        h_detail += " no integrated step"
    report.add("V10", f"{name}-image", k_ok, k_detail)
    report.add("V11", f"{name}-image", h_ok, h_detail)


def _calibrate(report: Report, images: dict):
    """Pick the cheapest ladder rung that meets the pixel rule on C3 and C4.

    A rung that misses the rule is a calibration diagnostic. It is not a suite
    failure. Calibration fails only when no eligible rung meets the rule.
    The pixel rule itself is unchanged.
    """
    chosen = None
    for rung in LADDER:
        if rung["name"] == "tight":
            continue
        ok = True
        notes = []
        for name in ("C3", "C4"):
            edge = shadow_edge(images[(name, "tight")]["mask"])
            diff = colour_difference(
                images[(name, rung["name"])]["rgb"], images[(name, "tight")]["rgb"], edge,
            )
            limit = 0.01 * diff["n_edge"]
            rung_ok = diff["off_edge"] == 0 and diff["on_edge"] <= limit
            ok = ok and rung_ok
            class_diff = int(np.count_nonzero(
                images[(name, rung["name"])]["mask"] != images[(name, "tight")]["mask"]
            ))
            notes.append(
                f"{name}: off={diff['off_edge']} on={diff['on_edge']}/{diff['n_edge']} "
                f"(1%={limit:.2f}) class-mask diffs={class_diff}"
            )
        detail = "; ".join(notes)
        if ok:
            report.add("render", f"{rung['name']}-vs-tight", True, detail)
            if chosen is None:
                chosen = rung
        else:
            report.note("render", f"{rung['name']}-vs-tight", "rejected candidate; " + detail)
    if chosen is None:
        report.add(
            "render", "calibrated", False,
            "no ladder rung met the pixel rule against the tight render",
        )
    else:
        report.add(
            "render", "calibrated", True,
            f"cheap render rtol={chosen['rtol']} atol={chosen['atol']} "
            f"({chosen['name']} rung; tight remains rtol={VALIDATION_RTOL} atol={VALIDATION_ATOL})",
        )
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "calibrated_settings.json").write_text(json.dumps({
        "cheap": None if chosen is None else {
            "rtol": chosen["rtol"], "atol": chosen["atol"], "name": chosen["name"],
        },
        "tight": {"rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL},
        "rule": "zero off-edge colour differences and at most 1% of shadow-edge pixels",
    }, indent=2))
    return chosen


def _timing(report: Report, images: dict):
    """Project both 1024² passes from the measured 512² cost at atol=1e-14."""
    cores = _workers()
    lines = []
    core_sum = 0.0
    rays = 0
    for name in CONFIG_ORDER:
        image = images[(name, "tight")]
        core_sum += image["core_seconds"]
        rays += image["n_escaped"] + image["n_captured"]
        per = image["core_seconds"] / max(image["n_escaped"], 1)
        lines.append(f"{name} {per*1e3:.2f} ms/escaped-ray, wall {image['wall_seconds']:.1f}s")
    per_ray = core_sum / max(rays, 1)
    # A 1024² frame has 4× the pixels. Captured pixels are cheap; scale by the
    # full pixel count using the measured core-seconds per pixel, which already
    # includes that mix.
    per_pixel = core_sum / (10 * 512 * 512)
    one_pass_core_hours = 10 * 1024 * 1024 * per_pixel / 3600.0
    two_pass = 2 * one_pass_core_hours
    wall_hours = two_pass / cores
    detail = (
        f"tight 512² mean {per_pixel*1e3:.3f} ms/pixel ({per_ray*1e3:.3f} ms averaged over all pixels); "
        f"one 1024² pass of C0–C9 ≈ {one_pass_core_hours:.2f} core-hours; "
        f"both passes at atol=1e-14 ≈ {two_pass:.2f} core-hours, {wall_hours:.2f} h on {cores} cores. "
        + " ".join(lines)
    )
    report.add("timing", "1024-projection", True, detail)
    (LOGS / "timing.json").write_text(json.dumps({
        "per_pixel_seconds": per_pixel,
        "one_pass_core_hours": one_pass_core_hours,
        "two_pass_core_hours_atol_1e-14": two_pass,
        "cores": cores,
        "wall_hours_two_passes": wall_hours,
    }, indent=2))


def _write(report: Report, images: dict):
    REPORTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    failures = report.failures()
    lines = [
        "# Milestone 1 validation",
        "",
        f"Failures: {len(failures)}",
        "",
        "| Check | Configuration | Result | Detail |",
        "|---|---|---|---|",
    ]
    for row in report.rows:
        if row.get("diagnostic"):
            flag = "note"
        elif row["passed"] is None:
            flag = "n/a"
        elif row["passed"]:
            flag = "pass"
        else:
            flag = "fail"
        detail = row["detail"].replace("|", "/")
        lines.append(f"| {row['check']} | {row['config']} | {flag} | {detail} |")
    if failures:
        lines.extend(["", "## Failures", ""])
        for row in failures:
            lines.append(f"- **{row['check']} {row['config']}**: {row['detail']}")
    lines.extend([
        "",
        "## Settings",
        "",
        f"- Validation `rtol={VALIDATION_RTOL}`, `atol={VALIDATION_ATOL}` "
        f"(effective rtol {effective_rtol(VALIDATION_RTOL)}; SciPy {SCIPY_VERSION}; "
        f"floor {RTOL_FLOOR}; atol vector length 5). Warnings are not filtered.",
        f"- V4 compares `rtol` {V4_RTOL_LOOSE} → {V4_RTOL_TIGHT} at `atol={VALIDATION_ATOL}`.",
        f"- Carter absolute test when `|K|/(ℓ² E²) < {K_SWITCH}`: "
        f"`|ΔK|/(ℓ² E²) ≤ {K_ABS_TOL}`. Otherwise the plan's relative rule `{K_REL_TOL}`. "
        "For C0, `ℓ = r_o`.",
        f"- Checkerboard: {CHECKERBOARD['n_phi_tiles']} φ tiles, {CHECKERBOARD['n_theta_tiles']} θ tiles, "
        "φ_o = 0, 8-bit PNG.",
        "",
        "## What this run did not execute",
        "",
        "The 1024² final images and their cheap-versus-tight comparison were not run. "
        "`scripts/render_final.py` renders them at the calibrated settings. "
        "Resolution, tolerance and the pixel rule were not reduced.",
        "",
    ])
    text = "\n".join(lines) + "\n"
    (REPORTS / "validation_report.md").write_text(text)
    (LOGS / "validation_rows.json").write_text(json.dumps(report.rows, indent=2))
    _ = images


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    report = run_suite()
    raise SystemExit(1 if report.failures() else 0)
