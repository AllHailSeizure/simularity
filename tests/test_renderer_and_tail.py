"""Component checks for the camera, the Hamiltonian renderer and the tail.

Run from the repository root::

    python3 -m tests.test_renderer_and_tail

These are not the V1–V13 suite. A failing check exits with status 1.
"""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.camera import (
    alpha_of,
    build_tetrad,
    direction_scale,
    launch_from_pinhole,
    schwarzschild_b,
)
from simularity.bl.geodesic.configs import CONFIGS, CRITICAL_EXTENTS_DEG
from simularity.bl.geodesic.critical import horizontal_image_extents_deg
from simularity.bl.geodesic.flatsky import flat_sky
from simularity.bl.geodesic.hamiltonian import backward_field, hamiltonian_contraction
from simularity.bl.geodesic.integrator import RTOL_FLOOR, effective_rtol, integrate_backward
from simularity.bl.geodesic.metric import sigma_delta
from simularity.bl.geodesic.potentials import RayClass, classify_radial, exterior_roots
from simularity.bl.geodesic.settings import H_TOL, K_ABS_TOL, K_REL_TOL, K_SWITCH, VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.geodesic.trace import trace_pinhole
from simularity.reference.kerr import sky_pinhole
from simularity.reference.schwarzschild import sky_direction

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "renderer_components.md"

# Ten degrees off the optical axis, as a pinhole coordinate.
_TAN10 = math.tan(math.radians(10.0))
# Printed C1 impact parameter, M = 1, r_o = 50, α = 10°.
_B10 = 8.861446459336184


def _record(check: str, config: str, passed: bool, detail: str) -> dict:
    return {"check": check, "config": config, "passed": bool(passed), "detail": detail}


def _gc(a_th, a_ph, b_th, b_ph) -> float:
    return great_circle(float(a_th), float(a_ph), float(b_th), float(b_ph))


def run_v1() -> dict:
    """C0 straight-line identity on a few pinhole rays."""
    theta = math.pi / 2.0
    # (0, 0) is the radial ray through the coordinate origin.
    samples = ((0.0, 0.0), (_TAN10, 0.0), (0.0, _TAN10), (0.2, -0.15), (1.0e-6, -2.0e-6))
    worst = 0.0
    worst_name = ""
    for x, y in samples:
        result = trace_pinhole(0.0, 0.0, 50.0, theta, 0.0, x, y, rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL)
        ref_th, ref_ph = flat_sky(x, y, theta, 0.0)
        err = math.inf if result.theta is None else _gc(result.theta, result.phi, ref_th, ref_ph)
        if err >= worst:
            worst = err
            worst_name = f"({x:.4f},{y:.4f})"
        if result.ray_class != "escaped":
            return _record("V1", "C0", False, f"{worst_name} class={result.ray_class} {result.failure}")
    passed = worst <= 1e-9
    return _record("V1", "C0", passed, f"max |sky−flat|={worst:.6e} at {worst_name} (limit 1e-9)")


def run_v2() -> list[dict]:
    theta = math.pi / 2.0
    rows = []
    radial = launch_from_pinhole(1.0, 0.0, 50.0, theta, 0.0, 0.0)
    b_rad = math.sqrt(max(0.0, radial.xi * radial.xi + radial.eta))
    rows.append(_record(
        "V2", "radial", b_rad <= 1e-14,
        f"|b/M|={b_rad:.6e} (limit 1e-14)",
    ))
    rho, sin_alpha, _norm = direction_scale(0.0, _TAN10)
    alpha = alpha_of(0.0, _TAN10)
    b = schwarzschild_b(50.0, 1.0, sin_alpha)
    up = launch_from_pinhole(1.0, 0.0, 50.0, theta, 0.0, _TAN10)
    right = launch_from_pinhole(1.0, 0.0, 50.0, theta, _TAN10, 0.0)
    left = launch_from_pinhole(1.0, 0.0, 50.0, theta, -_TAN10, 0.0)
    up_ok = (
        abs(up.xi) <= 1e-14
        and abs(up.b_total - _B10) / _B10 <= 1e-14
        and abs(up.p_theta / up.E - _B10) / _B10 <= 1e-14
        and abs(b - _B10) / _B10 <= 1e-14
        and abs(alpha - math.radians(10.0)) <= 1e-15
    )
    rows.append(_record(
        "V2", "C1-up10", up_ok,
        f"ξ={up.xi:.6e} b={up.b_total:.15f} p_θ/E={up.p_theta / up.E:.15f} "
        f"hypot b={b:.15f} ρ={rho:.6e} (printed {_B10})",
    ))
    rows.append(_record(
        "V2", "C1-right10", abs(right.xi - (-_B10)) / _B10 <= 1e-14,
        f"ξ={right.xi:.15f} (target {-_B10})",
    ))
    rows.append(_record(
        "V2", "C1-left10", abs(left.xi - _B10) / _B10 <= 1e-14,
        f"ξ={left.xi:.15f} (target {_B10})",
    ))
    return rows


def _constraint_row(name: str, result, launch) -> dict:
    diag = result.diagnostics
    ell = 1.0
    energy = launch.E
    kappa = abs(launch.K) / (ell * ell * energy * energy)
    dimless = diag.k_max_abs / (ell * ell * energy * energy)
    if kappa < K_SWITCH:
        k_ok = dimless <= K_ABS_TOL
        k_note = f"|ΔK|/(M²E²)={dimless:.6e}"
    else:
        k_ok = diag.k_max_rel <= K_REL_TOL
        k_note = f"|ΔK|/|K|={diag.k_max_rel:.6e}"
    # The sampled residual is |g^{μν} p_μ p_ν|/E² = |2H|/E², with H = (1/2) g p p.
    h_ok = diag.h_max <= H_TOL
    bitwise = result.E == launch.E and result.L == launch.L
    passed = k_ok and h_ok and bitwise and result.ray_class == "escaped"
    return _record(
        "V10/V11", name, passed,
        f"{k_note} |2H|/E²={diag.h_max:.6e} |H|/E²={0.5 * diag.h_max:.6e} "
        f"E,L bitwise={bitwise} (limits {K_REL_TOL}, {H_TOL})",
    )


def run_constraints() -> list[dict]:
    rows = []
    theta = math.pi / 2.0
    cases = (
        ("C1-up10", 1.0, 0.0, 50.0, theta, 0.0, _TAN10),
        ("C3", 1.0, 0.9, 50.0, theta, 0.2, 0.0),
    )
    for name, mass, spin, r_o, th, x, y in cases:
        launch = launch_from_pinhole(mass, spin, r_o, th, x, y)
        result = trace_pinhole(
            mass, spin, r_o, th, 0.0, x, y,
            rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL,
        )
        # Factor of 2: the backward radial speed is ∂H/∂p_r with H = (1/2) g p p,
        # which is g^{rr} p_r. The derivative of g p p would be twice that.
        sin_th, cos_th = (math.sin(th), math.cos(th))
        sigma, delta = sigma_delta(mass, spin, r_o, cos_th)
        chi = th if th <= math.pi / 2.0 else math.pi - th
        hemisphere = 1 if th <= math.pi / 2.0 else -1
        dr, *_rest = backward_field(
            mass, spin, launch.E, launch.L, r_o, chi, launch.p_r,
            launch.p_theta if hemisphere > 0 else -launch.p_theta,
            hemisphere, False,
        )
        speed = -(delta / sigma) * launch.p_r
        if abs(dr - speed) > 1e-12 * max(1.0, abs(speed)):
            return [_record("V10/V11", name, False, f"radial speed {dr} is not g^rr p_r ({speed})")]
        launch_2h = hamiltonian_contraction(
            mass, spin, r_o, sin_th, cos_th,
            launch.E, launch.L, launch.p_r, launch.p_theta,
        )
        if abs(launch_2h) / launch.E ** 2 > 1e-12:
            return [_record(
                "V10/V11", name, False,
                f"launch |2H|/E²={abs(launch_2h) / launch.E ** 2:.3e}",
            )]
        rows.append(_constraint_row(name, result, launch))
    return rows


def run_tail() -> dict:
    """Same Schwarzschild ray, three handoff radii, against the elliptic solver."""
    alpha = math.radians(10.0)
    x = math.tan(alpha)
    ref_th, ref_ph = sky_direction(alpha, 0.0, r_o=50, theta_o=math.pi / 2.0, M=1, dps=25)
    parts = []
    worst = 0.0
    passed = True
    for handoff in (80.0, 200.0, 800.0):
        result = trace_pinhole(
            1.0, 0.0, 50.0, math.pi / 2.0, 0.0, x, 0.0,
            rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL, handoff_r=handoff,
        )
        err = math.inf if result.theta is None else _gc(result.theta, result.phi, ref_th, ref_ph)
        w_ok = result.w_error is not None and result.w_error <= 1e-12
        place_ok = result.handoff_r is not None and abs(result.handoff_r - handoff) <= 1e-8 * handoff
        ok = err <= 1e-9 and w_ok and place_ok and result.ray_class == "escaped"
        passed = passed and ok
        worst = max(worst, err)
        parts.append(f"r={handoff:g} ang={err:.3e} |w+E|={result.w_error}")
    return _record("tail", "C1-right10", passed, f"max ang={worst:.6e}; " + "; ".join(parts))


def run_eta() -> list[dict]:
    mass, spin, energy = 1.0, 0.9, 1.0
    angular = 0.0
    carter_q = -0.25 * energy * energy
    roots = exterior_roots(mass, spin, energy, angular, carter_q, None)
    inward, _turn = classify_radial(mass, spin, 50.0, +1.0, energy, angular, carter_q)
    outward, _turn = classify_radial(mass, spin, 50.0, -1.0, energy, angular, carter_q)
    rows = [
        _record(
            "eta<0", "inward",
            roots == [] and inward is RayClass.CAPTURED,
            f"roots={roots} class={inward.value} (η=-0.25, p_r>0)",
        ),
        _record(
            "eta<0", "outward",
            roots == [] and outward is RayClass.ESCAPED,
            f"roots={roots} class={outward.value} (η=-0.25, p_r<0)",
        ),
    ]
    cfg = CONFIGS["C7"]
    photon = launch_from_pinhole(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, 0.0, 0.0)
    kind, _turn = classify_radial(cfg.M, cfg.a, cfg.r_o, photon.p_r, photon.E, photon.L, photon.Q)
    rows.append(_record(
        "eta<0", "C7-centre",
        photon.eta < 0.0 and kind is RayClass.CAPTURED,
        f"η={photon.eta:.6e} class={kind.value}",
    ))
    return rows


def run_poles() -> list[dict]:
    rows = []
    # Exact meridional rays. Up crosses the north pole, down the south pole.
    for name, beta, y in (
        ("C1-up10", math.pi / 2.0, _TAN10),
        ("C1-down10", -math.pi / 2.0, -_TAN10),
    ):
        result = trace_pinhole(
            1.0, 0.0, 50.0, math.pi / 2.0, 0.0, 0.0, y,
            rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL,
        )
        ref_th, ref_ph = sky_direction(
            math.radians(10.0), beta, r_o=50, theta_o=math.pi / 2.0, M=1, dps=25,
        )
        err = math.inf if result.theta is None else _gc(result.theta, result.phi, ref_th, ref_ph)
        poles = 0 if result.diagnostics is None else result.diagnostics.pole_crossings
        rows.append(_record(
            "pole", name,
            err <= 1e-9 and poles >= 1 and result.ray_class == "escaped",
            f"ang={err:.6e} poles={poles}",
        ))
    # Near-hole meridional ray, and the near-axis camera.
    kerr_cases = (
        ("C4", 1.0, "0.9", 10.0, math.pi / 2.0, "0", "0.6"),
        ("C7", 1.0, "0.9", 50.0, math.radians(5.0), "0.2", "0.1"),
    )
    for name, mass, spin, r_o, theta, x, y in kerr_cases:
        result = trace_pinhole(
            mass, float(spin), r_o, theta, 0.0, float(x), float(y),
            rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL,
        )
        ref = sky_pinhole(mass, spin, r_o, theta, 0, x, y, dps=20)
        if result.theta is None or ref["class"] != "escaped":
            rows.append(_record(
                "near-pole", name, False,
                f"renderer={result.ray_class} reference={ref.get('class')}",
            ))
            continue
        err = _gc(result.theta, result.phi, ref["theta"], ref["phi"])
        rows.append(_record(
            "near-pole", name, err <= 1e-8 and result.ray_class == "escaped",
            f"ang={err:.6e} (limit 1e-8)",
        ))
    return rows


def run_extents() -> dict:
    worst = 0.0
    parts = []
    for name, stored in CRITICAL_EXTENTS_DEG.items():
        cfg = CONFIGS[name]
        neg, pos = horizontal_image_extents_deg(cfg.M, cfg.a, cfg.r_o, cfg.theta_o)
        err = max(abs(neg - stored["image_x_neg"]), abs(pos - stored["image_x_pos"]))
        worst = max(worst, err)
        parts.append(f"{name} ({neg:.6f}, {pos:.6f})")
    passed = worst <= 1e-9
    return _record(
        "extents", "C6/C7/C9", passed,
        f"max |recomputed−stored|={worst:.3e} deg; " + "; ".join(parts),
    )


def run_tolerances() -> dict:
    source = inspect.getsource(integrate_backward)
    module = inspect.getsource(sys.modules["simularity.bl.geodesic.integrator"])
    suppressed = "filterwarnings" in module or "simplefilter" in module
    requested = 1e-16
    effective = effective_rtol(requested)
    floor_ok = abs(RTOL_FLOOR - 2.220446049250313e-14) / RTOL_FLOOR < 1e-12
    validation_ok = effective_rtol(VALIDATION_RTOL) == VALIDATION_RTOL
    # One short ray so the record carries the SciPy version and the atol vector.
    result = trace_pinhole(
        0.0, 0.0, 50.0, math.pi / 2.0, 0.0, 0.1, 0.0,
        rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL,
    )
    diag = result.diagnostics
    passed = (
        not suppressed
        and floor_ok
        and validation_ok
        and abs(effective - RTOL_FLOOR) <= 0.0
        and diag is not None
        and diag.rtol_requested == VALIDATION_RTOL
        and diag.rtol_effective == VALIDATION_RTOL
        and diag.atol == [VALIDATION_ATOL] * 5
        and diag.scipy_version
        and diag.n_steps > 0
    )
    return _record(
        "tolerances", "record", passed,
        f"scipy={diag.scipy_version} requested={diag.rtol_requested} "
        f"effective={diag.rtol_effective} floor={RTOL_FLOOR:.6e} "
        f"atol={diag.atol} steps={diag.n_steps} "
        f"clamp(1e-16)={effective:.6e} warnings_filtered={suppressed}",
    )


def run_all() -> list[dict]:
    rows = [run_v1()]
    rows.extend(run_v2())
    rows.extend(run_constraints())
    rows.append(run_tail())
    rows.extend(run_eta())
    rows.extend(run_poles())
    rows.append(run_extents())
    rows.append(run_tolerances())
    return rows


def _write(rows: list[dict]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    failures = [row for row in rows if not row["passed"]]
    lines = [
        "# Renderer component checks",
        "",
        "Generated by `python3 -m tests.test_renderer_and_tail`.",
        "",
        f"Failures: {len(failures)}",
        "",
        "| Check | Case | Result | Measured |",
        "|---|---|---|---|",
    ]
    for row in rows:
        flag = "pass" if row["passed"] else "fail"
        detail = row["detail"].replace("|", "/")
        lines.append(f"| {row['check']} | {row['config']} | {flag} | {detail} |")
    lines.append("")
    REPORT.write_text("\n".join(lines))


def main() -> int:
    print("Renderer component checks", flush=True)
    rows = run_all()
    failed = 0
    for row in rows:
        flag = "PASS" if row["passed"] else "FAIL"
        if not row["passed"]:
            failed += 1
        print(f"{flag}  {row['check']:12}  {row['config']:12}  {row['detail']}", flush=True)
    _write(rows)
    print(f"Wrote {REPORT}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
