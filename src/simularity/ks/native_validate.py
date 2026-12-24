"""Independent native C++20 validation against R1–R5, V1–V13, #18 and #34.

``python3 -m simularity.ks.native_validate`` runs the reference checks, scores the
native tracer on the Boyer–Lindquist camera presets, repeats the moving-observer
suite on Cartesian native traces, and finishes with
``python3 -m simularity.ks.validate --backend cpp``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from simularity.bl.geodesic.angles import cartesian_from_angles, great_circle
from simularity.bl.geodesic.camera import alpha_of, direction_scale, pinhole_xy, schwarzschild_b
from simularity.bl.geodesic.configs import CONFIG_ORDER, CONFIGS
from simularity.bl.geodesic.critical import (
    build_curve,
    equatorial_photon_radius,
    shell_constants,
    spherical_photon_orbit,
)
from simularity.bl.geodesic.flatsky import flat_sky
from simularity.bl.geodesic.settings import (
    H_TOL,
    K_ABS_TOL,
    K_REL_TOL,
    K_SWITCH,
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
from simularity.bl.geodesic.suite import PRINTED_IMAGE_DEG
from simularity.bl.observer.critical import aberrate, clear, shell
from simularity.bl.observer.observer import Event, Observer
from simularity.ks.axial import observer_for_configuration, pinhole_view
from simularity.ks.backend import BACKEND_CPP, native_module, trace_observer
from simularity.ks.camera import CartesianObserver
from simularity.ks.render import render, trace
from simularity.ks.validate import validate as _validate_cross_chart
from simularity.reference.kerr import sky_pinhole
from simularity.reference.schwarzschild import sky_direction
from simularity.reference.validation import run_reference

ROOT = Path.cwd()
NEAR_EDGE_DEG = 0.1
V3_PINHOLES = (
    (0.20, 0.00),
    (0.00, 0.22),
    (0.15, 0.08),
    (-0.18, 0.11),
    (0.28, -0.07),
    (-0.12, -0.16),
    (0.05, 0.30),
    (-0.25, -0.10),
)


def _record(check: str, config: str, passed: bool | None, detail: str) -> dict:
    return {"check": check, "config": config, "passed": passed, "detail": detail}


def _camera(cfg) -> CartesianObserver:
    model = "static" if cfg.M != 0.0 else "zamo"
    return observer_for_configuration(cfg, model)


def _native_camera(cfg):
    """Native C++ camera for a Boyer–Lindquist camera preset."""
    native = native_module()
    model = "static" if cfg.M != 0.0 else "zamo"
    return native.CartesianObserver.from_bl(
        cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.phi_o, cfg.charge, model
    )


def _native_from_bl(event: Event, model: str = "zamo", beta=None):
    native = native_module()
    return native.CartesianObserver.from_bl(
        event.M,
        event.a,
        event.r,
        event.theta,
        event.phi,
        event.charge,
        model,
        beta,
    )


def _native_constants(camera, direction):
    native = native_module()
    launch = camera.launch(direction)
    return native.constants_from_ks(
        camera.geometry,
        camera.event.x,
        camera.event.y,
        camera.event.z,
        launch["p_cov"],
    )


def _native_bisect(cfg, psi: float) -> float:
    """Bisect the native shadow edge at image azimuth ``psi``."""
    camera = _native_camera(cfg)
    native = native_module()
    lo, hi = 0.0, 1.2
    while hi - lo > V5_BISECT:
        mid = 0.5 * (lo + hi)
        rho = math.tan(mid)
        x, y = rho * math.cos(psi), rho * math.sin(psi)
        constants = _native_constants(camera, pinhole_view(x, y))
        classified = native.classify_radial(
            cfg.M,
            cfg.a,
            constants["r"],
            constants["p_r"],
            constants["E"],
            constants["L"],
            constants["Q"],
            cfg.charge,
        )
        if classified["ray_class"] == "captured":
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _native_horizontal_constants(cfg, alpha: float, psi: float) -> dict:
    camera = _native_camera(cfg)
    rho = math.tan(alpha)
    x, y = rho * math.cos(psi), rho * math.sin(psi)
    return _native_constants(camera, pinhole_view(x, y))


def score_v6(cfg, curve=None) -> tuple[bool, str]:
    """Score native horizontal launches against independent shell constants."""
    if curve is None:
        curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
    left = _native_bisect(cfg, math.pi)
    right = _native_bisect(cfg, 0.0)
    curve_err = max(abs(left - curve.alpha_at(math.pi)), abs(right - curve.alpha_at(0.0)))
    left_deg = math.degrees(math.atan2(math.tan(left) * math.cos(math.pi), 1.0))
    right_deg = math.degrees(math.atan2(math.tan(right), 1.0))
    printed_ok = True
    printed_note = ""
    if cfg.name in PRINTED_IMAGE_DEG:
        exp_l, exp_r, tol = PRINTED_IMAGE_DEG[cfg.name]
        printed_ok = abs(left_deg - exp_l) <= tol and abs(right_deg - exp_r) <= tol
        printed_note = f"printed Δ=({left_deg - exp_l:.3e},{right_deg - exp_r:.3e})°"
    ray_left = _native_horizontal_constants(cfg, left, math.pi)
    ray_right = _native_horizontal_constants(cfg, right, 0.0)
    xi_left = float(ray_left["L"]) / float(ray_left["E"])
    xi_right = float(ray_right["L"]) / float(ray_right["E"])
    if cfg.a == 0.0:
        _, b_c = spherical_photon_orbit(cfg.M, cfg.charge)
        # Image −x (left) has ξ = +b_c; image +x has ξ = −b_c.
        rel_l = abs(xi_left - b_c) / b_c
        rel_r = abs(xi_right - (-b_c)) / b_c
        sign_ok = xi_left > 0.0 and xi_right < 0.0
        xi_ok = rel_l <= 1e-7 and rel_r <= 1e-7 and sign_ok
        xi_note = f"ξ left={xi_left:.6e} right={xi_right:.6e} rel=({rel_l:.3e},{rel_r:.3e})"
    else:
        r_pro = equatorial_photon_radius(cfg.M, cfg.a, prograde=True, charge=cfg.charge)
        r_retro = equatorial_photon_radius(cfg.M, cfg.a, prograde=False, charge=cfg.charge)
        xi_pro, _ = shell_constants(cfg.M, cfg.a, r_pro, cfg.charge)
        xi_retro, _ = shell_constants(cfg.M, cfg.a, r_retro, cfg.charge)
        rels = []
        sign_ok = True
        for xi, momentum in ((xi_left, ray_left["L"]), (xi_right, ray_right["L"])):
            target = xi_pro if abs(xi - xi_pro) < abs(xi - xi_retro) else xi_retro
            prograde = cfg.a * float(momentum) > 0.0
            if prograde and target != xi_pro:
                sign_ok = False
            if (not prograde) and target != xi_retro:
                sign_ok = False
            rels.append(abs(xi - target) / abs(target))
        xi_ok = (
            max(rels) <= 1e-7
            and sign_ok
            and (cfg.a * float(ray_left["L"]) > 0.0) != (cfg.a * float(ray_right["L"]) > 0.0)
        )
        xi_note = (
            f"ξ left={xi_left:.6e} right={xi_right:.6e} "
            f"pro={xi_pro:.6e} retro={xi_retro:.6e} rel={max(rels):.3e} "
            f"aL left={cfg.a * float(ray_left['L']):.3e} right={cfg.a * float(ray_right['L']):.3e}"
        )
    passed = curve_err <= V5_ANGLE and printed_ok and xi_ok
    detail = (
        f"|bisect−curve|={curve_err:.3e} image=({left_deg:.7f},{right_deg:.7f}) "
        f"{printed_note} {xi_note}"
    )
    return passed, detail


def _axial_killing(camera) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(∂_t, ∂_φ)`` in Cartesian Kerr–Schild components."""
    x = float(camera.event.x)
    y = float(camera.event.y)
    xi_t = np.array([1.0, 0.0, 0.0, 0.0])
    xi_phi = np.array([0.0, -y, x, 0.0])
    return xi_t, xi_phi


def _cartesian_omega(camera) -> float:
    """Azimuthal angular velocity ``(x u^y − y u^x) / ((x²+y²) u^T)``."""
    u = np.asarray(camera.u, dtype=float)
    x = float(camera.event.x)
    y = float(camera.event.y)
    rho2 = x * x + y * y
    if rho2 <= 0.0 or u[0] == 0.0:
        raise ValueError("azimuthal velocity requires an off-axis observer")
    return float((x * u[2] - y * u[1]) / (rho2 * u[0]))


def _trace_pinhole(camera, x, y, *, rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL, handoff_r=None):
    return trace_observer(
        camera,
        pinhole_view(x, y),
        rtol=rtol,
        atol=atol,
        handoff_r=handoff_r,
        backend=BACKEND_CPP,
    )


def _separated(cfg, x, y) -> bool:
    if cfg.flat:
        return True
    curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
    psi = math.atan2(y, x) if (x != 0.0 or y != 0.0) else 0.0
    return abs(alpha_of(x, y) - curve.alpha_at(psi)) > math.radians(NEAR_EDGE_DEG)


def _ordinary_pinholes(cfg, count: int = 8, extra_deg: float = 8.0) -> tuple[tuple[float, float], ...]:
    """Pinholes outside the shadow, at least ``extra_deg`` from the critical curve."""
    if cfg.flat:
        return V3_PINHOLES
    curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
    pinholes = []
    for k in range(count):
        psi = -math.pi + (2.0 * math.pi * k) / count
        alpha = curve.alpha_at(psi) + math.radians(extra_deg)
        limit = 0.5 * cfg.fov - math.radians(1.0)
        if alpha >= limit:
            alpha = 0.5 * (curve.alpha_at(psi) + 0.5 * cfg.fov)
        rho = math.tan(alpha)
        pinholes.append((rho * math.cos(psi), rho * math.sin(psi)))
    return tuple(pinholes)


def _handoff_pinhole(cfg) -> tuple[float, float]:
    if cfg.flat:
        return 0.3, 0.15
    curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
    psi = 0.2
    alpha = curve.alpha_at(psi) + math.radians(8.0)
    rho = math.tan(alpha)
    return rho * math.cos(psi), rho * math.sin(psi)


def _reference_pinhole(cfg, x, y):
    try:
        return sky_pinhole(
            cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.phi_o, x, y, dps=25, charge=cfg.charge
        )
    except Exception as err:  # noqa: BLE001 — reference solver failures are scored, not crashed
        return {"class": "unresolved", "theta": None, "phi": None, "error": str(err)}


def _carter_ok(camera, ray) -> tuple[bool, str]:
    if ray.diagnostics is None or ray.diagnostics.n_eval <= 0:
        return False, "missing diagnostics"
    energy = ray.E if ray.E else 1.0
    hamiltonian = ray.diagnostics.null_max / (energy * energy)
    scale = (camera.r if camera.geometry.flat else max(camera.geometry.M, 1.0)) ** 2 * energy * energy
    kappa = abs(ray.K) / max(scale, 1e-30)
    q_abs = ray.diagnostics.q_max_abs / max(scale, 1e-30)
    q_rel = ray.diagnostics.q_max_abs / max(abs(ray.Q), 1e-30)
    small = kappa < K_SWITCH or abs(ray.Q) / max(scale, 1e-30) < K_SWITCH
    k_ok = q_abs <= K_ABS_TOL if small else q_rel <= K_REL_TOL
    h_ok = hamiltonian <= H_TOL
    return k_ok and h_ok, f"|gpp|/E²={hamiltonian:.3e} Qabs={q_abs:.3e} Qrel={q_rel:.3e}"


def run_v_suite(*, image_size: int = 32) -> list[dict]:
    rows = []
    # V1: flat identity.
    cfg = CONFIGS["C0"]
    camera = _camera(cfg)
    worst = 0.0
    worst_name = ""
    failed = False
    for x, y in ((0.0, 0.0), (math.tan(math.radians(10.0)), 0.0), (0.2, -0.15)):
        ray = _trace_pinhole(camera, x, y)
        ref_th, ref_ph = flat_sky(x, y, cfg.theta_o, cfg.phi_o)
        err = math.inf if ray.theta is None else great_circle(ray.theta, ray.phi, ref_th, ref_ph)
        if err >= worst:
            worst = err
            worst_name = f"({x:.4f},{y:.4f})"
        if ray.ray_class != "escaped":
            failed = True
    rows.append(
        _record("V1", "C0", (not failed) and worst <= V1_ANGLE, f"max |sky−flat|={worst:.6e} at {worst_name} (limit {V1_ANGLE:.0e})")
    )
    for name in CONFIG_ORDER:
        if name != "C0":
            rows.append(_record("V1", name, None, "flat identity is C0"))

    # V2: Schwarzschild impact parameter from the native launch and constants.
    alpha = math.radians(10.0)
    for name in ("C1", "C2"):
        cfg = CONFIGS[name]
        x, y = 0.0, math.tan(alpha)
        camera = _native_camera(cfg)
        constants = _native_constants(camera, pinhole_view(x, y))
        energy = float(constants["E"])
        xi = float(constants["L"]) / energy
        eta = float(constants["Q"]) / (energy * energy)
        impact = math.sqrt(xi * xi + eta)
        _rho, sin_alpha, _norm = direction_scale(x, y)
        formula = schwarzschild_b(cfg.r_o, cfg.M, sin_alpha)
        rel = abs(impact - formula) / formula
        rows.append(_record("V2", name, rel <= 1e-14, f"|b − formula|/formula={rel:.3e}"))
    for name in CONFIG_ORDER:
        if name not in ("C1", "C2"):
            rows.append(_record("V2", name, None, "Schwarzschild impact-parameter regression is C1 and C2"))

    class_mismatch = 0
    compared = 0
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        camera = _camera(cfg)
        if name == "C0":
            rows.append(_record("V3", name, None, "flat identity is V1, not the curved reference"))
            rows.append(_record("V4", name, None, "no shadow edge"))
            rows.append(_record("V9", name, None, "zero-spin limit is C1 and C2"))
        else:
            worst = 0.0
            bad = 0
            n = 0
            py_bad = 0
            for x, y in _ordinary_pinholes(cfg):
                if not _separated(cfg, x, y):
                    continue
                ray = _trace_pinhole(camera, x, y)
                py_ray = trace_observer(
                    camera, pinhole_view(x, y), rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL, backend="python"
                )
                if ray.ray_class != py_ray.ray_class:
                    py_bad += 1
                    class_mismatch += 1
                compared += 1
                if ray.ray_class != "escaped":
                    if ray.ray_class == "unresolved":
                        bad += 1
                    continue
                reference = _reference_pinhole(cfg, x, y)
                if reference["class"] != "escaped" or ray.theta is None:
                    bad += 1
                    continue
                angle = great_circle(ray.theta, ray.phi, float(reference["theta"]), float(reference["phi"]))
                worst = max(worst, angle)
                n += 1
                if angle > V3_ANGLE:
                    bad += 1
            rows.append(
                _record(
                    "V3",
                    name,
                    bad == 0 and py_bad == 0 and n > 0,
                    f"n={n} max ang={worst:.3e} class mismatches vs python={py_bad} (limit {V3_ANGLE:.0e})",
                )
            )

            misses = []
            curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
            for k, psi in enumerate((-2.0, -0.7, 0.4, 1.8)):
                for delta_deg in (0.1, 0.01):
                    alpha = curve.alpha_at(psi) + math.radians(delta_deg)
                    rho = math.tan(alpha)
                    x, y = rho * math.cos(psi), rho * math.sin(psi)
                    reference = _reference_pinhole(cfg, x, y)
                    loose = _trace_pinhole(camera, x, y, rtol=V4_RTOL_LOOSE, atol=VALIDATION_ATOL)
                    tight = _trace_pinhole(camera, x, y, rtol=V4_RTOL_TIGHT, atol=VALIDATION_ATOL)
                    bound = V4_ANGLE_AT_0_1_DEG * (0.1 / delta_deg)
                    if (
                        reference["class"] != "escaped"
                        or loose.ray_class != "escaped"
                        or tight.ray_class != "escaped"
                        or loose.theta is None
                        or tight.theta is None
                    ):
                        misses.append(f"k={k} δ={delta_deg} class")
                        continue
                    err_l = great_circle(loose.theta, loose.phi, float(reference["theta"]), float(reference["phi"]))
                    err_t = great_circle(tight.theta, tight.phi, float(reference["theta"]), float(reference["phi"]))
                    if err_l > bound or err_t > bound:
                        misses.append(f"k={k} δ={delta_deg} err {err_l:.3e}/{err_t:.3e}")
            rows.append(_record("V4", name, not misses, f"misses={len(misses)}" + ("" if not misses else "; " + "; ".join(misses[:4]))))
            if name in ("C1", "C2"):
                eworst = 0.0
                ebad = 0
                en = 0
                for x, y in _ordinary_pinholes(cfg):
                    if not _separated(cfg, x, y):
                        continue
                    ray = _trace_pinhole(camera, x, y)
                    if ray.ray_class != "escaped" or ray.theta is None:
                        ebad += 1
                        continue
                    elliptic_theta, elliptic_phi = sky_direction(
                        alpha_of(x, y),
                        math.atan2(y, x),
                        r_o=cfg.r_o,
                        theta_o=cfg.theta_o,
                        phi_o=cfg.phi_o,
                        M=cfg.M,
                        dps=25,
                    )
                    angle = great_circle(ray.theta, ray.phi, float(elliptic_theta), float(elliptic_phi))
                    eworst = max(eworst, angle)
                    en += 1
                    if angle > V3_ANGLE:
                        ebad += 1
                rows.append(_record("V9", name, ebad == 0 and en > 0, f"vs elliptic n={en} bad={ebad} max ang={eworst:.3e}"))
            else:
                rows.append(_record("V9", name, None, "zero-spin limit is C1 and C2"))

        # V5: native C++ launch, constants and classifier. The Python critical
        # curve remains the independent analytic reference.
        if cfg.flat:
            rows.append(_record("V5", name, None, "no critical curve"))
            rows.append(_record("V6", name, None, "no critical curve"))
        else:
            curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
            worst = 0.0
            camera = _native_camera(cfg)
            native = native_module()
            for k in range(32):
                psi = -math.pi + (2.0 * math.pi * k) / 32.0
                lo, hi = 0.0, 1.2
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    rho = math.tan(mid)
                    x, y = rho * math.cos(psi), rho * math.sin(psi)
                    constants = _native_constants(camera, pinhole_view(x, y))
                    classified = native.classify_radial(
                        cfg.M,
                        cfg.a,
                        constants["r"],
                        constants["p_r"],
                        constants["E"],
                        constants["L"],
                        constants["Q"],
                        cfg.charge,
                    )
                    if classified["ray_class"] == "captured":
                        lo = mid
                    else:
                        hi = mid
                worst = max(worst, abs(0.5 * (lo + hi) - curve.alpha_at(psi)))
            rows.append(_record("V5", name, worst <= V5_ANGLE, f"max |bisect−curve|={worst:.3e} rad (limit {V5_ANGLE:.0e})"))
            if name in ("C1", "C2", "C3", "C4", "C5", "C8"):
                passed, detail = score_v6(cfg, curve)
                rows.append(_record("V6", name, passed, detail))
            else:
                rows.append(_record("V6", name, None, "horizontal sign check is C1–C5 and C8"))

        # V10/V11 conservation on the V3 sample.
        camera = _camera(cfg)
        k_bad = 0
        h_bad = 0
        n = 0
        worst_h = 0.0
        note = ""
        for x, y in _ordinary_pinholes(cfg):
            ray = _trace_pinhole(camera, x, y)
            if ray.ray_class != "escaped":
                continue
            ok, detail = _carter_ok(camera, ray)
            n += 1
            energy = ray.E if ray.E else 1.0
            hamiltonian = 0.0 if ray.diagnostics is None else ray.diagnostics.null_max / (energy * energy)
            worst_h = max(worst_h, hamiltonian)
            if not ok:
                k_bad += 1
                note = detail
            if hamiltonian > H_TOL:
                h_bad += 1
        if cfg.flat:
            rows.append(_record("V10", name, n > 0, f"flat sampled rays={n}"))
            rows.append(_record("V11", name, n > 0 and worst_h <= H_TOL, f"max |g p p|/E²={worst_h:.3e}"))
        else:
            rows.append(_record("V10", name, k_bad == 0 and n > 0, f"sampled rays={n} failures={k_bad} {note}".rstrip()))
            rows.append(
                _record("V11", name, h_bad == 0 and n > 0 and worst_h <= H_TOL, f"max |g p p|/E²={worst_h:.3e} (limit {H_TOL:.0e}) on {n} rays")
            )

        # V12: class mask on a modest native frame, away from the edge.
        data = render(camera, image_size, cfg.fov, backend=BACKEND_CPP, rtol=1e-10, atol=1e-12)
        unresolved = int(np.sum(data["ray_class"] == "unresolved"))
        captured = int(np.sum(data["ray_class"] == "captured"))
        disagree = 0
        if not cfg.flat:
            curve = build_curve(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.charge)
            for j, i in np.ndindex(image_size, image_size):
                x, y = pinhole_xy(i, j, image_size, image_size, cfg.fov)
                classified = "captured" if data["ray_class"][j, i] == "captured" else "other"
                inside = alpha_of(x, y) < curve.alpha_at(math.atan2(y, x) if (x or y) else 0.0)
                if (classified == "captured") != inside and abs(
                    alpha_of(x, y) - curve.alpha_at(math.atan2(y, x) if (x or y) else 0.0)
                ) > V5_ANGLE:
                    # Compare against the traced class only away from the edge.
                    if data["ray_class"][j, i] in {"captured", "escaped"}:
                        expected = "captured" if inside else "escaped"
                        if data["ray_class"][j, i] != expected and data["ray_class"][j, i] != "critical":
                            disagree += 1
        rows.append(
            _record(
                "V12",
                name,
                unresolved == 0 and disagree == 0,
                f"{image_size}² captured={captured} disagree={disagree} unresolved={unresolved}",
            )
        )

        # V13: three handoff radii.
        x, y = _handoff_pinhole(cfg)
        traces = []
        failed_handoff = None
        for factor in (2.0, 5.0, 10.0):
            ray = _trace_pinhole(camera, x, y, handoff_r=factor * cfg.r_o)
            if ray.ray_class != "escaped" or ray.theta is None:
                failed_handoff = f"handoff {factor * cfg.r_o} class {ray.ray_class} failure={ray.failure}"
                break
            traces.append(ray)
        if failed_handoff:
            rows.append(_record("V13", name, False, failed_handoff))
        else:
            spread = max(
                great_circle(traces[i].theta, traces[i].phi, traces[j].theta, traces[j].phi)
                for i in range(3)
                for j in range(i + 1, 3)
            )
            if cfg.flat:
                ref_th, ref_ph = flat_sky(x, y, cfg.theta_o, cfg.phi_o)
                worst = max(great_circle(ray.theta, ray.phi, ref_th, ref_ph) for ray in traces)
            else:
                reference = _reference_pinhole(cfg, x, y)
                if reference["class"] != "escaped" or reference["theta"] is None:
                    worst = math.inf
                else:
                    worst = max(
                        great_circle(ray.theta, ray.phi, float(reference["theta"]), float(reference["phi"]))
                        for ray in traces
                    )
            rows.append(
                _record(
                    "V13",
                    name,
                    worst <= V3_ANGLE and spread <= V3_ANGLE,
                    f"max vs reference={worst:.3e} spread={spread:.3e}",
                )
            )

        if name not in ("C0", "C1", "C2", "C3", "C4", "C5", "C8"):
            rows.append(_record("V8", name, None, "not an equatorial configuration"))
        else:
            worst = 0.0
            bad = 0
            n = 0
            for x, y in _ordinary_pinholes(cfg)[:4]:
                first = _trace_pinhole(camera, x, y)
                second = _trace_pinhole(camera, x, -y)
                n += 1
                if first.ray_class != second.ray_class:
                    bad += 1
                    continue
                if first.ray_class != "escaped":
                    continue
                err = great_circle(second.theta, second.phi, math.pi - first.theta, first.phi)
                worst = max(worst, err)
                if err > 1e-8:
                    bad += 1
            rows.append(_record("V8", name, bad == 0, f"n={n} bad={bad} max ang={worst:.3e}"))

    # V7 spin reversal C3/C5.
    worst = 0.0
    bad = 0
    n = 0
    cam3 = _camera(CONFIGS["C3"])
    cam5 = _camera(CONFIGS["C5"])
    for x, y in _ordinary_pinholes(CONFIGS["C3"]):
        left = _trace_pinhole(cam3, x, y)
        right = _trace_pinhole(cam5, -x, y)
        n += 1
        if left.ray_class != right.ray_class:
            bad += 1
            continue
        if left.ray_class != "escaped":
            continue
        err = great_circle(right.theta, right.phi, left.theta, -left.phi)
        worst = max(worst, err)
        if err > 1e-8:
            bad += 1
    rows.append(_record("V7", "C3/C5", bad == 0, f"n={n} bad={bad} max ang={worst:.3e}"))
    for name in CONFIG_ORDER:
        if name not in ("C3", "C5"):
            rows.append(_record("V7", name, None, "spin reversal is the C3/C5 pair"))

    rows.append(
        _record(
            "class-agreement",
            "C0-C9",
            class_mismatch == 0,
            f"native vs python class mismatches away from the shadow edge: {class_mismatch} / {compared}",
        )
    )
    return rows


def run_native_observer_checks() -> dict:
    """#18 checks using Cartesian native traces."""
    rows = {}

    def check(label, error, limit=1e-12):
        error = float(error)
        rows[label] = (
            max(rows.get(label, (0,))[0], error if np.isfinite(error) else np.inf),
            limit,
        )

    def frame(observer, label="frame", limit=1e-12):
        residual = observer.frame @ observer.metric @ observer.frame.T - np.diag([-1, 1, 1, 1])
        check(label + " orthonormality", abs(residual).max(), limit)
        check(label + " velocity norm", abs(residual[0, 0]), limit)

    flat = CartesianObserver.from_bl(Event(0, 0, 10), "boost", [0.2, 0, 0.8])
    frame(_native_from_bl(Event(0, 0, 10), "boost", [0.2, 0, 0.8]))
    b = np.asarray(flat.beta, dtype=float)
    gamma = 1 / math.sqrt(1 - b @ b)
    for n in np.vstack((np.eye(3), -np.eye(3))):
        ray, g = trace(flat, n, backend=BACKEND_CPP)
        check("SR Doppler", abs(g * gamma * (1 - b @ n) - 1))
        parallel = b * (b @ n) / (b @ b)
        expected = (parallel - b + (n - parallel) / gamma) / (1 - b @ n)
        sky = np.array(cartesian_from_angles(ray.theta, ray.phi))
        chord = np.linalg.norm(sky - expected[[0, 2, 1]] * [1, 1, -1])
        check("SR aberration (rad)", 2 * np.arcsin(min(1.0, chord / 2)))

    data = render(CartesianObserver.from_bl(Event(1, 0, 10), "static"), 5, np.deg2rad(100), backend=BACKEND_CPP)
    mask = data["ray_class"] == "escaped"
    check("unresolved static pixels", np.sum(data["ray_class"] == "unresolved"), 0)
    for field, power in (("g", 1), ("g4", 4), ("temperature_ratio", 1)):
        check(
            "Schwarzschild static " + field,
            abs(data[field][mask] * math.sqrt(0.8) ** power - 1).max() if mask.any() else np.inf,
        )
    for r in (10, 2.5, 2.01, 2.0001):
        _ray, g = trace(CartesianObserver.from_bl(Event(1, 0, r), "infall"), [1, 0, 0], backend=BACKEND_CPP)
        # Cartesian float64 near r₊ = 2 is limited at ~1e-11; M3 scores frequency at 1e-10.
        limit = 1e-10 if r <= 2.0001 else 1e-12
        check("Schwarzschild infall", abs(g * (1 + math.sqrt(2 / r)) - 1), limit)

    rn = Event(1, 0, 2.5, charge=0.8)
    speed2 = 2 * rn.M / rn.r - (rn.charge / rn.r) ** 2
    for model, factor in (("static", math.sqrt(1 - speed2)), ("infall", 1 + math.sqrt(speed2))):
        _ray, g = trace(CartesianObserver.from_bl(rn, model), [1, 0, 0], backend=BACKEND_CPP)
        check("Reissner–Nordström " + model, abs(g * factor - 1))

    for a in (0.9, -0.9):
        for model, r in (("prograde", 2.0), ("prograde", 3.0), ("retrograde", 10.0)):
            observer = _native_from_bl(Event(1, a, r), model)
            frame(observer)
            omega = _cartesian_omega(observer)
            check("circular geodesic", abs(r**3 * omega**2 - (1 - a * omega) ** 2))
    frame(_native_from_bl(Event(1, 0.9, 6, 1e-7)))
    frame(_native_from_bl(Event(1, 0.9, 1.4359)), "near horizon", 1e-9)
    frame(_native_from_bl(Event(1, 0, 10), "boost", [0, 0.99999, 0]), "high boost", 1e-9)
    inner = CartesianObserver.from_bl(Event(1, 0.9, 1.8))
    native_inner = _native_from_bl(Event(1, 0.9, 1.8))
    frame(native_inner)
    xi_t, xi_phi = _axial_killing(native_inner)
    metric = np.asarray(native_inner.metric, dtype=float)
    velocity = np.asarray(native_inner.u, dtype=float)
    angular_momentum = float((metric @ velocity) @ xi_phi)
    omega = _cartesian_omega(native_inner)
    g_tphi = float((metric @ xi_t) @ xi_phi)
    g_phiphi = float((metric @ xi_phi) @ xi_phi)
    dragging = abs(omega + g_tphi / g_phiphi)
    if abs(omega) <= 1e-6:
        dragging = math.inf
    check("ZAMO angular momentum", abs(angular_momentum))
    check("ZAMO dragging", dragging)
    for outward in (True, False):
        classes = render(inner, 4, math.pi / 2, outward=outward, backend=BACKEND_CPP)["ray_class"]
        check("unresolved ergosphere pixels", np.sum(classes == "unresolved"), 0)

    pairs = [
        (Event(1, 0.9, 10), "static"),
        (Event(1, 0.9, 3), "prograde"),
        (Event(1, 0.9, 10), "retrograde"),
        (Event(1, 0.9, 1.8), "infall"),
        (Event(1, 0.8, 1.8, charge=0.5), "infall"),
        (Event(1, -0.6, 4, charge=0.7), "prograde"),
        (Event(1, -0.7, 8, 1.1, 0.4), "boost"),
    ]
    for event, model in pairs:
        zamo = CartesianObserver.from_bl(event, "zamo")
        moving = CartesianObserver.from_bl(event, model, [0.2, 0.3, -0.4] if model == "boost" else None)
        zamo_bl = Observer(event, "zamo")
        moving_bl = Observer(event, model, [0.2, 0.3, -0.4] if model == "boost" else None)
        frame(moving)
        curve = shell(zamo_bl)
        moving_curve, _ = aberrate(curve, moving_bl.beta)
        compared = 0
        for vector in ([1, 0.2, 0.1], [1, -0.3, -0.3], [-0.2, 0.4, -1], [-1, 0.3, 0.7]):
            direction = vector / np.linalg.norm(vector)
            other, factor = aberrate(direction, moving_bl.beta)
            if not (clear(direction, curve) and clear(other, moving_curve)):
                continue
            first, g = trace(zamo, direction, backend=BACKEND_CPP)
            second, h = trace(moving, other, backend=BACKEND_CPP)
            check("class mismatches", first.ray_class != second.ray_class, 0)
            check("unresolved paired rays", "unresolved" in (first.ray_class, second.ray_class), 0)
            if first.ray_class == second.ray_class == "escaped":
                compared += 1
                check(model + " sky (rad)", great_circle(first.theta, first.phi, second.theta, second.phi), 1e-8)
                check(model + " Doppler", abs(h / (factor * g) - 1), 1e-10)
        check(model + " missing escaped pairs", compared == 0, 0)
    return rows


def run_native_validation(*, fast_cross_chart: bool = False, image_size: int = 32) -> dict:
    print("Reference checks R1–R5", flush=True)
    r_rows = run_reference()
    for row in r_rows:
        flag = "PASS" if row["passed"] else "FAIL"
        print(f"{flag}  {row['check']:4}  {row['config']:12}  {row['detail']}", flush=True)

    print("Native V1–V13", flush=True)
    v_rows = run_v_suite(image_size=image_size)
    for row in v_rows:
        if row["passed"] is None:
            flag = "N/A "
        else:
            flag = "PASS" if row["passed"] else "FAIL"
        print(f"{flag}  {row['check']:4}  {row['config']:12}  {row['detail']}", flush=True)

    print("Native #18 moving-observer checks", flush=True)
    m2_rows = run_native_observer_checks()
    m2_failed = []
    for name, (value, limit) in m2_rows.items():
        passed = value <= limit
        if not passed:
            m2_failed.append(name)
        print(f"{'PASS' if passed else 'FAIL'}  #18  {name:40}  {value:.6g} (limit {limit:g})", flush=True)

    print("Native #34 cross-chart validation", flush=True)
    m3_report = _validate_cross_chart(fast=fast_cross_chart, backend=BACKEND_CPP)
    print(f"{'PASS' if m3_report.passed else 'FAIL'}  #34  backend=cpp  failures={len(m3_report.failures)}", flush=True)
    for key, value in m3_report.worst.items():
        print(f"      worst {key}: {value:.6g}", flush=True)

    r_failed = [row for row in r_rows if not row["passed"]]
    v_failed = [row for row in v_rows if row["passed"] is False]
    passed = not r_failed and not v_failed and not m2_failed and m3_report.passed
    return {
        "passed": passed,
        "r1_r5": r_rows,
        "v1_v13": v_rows,
        "m2": {name: {"value": value, "limit": limit} for name, (value, limit) in m2_rows.items()},
        "m3": {
            "passed": m3_report.passed,
            "failures": m3_report.failures,
            "worst": m3_report.worst,
            "population": m3_report.population,
        },
        "failures": {
            "r1_r5": len(r_failed),
            "v1_v13": len(v_failed),
            "m2": len(m2_failed),
            "m3": 0 if m3_report.passed else len(m3_report.failures),
        },
    }


def write_report(payload: dict, markdown: Path, json_path: Path) -> None:
    markdown.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Native C++20 validation",
        "",
        f"Result: {'PASS' if payload['passed'] else 'FAIL'}",
        "",
        "## R1–R5",
        "",
    ]
    for row in payload["r1_r5"]:
        lines.append(f"- {'PASS' if row['passed'] else 'FAIL'} {row['check']} {row['config']}: {row['detail']}")
    lines.extend(["", "## V1–V13", ""])
    for row in payload["v1_v13"]:
        flag = "n/a" if row["passed"] is None else ("PASS" if row["passed"] else "FAIL")
        lines.append(f"- {flag} {row['check']} {row['config']}: {row['detail']}")
    lines.extend(["", "## #18", ""])
    for name, item in payload["m2"].items():
        flag = "PASS" if item["value"] <= item["limit"] else "FAIL"
        lines.append(f"- {flag} {name}: {item['value']:.6g} (limit {item['limit']:g})")
    lines.extend(["", "## #34", "", f"- {'PASS' if payload['m3']['passed'] else 'FAIL'} python3 -m simularity.ks.validate --backend cpp"])
    for key, value in payload["m3"]["worst"].items():
        lines.append(f"- worst {key}: {value:.6g}")
    markdown.write_text("\n".join(lines) + "\n")
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="use the CI-sized #34 sample")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "m4_native.md")
    parser.add_argument("--json", type=Path, default=ROOT / "reports" / "m4_native.json")
    args = parser.parse_args(argv)
    payload = run_native_validation(fast_cross_chart=args.fast, image_size=args.image_size)
    write_report(payload, args.output, args.json)
    print(f"Wrote {args.output}", flush=True)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
