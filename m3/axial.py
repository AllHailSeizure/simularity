"""Exact axial cameras, circular-shadow checks and the C7 inclination limit.

The milestone-1 renderer cannot seat an observer on ``sin θ = 0``. These
helpers build the Cartesian cameras for ``C7_axial`` and its south-pole
twin, compare a traced shadow with the ``L = 0`` critical curve, and
measure how the near-axis C7 sequence approaches that axial view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from m1.angles import great_circle
from m1.camera import alpha_of, pinhole_xy
from m1.configs import CONFIGS, Configuration
from m1.potentials import RayClass, classify_radial
from m1.settings import (
    H_TOL,
    K_ABS_TOL,
    K_REL_TOL,
    K_SWITCH,
    V3_ANGLE,
    V4_ANGLE_AT_0_1_DEG,
    V4_RTOL_LOOSE,
    V4_RTOL_TIGHT,
    V5_ANGLE,
    V5_BISECT,
    VALIDATION_ATOL,
    VALIDATION_RTOL,
)
from m2.observer import Event
from m3.backend import BACKEND_CPP, BACKEND_PYTHON, native_module, native_observer, require_backend, trace_launch
from m3.camera import CartesianObserver
from m3.configs import AXIAL_CONFIGS, C7_AXIAL, C7_INCLINATION_SEQUENCE_DEG
from m3.critical import AxialCriticalCurve, axial_curve_for_observer, axial_shadow_angle
from m3.geometry import Geometry
from m3.trace import constants_from_ks
from reference.kerr import sky_axial_pinhole

# Modest samples keep the unit tests inside the pull-request budget.
# Full-resolution frames stay available through ``m3.render.render``.
V3_PIXELS = (
    (0.20, 0.00),
    (0.00, 0.22),
    (0.15, 0.08),
    (-0.18, 0.11),
    (0.28, -0.07),
    (-0.12, -0.16),
)
V4_AZIMUTHS = 4
V4_DELTAS_DEG = (0.1, 0.01)
V5_AZIMUTHS = 16
SHADOW_AZIMUTHS = 16
CONVERGENCE_PIXELS = ((0.25, 0.05), (-0.18, 0.12), (0.00, 0.30))
UNRESOLVED_FRACTION = 1e-4
UNRESOLVED_CURVE_RAD = 1e-6


@dataclass(frozen=True)
class CheckResult:
    """One scored axial check."""

    name: str
    passed: bool
    detail: str


def geometry_of(cfg: Configuration) -> Geometry:
    return Geometry(cfg.M, cfg.a, cfg.charge)


def observer_for_configuration(
    cfg: Configuration, model: str = "static", roll: float = 0.0
) -> CartesianObserver:
    """Cartesian camera for a milestone configuration, including the poles."""
    return CartesianObserver.from_bl(
        Event(cfg.M, cfg.a, cfg.r_o, cfg.theta_o, cfg.phi_o, cfg.charge),
        model,
        roll=roll,
    )


def axial_observer(
    cfg: Configuration = C7_AXIAL, model: str = "static", roll: float = 0.0
) -> CartesianObserver:
    observer = observer_for_configuration(cfg, model, roll)
    if not observer.on_axis:
        raise ValueError(f"{cfg.name} is not an axial camera")
    return observer


def pinhole_view(x: float, y: float, *, outward: bool = False) -> np.ndarray:
    """Unit viewing direction of an inward pinhole, matching ``m3.render``."""
    sign = 1.0 if outward else -1.0
    direction = np.array([sign, -y, -sign * x], dtype=float)
    return direction / np.linalg.norm(direction)


def trace_pinhole(
    observer: CartesianObserver,
    x: float,
    y: float,
    *,
    rtol: float,
    atol: float,
    handoff_r: float | None = None,
    backend: str = BACKEND_PYTHON,
):
    launch = observer.launch(pinhole_view(x, y))
    return trace_launch(
        observer, launch.p_cov, rtol=rtol, atol=atol, handoff_r=handoff_r, backend=backend
    )


def classify_direction(
    observer: CartesianObserver, direction, *, backend: str = BACKEND_PYTHON
) -> str:
    """Classify one camera direction with the selected backend's launch path."""
    backend = require_backend(backend)
    if backend == BACKEND_CPP:
        native = native_module()
        camera = native_observer(observer)
        launch = camera.launch(np.asarray(direction, dtype=float))
        constants = native.constants_from_ks(
            camera.geometry,
            camera.event.x,
            camera.event.y,
            camera.event.z,
            launch["p_cov"],
        )
        if camera.geometry.flat:
            return RayClass.ESCAPED.value
        classified = native.classify_radial(
            camera.geometry.M,
            camera.geometry.a,
            constants["r"],
            constants["p_r"],
            constants["E"],
            constants["L"],
            constants["Q"],
            camera.geometry.charge,
        )
        return classified["ray_class"]
    launch = observer.launch(direction)
    constants = constants_from_ks(
        observer.geometry,
        observer.event.x,
        observer.event.y,
        observer.event.z,
        launch.p_cov,
    )
    if observer.geometry.flat:
        return RayClass.ESCAPED.value
    kind, _turn = classify_radial(
        observer.geometry.M,
        observer.geometry.a,
        constants.r,
        constants.p_r,
        constants.E,
        constants.L,
        constants.Q,
        observer.geometry.charge,
    )
    return kind.value


def classify_pinhole(
    observer: CartesianObserver, x: float, y: float, *, backend: str = BACKEND_PYTHON
) -> str:
    return classify_direction(observer, pinhole_view(x, y), backend=backend)


def _bisect_alpha(observer: CartesianObserver, psi: float, *, backend: str = BACKEND_PYTHON) -> float:
    # Start inside the old bound, then open the bracket across the forward
    # hemisphere until an escaped direction is found. A close observer can
    # have a shadow wider than 1.2 rad. Stay a little short of π/2 so the
    # pinhole radius tan α remains a usable screen coordinate.
    lo = 0.0
    hi = 1.2
    limit = 0.5 * math.pi - 1e-4

    def captured(alpha: float) -> bool:
        rho = math.tan(alpha)
        return (
            classify_pinhole(
                observer, rho * math.cos(psi), rho * math.sin(psi), backend=backend
            )
            == RayClass.CAPTURED.value
        )

    if not captured(lo):
        raise RuntimeError(f"axial bisection bracket failed at ψ={psi}")
    while captured(hi):
        if hi >= limit:
            raise RuntimeError(f"axial bisection bracket failed at ψ={psi}")
        hi = min(limit, hi + 0.15)
    while hi - lo > V5_BISECT:
        mid = 0.5 * (lo + hi)
        if captured(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def shadow_radii(
    observer: CartesianObserver, n_psi: int = SHADOW_AZIMUTHS, *, backend: str = BACKEND_PYTHON
) -> np.ndarray:
    """Bisected shadow radii ``tan α`` at evenly spaced image azimuths."""
    radii = []
    for k in range(n_psi):
        psi = -math.pi + (2.0 * math.pi * k) / n_psi
        radii.append(math.tan(_bisect_alpha(observer, psi, backend=backend)))
    return np.asarray(radii, dtype=float)


def check_circular_shadow(
    observer: CartesianObserver | None = None,
    curve: AxialCriticalCurve | None = None,
    n_psi: int = SHADOW_AZIMUTHS,
    *,
    backend: str = BACKEND_PYTHON,
) -> CheckResult:
    """The axial outline is a circle whose radius matches the ``L = 0`` curve."""
    if observer is None:
        observer = axial_observer()
    if curve is None:
        curve = axial_curve_for_observer(observer)
    else:
        # A caller-supplied static curve is still the wrong boundary for a
        # moving camera, whose aberrated shadow is not that circle.
        axial_curve_for_observer(observer)
    radii = shadow_radii(observer, n_psi, backend=backend)
    spread = float(np.max(radii) - np.min(radii))
    radius_err = float(np.max(np.abs(radii - curve.rho)))
    alpha_err = float(np.max(np.abs(np.arctan(radii) - curve.alpha)))
    # Circularity is an angle test at the V5 scale. The radius itself is
    # recovered from the same bisection, so it inherits that tolerance.
    passed = alpha_err <= V5_ANGLE and spread <= math.tan(curve.alpha + V5_ANGLE) - math.tan(
        max(curve.alpha - V5_ANGLE, 0.0)
    )
    detail = (
        f"n={n_psi} rho={curve.rho:.8f} spread={spread:.3e} "
        f"max|rho-analytic|={radius_err:.3e} max|alpha-analytic|={alpha_err:.3e} "
        f"(limit {V5_ANGLE:.0e} rad)"
    )
    return CheckResult("circular-shadow", passed, detail)


def _observer_is_south(observer: CartesianObserver, south: bool) -> bool:
    """Use the seated pole, and reject a flag that names the other pole."""
    if observer.on_axis:
        actual = observer.event.z < 0.0
        if south != actual:
            raise ValueError("south flag does not match the axial observer")
        return actual
    return south


def _unrolled_pixel(observer: CartesianObserver, x: float, y: float) -> tuple[float, float]:
    """Map a rolled screen pixel onto the pinned axial tetrad.

    Positive roll turns image ``+x`` toward image ``+y``, so the same
    physical ray sits at the oppositely rotated pixel. ``sky_axial_pinhole``
    always reads the unrolled tetrad.
    """
    roll = float(observer.roll)
    if roll == 0.0:
        return x, y
    cosine = math.cos(roll)
    sine = math.sin(roll)
    return x * cosine - y * sine, x * sine + y * cosine


def check_v3(
    observer: CartesianObserver, *, south: bool, dps: int = 25, backend: str = BACKEND_PYTHON
) -> CheckResult:
    """Escaped axial rays against the independent axial quadrature."""
    worst = 0.0
    failures = []
    geometry = observer.geometry
    south = _observer_is_south(observer, south)
    for x, y in V3_PIXELS:
        ray = trace_pinhole(
            observer, x, y, rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL, backend=backend
        )
        x_ref, y_ref = _unrolled_pixel(observer, x, y)
        reference = sky_axial_pinhole(
            geometry.M,
            geometry.a,
            observer.r,
            x_ref,
            y_ref,
            dps=dps,
            south=south,
            charge=geometry.charge,
        )
        if ray.ray_class != "escaped" or reference["class"] != "escaped" or ray.theta is None:
            failures.append(f"({x},{y}) class {ray.ray_class}/{reference['class']}")
            continue
        angle = great_circle(ray.theta, ray.phi, float(reference["theta"]), float(reference["phi"]))
        worst = max(worst, angle)
        if angle > V3_ANGLE:
            failures.append(f"({x},{y}) ang={angle:.3e}")
    passed = not failures and worst <= V3_ANGLE
    detail = f"n={len(V3_PIXELS)} max ang={worst:.3e} (limit {V3_ANGLE:.0e})"
    if failures:
        detail += "; " + "; ".join(failures[:4])
    return CheckResult("V3", passed, detail)


def check_v4(
    observer: CartesianObserver, *, south: bool, dps: int = 25, backend: str = BACKEND_PYTHON
) -> CheckResult:
    """Near-edge sky error at the loose and tight validation tolerances."""
    curve = axial_curve_for_observer(observer)
    geometry = observer.geometry
    south = _observer_is_south(observer, south)
    misses = []
    checked = 0
    for k in range(V4_AZIMUTHS):
        psi = -math.pi + (2.0 * math.pi * k) / V4_AZIMUTHS
        for delta_deg in V4_DELTAS_DEG:
            alpha = curve.alpha + math.radians(delta_deg)
            rho = math.tan(alpha)
            x = rho * math.cos(psi)
            y = rho * math.sin(psi)
            x_ref, y_ref = _unrolled_pixel(observer, x, y)
            reference = sky_axial_pinhole(
                geometry.M,
                geometry.a,
                observer.r,
                x_ref,
                y_ref,
                dps=dps,
                south=south,
                charge=geometry.charge,
            )
            loose = trace_pinhole(
                observer, x, y, rtol=V4_RTOL_LOOSE, atol=VALIDATION_ATOL, backend=backend
            )
            tight = trace_pinhole(
                observer, x, y, rtol=V4_RTOL_TIGHT, atol=VALIDATION_ATOL, backend=backend
            )
            checked += 1
            bound = V4_ANGLE_AT_0_1_DEG * (0.1 / delta_deg)
            if (
                reference["class"] != "escaped"
                or loose.ray_class != "escaped"
                or tight.ray_class != "escaped"
                or loose.theta is None
                or tight.theta is None
            ):
                misses.append(f"ψ={psi:.3f} δ={delta_deg} class")
                continue
            err_l = great_circle(loose.theta, loose.phi, float(reference["theta"]), float(reference["phi"]))
            err_t = great_circle(tight.theta, tight.phi, float(reference["theta"]), float(reference["phi"]))
            if err_l > bound or err_t > bound:
                misses.append(f"ψ={psi:.3f} δ={delta_deg} err {err_l:.3e}/{err_t:.3e}")
                continue
            if err_t < bound / 100.0:
                continue
            if err_t == 0.0 or err_l >= 10.0 * err_t:
                continue
            misses.append(f"ψ={psi:.3f} δ={delta_deg} shrink {err_l:.3e} → {err_t:.3e}")
    detail = f"n={checked} misses={len(misses)}"
    if misses:
        detail += "; " + "; ".join(misses[:4])
    return CheckResult("V4", not misses, detail)


def check_v5(observer: CartesianObserver | None = None, *, backend: str = BACKEND_PYTHON) -> CheckResult:
    """Bisected axial edge against the analytic critical angle."""
    if observer is None:
        observer = axial_observer()
    curve = axial_curve_for_observer(observer)
    worst = 0.0
    for k in range(V5_AZIMUTHS):
        psi = -math.pi + (2.0 * math.pi * k) / V5_AZIMUTHS
        worst = max(worst, abs(_bisect_alpha(observer, psi, backend=backend) - curve.alpha))
    return CheckResult(
        "V5",
        worst <= V5_ANGLE,
        f"max |bisect−curve|={worst:.3e} rad (limit {V5_ANGLE:.0e})",
    )


def _constraint_measures(observer: CartesianObserver, ray) -> tuple[float, float, float, float]:
    """Return ``(k_rel, k_abs_dimless, kappa, h)`` for one integrated ray."""
    if ray.diagnostics is None or ray.diagnostics.n_steps <= 0:
        raise RuntimeError("constraint sample needs an integrated ray")
    energy = ray.E if ray.E else 1.0
    ell = observer.r if observer.geometry.flat else observer.geometry.M
    # On the axis L stays 0, so the Carter drift of K equals the drift of Q.
    k_abs = ray.diagnostics.q_max_abs
    k_rel = k_abs / max(abs(ray.K), 1e-30)
    scale = ell * ell * energy * energy
    return k_rel, k_abs / scale, abs(ray.K) / scale, ray.diagnostics.null_max / (energy * energy)


def check_v10_v11(
    observer: CartesianObserver, *, backend: str = BACKEND_PYTHON
) -> tuple[CheckResult, CheckResult]:
    """Carter and null residuals on the V3 sample, at the M1 thresholds."""
    k_bad = 0
    h_bad = 0
    worst_h = 0.0
    worst_note = ""
    n = 0
    for x, y in V3_PIXELS:
        ray = trace_pinhole(
            observer, x, y, rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL, backend=backend
        )
        if ray.ray_class != "escaped":
            k_bad += 1
            h_bad += 1
            worst_note = f"({x},{y}) {ray.ray_class}"
            continue
        k_rel, dimless, kappa, hamiltonian = _constraint_measures(observer, ray)
        n += 1
        worst_h = max(worst_h, hamiltonian)
        if kappa < K_SWITCH:
            k_ok = dimless <= K_ABS_TOL
        else:
            k_ok = k_rel <= K_REL_TOL
        if not k_ok:
            k_bad += 1
            worst_note = f"({x},{y}) |ΔK|/K={k_rel:.3e}"
        if hamiltonian > H_TOL:
            h_bad += 1
    v10 = CheckResult(
        "V10",
        k_bad == 0 and n > 0,
        f"sampled rays={n} failures={k_bad} {worst_note}".rstrip(),
    )
    v11 = CheckResult(
        "V11",
        h_bad == 0 and n > 0 and worst_h <= H_TOL,
        f"max |g p p|/E²={worst_h:.3e} (limit {H_TOL:.0e}) on {n} rays",
    )
    return v10, v11


def check_v12(
    observer: CartesianObserver,
    cfg: Configuration = C7_AXIAL,
    size: int = 16,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    backend: str = BACKEND_PYTHON,
) -> CheckResult:
    """Class mask against the circular curve, plus the unresolved-population rule."""
    backend = require_backend(backend)
    curve = axial_curve_for_observer(observer)
    disagree = 0
    unresolved = []
    captured = 0
    for j in range(size):
        for i in range(size):
            x, y = pinhole_xy(i, j, size, size, cfg.fov)
            alpha = alpha_of(x, y)
            inside = alpha < curve.alpha
            if backend == BACKEND_CPP:
                # Trace every pixel with the native engine and score that class
                # against the analytic circle, including captured samples.
                ray = trace_pinhole(observer, x, y, rtol=rtol, atol=atol, backend=backend)
                classified = ray.ray_class
                if classified == "unresolved" or ray.failure:
                    unresolved.append((i, j, alpha))
            else:
                classified = classify_pinhole(observer, x, y, backend=backend)
                if classified != RayClass.CAPTURED.value:
                    ray = trace_pinhole(observer, x, y, rtol=rtol, atol=atol, backend=backend)
                    if ray.ray_class == "unresolved" or ray.failure:
                        unresolved.append((i, j, alpha))
            if classified == RayClass.CAPTURED.value:
                captured += 1
            if (classified == RayClass.CAPTURED.value) != inside and abs(alpha - curve.alpha) > V5_ANGLE:
                disagree += 1
    pixels = size * size
    fraction = len(unresolved) / pixels
    far = sum(1 for _i, _j, alpha in unresolved if abs(alpha - curve.alpha) > UNRESOLVED_CURVE_RAD)
    passed = disagree == 0 and fraction <= UNRESOLVED_FRACTION and far == 0
    detail = (
        f"{size}² captured={captured} disagree={disagree} "
        f"unresolved={len(unresolved)} fraction={fraction:.3e} far={far}"
    )
    return CheckResult("V12", passed, detail)


def inclination_sequence(
    degrees: tuple[float, ...] = C7_INCLINATION_SEQUENCE_DEG,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-13,
    n_psi: int = 8,
    backend: str = BACKEND_PYTHON,
) -> list[dict]:
    """Compare near-axis C7 cameras with the exact axial view.

    Each row reports the mean shadow-radius gap and the worst sky-angle gap
    on a fixed set of pixels. The pinned basis makes that sky gap fall to
    zero with the inclination, with no leftover roll.
    """
    axial = axial_observer(C7_AXIAL)
    axial_curve = axial_shadow_angle(C7_AXIAL.M, C7_AXIAL.a, C7_AXIAL.r_o, C7_AXIAL.charge)
    axial_rays = {
        pixel: trace_pinhole(axial, pixel[0], pixel[1], rtol=rtol, atol=atol, backend=backend)
        for pixel in CONVERGENCE_PIXELS
    }
    rows = []
    base = CONFIGS["C7"]
    for theta_deg in degrees:
        if theta_deg == 0.0:
            observer = axial
            radii = shadow_radii(observer, n_psi, backend=backend)
            sky_gap = 0.0
        else:
            cfg = Configuration(
                f"C7_{theta_deg:g}",
                base.spacetime,
                base.M,
                base.a,
                base.r_o,
                math.radians(theta_deg),
                base.fov,
                base.phi_o,
                base.charge,
            )
            observer = observer_for_configuration(cfg)
            radii = shadow_radii(observer, n_psi, backend=backend)
            sky_gap = 0.0
            for pixel, axial_ray in axial_rays.items():
                ray = trace_pinhole(
                    observer, pixel[0], pixel[1], rtol=rtol, atol=atol, backend=backend
                )
                if (
                    ray.ray_class != "escaped"
                    or axial_ray.ray_class != "escaped"
                    or ray.theta is None
                    or axial_ray.theta is None
                ):
                    sky_gap = math.inf
                    break
                sky_gap = max(
                    sky_gap,
                    great_circle(ray.theta, ray.phi, axial_ray.theta, axial_ray.phi),
                )
        radius_gap = float(np.max(np.abs(radii - axial_curve.rho)))
        rows.append(
            {
                "theta_deg": float(theta_deg),
                "mean_rho": float(np.mean(radii)),
                "rho_spread": float(np.max(radii) - np.min(radii)),
                "radius_gap": radius_gap,
                "sky_gap": float(sky_gap),
                "axial_rho": axial_curve.rho,
            }
        )
    return rows


def format_inclination_sequence(rows: list[dict]) -> str:
    lines = [
        "theta_deg  mean_rho  rho_spread  radius_gap  sky_gap",
    ]
    for row in rows:
        lines.append(
            f"{row['theta_deg']:8.3f}  {row['mean_rho']:.8f}  {row['rho_spread']:.3e}  "
            f"{row['radius_gap']:.3e}  {row['sky_gap']:.3e}"
        )
    return "\n".join(lines)


def run_axial_checks(cfg: Configuration = C7_AXIAL, *, backend: str = BACKEND_PYTHON) -> list[CheckResult]:
    """Score the exact axial view with the milestone-1 V3–V5 and V10–V12 limits."""
    backend = require_backend(backend)
    observer = axial_observer(cfg)
    south = cfg.theta_o == math.pi
    results = [
        check_circular_shadow(observer, backend=backend),
        check_v3(observer, south=south, backend=backend),
        check_v4(observer, south=south, backend=backend),
        check_v5(observer, backend=backend),
    ]
    results.extend(check_v10_v11(observer, backend=backend))
    results.append(check_v12(observer, cfg, backend=backend))
    return results


# Re-export the named cameras so callers can stay in this module.
AXIAL_VIEWS = AXIAL_CONFIGS
