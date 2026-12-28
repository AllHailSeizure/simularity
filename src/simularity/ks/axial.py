"""Exact axial cameras, circular-shadow checks and the C7 inclination limit.

The Boyer–Lindquist renderer cannot seat an observer on ``sin θ = 0``. These
helpers build the Cartesian cameras for ``C7_axial`` and its south-pole
twin, compare a traced shadow with the ``L = 0`` critical curve, and
measure how the near-axis C7 sequence approaches that axial view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.camera import alpha_of, pinhole_xy
from simularity.bl.geodesic.configs import CONFIGS, Configuration
from simularity.bl.geodesic.potentials import RayClass, classify_radial
from simularity.bl.geodesic.settings import (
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
from simularity.bl.observer.observer import Event
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON, native_module, native_observer, require_backend, trace_launch
from simularity.ks.camera import CartesianObserver, pinhole_view
from simularity.ks.configs import AXIAL_CONFIGS, C7_AXIAL, C7_INCLINATION_SEQUENCE_DEG
from simularity.ks.critical import AxialCriticalCurve, axial_curve_for_observer, axial_shadow_angle
from simularity.ks.geometry import Geometry
from simularity.ks.trace import constants_from_ks

# Modest samples keep the unit tests inside the pull-request budget.
# Full-resolution frames stay available through ``simularity.ks.render.render``.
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


def geometry_of(cfg: Configuration) -> Geometry:
    return Geometry(cfg.M, cfg.a, cfg.charge)


def observer_for_configuration(
    cfg: Configuration, model: str = "static", roll: float = 0.0
) -> CartesianObserver:
    """Cartesian camera for a Boyer–Lindquist camera preset, including the poles."""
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


def trace_pinhole(
    observer: CartesianObserver,
    x: float,
    y: float,
    *,
    rtol: float,
    atol: float,
    handoff_r: float | None = None,
    backend: str = BACKEND_CPP,
):
    launch = observer.launch(pinhole_view(x, y))
    return trace_launch(
        observer, launch.p_cov, rtol=rtol, atol=atol, handoff_r=handoff_r, backend=backend
    )


def classify_direction(
    observer: CartesianObserver, direction, *, backend: str = BACKEND_CPP
) -> str:
    """Classify one camera direction with the selected backend's launch path."""
    backend = require_backend(backend)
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


def classify_pinhole(
    observer: CartesianObserver, x: float, y: float, *, backend: str = BACKEND_CPP
) -> str:
    return classify_direction(observer, pinhole_view(x, y), backend=backend)


def _bisect_alpha(observer: CartesianObserver, psi: float, *, backend: str = BACKEND_CPP) -> float:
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
    observer: CartesianObserver, n_psi: int = SHADOW_AZIMUTHS, *, backend: str = BACKEND_CPP
) -> np.ndarray:
    """Bisected shadow radii ``tan α`` at evenly spaced image azimuths."""
    radii = []
    for k in range(n_psi):
        psi = -math.pi + (2.0 * math.pi * k) / n_psi
        radii.append(math.tan(_bisect_alpha(observer, psi, backend=backend)))
    return np.asarray(radii, dtype=float)


def inclination_sequence(
    degrees: tuple[float, ...] = C7_INCLINATION_SEQUENCE_DEG,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-13,
    n_psi: int = 8,
    backend: str = BACKEND_CPP,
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


# Re-export the named cameras so callers can stay in this module.
AXIAL_VIEWS = AXIAL_CONFIGS
