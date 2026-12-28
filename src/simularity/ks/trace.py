"""Trace Cartesian camera rays and classify them from the radial potential.

Classification uses the coordinate-invariant constants ``(E, L, Q)`` and
the Boyer–Lindquist radial momentum of the future-directed photon, matching
:func:`simularity.bl.geodesic.potentials.classify_radial`. Capture is decided before any
integration. Ingoing Kerr–Schild is regular across the future horizon
``H⁺`` and singular on the past horizon ``H⁻``, where a backward-traced
captured ray has ``p_r ~ 1/Δ`` and ``T → -∞``. Exterior captured camera rays are therefore not integrated across ``r₊``.
They are integrated only when a pre-horizon constraint sample is requested,
and then stop safely outside ``r₊``. For pure-KS cameras inside H⁺, the
regular inward future branch can instead trace backward out through H⁺.
Its invariants use no BL horizon denominator, and nonconnecting rays are
masked rather than pushed through the coordinate-singular past endpoint.

Escaped rays are integrated backward to ``handoff_r`` on the final outward
leg and continued with the regular ``u = 1/r`` tail of :mod:`simularity.bl.geodesic.tail`.
The handoff applies the chart twist ``Δφ(r)`` from :mod:`simularity.ks.charts`, so
the returned sky direction is the Boyer–Lindquist / asymptotic frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.camera import carter_from_state
from simularity.bl.geodesic.potentials import RayClass, classify_radial, radial_offset
from simularity.bl.geodesic.settings import H_TOL, K_ABS_TOL, K_REL_TOL, K_SWITCH, VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.observer.observer import Observer
from simularity.ks.camera import CartesianObserver, direction_in_unrolled_frame
from simularity.ks.geometry import (
    Geometry,
    axial_angular_momentum,
    delta_phi,
    inverse_metric,
    kerr_radius,
    killing_energy,
)
from simularity.ks.integrator import (
    CartesianDiagnostics,
    kerr_radius_of,
    pack_state,
)

CHART_KERR_SCHILD = "kerr-schild"
CHART_BOYER_LINDQUIST = "boyer-lindquist"
CHARTS = (CHART_KERR_SCHILD, CHART_BOYER_LINDQUIST)
POLE_SIN_HANDOFF = 1e-4
AXIS_LEAVE = 1e-8
HANDOFF_RADIUS_ATOL = 1e-9


@dataclass
class CartesianConstants:
    """Invariant photon constants and Boyer–Lindquist momenta at one KS event."""

    r: float
    theta: float
    phi: float | None
    E: float
    L: float
    Q: float
    K: float
    p_r: float
    p_theta: float
    on_axis: bool


@dataclass(frozen=True)
class KSInvariants:
    """Regular local invariants in ingoing KS, including at either horizon."""

    r: float
    theta: float
    psi: float | None
    E: float
    L: float
    Q: float
    K: float
    dr_future: float
    dr_scale: float
    p_theta: float
    on_axis: bool


@dataclass
class CartesianTraceResult:
    """Sky result of one Cartesian ray, with the Boyer–Lindquist outcome names."""

    ray_class: str
    theta: float | None = None
    phi: float | None = None
    turn: float | None = None
    handoff_r: float | None = None
    handoff_theta: float | None = None
    handoff_phi: float | None = None
    handoff_p_theta: float | None = None
    failure: str | None = None
    diagnostics: CartesianDiagnostics | None = None
    E: float = 0.0
    L: float = 0.0
    Q: float = 0.0
    K: float = 0.0
    chart: str = CHART_KERR_SCHILD
    sample_r: float | None = None
    sample_state: np.ndarray | None = None
    r_min: float | None = None


def _exact_axis(x: float, y: float) -> bool:
    return x == 0.0 and y == 0.0


def bl_colatitude(geometry: Geometry, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Return ``(r, θ, sin θ)``. ``sin(π)`` is not used; the south pole is exact."""
    r = kerr_radius(x, y, z, geometry.a)
    if r == 0.0:
        raise ValueError("colatitude is undefined at the Kerr ring r = 0")
    if _exact_axis(x, y):
        theta = 0.0 if z >= 0.0 else math.pi
        return r, theta, 0.0
    sin_th = math.sqrt((x * x + y * y) / (r * r + geometry.a * geometry.a))
    cos_th = max(-1.0, min(1.0, z / r))
    theta = math.atan2(sin_th, cos_th)
    return r, theta, sin_th


def _radius_gradient(geometry: Geometry, x: float, y: float, z: float, r: float) -> tuple[float, float, float]:
    if geometry.a == 0.0:
        return x / r, y / r, z / r
    tmp = x * x + y * y + z * z - geometry.a * geometry.a
    scale = math.hypot(tmp, 2.0 * geometry.a * z)
    return (
        x * r / scale,
        y * r / scale,
        z * (scale + x * x + y * y + z * z + geometry.a * geometry.a) / (2.0 * r * scale),
    )


def invariants_from_ks(
    geometry: Geometry, x: float, y: float, z: float, p_cov
) -> KSInvariants:
    """Compute E, Lz, Q, K and dr/dλ without a BL horizon denominator."""
    p = np.asarray(p_cov, dtype=float)
    if p.shape != (4,) or not np.isfinite(p).all():
        raise ValueError("covariant momentum must have four finite components")
    r, theta, sin_th = bl_colatitude(geometry, x, y, z)
    E = killing_energy(p)
    L = axial_angular_momentum(p, x, y)
    ginv = inverse_metric(geometry, x, y, z)
    velocity = ginv @ p
    drx, dry, drz = _radius_gradient(geometry, x, y, z, r)
    dr_dlam = drx * velocity[1] + dry * velocity[2] + drz * velocity[3]
    cos_th = math.cos(theta) if not _exact_axis(x, y) else (1.0 if z >= 0.0 else -1.0)
    sigma = r * r + geometry.a * geometry.a * cos_th * cos_th
    on_axis = _exact_axis(x, y)
    if on_axis:
        transverse = math.hypot(float(velocity[1]), float(velocity[2]))
        dtheta = transverse / math.sqrt(r * r + geometry.a * geometry.a)
        p_theta = sigma * dtheta
        psi = None
        if L != 0.0 and abs(L) > 1e-12 * max(1.0, abs(E)):
            raise ValueError("nonzero axial momentum on the spin axis")
        L = 0.0
    else:
        psi = math.atan2(r * y - geometry.a * x, r * x + geometry.a * y)
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        dx_dth = (r * cos_psi - geometry.a * sin_psi) * cos_th
        dy_dth = (r * sin_psi + geometry.a * cos_psi) * cos_th
        dz_dth = -r * sin_th
        p_theta = float(p[1] * dx_dth + p[2] * dy_dth + p[3] * dz_dth)
    sine = 1e-300 if on_axis or sin_th == 0.0 else sin_th
    Q, K = carter_from_state(geometry.a, E, L, p_theta, sine, cos_th)
    dr_scale = abs(drx * velocity[1]) + abs(dry * velocity[2]) + abs(drz * velocity[3])
    return KSInvariants(r, theta, psi, E, L, Q, K, dr_dlam, dr_scale, p_theta, on_axis)


def constants_from_ks(
    geometry: Geometry, x: float, y: float, z: float, p_cov
) -> CartesianConstants:
    """Exterior BL momenta plus invariant photon constants at one KS event."""
    inv = invariants_from_ks(geometry, x, y, z, p_cov)
    if not geometry.flat and inv.r <= geometry.outer_horizon():
        raise ValueError("BL radial momentum and azimuth require exterior radii")
    if geometry.flat:
        p_r = inv.dr_future
    else:
        cos_th = math.cos(inv.theta) if not inv.on_axis else (1.0 if z >= 0.0 else -1.0)
        sigma = inv.r * inv.r + geometry.a * geometry.a * cos_th * cos_th
        p_r = sigma * inv.dr_future / geometry.delta(inv.r)
    phi = None if inv.psi is None else inv.psi + (0.0 if geometry.flat else delta_phi(geometry, inv.r))
    return CartesianConstants(inv.r, inv.theta, phi, inv.E, inv.L, inv.Q, inv.K, p_r, inv.p_theta, inv.on_axis)


def crosses_future_horizon(geometry: Geometry, inv: KSInvariants) -> bool:
    """Can a past-directed interior photon enter this exterior via H+?

    At H+ the conserved contraction with the future horizon generator is
    proportional to P_+ = E(r_+²+a²) − a Lz. A strictly positive P_+ is
    required for crossing from the interior in the past direction. The
    other branch approaches the coordinate-singular past endpoint; it
    does not see this exterior and must not be numerically forced across.
    """
    r_plus = geometry.outer_horizon()
    # A horizon generator itself has P+ = dr/dλ = 0. When a camera
    # lies on H+ to roundoff, cancellation in the radial contraction
    # must not create a fake crossing of that generator.
    if abs(inv.r - r_plus) <= 8 * math.ulp(r_plus) and abs(inv.dr_future) <= 32 * np.finfo(float).eps * inv.dr_scale:
        return False
    P_plus = math.fsum((inv.E * (r_plus - geometry.M) * (r_plus + geometry.M),
                       radial_offset(geometry.M, geometry.a, inv.E, inv.L)))
    return bool(P_plus > 0.0 and inv.dr_future < 0.0)


def _as_cartesian_observer(observer) -> CartesianObserver:
    if isinstance(observer, CartesianObserver):
        return observer
    if isinstance(observer, Observer):
        beta = observer.beta if observer.model == "boost" else None
        return CartesianObserver.from_bl(observer.event, observer.model, beta)
    raise TypeError("observer must be a CartesianObserver or simularity.bl.observer.observer.Observer")


def capture_stop_radius(geometry: Geometry, r_o: float) -> float:
    """Stay a finite gap outside ``r₊``, matching the Boyer–Lindquist sampler."""
    r_plus = geometry.outer_horizon()
    return r_plus + min(0.2, 0.5 * (r_o - r_plus))


# Backward Kerr–Schild captured rays approach the past-horizon singularity.
# Default DOP853 steps can then leave |g p p|/E² above the advertised limit.
_CAPTURED_MAX_STEPS = (np.inf, 0.01, 0.002, 0.001)
_CAPTURED_CONSERVED_ABS = 1e-10
_BUDGET_EXHAUSTED = "field-evaluation budget exhausted"


def sky_error(result: CartesianTraceResult, theta: float, phi: float) -> float:
    from simularity.bl.geodesic.angles import great_circle

    if result.theta is None or result.phi is None:
        return math.inf
    return great_circle(result.theta, result.phi, theta, phi)


def trace_launch(observer, p_cov, **options):
    """Trace via the bundled GRITE engine; independent reference lives in GRITE validation."""
    from simularity.ks.backend import trace_launch as native_trace_launch
    return native_trace_launch(observer, p_cov, **options)


def trace_observer(observer, direction, **options):
    """Trace one observer ray using the bundled GRITE engine."""
    from simularity.ks.backend import trace_observer as native_trace_observer
    return native_trace_observer(observer, direction, **options)
