"""Maps between Boyer–Lindquist and ingoing Cartesian Kerr–Schild charts.

Boyer–Lindquist events use ``(t, r, θ, φ)``. Cartesian events use
``(T, x, y, z)``. With the asymptotic twist ``Δφ(r)`` of
:func:`simularity.ks.geometry.delta_phi`,

    ψ = φ - Δφ(r),
    x + i y = (r + i a) sin θ exp(i ψ),
    z = r cos θ,
    T = t + F(r),

where ``F'(r) = (2 M r - charge²) / Δ``. Contravariant vectors transform
with the Jacobian ``∂x_KS / ∂x_BL``. Covariant covectors transform with
the inverse transpose.

The Boyer–Lindquist chart is ill-conditioned near the poles, where
``sin θ → 0`` and the azimuthal direction degenerates, and near the outer
horizon, where ``Δ → 0`` and ``∂T/∂r`` diverges. Cartesian Kerr–Schild
coordinates remain regular at both places. Exact-axis events have no
Boyer–Lindquist azimuth; convert those cameras in the Cartesian chart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.metric import check_exterior
from simularity.ks.geometry import (
    Geometry,
    delta_phi,
    kerr_radius,
    time_shift,
    time_shift_derivative,
)


# Boyer–Lindquist inversion of a Cartesian Jacobian loses digits once the
# coordinate singularity is close. These thresholds mark the documented
# ill-conditioned regimes; they are diagnostics, not chart cuts.
POLE_SIN_LIMIT = 1e-6
HORIZON_GAP_LIMIT = 1e-4


@dataclass(frozen=True)
class BLEvent:
    """An event in Boyer–Lindquist coordinates."""

    t: float
    r: float
    theta: float
    phi: float


@dataclass(frozen=True)
class KSEvent:
    """An event in ingoing Cartesian Kerr–Schild coordinates."""

    T: float
    x: float
    y: float
    z: float


def _as_geometry(geometry: Geometry | tuple[float, float, float]) -> Geometry:
    if isinstance(geometry, Geometry):
        return geometry
    M, a, charge = geometry
    return Geometry(M, a, charge)


def _exact_pole(theta: float) -> bool:
    """True at the exact north or south pole.

    ``sin(π)`` is about ``1.22e-16``, so a sine test alone misses the south pole.
    """
    return theta <= 0.0 or theta >= math.pi


def bl_embedding(geometry: Geometry, r: float, theta: float, phi: float) -> tuple[float, float, float, float]:
    """Return ``(x, y, z, ψ)`` for a Boyer–Lindquist spatial event."""
    psi = phi if geometry.flat else phi - delta_phi(geometry, r)
    if _exact_pole(theta):
        return 0.0, 0.0, r if theta <= 0.0 else -r, psi
    sin_th = math.sin(theta)
    cos_th = math.cos(theta)
    cos_psi = math.cos(psi)
    sin_psi = math.sin(psi)
    x = (r * cos_psi - geometry.a * sin_psi) * sin_th
    y = (r * sin_psi + geometry.a * cos_psi) * sin_th
    z = r * cos_th
    return x, y, z, psi


def bl_to_ks(geometry: Geometry, event: BLEvent) -> KSEvent:
    """Map a Boyer–Lindquist event to Cartesian Kerr–Schild coordinates."""
    geometry = _as_geometry(geometry)
    if not geometry.flat:
        check_exterior(geometry.M, geometry.a, event.r, geometry.charge)
    elif event.r <= 0.0:
        raise ValueError("flat-space radius must be positive")
    if not 0.0 <= event.theta <= math.pi:
        raise ValueError("colatitude must lie in [0, π]")
    x, y, z, _ = bl_embedding(geometry, event.r, event.theta, event.phi)
    T = event.t + time_shift(geometry, event.r)
    return KSEvent(T, x, y, z)


def ks_to_bl(geometry: Geometry, event: KSEvent) -> BLEvent:
    """Map a Cartesian Kerr–Schild event to Boyer–Lindquist coordinates.

    Raises ``ValueError`` on the spin axis, where ``φ`` is undefined.
    """
    geometry = _as_geometry(geometry)
    r = kerr_radius(event.x, event.y, event.z, geometry.a)
    if not geometry.flat:
        check_exterior(geometry.M, geometry.a, r, geometry.charge)
    elif r <= 0.0:
        raise ValueError("flat-space radius must be positive")
    if event.x == 0.0 and event.y == 0.0:
        raise ValueError("Boyer-Lindquist azimuth is undefined on the spin axis")
    # atan2 keeps a small colatitude accurate; acos(z/r) loses it near a pole.
    sin_th = math.sqrt((event.x * event.x + event.y * event.y) / (r * r + geometry.a * geometry.a))
    cos_th = max(-1.0, min(1.0, event.z / r))
    theta = math.atan2(sin_th, cos_th)
    # (r x + a y) + i (r y - a x) = (r² + a²) sin θ exp(i ψ)
    psi = math.atan2(r * event.y - geometry.a * event.x, r * event.x + geometry.a * event.y)
    phi = psi + (0.0 if geometry.flat else delta_phi(geometry, r))
    t = event.T - time_shift(geometry, r)
    return BLEvent(t, r, theta, phi)


def jacobian_bl_to_ks(geometry: Geometry, r: float, theta: float, phi: float) -> np.ndarray:
    """``∂(T, x, y, z) / ∂(t, r, θ, φ)`` at a Boyer–Lindquist event."""
    geometry = _as_geometry(geometry)
    if geometry.flat:
        psi = phi
        dpsi_dr = 0.0
        dT_dr = 0.0
    else:
        check_exterior(geometry.M, geometry.a, r, geometry.charge)
        psi = phi - delta_phi(geometry, r)
        dpsi_dr = geometry.a / geometry.delta(r)
        dT_dr = time_shift_derivative(geometry, r)
    if _exact_pole(theta):
        raise ValueError("Boyer-Lindquist Jacobian is singular on the spin axis")
    sin_th = math.sin(theta)
    cos_th = math.cos(theta)
    cos_psi = math.cos(psi)
    sin_psi = math.sin(psi)
    x = (r * cos_psi - geometry.a * sin_psi) * sin_th
    y = (r * sin_psi + geometry.a * cos_psi) * sin_th
    jac = np.zeros((4, 4))
    jac[0, 0] = 1.0
    jac[0, 1] = dT_dr
    jac[1, 1] = sin_th * cos_psi - y * dpsi_dr
    jac[1, 2] = (r * cos_psi - geometry.a * sin_psi) * cos_th
    jac[1, 3] = -y
    jac[2, 1] = sin_th * sin_psi + x * dpsi_dr
    jac[2, 2] = (r * sin_psi + geometry.a * cos_psi) * cos_th
    jac[2, 3] = x
    jac[3, 1] = cos_th
    jac[3, 2] = -r * sin_th
    return jac


def jacobian_ks_to_bl(geometry: Geometry, event: KSEvent) -> np.ndarray:
    """``∂(t, r, θ, φ) / ∂(T, x, y, z)``, the inverse Boyer–Lindquist Jacobian."""
    bl = ks_to_bl(geometry, event)
    return np.linalg.inv(jacobian_bl_to_ks(geometry, bl.r, bl.theta, bl.phi))


def transform_vector_bl_to_ks(jacobian: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Push a contravariant vector forward with the Jacobian."""
    return jacobian @ np.asarray(vector, dtype=float)


def transform_vector_ks_to_bl(jacobian: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Pull a contravariant vector back with the inverse Jacobian."""
    return np.linalg.solve(jacobian, np.asarray(vector, dtype=float))


def transform_covector_bl_to_ks(jacobian: np.ndarray, covector: np.ndarray) -> np.ndarray:
    """Push a covector with the inverse transpose: ``p_BL = p_KS · J``."""
    return np.linalg.solve(jacobian.T, np.asarray(covector, dtype=float))


def transform_covector_ks_to_bl(jacobian: np.ndarray, covector: np.ndarray) -> np.ndarray:
    """Pull a covector back: ``p_BL = J^T p_KS``."""
    return jacobian.T @ np.asarray(covector, dtype=float)


def bl_jacobian_condition(geometry: Geometry, r: float, theta: float, phi: float = 0.0) -> float:
    """Condition number of the Boyer–Lindquist to Kerr–Schild Jacobian."""
    return float(np.linalg.cond(jacobian_bl_to_ks(geometry, r, theta, phi)))


def chart_is_ill_conditioned(geometry: Geometry, r: float, theta: float) -> bool:
    """True near a pole or the outer horizon, where the BL Jacobian is stiff."""
    if _exact_pole(theta) or abs(math.sin(theta)) < POLE_SIN_LIMIT:
        return True
    if geometry.flat:
        return False
    return (r - geometry.outer_horizon()) < HORIZON_GAP_LIMIT * max(geometry.M, 1.0)
