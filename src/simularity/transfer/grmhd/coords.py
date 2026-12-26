"""Ingoing Kerr–Schild ↔ MKS/FMKS coordinate maps.

Dump native coordinates ``(X1, X2, X3)`` follow the iharm3d / KHARMA
modified Kerr–Schild charts. Spherical Kerr–Schild uses the same
ingoing azimuth ``ψ`` as Simularity's Cartesian embedding

    x + i y = (r + i a) sin θ exp(i ψ),    z = r cos θ.

The maps below are the exact Gammie et al. (2003) MKS formulae and the
FMKS blend used by iharm3d, without the small-θ clip that some analysis
codes apply near the poles. That clip would break a ``1e-12`` round-trip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.ks.geometry import Geometry, kerr_radius
from simularity.ks.trace import bl_colatitude

COORD_MKS = "mks"
COORD_FMKS = "fmks"
COORD_SYSTEMS = (COORD_MKS, COORD_FMKS)

_NEWTON_TOL = 1.0e-15
_NEWTON_MAX = 40


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("coordinate parameters must be finite")


def _signed_pow(base: float, exponent: float) -> float:
    """``base**exponent`` that keeps the sign for odd integer exponents."""
    if exponent == int(exponent):
        iexp = int(exponent)
        magnitude = abs(base) ** iexp
        if iexp % 2 == 1:
            return math.copysign(magnitude, base) if base != 0.0 else 0.0
        return magnitude
    if base < 0.0:
        raise ValueError("non-integer power of a negative base is undefined")
    return base**exponent


@dataclass(frozen=True)
class CoordinateMap:
    """MKS or FMKS chart parameters for one dump."""

    system: str
    a: float
    hslope: float
    r0: float = 0.0
    startx1: float = 0.0
    poly_xt: float = 0.82
    poly_alpha: float = 14.0
    mks_smooth: float = 0.5
    mass: float = 1.0

    def __post_init__(self) -> None:
        system = str(self.system).lower()
        object.__setattr__(self, "system", system)
        if system not in COORD_SYSTEMS:
            raise ValueError("coordinate system must be mks or fmks")
        _finite(
            self.a,
            self.hslope,
            self.r0,
            self.startx1,
            self.poly_xt,
            self.poly_alpha,
            self.mks_smooth,
            self.mass,
        )
        if self.mass <= 0.0:
            raise ValueError("mass must be positive")
        if not (0.0 < self.hslope <= 1.0):
            raise ValueError("hslope must lie in (0, 1]")
        if self.system == COORD_FMKS:
            if self.poly_xt <= 0.0:
                raise ValueError("poly_xt must be positive")
            if self.poly_alpha <= 0.0:
                raise ValueError("poly_alpha must be positive")

    @property
    def poly_norm(self) -> float:
        return 0.5 * math.pi / (
            1.0
            + 1.0 / ((self.poly_alpha + 1.0) * self.poly_xt**self.poly_alpha)
        )


def ks_spherical_to_cartesian(
    a: float, r: float, theta: float, phi: float
) -> tuple[float, float, float]:
    """Cartesian Kerr–Schild ``(x, y, z)`` from spherical ``(r, θ, ψ)``."""
    _finite(a, r, theta, phi)
    sin_th = math.sin(theta)
    cos_ph = math.cos(phi)
    sin_ph = math.sin(phi)
    x = (r * cos_ph - a * sin_ph) * sin_th
    y = (r * sin_ph + a * cos_ph) * sin_th
    z = r * math.cos(theta)
    return x, y, z


def cartesian_to_ks_spherical(
    geometry: Geometry, x: float, y: float, z: float
) -> tuple[float, float, float]:
    """Spherical Kerr–Schild ``(r, θ, ψ)`` from Cartesian ``(x, y, z)``."""
    r = kerr_radius(x, y, z, geometry.a)
    _, theta, _ = bl_colatitude(geometry, x, y, z)
    if x == 0.0 and y == 0.0:
        phi = 0.0
    else:
        phi = math.atan2(r * y - geometry.a * x, r * x + geometry.a * y)
    return r, theta, phi


def jacobian_ks_spherical_to_cartesian(
    a: float, r: float, theta: float, phi: float
) -> np.ndarray:
    """``∂(T, x, y, z) / ∂(t, r, θ, ψ)``."""
    _finite(a, r, theta, phi)
    sin_th = math.sin(theta)
    cos_th = math.cos(theta)
    cos_ph = math.cos(phi)
    sin_ph = math.sin(phi)
    jac = np.zeros((4, 4), dtype=float)
    jac[0, 0] = 1.0
    jac[1, 1] = cos_ph * sin_th
    jac[1, 2] = (r * cos_ph - a * sin_ph) * cos_th
    jac[1, 3] = (-r * sin_ph - a * cos_ph) * sin_th
    jac[2, 1] = sin_ph * sin_th
    jac[2, 2] = (r * sin_ph + a * cos_ph) * cos_th
    jac[2, 3] = (r * cos_ph - a * sin_ph) * sin_th
    jac[3, 1] = cos_th
    jac[3, 2] = -r * sin_th
    return jac


def _mks_theta(hslope: float, x2: float) -> float:
    return math.pi * x2 + 0.5 * (1.0 - hslope) * math.sin(2.0 * math.pi * x2)


def _mks_dtheta_dx2(hslope: float, x2: float) -> float:
    return math.pi + (1.0 - hslope) * math.pi * math.cos(2.0 * math.pi * x2)


def _fmks_theta_j(coords: CoordinateMap, x2: float) -> float:
    y = 2.0 * x2 - 1.0
    return (
        coords.poly_norm
        * y
        * (1.0 + _signed_pow(y / coords.poly_xt, coords.poly_alpha) / (coords.poly_alpha + 1.0))
        + 0.5 * math.pi
    )


def native_radius(coords: CoordinateMap, x1: float) -> float:
    """Boyer–Lindquist radius ``r = R0 + exp(X1)``."""
    _finite(x1)
    return coords.r0 + math.exp(x1)


def native_theta(coords: CoordinateMap, x1: float, x2: float) -> float:
    """Colatitude of the native chart."""
    _finite(x1, x2)
    theta_g = _mks_theta(coords.hslope, x2)
    if coords.system == COORD_MKS:
        return theta_g
    blend = math.exp(coords.mks_smooth * (coords.startx1 - x1))
    return theta_g + blend * (_fmks_theta_j(coords, x2) - theta_g)


def native_to_ks(
    coords: CoordinateMap, x1: float, x2: float, x3: float
) -> tuple[float, float, float]:
    """Map native ``(X1, X2, X3)`` to spherical KS ``(r, θ, ψ)``."""
    _finite(x1, x2, x3)
    return native_radius(coords, x1), native_theta(coords, x1, x2), x3


def _invert_x2(coords: CoordinateMap, x1: float, theta: float) -> float:
    x2 = min(1.0, max(0.0, theta / math.pi))
    for _ in range(_NEWTON_MAX):
        residual = native_theta(coords, x1, x2) - theta
        deriv = native_dtheta_dx2(coords, x1, x2)
        if deriv == 0.0:
            raise RuntimeError("native colatitude map is singular")
        step = residual / deriv
        x2 -= step
        if abs(step) < _NEWTON_TOL and abs(residual) < _NEWTON_TOL:
            return x2
    residual = native_theta(coords, x1, x2) - theta
    if abs(residual) > 1.0e-12:
        raise RuntimeError("FMKS colatitude inversion failed to converge")
    return x2


def native_dtheta_dx2(coords: CoordinateMap, x1: float, x2: float) -> float:
    """``∂θ / ∂X2``."""
    dtheta_g = _mks_dtheta_dx2(coords.hslope, x2)
    if coords.system == COORD_MKS:
        return dtheta_g
    y = 2.0 * x2 - 1.0
    alpha = coords.poly_alpha
    dtheta_j = 2.0 * coords.poly_norm * (
        1.0
        + _signed_pow(y / coords.poly_xt, alpha) / (alpha + 1.0)
        + (alpha * y * _signed_pow(y / coords.poly_xt, alpha - 1.0))
        / ((alpha + 1.0) * coords.poly_xt)
    )
    blend = math.exp(coords.mks_smooth * (coords.startx1 - x1))
    return dtheta_g + blend * (dtheta_j - dtheta_g)


def native_dtheta_dx1(coords: CoordinateMap, x1: float, x2: float) -> float:
    """``∂θ / ∂X1``. Identically zero for MKS."""
    if coords.system == COORD_MKS:
        return 0.0
    theta_g = _mks_theta(coords.hslope, x2)
    blend = math.exp(coords.mks_smooth * (coords.startx1 - x1))
    return -coords.mks_smooth * blend * (_fmks_theta_j(coords, x2) - theta_g)


def ks_to_native(
    coords: CoordinateMap, r: float, theta: float, phi: float
) -> tuple[float, float, float]:
    """Invert spherical KS ``(r, θ, ψ)`` to native ``(X1, X2, X3)``."""
    _finite(r, theta, phi)
    radial = r - coords.r0
    if radial <= 0.0:
        raise ValueError("radius must exceed R0")
    x1 = math.log(radial)
    x2 = _invert_x2(coords, x1, theta)
    return x1, x2, phi


def jacobian_native_to_ks(
    coords: CoordinateMap, x1: float, x2: float, x3: float
) -> np.ndarray:
    """``∂(t, r, θ, ψ) / ∂(X0, X1, X2, X3)``."""
    del x3
    jac = np.zeros((4, 4), dtype=float)
    jac[0, 0] = 1.0
    jac[1, 1] = math.exp(x1)
    jac[2, 1] = native_dtheta_dx1(coords, x1, x2)
    jac[2, 2] = native_dtheta_dx2(coords, x1, x2)
    jac[3, 3] = 1.0
    return jac


def jacobian_native_to_cartesian(
    coords: CoordinateMap, x1: float, x2: float, x3: float
) -> np.ndarray:
    """``∂(T, x, y, z) / ∂(X0, X1, X2, X3)``."""
    r, theta, phi = native_to_ks(coords, x1, x2, x3)
    return jacobian_ks_spherical_to_cartesian(coords.a, r, theta, phi) @ jacobian_native_to_ks(
        coords, x1, x2, x3
    )


def cartesian_to_native(
    coords: CoordinateMap, geometry: Geometry, x: float, y: float, z: float
) -> tuple[float, float, float]:
    """Map Cartesian Kerr–Schild ``(x, y, z)`` to native dump coordinates.

    Cartesian lengths are divided by ``geometry.M`` so the dump chart,
    which is stored in units of the black-hole mass, stays consistent.
    """
    scale = geometry.M
    r, theta, phi = cartesian_to_ks_spherical(
        Geometry(1.0, geometry.a / scale, geometry.charge / scale),
        x / scale,
        y / scale,
        z / scale,
    )
    return ks_to_native(coords, r, theta, phi)


def native_to_cartesian(
    coords: CoordinateMap, geometry: Geometry, x1: float, x2: float, x3: float
) -> tuple[float, float, float]:
    """Map native dump coordinates to Cartesian Kerr–Schild ``(x, y, z)``."""
    r, theta, phi = native_to_ks(coords, x1, x2, x3)
    x, y, z = ks_spherical_to_cartesian(coords.a, r, theta, phi)
    scale = geometry.M
    return x * scale, y * scale, z * scale
