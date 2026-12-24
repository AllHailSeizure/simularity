"""Thin equatorial Kerr disc kinematics in Cartesian Kerr–Schild coordinates.

The disc is uncharged Kerr only. Spin is the signed dimensionless
``a_star = a / M`` in ``(-1, 1)``. Negative ``a_star`` is a retrograde disc:
the hole rotates opposite the disc, and the disc itself always orbits with
``u^φ > 0``. Exact extremal spin is excluded because ``r_ISCO = r₊`` and the
plunging gap vanishes.

Circular equatorial geodesics have ``u^r_BL = 0``, so the Cartesian
Kerr–Schild 4-velocity needs no ``1/Δ`` Jacobian terms:

    u^μ_KS = (u^t, −y u^φ, +x u^φ, 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.ks.geometry import Geometry, kerr_radius, metric


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("disc parameters must be finite")


def require_uncharged_kerr(charge: float) -> None:
    """Raise ``ValueError`` unless the hole is uncharged Kerr."""
    _finite(charge)
    if charge != 0.0:
        raise ValueError("thin disc requires charge == 0")


def require_spin(a_star: float) -> None:
    """Raise ``ValueError`` unless ``a_star`` lies in the open interval ``(-1, 1)``."""
    _finite(a_star)
    if abs(a_star) >= 1.0:
        raise ValueError("a_star must lie in (-1, 1)")


def r_isco(M: float, a_star: float) -> float:
    """Bardeen–Press–Teukolsky ISCO radius for signed spin ``a_star``.

    ``a_star = 0`` returns ``6 M``. The prograde limit ``a_star → 1⁻``
    approaches ``M`` and the retrograde limit ``a_star → −1⁺`` approaches
    ``9 M``.
    """
    _finite(M)
    require_spin(a_star)
    if M <= 0.0:
        raise ValueError("ISCO requires positive mass")
    z1 = 1.0 + math.cbrt(1.0 - a_star * a_star) * (
        math.cbrt(1.0 + a_star) + math.cbrt(1.0 - a_star)
    )
    # Cube-root roundoff can push z1 a few ulps above the Schwarzschild
    # value 3. The exact Bardeen–Press–Teukolsky factor never exceeds 3.
    z1 = min(z1, 3.0)
    z2 = math.sqrt(3.0 * a_star * a_star + z1 * z1)
    offset = math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))
    if a_star >= 0.0:
        return M * (3.0 + z2 - offset)
    return M * (3.0 + z2 + offset)


def circular_equatorial_velocity(M: float, a: float, r: float) -> tuple[float, float]:
    """Boyer–Lindquist ``(u^t, u^φ)`` of the disc orbit with ``u^φ > 0``.

    ``a`` is the signed dimensionful spin. The formulae are the circular
    equatorial Kerr values of Bardeen, Press and Teukolsky.
    """
    _finite(M, a, r)
    if M <= 0.0:
        raise ValueError("circular disc orbits require positive mass")
    if r <= 0.0:
        raise ValueError("circular disc orbits require positive radius")
    sqrt_m = math.sqrt(M)
    sqrt_r = math.sqrt(r)
    r32 = r * sqrt_r
    radicand = r32 - 3.0 * M * sqrt_r + 2.0 * a * sqrt_m
    if radicand <= 0.0:
        raise ValueError("circular equatorial orbit does not exist at this radius")
    root = math.sqrt(radicand)
    r34 = math.sqrt(r32)
    u_t = (r32 + a * sqrt_m) / (r34 * root)
    u_phi = sqrt_m / (r34 * root)
    return u_t, u_phi


def ks_disc_four_velocity(geometry: Geometry, x: float, y: float) -> np.ndarray:
    """Cartesian Kerr–Schild disc 4-velocity on the equator ``z = 0``.

    Uses ``u^r_BL = 0``, so ``u^T = u^t`` and
    ``(u^x, u^y) = (−y u^φ, +x u^φ)``.
    """
    require_uncharged_kerr(geometry.charge)
    if geometry.flat:
        raise ValueError("thin disc requires a black hole")
    r = kerr_radius(x, y, 0.0, geometry.a)
    u_t, u_phi = circular_equatorial_velocity(geometry.M, geometry.a, r)
    return np.array([u_t, -y * u_phi, x * u_phi, 0.0], dtype=float)


def four_velocity_norm(geometry: Geometry, x: float, y: float, u: np.ndarray) -> float:
    """``g_{μν} u^μ u^ν`` at the equatorial event ``(x, y, 0)``."""
    g = metric(geometry, x, y, 0.0)
    return float(u @ g @ u)


@dataclass(frozen=True)
class ThinDisc:
    """Opaque geometrically thin equatorial disc from ``r_ISCO`` to ``r_out``."""

    M: float
    a_star: float
    r_out: float
    charge: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.M, self.a_star, self.r_out, self.charge)
        require_uncharged_kerr(self.charge)
        require_spin(self.a_star)
        if self.M <= 0.0:
            raise ValueError("thin disc requires positive mass")
        inner = r_isco(self.M, self.a_star)
        if self.r_out <= inner:
            raise ValueError("r_out must lie outside the ISCO")

    @property
    def a(self) -> float:
        """Signed dimensionful spin ``a = a_star M``."""
        return self.a_star * self.M

    @property
    def r_isco(self) -> float:
        return r_isco(self.M, self.a_star)

    def geometry(self) -> Geometry:
        return Geometry(self.M, self.a, 0.0)

    def four_velocity(self, x: float, y: float) -> np.ndarray:
        return ks_disc_four_velocity(self.geometry(), x, y)
