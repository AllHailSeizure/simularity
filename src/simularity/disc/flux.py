"""Novikov–Thorne / Page–Thorne radiative flux on a thin Kerr disc.

The dimensionless flux follows Page & Thorne (1974). With
``x = sqrt(r / M)``, ``x0 = sqrt(r_ISCO / M)`` and signed spin ``a_star``,

    F(r) = (Ṁ_0 / 4π) f(r) / r ,

where ``f`` is their equation (15n). The default ``Ṁ_0 = 1`` leaves a
dimensionless profile. Physical ``(M, Ṁ)`` and ``T_max`` scaling belong
downstream. Inside and on the ISCO the no-torque model radiates nothing,
so ``F(r) = 0`` for ``r ≤ r_ISCO``.

The closed form is rewritten with ``log1p`` differences from ``x0``. That
keeps ``F(r_ISCO) = 0`` exact and avoids the cancellation that otherwise
drives ``F`` negative just outside the ISCO at high spin. Direct
quadrature of the defining integral is provided as an independent check.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.integrate import quad

from simularity.disc.disc import r_isco, require_spin

_SCHWARZSCHILD_SPIN = 1.0e-14


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("flux parameters must be finite")


def _require_mass(M: float) -> None:
    _finite(M)
    if M <= 0.0:
        raise ValueError("Page–Thorne flux requires positive mass")


def _as_radius_array(r) -> tuple[np.ndarray, bool]:
    array = np.asarray(r, dtype=float)
    scalar = array.ndim == 0
    return np.atleast_1d(array), scalar


def _page_thorne_roots(a_star: float) -> tuple[float, float, float]:
    """Roots ``x1 > x2 > x3`` of ``x^3 - 3x + 2 a_star = 0``."""
    if abs(a_star) <= _SCHWARZSCHILD_SPIN:
        root = math.sqrt(3.0)
        return root, 0.0, -root
    acosa = math.acos(a_star) / 3.0
    x1 = 2.0 * math.cos(acosa - math.pi / 3.0)
    x2 = 2.0 * math.cos(acosa + math.pi / 3.0)
    x3 = -2.0 * math.cos(acosa)
    return x1, x2, x3


def _schwarzschild_bracket(x: float, x0: float) -> float:
    """Stable Schwarzschild form of the Page–Thorne bracket."""
    dx = x - x0
    root3 = math.sqrt(3.0)
    return dx + 0.5 * root3 * (
        math.log1p(dx / (x0 + root3)) - math.log1p(dx / (x0 - root3))
    )


def _kerr_bracket(a_star: float, x: float, x0: float) -> float:
    """Stable Kerr bracket of Page–Thorne equation (15n)."""
    if abs(a_star) <= _SCHWARZSCHILD_SPIN:
        return _schwarzschild_bracket(x, x0)
    x1, x2, x3 = _page_thorne_roots(a_star)
    dx = x - x0
    c1 = 3.0 * (x1 - a_star) ** 2 / (x1 * (x1 - x2) * (x1 - x3))
    c2 = 3.0 * (x2 - a_star) ** 2 / (x2 * (x2 - x1) * (x2 - x3))
    c3 = 3.0 * (x3 - a_star) ** 2 / (x3 * (x3 - x1) * (x3 - x2))
    return (
        dx
        - 1.5 * a_star * math.log1p(dx / x0)
        - c1 * math.log1p(dx / (x0 - x1))
        - c2 * math.log1p(dx / (x0 - x2))
        - c3 * math.log1p(dx / (x0 - x3))
    )


def _kerr_prefactor(M: float, a_star: float, x: float) -> float:
    return (1.5 / M) / (x * x * (x * x * x - 3.0 * x + 2.0 * a_star))


def circular_orbit_quantities(M: float, a_star: float, r: float) -> tuple[float, float, float]:
    """Return Boyer–Lindquist ``(E, L, Omega)`` of the disc orbit.

    ``E`` and ``L`` are the conserved energy and angular momentum per unit
    rest mass. ``Omega = u^φ / u^t``. The disc always has ``L > 0``.
    """
    _require_mass(M)
    require_spin(a_star)
    _finite(r)
    if r <= 0.0:
        raise ValueError("circular disc orbits require positive radius")
    a = a_star * M
    sqrt_m = math.sqrt(M)
    sqrt_r = math.sqrt(r)
    r32 = r * sqrt_r
    radicand = r32 - 3.0 * M * sqrt_r + 2.0 * a * sqrt_m
    if radicand <= 0.0:
        raise ValueError("circular equatorial orbit does not exist at this radius")
    denom = (r ** 0.75) * math.sqrt(radicand)
    energy = (r32 - 2.0 * M * sqrt_r + a * sqrt_m) / denom
    angular = sqrt_m * (r * r - 2.0 * a * sqrt_m * sqrt_r + a * a) / denom
    omega = sqrt_m / (r32 + a * sqrt_m)
    return energy, angular, omega


def _angular_momentum_derivative(M: float, a_star: float, r: float) -> float:
    """``dL/dr`` of the circular equatorial orbit, vanishing at the ISCO."""
    x = math.sqrt(r / M)
    numerator = (a_star + x ** 3) * (
        -3.0 * a_star * a_star + 8.0 * a_star * x + x ** 4 - 6.0 * x * x
    )
    denominator = (x ** 2.5) * (2.0 * a_star + x ** 3 - 3.0 * x) ** 1.5
    dL_dx = M * numerator / denominator
    dx_dr = 0.5 / math.sqrt(M * r)
    return dL_dx * dx_dr


def _omega_derivative(M: float, a_star: float, r: float) -> float:
    x = math.sqrt(r / M)
    beta = 1.0 + a_star / (x ** 3)
    return -1.5 / (M * M * (x ** 5) * beta * beta)


def page_thorne_integrand(M: float, a_star: float, r: float) -> float:
    """Integrand ``(E - Ω L) dL/dr`` of the Page–Thorne integral."""
    energy, angular, omega = circular_orbit_quantities(M, a_star, r)
    return (energy - omega * angular) * _angular_momentum_derivative(M, a_star, r)


def page_thorne_f_quadrature(M: float, a_star: float, r: float) -> float:
    """Page–Thorne ``f(r)`` from direct quadrature of equation (12)."""
    _require_mass(M)
    require_spin(a_star)
    _finite(r)
    inner = r_isco(M, a_star)
    if r <= inner:
        return 0.0
    integral, _ = quad(
        lambda radius: page_thorne_integrand(M, a_star, radius),
        inner,
        r,
        epsabs=1.0e-14,
        epsrel=1.0e-10,
        limit=500,
    )
    energy, angular, omega = circular_orbit_quantities(M, a_star, r)
    gap = energy - omega * angular
    return -_omega_derivative(M, a_star, r) / (gap * gap) * integral


def page_thorne_f(M: float, a_star: float, r: float) -> float:
    """Closed-form Page–Thorne ``f(r)``, equation (15n)."""
    _require_mass(M)
    require_spin(a_star)
    _finite(r)
    inner = r_isco(M, a_star)
    if r <= inner:
        return 0.0
    x = math.sqrt(r / M)
    x0 = math.sqrt(inner / M)
    value = _kerr_prefactor(M, a_star, x) * _kerr_bracket(a_star, x, x0)
    if value > 0.0:
        return value
    # Residual cancellation can only appear a few ulps outside the ISCO.
    # The defining integral is positive there by construction.
    return page_thorne_f_quadrature(M, a_star, r)


def radiative_flux(M: float, a_star: float, r, *, mdot: float = 1.0):
    """Dimensionless Page–Thorne flux ``F(r)``.

    ``F(r_ISCO) = 0`` exactly. At large radius the profile approaches the
    Newtonian law ``F ∝ r^{-3}``. ``mdot`` is the Page–Thorne rest-mass
    accretion rate ``Ṁ_0``.
    """
    _require_mass(M)
    require_spin(a_star)
    _finite(mdot)
    radii, scalar = _as_radius_array(r)
    if np.any(~np.isfinite(radii)):
        raise ValueError("flux parameters must be finite")
    flux = np.empty(radii.shape, dtype=float)
    for index, radius in np.ndenumerate(radii):
        if radius <= 0.0:
            raise ValueError("Page–Thorne flux requires positive radius")
        if radius <= r_isco(M, a_star):
            flux[index] = 0.0
            continue
        flux[index] = (mdot / (4.0 * math.pi)) * page_thorne_f(M, a_star, float(radius)) / radius
    if scalar:
        return float(flux[0])
    return flux


def radiative_flux_quadrature(M: float, a_star: float, r, *, mdot: float = 1.0):
    """Page–Thorne flux from numerical quadrature of the defining integral."""
    _require_mass(M)
    require_spin(a_star)
    _finite(mdot)
    radii, scalar = _as_radius_array(r)
    flux = np.empty(radii.shape, dtype=float)
    for index, radius in np.ndenumerate(radii):
        if radius <= r_isco(M, a_star):
            flux[index] = 0.0
            continue
        flux[index] = (
            (mdot / (4.0 * math.pi)) * page_thorne_f_quadrature(M, a_star, float(radius)) / radius
        )
    if scalar:
        return float(flux[0])
    return flux


def effective_temperature(M: float, a_star: float, r, *, mdot: float = 1.0):
    """Dimensionless emission temperature ``T_emit ~ F(r)^{1/4}``."""
    flux = radiative_flux(M, a_star, r, mdot=mdot)
    temperature = np.power(np.maximum(flux, 0.0), 0.25)
    if np.isscalar(r) or (isinstance(r, np.ndarray) and np.asarray(r).ndim == 0):
        return float(temperature)
    return temperature


def newtonian_flux_scale(M: float, r: float, *, mdot: float = 1.0) -> float:
    """Newtonian large-radius flux ``3 Ṁ_0 M / (8 π r^3)``."""
    _require_mass(M)
    _finite(r, mdot)
    if r <= 0.0:
        raise ValueError("Page–Thorne flux requires positive radius")
    return 3.0 * mdot * M / (8.0 * math.pi * r ** 3)


def flux_samples(M: float, a_star: float, radii: Iterable[float], *, mdot: float = 1.0) -> np.ndarray:
    """Evaluate ``F(r)`` on an iterable of radii."""
    return np.asarray([radiative_flux(M, a_star, float(radius), mdot=mdot) for radius in radii])
