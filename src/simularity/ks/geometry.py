"""Ingoing Cartesian Kerr–Schild geometry for the Kerr–Newman family.

Conventions
-----------
Metric signature ``(-, +, +, +)``. Geometric units ``G = c = 1``, so mass
``M``, spin ``a`` and signed black-hole charge ``charge`` (also written
``q``) are lengths. The photon Carter constant ``Q`` is a different
quantity and never enters the metric.

Coordinates are ingoing Cartesian Kerr–Schild ``(T, x, y, z)``. The spin
axis is ``+z``. The spatial triad is right-handed: ``+x``, ``+y``, ``+z``
obey the usual cross product, and the azimuth increases from ``+x`` toward
``+y``. At spatial infinity the Cartesian axes share the Boyer–Lindquist
orientation in which ``φ = 0`` lies on ``+x`` and ``θ = 0`` lies on ``+z``.

The Kerr radius ``r ≥ 0`` is the Boyer–Lindquist radius. It solves

    (x² + y²) / (r² + a²) + z² / r² = 1

and equals the Cartesian distance ``sqrt(x² + y² + z²)`` only when
``a = 0``. The embedding that defines the chart is

    x + i y = (r + i a) sin θ exp(i ψ),    z = r cos θ,
    dψ = dφ + (a / Δ) dr,    dT = dt + (2 M r - q²) / Δ dr,
    Δ = r² - 2 M r + a² + q².

The asymptotic azimuth twist that matches the two charts at infinity is

    Δφ(r) = ∫_r^∞ (a / Δ) dr,

so ``ψ = φ - Δφ(r)``. For a sub-extremal hole (``r₊ > r₋``)

    Δφ(r) = a / (r₊ - r₋) · ln((r - r₋) / (r - r₊)),

evaluated with ``log1p`` on the exterior so a small horizon gap does not
cancel. At extremality ``r₊ = r₋ = M`` the same integral is ``a / (r - M)``.

The metric is the Kerr–Schild form

    g_μν = η_μν + 2 H ℓ_μ ℓ_ν,    g^μν = η^μν - 2 H ℓ^μ ℓ^ν,

with

    H = (M r - q² / 2) r² / (r⁴ + a² z²),
    ℓ_μ = (1, (r x + a y) / (r² + a²), (r y - a x) / (r² + a²), z / r).

``ℓ^μ`` is ``ℓ_μ`` raised with ``η``. The overall sign of ``ℓ`` does not
change the metric. This is the ingoing convention of Blacklight
(arXiv:2203.15963, eqs. 1–2) with the ``+`` time component: the smoke
test ``M = 1``, ``a = 0.9``, ``q = 0`` at ``(T, x, y, z) = (0, 3, 0.9, 0)``
with ``p_μ = (-1, -1, 0, 0)`` is null and has ``dx^μ / dλ = (1, -1, 0, 0)``.

``charge`` is the signed hole charge. Reversing it leaves the metric
unchanged because only ``q²`` appears.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.metric import delta_at, horizon_discriminant, outer_horizon

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("geometry parameters and coordinates must be finite")


@dataclass(frozen=True)
class Geometry:
    """Mass, spin and signed charge of one Kerr–Newman spacetime.

    ``M = a = charge = 0`` is the flat control. Otherwise ``M > 0`` and
    ``a² + charge² ≤ M²``. ``charge`` is independent of a photon's Carter
    constant.
    """

    M: float
    a: float = 0.0
    charge: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.M, self.a, self.charge)
        if self.M == 0.0:
            if self.a != 0.0 or self.charge != 0.0:
                raise ValueError("flat space requires M = a = charge = 0")
            return
        if self.M < 0.0:
            raise ValueError("mass must be non-negative")
        if horizon_discriminant(self.M, self.a, self.charge) < 0.0:
            raise ValueError("spin and charge exceed the extremal bound a² + charge² <= M²")

    @property
    def flat(self) -> bool:
        return self.M == 0.0

    @property
    def q(self) -> float:
        """Signed black-hole charge. Distinct from the photon Carter constant."""
        return self.charge

    def discriminant(self) -> float:
        if self.flat:
            return 0.0
        return horizon_discriminant(self.M, self.a, self.charge)

    def horizons(self) -> tuple[float, float]:
        """Outer and inner horizons ``(r₊, r₋)``. Flat space has none."""
        if self.flat:
            raise ValueError("flat space has no horizon")
        disc = self.discriminant()
        root = math.sqrt(disc)
        return self.M + root, self.M - root

    def outer_horizon(self) -> float:
        if self.flat:
            return 0.0
        return outer_horizon(self.M, self.a, self.charge)

    def delta(self, r: float) -> float:
        return delta_at(self.M, self.a, r, self.charge)

    def extremal(self) -> bool:
        return (not self.flat) and self.discriminant() == 0.0


def cartesian_distance(x: float, y: float, z: float) -> float:
    """Euclidean radius ``sqrt(x² + y² + z²)``, distinct from the Kerr radius."""
    _finite(x, y, z)
    return math.sqrt(x * x + y * y + z * z)


def kerr_radius(x: float, y: float, z: float, a: float = 0.0) -> float:
    """Boyer–Lindquist radius solving the oblate embedding, ``r ≥ 0``."""
    _finite(x, y, z, a)
    rho2 = x * x + y * y
    radius2 = rho2 + z * z
    if a == 0.0:
        return math.sqrt(radius2)
    tmp = radius2 - a * a
    disc = math.hypot(tmp, 2.0 * a * z)
    if z == 0.0 and radius2 <= a * a:
        return 0.0
    if tmp >= 0.0:
        r2 = 0.5 * (tmp + disc)
    else:
        r2 = (a * a * z * z) / (0.5 * (disc - tmp))
    return math.sqrt(max(r2, 0.0))


def _require_radius(r: float, geometry: Geometry) -> None:
    if r == 0.0 and not geometry.flat:
        raise ValueError("Cartesian Kerr-Schild metric is singular at the Kerr ring r = 0")


def _ks_scalar_fields(
    geometry: Geometry, x: float, y: float, z: float
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return ``(r, H, ℓ_μ, ℓ^μ)``."""
    r = kerr_radius(x, y, z, geometry.a)
    _require_radius(r, geometry)
    if geometry.flat:
        # Minkowski space still has a radial principal congruence away from
        # the origin. At r = 0 the metric is regular, but the direction is not.
        if r == 0.0:
            ell_cov = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            ell_cov = np.array([1.0, x / r, y / r, z / r])
        return r, 0.0, ell_cov, ETA @ ell_cov
    a = geometry.a
    denom = r * r + a * a
    polar = r * r * r * r + a * a * z * z
    two_h = (2.0 * geometry.M * r - geometry.charge * geometry.charge) * r * r / polar
    ell_cov = np.array(
        [1.0, (r * x + a * y) / denom, (r * y - a * x) / denom, z / r],
        dtype=float,
    )
    return r, 0.5 * two_h, ell_cov, ETA @ ell_cov


def metric(geometry: Geometry, x: float, y: float, z: float) -> np.ndarray:
    """Covariant Cartesian Kerr–Schild metric ``g_μν`` at ``(x, y, z)``."""
    _, H, ell_cov, _ = _ks_scalar_fields(geometry, x, y, z)
    return ETA + (2.0 * H) * np.outer(ell_cov, ell_cov)


def inverse_metric(geometry: Geometry, x: float, y: float, z: float) -> np.ndarray:
    """Contravariant metric ``g^μν = η^μν - 2 H ℓ^μ ℓ^ν``."""
    _, H, _, ell_up = _ks_scalar_fields(geometry, x, y, z)
    return ETA - (2.0 * H) * np.outer(ell_up, ell_up)


def _require_null_direction(geometry: Geometry, x: float, y: float, z: float) -> None:
    if geometry.flat and kerr_radius(x, y, z, geometry.a) == 0.0:
        raise ValueError("principal null direction is undefined at the origin")


def principal_null_covector(geometry: Geometry, x: float, y: float, z: float) -> np.ndarray:
    """Ingoing principal null covector ``ℓ_μ`` with ``ℓ_T = +1``.

    In flat space this is ``(1, x/r, y/r, z/r)`` at nonzero radius, so the
    field stays null. The radial direction is undefined at the origin.
    """
    _require_null_direction(geometry, x, y, z)
    return _ks_scalar_fields(geometry, x, y, z)[2]


def principal_null_vector(geometry: Geometry, x: float, y: float, z: float) -> np.ndarray:
    """``ℓ^μ = η^μν ℓ_ν``. Raises at the origin, where the direction is undefined."""
    _require_null_direction(geometry, x, y, z)
    return _ks_scalar_fields(geometry, x, y, z)[3]


def kerr_schild_h(geometry: Geometry, x: float, y: float, z: float) -> float:
    """Scalar ``H`` in ``g = η + 2 H ℓ ⊗ ℓ``."""
    return _ks_scalar_fields(geometry, x, y, z)[1]


def delta_phi(geometry: Geometry, r: float) -> float:
    """Asymptotic KS–BL azimuth twist ``Δφ(r) = ∫_r^∞ (a / Δ) dr``.

    Sub-extremal: ``a / (r₊ - r₋) · ln((r - r₋) / (r - r₊))``.
    Extremal: ``a / (r - M)``. The exterior evaluation uses ``log1p`` so a
    vanishing horizon gap recovers the extremal value without dividing by
    ``r₊ - r₋`` after cancellation.
    """
    _finite(r)
    if geometry.flat or geometry.a == 0.0:
        return 0.0
    r_plus, r_minus = geometry.horizons()
    if r <= r_plus:
        raise ValueError("azimuth twist is defined for exterior radii r > r₊")
    gap = r_plus - r_minus
    if gap == 0.0:
        return geometry.a / (r - geometry.M)
    # ln((r - r₋)/(r - r₊)) = log1p((r₊ - r₋)/(r - r₊)) for r > r₊.
    return geometry.a / gap * math.log1p(gap / (r - r_plus))


def time_shift(geometry: Geometry, r: float) -> float:
    """Antiderivative ``F(r)`` with ``F'(r) = (2 M r - q²) / Δ`` and ``T = t + F(r)``.

    The additive constant is a global time translation. The combination
    used here stays finite at extremality and matches
    ``F(r) = 2 M ln|r - 2M|`` for Schwarzschild.
    """
    _finite(r)
    if geometry.flat:
        return 0.0
    r_plus, r_minus = geometry.horizons()
    gap = r_plus - r_minus
    if gap == 0.0:
        if r == geometry.M:
            raise ValueError("Kerr-Schild time shift diverges on the extremal horizon")
        return 2.0 * geometry.M * math.log(abs(r - geometry.M)) - (
            geometry.M * geometry.M + geometry.a * geometry.a
        ) / (r - geometry.M)
    if r == r_plus or r == r_minus:
        raise ValueError("Kerr-Schild time shift diverges on a horizon")
    # F = -((r₊² + a²)/gap) ln|(r - r₋)/(r - r₊)| + 2 M ln|r - r₋|
    if r > r_plus:
        log_ratio = math.log1p(gap / (r - r_plus))
    else:
        log_ratio = math.log(abs((r - r_minus) / (r - r_plus)))
    return (
        -((r_plus * r_plus + geometry.a * geometry.a) / gap) * log_ratio
        + 2.0 * geometry.M * math.log(abs(r - r_minus))
    )


def time_shift_derivative(geometry: Geometry, r: float) -> float:
    """``dF/dr = (2 M r - charge²) / Δ``."""
    if geometry.flat:
        return 0.0
    delta = geometry.delta(r)
    if delta == 0.0:
        raise ValueError("Kerr-Schild time shift derivative diverges on a horizon")
    return (2.0 * geometry.M * r - geometry.charge * geometry.charge) / delta


def _radius_and_gradient(
    x: float, y: float, z: float, a: float
) -> tuple[float, np.ndarray]:
    """Kerr radius and ``(∂r/∂x, ∂r/∂y, ∂r/∂z)``."""
    r = kerr_radius(x, y, z, a)
    if a == 0.0:
        if r == 0.0:
            raise ValueError("radial derivatives are undefined at the origin")
        return r, np.array([x / r, y / r, z / r])
    if r == 0.0:
        raise ValueError("Kerr radius derivatives are singular on the disk r = 0")
    tmp = x * x + y * y + z * z - a * a
    scale = math.hypot(tmp, 2.0 * a * z)
    dr = np.array(
        [
            x * r / scale,
            y * r / scale,
            z * (scale + x * x + y * y + z * z + a * a) / (2.0 * r * scale),
        ]
    )
    return r, dr


def _spatial_derivatives(
    geometry: Geometry, x: float, y: float, z: float
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``r``, ``H``, ``ℓ_μ``, ``ℓ^μ``, ``∂_i H``, ``∂_i ℓ_μ`` (i = x, y, z)."""
    if geometry.flat:
        # The Minkowski metric is constant, including at the origin. Skip the
        # radial gradient, which is undefined there.
        r, H, ell, ell_up = _ks_scalar_fields(geometry, x, y, z)
        return r, H, ell, ell_up, np.zeros(3), np.zeros((3, 4))
    r, dr = _radius_and_gradient(x, y, z, geometry.a)
    _require_radius(r, geometry)
    a = geometry.a
    q2 = geometry.charge * geometry.charge
    polar = r ** 4 + a * a * z * z
    numer = (2.0 * geometry.M * r - q2) * r * r
    two_h = numer / polar
    H = 0.5 * two_h
    denom = r * r + a * a
    ell = np.array([1.0, (r * x + a * y) / denom, (r * y - a * x) / denom, z / r])
    # ∂(2H)/∂r at fixed z, and explicit ∂(2H)/∂z at fixed r.
    d_numer_dr = 6.0 * geometry.M * r * r - 2.0 * q2 * r
    d_polar_dr = 4.0 * r ** 3
    d_two_h_dr = (d_numer_dr * polar - numer * d_polar_dr) / (polar * polar)
    d_two_h_dz = -numer * (2.0 * a * a * z) / (polar * polar)
    dH = np.empty(3)
    dell = np.zeros((3, 4))
    for i in range(3):
        dH[i] = 0.5 * (d_two_h_dr * dr[i] + (d_two_h_dz if i == 2 else 0.0))
        d_denom = 2.0 * r * dr[i]
        dell[i, 1] = (
            (dr[i] * x + (r if i == 0 else 0.0) + (a if i == 1 else 0.0)) * denom
            - (r * x + a * y) * d_denom
        ) / (denom * denom)
        dell[i, 2] = (
            (dr[i] * y + (r if i == 1 else 0.0) - (a if i == 0 else 0.0)) * denom
            - (r * y - a * x) * d_denom
        ) / (denom * denom)
        dell[i, 3] = ((1.0 if i == 2 else 0.0) * r - z * dr[i]) / (r * r)
    return r, H, ell, ETA @ ell, dH, dell


def metric_and_derivatives(
    geometry: Geometry, x: float, y: float, z: float
) -> tuple[np.ndarray, np.ndarray]:
    """``g_μν`` and ``∂g_μν / ∂x^α`` with ``α`` running over ``(T, x, y, z)``.

    The metric is stationary, so the ``T`` derivative vanishes. Spatial
    derivatives are the analytic Kerr–Schild gradients prepared for the
    Cartesian geodesic integrator.
    """
    _, H, ell, _, dH, dell = _spatial_derivatives(geometry, x, y, z)
    g = ETA + (2.0 * H) * np.outer(ell, ell)
    dg = np.zeros((4, 4, 4))
    for i in range(3):
        dg[i + 1] = (2.0 * dH[i]) * np.outer(ell, ell) + (2.0 * H) * (
            np.outer(dell[i], ell) + np.outer(ell, dell[i])
        )
    return g, dg


def inverse_metric_and_derivatives(
    geometry: Geometry, x: float, y: float, z: float
) -> tuple[np.ndarray, np.ndarray]:
    """``g^μν`` and ``∂g^μν / ∂x^α`` in the same index order as the metric."""
    _, H, _, ell_up, dH, dell = _spatial_derivatives(geometry, x, y, z)
    ginv = ETA - (2.0 * H) * np.outer(ell_up, ell_up)
    # Raising with η: ∂ℓ^μ = η^μν ∂ℓ_ν, and η is constant.
    dell_up = dell @ ETA
    dginv = np.zeros((4, 4, 4))
    for i in range(3):
        dginv[i + 1] = -(2.0 * dH[i]) * np.outer(ell_up, ell_up) - (2.0 * H) * (
            np.outer(dell_up[i], ell_up) + np.outer(ell_up, dell_up[i])
        )
    return ginv, dginv


def killing_energy(p_cov: np.ndarray) -> float:
    """``E = -p_T``. Equals ``-p_t`` after a chart map because ``∂_t = ∂_T``."""
    return float(-p_cov[0])


def axial_angular_momentum(p_cov: np.ndarray, x: float, y: float) -> float:
    """``L_z = -y p_x + x p_y``, the contraction with ``∂_φ = -y ∂_x + x ∂_y``."""
    return float(-y * p_cov[1] + x * p_cov[2])
