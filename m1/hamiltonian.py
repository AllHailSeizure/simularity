"""Canonical Boyer–Lindquist Hamiltonian vector field.

The state momenta are the future-directed covariant momenta. The independent
variable increases along the backward ray, so the vector field is minus the
future Hamiltonian field for the coordinates and plus it for the momenta.

``p_t = -E`` and ``p_φ = L`` are constants of the motion and are not evolved.
Colatitude is measured from the nearer pole: the evolved angle ``χ`` is
``θ`` in the north and ``π - θ`` in the south.
"""

from __future__ import annotations

import math


# Stop the coordinate chart this far from a pole and cross analytically.
POLE_EPSILON = 1e-12


def _derivatives(M: float, a: float, r: float, sin_theta: float, cos_theta: float,
                 E: float, L: float, p_r: float, p_theta: float) -> tuple[float, float]:
    """Return ``(∂H/∂r, ∂H/∂θ)`` for the full Hamiltonian, singular piece included."""
    pt = -E
    pphi = L
    x0 = r * r
    x1 = a * a
    # Sigma
    x2 = cos_theta * cos_theta * x1 + x0
    x3 = 1.0 / (x2 * x2)
    x4 = 2.0 * r
    x5 = x0 + x1
    # Delta
    x6 = -M * x4 + x5
    x7 = x6 * x6
    x8 = p_r * p_r
    x9 = M - r
    x10 = x2 * x9
    x11 = p_theta * p_theta + x6 * x8
    x12 = M * a * pphi
    x13 = sin_theta * sin_theta * x1
    x14 = x2 * x6
    x15 = pphi * pphi * x1
    x16 = 4.0 * pt * r * x12
    x17 = pt * pt
    x18 = x17 * (x13 * x6 - x5 * x5)
    x19 = x15 + x16 - x18
    d_reg_r = x3 * (
        -pt * x14 * (pt * (x13 * x9 + x4 * x5) + 2.0 * x12)
        - r * x11 * x7
        + r * x19 * x6
        - x10 * x19
        - x10 * x7 * x8
    ) / x7
    d_reg_th = cos_theta * sin_theta * x1 * x3 * (
        x11 * x6 + x14 * x17 - x15 - x16 + x18
    ) / x6
    s2 = sin_theta * sin_theta
    # H_sing = L² / (2 Σ sin²θ). Its r derivative is regular in the combination below.
    if pphi == 0.0:
        return d_reg_r, d_reg_th
    d_sing_r = -(pphi * pphi) * r * x3 / s2
    sigma_minus = x2 - x1 * s2
    d_sing_th = -(pphi * pphi) * cos_theta * sigma_minus * x3 / (sin_theta * s2)
    return d_reg_r + d_sing_r, d_reg_th + d_sing_th


def sigma_delta(M: float, a: float, r: float, cos_theta: float) -> tuple[float, float]:
    sigma = r * r + a * a * cos_theta * cos_theta
    delta = r * r - 2.0 * M * r + a * a
    return sigma, delta


def backward_field(
    M: float,
    a: float,
    E: float,
    L: float,
    r: float,
    chi: float,
    p_r: float,
    p_chi: float,
    hemisphere: int,
    freeze_equator: bool,
) -> tuple[float, float, float, float, float]:
    """Derivatives ``(dr, dχ, dφ, dp_r, dp_χ)`` along the backward ray.

    ``hemisphere`` is ``+1`` in the north and ``-1`` in the south.
    """
    if freeze_equator:
        sin_theta = 1.0
        cos_theta = 0.0
        p_theta = 0.0
        p_chi = 0.0
    else:
        # χ is the colatitude from the nearer pole, so sin is accurate at both.
        sin_theta = math.sin(chi)
        if sin_theta < POLE_EPSILON:
            sin_theta = POLE_EPSILON
        cos_abs = math.cos(chi)
        cos_theta = hemisphere * cos_abs
        p_theta = hemisphere * p_chi
    sigma, delta = sigma_delta(M, a, r, cos_theta)
    dH_dr, dH_dth = _derivatives(M, a, r, sin_theta, cos_theta, E, L, p_r, p_theta)
    dr = -(delta / sigma) * p_r
    if freeze_equator:
        dchi = 0.0
        dp_chi = 0.0
    else:
        dchi = -p_chi / sigma
        # dp_χ/dλ_back = ∂H/∂χ = (∂H/∂θ)(dθ/dχ) and dθ/dχ = hemisphere.
        dp_chi = hemisphere * dH_dth
    # dφ/dλ_future = a(2 M E r - a L)/(Σ Δ) + L/(Σ sin²θ)
    s2 = sin_theta * sin_theta
    dphi_future = a * (2.0 * M * E * r - a * L) / (sigma * delta) + L / (sigma * s2)
    dphi = -dphi_future
    dp_r = dH_dr
    return dr, dchi, dphi, dp_r, dp_chi


def carter_K(a: float, E: float, L: float, p_theta: float, sin_theta: float) -> float:
    """``K = p_θ² + (L/sinθ - a E sinθ)²``."""
    if sin_theta == 0.0:
        if L != 0.0:
            return math.inf
        return p_theta * p_theta
    term = L / sin_theta - a * E * sin_theta
    return p_theta * p_theta + term * term


def hamiltonian_contraction(
    M: float,
    a: float,
    r: float,
    sin_theta: float,
    cos_theta: float,
    E: float,
    L: float,
    p_r: float,
    p_theta: float,
) -> float:
    """Full ``g^{μν} p_μ p_ν`` (not the 1/2 Hamiltonian)."""
    s2 = sin_theta * sin_theta
    c2 = cos_theta * cos_theta
    sigma = r * r + a * a * c2
    delta = r * r - 2.0 * M * r + a * a
    big_a = (r * r + a * a) ** 2 - delta * a * a * s2
    pt = -E
    gtt = -big_a / (sigma * delta)
    gtphi = -2.0 * M * a * r / (sigma * delta)
    grr = delta / sigma
    gth = 1.0 / sigma
    gph = 1.0 / (sigma * s2) - a * a / (sigma * delta)
    return (
        gtt * pt * pt
        + 2.0 * gtphi * pt * L
        + grr * p_r * p_r
        + gth * p_theta * p_theta
        + gph * L * L
    )
