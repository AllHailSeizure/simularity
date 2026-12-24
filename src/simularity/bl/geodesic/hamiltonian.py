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

from simularity.bl.geodesic.metric import horizon_discriminant
from simularity.bl.geodesic.potentials import radial_offset


# Stop the coordinate chart this far from a pole and cross analytically.
POLE_EPSILON = 1e-12


def _terms(M, a, E, L, gap, st, ct, p_r, p_theta, disc, offset):
    """Evaluate 2ΣH = Δ p_r² + K − P²/Δ without expanding P².

    Keeping P factored is important near the horizon where both P and Δ
    can be extremely small on the escaping branch.
    """
    r = gap + M
    sigma = r*r + a*a*ct*ct
    delta = gap*gap - disc
    P = E * gap * (gap + 2*M) + offset
    ratio = P / delta
    angular = L / st - a*E*st
    two_h = (delta*p_r*p_r + p_theta*p_theta + angular*angular - P*ratio) / sigma
    return sigma, delta, ratio, angular, two_h


def shifted_contraction(M, a, E, L, gap, st, ct, p_r, p_theta, disc, offset):
    """Full null constraint in the integrator's shifted radial variable."""
    return _terms(M, a, E, L, gap, st, ct, p_r, p_theta, disc, offset)[-1]


def _derivatives(M: float, a: float, r: float, sin_theta: float, cos_theta: float,
                 E: float, L: float, p_r: float, p_theta: float, charge: float = 0.0) -> tuple[float, float]:
    """Hamiltonian derivatives used by the independent symbolic check."""
    chi = math.atan2(sin_theta, abs(cos_theta))
    hemisphere = 1 if cos_theta >= 0 else -1
    *_, dr, dchi = backward_field(M, a, E, L, r, chi, p_r, hemisphere*p_theta,
                                  hemisphere, False, charge)
    return dr, hemisphere*dchi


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
    charge: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Derivatives ``(dr, dχ, dφ, dp_r, dp_χ)`` along the backward ray.

    ``hemisphere`` is ``+1`` in the north and ``-1`` in the south.
    """
    return shifted_field(
        M, a, E, L, r - M, chi, p_r, p_chi, hemisphere, freeze_equator,
        horizon_discriminant(M, a, charge), radial_offset(M, a, E, L),
    )


def shifted_field(M, a, E, L, gap, chi, p_r, p_chi, hemisphere, freeze_equator, disc, offset):
    """Hamilton's equations in x = r − M, with p_x = p_r and dx = dr."""
    if freeze_equator:
        st, ct, p_theta = 1.0, 0.0, 0.0
    else:
        st = max(math.sin(chi), POLE_EPSILON)
        ct = hemisphere * math.cos(chi)
        p_theta = hemisphere * p_chi
    sigma, delta, ratio, angular, two_h = _terms(
        M, a, E, L, gap, st, ct, p_r, p_theta, disc, offset
    )
    r = gap + M
    dr = -delta * p_r / sigma
    dphi = -(a * ratio + angular / st) / sigma
    # Differentiate before imposing H = 0 so these also hold off the null shell.
    dp_r = (gap * (p_r*p_r + ratio*ratio) - 2*r*E*ratio - r*two_h) / sigma
    if freeze_equator:
        return dr, 0.0, dphi, dp_r, 0.0
    dchi = -p_chi / sigma
    dp_theta = ct * (a*a*st*two_h - angular * (L/(st*st) + a*E)) / sigma
    return dr, dchi, dphi, dp_r, hemisphere * dp_theta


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
    charge: float = 0.0,
) -> float:
    """Full ``g^{μν} p_μ p_ν`` (not the 1/2 Hamiltonian)."""
    return shifted_contraction(
        M, a, E, L, r - M, sin_theta, cos_theta, p_r, p_theta,
        horizon_discriminant(M, a, charge), radial_offset(M, a, E, L),
    )
