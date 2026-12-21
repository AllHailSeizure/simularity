"""Boyer–Lindquist metric components for the Kerr–Newman family.

``charge`` is the signed electric charge in geometrized units (a length,
like M and a). Q in the ray equations remains the photon's Carter constant.

The flat control uses the same coordinate basis with ``M = a = 0``, which is
Minkowski spacetime in spherical coordinates. Callers keep a fiducial length
and never divide by ``M`` on that configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache


@dataclass(frozen=True)
class MetricState:
    """Covariant and contravariant components at one event."""

    sigma: float
    delta: float
    g_tt: float
    g_tphi: float
    g_rr: float
    g_thth: float
    g_phph: float
    gtt: float
    gtphi: float
    grr: float
    gthth: float
    gphph: float


@lru_cache(maxsize=128)
def horizon_discriminant(M: float, a: float, charge: float) -> float:
    """Compute M² − a² − charge² once per geometry, before rounding.

    Honor exact binary triples at every scale. An exact equality in the
    shortest decimal inputs (e.g. 0.6, 0.8) also denotes extremality, as
    in the decimal reference. Never clamp a band of nearby geometries.
    """
    if not all(map(math.isfinite, (M, a, charge))):
        raise ValueError("mass, spin and charge must be finite")
    m, s, q = (Fraction(float(x)) for x in (M, a, charge))
    disc = m*m - s*s - q*q
    if disc and abs(disc) <= 8 * math.ulp(float(m*m)):
        md, sd, qd = (Fraction(str(float(x))) for x in (M, a, charge))
        if md*md == sd*sd + qd*qd:
            return 0.0
    return float(disc)


def delta_at(M: float, a: float, r: float, charge: float = 0.0) -> float:
    """Shift the origin before squaring to retain the extremal horizon gap."""
    gap = r - M
    return gap * gap - horizon_discriminant(M, a, charge)


def sigma_delta(M: float, a: float, r: float, cos_theta: float, charge: float = 0.0) -> tuple[float, float]:
    cos2 = cos_theta * cos_theta
    sigma = r * r + a * a * cos2
    return sigma, delta_at(M, a, r, charge)


def metric_at(
    M: float, a: float, r: float, sin_theta: float, cos_theta: float, charge: float = 0.0,
) -> MetricState:
    """Metric at an event. ``sin_theta`` and ``cos_theta`` are supplied by the caller
    so a near-pole chart can pass an accurate small sine.
    """
    sin2 = sin_theta * sin_theta
    sigma, delta = sigma_delta(M, a, r, cos_theta, charge)
    if sigma == 0.0 or delta == 0.0 or sin2 == 0.0:
        raise ValueError("metric evaluated on a coordinate singularity")
    a2 = a * a
    r2 = r * r
    big_a = (r2 + a2) ** 2 - delta * a2 * sin2
    g_tt = (a2 * sin2 - delta) / sigma
    drag = 2.0 * M * a * r - a * charge * charge
    g_tphi = -drag * sin2 / sigma
    g_rr = sigma / delta
    g_thth = sigma
    g_phph = big_a * sin2 / sigma
    gtt = -big_a / (sigma * delta)
    gtphi = -drag / (sigma * delta)
    grr = delta / sigma
    gthth = 1.0 / sigma
    gphph = 1.0 / (sigma * sin2) - a2 / (sigma * delta)
    return MetricState(
        sigma=sigma,
        delta=delta,
        g_tt=g_tt,
        g_tphi=g_tphi,
        g_rr=g_rr,
        g_thth=g_thth,
        g_phph=g_phph,
        gtt=gtt,
        gtphi=gtphi,
        grr=grr,
        gthth=gthth,
        gphph=gphph,
    )


def outer_horizon(M: float, a: float, charge: float = 0.0) -> float:
    """Outer black-hole horizon, including the extremal limit."""
    if M <= 0.0:
        raise ValueError("a black hole requires positive mass")
    disc = horizon_discriminant(M, a, charge)
    if disc < 0.0:
        raise ValueError("spin and charge exceed the extremal bound a² + charge² <= M²")
    return M + math.sqrt(disc)


def check_exterior(M: float, a: float, r: float, charge: float = 0.0) -> None:
    """Allow the flat control or a camera strictly outside a black hole."""
    horizon = 0.0 if M == a == charge == 0 else outer_horizon(M, a, charge)
    if not math.isfinite(r) or r <= horizon:
        raise ValueError("observer must be exterior to the outer horizon")


def static_four_velocity_factor(g_tt: float) -> float:
    """``u^t = 1/sqrt(-g_tt)`` for a static observer. Requires ``g_tt < 0``."""
    if g_tt >= 0.0:
        raise ValueError("static observer is not outside the ergosphere")
    return 1.0 / math.sqrt(-g_tt)
