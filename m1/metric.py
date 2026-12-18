"""Boyer–Lindquist metric components for Kerr, Schwarzschild and Minkowski.

The flat control uses the same coordinate basis with ``M = a = 0``, which is
Minkowski spacetime in spherical coordinates. Callers keep a fiducial length
and never divide by ``M`` on that configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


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


def sigma_delta(M: float, a: float, r: float, cos_theta: float) -> tuple[float, float]:
    cos2 = cos_theta * cos_theta
    sigma = r * r + a * a * cos2
    delta = r * r - 2.0 * M * r + a * a
    return sigma, delta


def metric_at(M: float, a: float, r: float, sin_theta: float, cos_theta: float) -> MetricState:
    """Metric at an event. ``sin_theta`` and ``cos_theta`` are supplied by the caller
    so a near-pole chart can pass an accurate small sine.
    """
    sin2 = sin_theta * sin_theta
    sigma, delta = sigma_delta(M, a, r, cos_theta)
    if sigma == 0.0 or delta == 0.0 or sin2 == 0.0:
        raise ValueError("metric evaluated on a coordinate singularity")
    a2 = a * a
    r2 = r * r
    big_a = (r2 + a2) ** 2 - delta * a2 * sin2
    g_tt = -(1.0 - 2.0 * M * r / sigma)
    g_tphi = -2.0 * M * a * r * sin2 / sigma
    g_rr = sigma / delta
    g_thth = sigma
    g_phph = big_a * sin2 / sigma
    gtt = -big_a / (sigma * delta)
    gtphi = -2.0 * M * a * r / (sigma * delta)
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


def outer_horizon(M: float, a: float) -> float:
    """``r_+ = M + sqrt(M^2 - a^2)``. Undefined for the flat control."""
    if M <= 0.0:
        raise ValueError("flat spacetime has no horizon")
    disc = M * M - a * a
    if disc < 0.0:
        raise ValueError("spin is above the extremal bound")
    return M + math.sqrt(disc)


def static_four_velocity_factor(g_tt: float) -> float:
    """``u^t = 1/sqrt(-g_tt)`` for a static observer. Requires ``g_tt < 0``."""
    if g_tt >= 0.0:
        raise ValueError("static observer is not outside the ergosphere")
    return 1.0 / math.sqrt(-g_tt)
