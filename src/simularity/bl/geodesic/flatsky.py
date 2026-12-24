"""Exact celestial direction of a straight ray in the flat control.

Minkowski space in spherical coordinates sends a ray from the static
observer to infinity along a Euclidean straight line. The asymptotic
Boyer–Lindquist angles are the spherical angles of that direction.
"""

from __future__ import annotations

import math

from simularity.bl.geodesic.camera import direction_scale


def flat_sky(x: float, y: float, theta_o: float, phi_o: float = 0.0) -> tuple[float, float]:
    """Return ``(θ_∞, φ_∞)`` for a pinhole ray when ``M = a = 0``.

    The future photon direction is ``n = (e_r - x e_φ + y e_θ) / N``. The
    backward ray leaves the observer along ``-n``, and the position vector
    at infinity is parallel to that departure direction.
    """
    _rho, _sin_alpha, norm = direction_scale(x, y)
    n_r = 1.0 / norm
    n_theta = y / norm
    n_phi = -x / norm
    st = math.sin(theta_o)
    ct = math.cos(theta_o)
    sp = math.sin(phi_o)
    cp = math.cos(phi_o)
    # e_r, e_θ, e_φ in the Cartesian embedding.
    e_r = (st * cp, st * sp, ct)
    e_th = (ct * cp, ct * sp, -st)
    e_ph = (-sp, cp, 0.0)
    # Source direction s = -n.
    s = tuple(
        -n_r * e_r[i] - n_theta * e_th[i] - n_phi * e_ph[i]
        for i in range(3)
    )
    theta = math.acos(max(-1.0, min(1.0, s[2])))
    phi = math.atan2(s[1], s[0])
    return theta, phi
