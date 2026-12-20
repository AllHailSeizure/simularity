"""Critical viewing directions in the ZAMO frame and exact SR aberration."""

from math import pi

import numpy as np
from scipy.optimize import brentq

from m1.critical import equatorial_photon_radius, shell_constants


def _constants(e, r):
    if abs(e.a) == e.M:
        # Cancel the common (r-M) factors before taking the horizon limit.
        return (2 * e.M**2 - (r - e.M) ** 2) / e.a, r**3 * (4 * e.M - r) / e.M**2
    return shell_constants(e.M, e.a, r)


def _shell_interval(e):
    """Bracket both polar turning points around the zero-Lz spherical orbit.

    A uniform scan can miss the entire interval for near-axis observers.
    """
    lo, hi = [equatorial_photon_radius(e.M, e.a, p) for p in (True, False)]
    if abs(e.a) == e.M:
        # Removable singularity in the non-horizon spherical branch.
        lo = e.M

    def xi(r):
        return _constants(e, r)[0]

    def polar(r):
        x, q = _constants(e, r)
        return q + (e.a * np.cos(e.theta)) ** 2 - (x / np.tan(e.theta)) ** 2

    middle = brentq(xi, lo, hi, xtol=1e-15)
    return tuple(
        brentq(polar, edge, middle, xtol=1e-15) if polar(edge) < 0 else edge
        for edge in (lo, hi)
    )


def aberrate(n, beta):
    """ZAMO source directions -> moving directions and frequency multipliers."""
    n = np.asarray(n)
    b = np.asarray(beta)
    gamma = 1 / np.sqrt(1 - b @ b)
    dot = n @ b
    ratio = gamma * (1 + dot)
    shifted = n + (gamma + gamma**2 / (gamma + 1) * dot)[..., None] * b
    return shifted / ratio[..., None], ratio


def shell(zamo, samples=4096):
    """Ordered unit vectors. The radial sign changes inside the photon shell."""
    e = zamo.event
    if zamo.model != "zamo" or e.M <= 0:
        raise ValueError("expected a black hole ZAMO")
    if not e.a:
        angle = np.linspace(0, 2 * pi, samples, endpoint=False)
        s = np.sqrt(27) * e.M * zamo.lapse / e.r
        c = np.sign(3 * e.M - e.r) * np.sqrt(max(0.0, 1 - s * s))
        return np.column_stack(
            (np.full(samples, c), s * np.sin(angle), s * np.cos(angle))
        )
    lo, hi = _shell_interval(e)
    # Cluster samples at polar turning points to resolve both branches.
    u = np.linspace(0, pi, samples // 2 + 1)
    r = lo + (hi - lo) * np.sin(u / 2) ** 2
    xi, eta = _constants(e, r)
    energy = (1 - zamo.omega * xi) / zamo.lapse
    az = -xi / (zamo.scale[2] * energy)
    polar2 = eta + (e.a * np.cos(e.theta)) ** 2 - (xi / np.tan(e.theta)) ** 2
    polar = np.sqrt(np.maximum(0.0, polar2)) / (zamo.scale[1] * energy)
    if lo == e.M and polar[0] > 0:
        # At extremal spin the limiting horizon segment has constant xi.
        count = samples // 4
        polar = np.r_[np.linspace(0, polar[0], count, endpoint=False), polar]
        az = np.r_[np.full(count, az[0]), az]
        r = np.r_[np.full(count, lo), r]
    radial = np.sign(r - e.r) * np.sqrt(np.maximum(0.0, 1 - az**2 - polar**2))
    upper = np.column_stack((radial, polar, az))
    return np.vstack((upper, upper[-2:0:-1] * [1, -1, 1]))


def clear(n, curve, degrees=0.1):
    """Conservative chord-distance test with one sample interval of padding."""
    gap = np.linalg.norm(curve - n, axis=1).min()
    spacing = np.linalg.norm(curve - np.roll(curve, 1, axis=0), axis=1).max()
    return gap >= 2 * np.sin(np.deg2rad(degrees) / 2) + spacing
