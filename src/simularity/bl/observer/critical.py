"""Critical viewing directions in the ZAMO frame and exact SR aberration."""

from math import pi

import numpy as np

from simularity.bl.geodesic.critical import shell_interval, shell_point, spherical_photon_orbit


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
        radius, b = spherical_photon_orbit(e.M, e.charge)
        s = min(1.0, b * zamo.lapse / e.r)
        c = np.sign(radius - e.r) * np.sqrt(max(0.0, 1 - s * s))
        return np.column_stack(
            (np.full(samples, c), s * np.sin(angle), s * np.cos(angle))
        )
    lo, hi = shell_interval(e.M, e.a, e.theta, e.charge)
    # Cluster samples at polar turning points to resolve both branches.
    u = np.linspace(0, pi, samples // 2 + 1)
    t = lo + (hi - lo) * np.sin(u / 2) ** 2
    r, xi, eta = shell_point(e.M, e.a, t, e.charge)
    energy = (1 - zamo.omega * xi) / zamo.lapse
    az = -xi / (zamo.scale[2] * energy)
    polar2 = eta + (e.a * np.cos(e.theta)) ** 2 - (xi / np.tan(e.theta)) ** 2
    polar = np.sqrt(np.maximum(0.0, polar2)) / (zamo.scale[1] * energy)
    if r[0] == e.M and polar[0] > 0:
        # At extremality the limiting horizon segment has constant xi.
        count = samples // 4
        polar = np.r_[np.linspace(0, polar[0], count, endpoint=False), polar]
        az = np.r_[np.full(count, az[0]), az]
        r = np.r_[np.full(count, e.M), r]
    radial = np.sign(r - e.r) * np.sqrt(np.maximum(0.0, 1 - az**2 - polar**2))
    upper = np.column_stack((radial, polar, az))
    return np.vstack((upper, upper[-2:0:-1] * [1, -1, 1]))


def clear(n, curve, degrees=0.1):
    """Conservative chord-distance test with one sample interval of padding."""
    gap = np.linalg.norm(curve - n, axis=1).min()
    spacing = np.linalg.norm(curve - np.roll(curve, 1, axis=0), axis=1).max()
    return gap >= 2 * np.sin(np.deg2rad(degrees) / 2) + spacing
