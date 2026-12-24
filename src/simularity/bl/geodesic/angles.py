"""Great-circle distance on the sky and angle helpers."""

from __future__ import annotations

import math


def wrap_pi(phi: float) -> float:
    """Wrap to (-π, π]."""
    y = math.fmod(phi + math.pi, 2.0 * math.pi)
    if y <= 0.0:
        y += 2.0 * math.pi
    return y - math.pi


def great_circle(theta1: float, phi1: float, theta2: float, phi2: float) -> float:
    """Haversine great-circle distance, stable for tiny separations."""
    dth = theta2 - theta1
    dph = phi2 - phi1
    sin_dth = math.sin(0.5 * dth)
    sin_dph = math.sin(0.5 * dph)
    h = sin_dth * sin_dth + math.sin(theta1) * math.sin(theta2) * sin_dph * sin_dph
    h = min(1.0, max(0.0, h))
    return 2.0 * math.asin(math.sqrt(h))


def cartesian_from_angles(theta: float, phi: float) -> tuple[float, float, float]:
    st = math.sin(theta)
    return st * math.cos(phi), st * math.sin(phi), math.cos(theta)


def angles_from_cartesian(x: float, y: float, z: float) -> tuple[float, float]:
    norm = math.sqrt(x * x + y * y + z * z)
    theta = math.acos(max(-1.0, min(1.0, z / norm)))
    phi = math.atan2(y, x)
    return theta, phi
