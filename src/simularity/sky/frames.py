"""ICRS and Galactic Cartesian frames for sky maps and catalogs.

The rotation is the Hipparcos / Gaia ICRS-to-Galactic matrix. Galactic
longitude ``l`` and latitude ``b`` use the right-handed triad with
``+X`` toward the Galactic centre and ``+Z`` toward the north Galactic
pole.
"""

from __future__ import annotations

import numpy as np

# ESA / Hipparcos / Gaia: r_gal = R @ r_icrs.
ICRS_TO_GALACTIC = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669],
    ],
    dtype=float,
)
GALACTIC_TO_ICRS = ICRS_TO_GALACTIC.T


def icrs_to_galactic_matrix() -> np.ndarray:
    """Exact ICRS → Galactic rotation matrix."""
    return ICRS_TO_GALACTIC.copy()


def galactic_to_icrs_matrix() -> np.ndarray:
    """Exact Galactic → ICRS rotation matrix."""
    return GALACTIC_TO_ICRS.copy()


def equatorial_unit_vectors(ra_deg, dec_deg) -> np.ndarray:
    """Right-handed ICRS unit vectors from RA/Dec in degrees."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    vectors = np.stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)), axis=-1)
    return vectors


def galactic_unit_vectors(l_deg, b_deg) -> np.ndarray:
    """Right-handed Galactic unit vectors from ``(l, b)`` in degrees."""
    lon = np.deg2rad(np.asarray(l_deg, dtype=float))
    lat = np.deg2rad(np.asarray(b_deg, dtype=float))
    cos_lat = np.cos(lat)
    return np.stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)), axis=-1)


def icrs_to_galactic(vectors) -> np.ndarray:
    """Rotate ICRS Cartesian vectors into the Galactic frame."""
    vectors = np.asarray(vectors, dtype=float)
    return vectors @ ICRS_TO_GALACTIC.T


def galactic_to_icrs(vectors) -> np.ndarray:
    """Rotate Galactic Cartesian vectors into the ICRS frame."""
    vectors = np.asarray(vectors, dtype=float)
    return vectors @ GALACTIC_TO_ICRS.T


def radec_from_unit_vectors(vectors) -> tuple[np.ndarray, np.ndarray]:
    """RA/Dec in degrees from ICRS unit vectors."""
    vectors = np.asarray(vectors, dtype=float)
    ra = np.rad2deg(np.arctan2(vectors[..., 1], vectors[..., 0])) % 360.0
    dec = np.rad2deg(np.arcsin(np.clip(vectors[..., 2], -1.0, 1.0)))
    return ra, dec


def galactic_lb_from_unit_vectors(vectors) -> tuple[np.ndarray, np.ndarray]:
    """Galactic ``(l, b)`` in degrees from Galactic unit vectors."""
    vectors = np.asarray(vectors, dtype=float)
    lon = np.rad2deg(np.arctan2(vectors[..., 1], vectors[..., 0])) % 360.0
    lat = np.rad2deg(np.arcsin(np.clip(vectors[..., 2], -1.0, 1.0)))
    return lon, lat


def bl_sky_to_icrs(theta, phi) -> np.ndarray:
    """Map asymptotic Boyer–Lindquist ``(θ, φ)`` onto ICRS unit vectors.

    The renderer identifies the asymptotic Cartesian axes with ICRS:
    ``φ = 0`` on ``+x`` (RA = 0) and ``θ = 0`` on ``+z`` (Dec = +90°).
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    sin_th = np.sin(theta)
    return np.stack((sin_th * np.cos(phi), sin_th * np.sin(phi), np.cos(theta)), axis=-1)


def icrs_to_bl_sky(vectors) -> tuple[np.ndarray, np.ndarray]:
    """Asymptotic ``(θ, φ)`` from ICRS unit vectors."""
    vectors = np.asarray(vectors, dtype=float)
    theta = np.arccos(np.clip(vectors[..., 2], -1.0, 1.0))
    phi = np.arctan2(vectors[..., 1], vectors[..., 0])
    return theta, phi
