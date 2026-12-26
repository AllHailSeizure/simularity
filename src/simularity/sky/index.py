"""Spatial lookups on the unit sphere with ``scipy.spatial.cKDTree``."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from simularity.sky.schema import StarCatalog, unit_vectors


def angular_separation_deg(ra1, dec1, ra2, dec2):
    """Great-circle separation in degrees."""
    v1 = unit_vectors(np.atleast_1d(ra1), np.atleast_1d(dec1))
    v2 = unit_vectors(np.atleast_1d(ra2), np.atleast_1d(dec2))
    dots = np.clip(np.sum(v1 * v2, axis=-1), -1.0, 1.0)
    sep = np.rad2deg(np.arccos(dots))
    if np.isscalar(ra1) and np.isscalar(ra2):
        return float(sep[0])
    return sep


def chord_from_angle_deg(radius_deg: float) -> float:
    """Euclidean chord length on the unit sphere for an angular radius."""
    if not math.isfinite(radius_deg) or radius_deg < 0.0:
        raise ValueError("angular radius must be a finite non-negative number")
    half = 0.5 * math.radians(min(radius_deg, 180.0))
    return 2.0 * math.sin(half)


class CatalogIndex:
    """Cone, box, and nearest-neighbour lookup on catalog sky positions."""

    def __init__(self, catalog: StarCatalog):
        self.catalog = catalog
        if len(catalog) == 0:
            self._tree = None
            self._xyz = np.zeros((0, 3), dtype=float)
        else:
            self._xyz = unit_vectors(catalog.ra_deg, catalog.dec_deg)
            self._tree = cKDTree(self._xyz)

    def cone_search(self, ra_deg: float, dec_deg: float, radius_deg: float) -> np.ndarray:
        """Indices of stars within ``radius_deg`` of ``(ra, dec)``."""
        if self._tree is None:
            return np.zeros(0, dtype=np.intp)
        center = unit_vectors([ra_deg], [dec_deg])[0]
        hits = self._tree.query_ball_point(center, chord_from_angle_deg(radius_deg))
        return np.sort(np.asarray(hits, dtype=np.intp))

    def nearest(self, ra_deg: float, dec_deg: float) -> tuple[int, float]:
        """Index and angular separation in degrees of the nearest star."""
        if self._tree is None:
            raise ValueError("nearest lookup requires a non-empty catalog")
        center = unit_vectors([ra_deg], [dec_deg])[0]
        chord, index = self._tree.query(center, k=1)
        chord = float(np.clip(chord, 0.0, 2.0))
        angle = math.degrees(2.0 * math.asin(min(1.0, chord / 2.0)))
        return int(index), angle

    def box_search(
        self, ra_min_deg: float, ra_max_deg: float, dec_min_deg: float, dec_max_deg: float
    ) -> np.ndarray:
        """Indices inside an RA/Dec box, with RA wrap through 0/360 handled.

        After RA endpoints are reduced modulo 360, a normalized minimum
        greater than the maximum selects the wrap-around interval, for
        example ``(-10, 10)``, ``(350, 10)``, or ``(350, 370)``.
        """
        if not (dec_min_deg <= dec_max_deg):
            raise ValueError("dec_min_deg must be <= dec_max_deg")
        ra = np.mod(self.catalog.ra_deg, 360.0)
        dec = self.catalog.dec_deg
        in_dec = (dec >= dec_min_deg) & (dec <= dec_max_deg)
        span = ra_max_deg - ra_min_deg
        if span >= 360.0:
            in_ra = np.ones(ra.shape, dtype=bool)
        else:
            ra_min = ra_min_deg % 360.0
            # Keep an upper endpoint of 360 so boxes such as (350, 360)
            # are not collapsed to (350, 0) by modular reduction.
            if ra_max_deg > ra_min_deg and ra_max_deg % 360.0 == 0.0:
                ra_max = 360.0
            else:
                ra_max = ra_max_deg % 360.0
            # Decide wrapping from the normalized endpoints so boxes such
            # as (-10, 10) and (350, 370) still cross RA zero.
            if ra_min <= ra_max:
                in_ra = (ra >= ra_min) & (ra <= ra_max)
            else:
                in_ra = (ra >= ra_min) | (ra <= ra_max)
        return np.flatnonzero(in_dec & in_ra)
