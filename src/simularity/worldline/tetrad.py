"""Orthonormal tetrads and four-velocity handling in Kerr–Schild."""

from __future__ import annotations

import math

import numpy as np

from simularity.ks.geometry import Geometry, inverse_metric, metric, principal_null_covector
from simularity.worldline.connection import ETA


def _finite_vector(vector, name: str) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    if array.shape != (4,):
        raise ValueError(f"{name} must have four components")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def inner_product(metric_cov: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    return float(np.asarray(left, dtype=float) @ metric_cov @ np.asarray(right, dtype=float))


def four_velocity_norm(geometry: Geometry, position, four_velocity) -> float:
    """``g_{μν} u^μ u^ν`` at a Cartesian event."""
    coords = np.asarray(position, dtype=float)
    u = _finite_vector(four_velocity, "four-velocity")
    g = metric(geometry, float(coords[1]), float(coords[2]), float(coords[3]))
    return inner_product(g, u, u)


def normalize_four_velocity(geometry: Geometry, position, four_velocity) -> np.ndarray:
    """Return a future-directed unit timelike four-velocity."""
    coords = np.asarray(position, dtype=float)
    if coords.shape != (4,):
        raise ValueError("position must be (T, x, y, z)")
    u = _finite_vector(four_velocity, "four-velocity")
    g = metric(geometry, float(coords[1]), float(coords[2]), float(coords[3]))
    norm2 = inner_product(g, u, u)
    if not math.isfinite(norm2) or norm2 >= 0.0:
        raise ValueError("four-velocity must be timelike")
    u = u / math.sqrt(-norm2)
    # In the ingoing KS chart, -ell^mu is the future principal null
    # vector, whose time component is +1 everywhere (ell_T = +1).
    # Its metric inner product with a future timelike u is negative,
    # hence ell_mu u^mu > 0; unlike u[0], this remains a valid test in
    # the charged interior. Flat space has ordinary Minkowski time.
    orientation = (
        u[0] if geometry.flat
        else float(principal_null_covector(geometry, *coords[1:4]) @ u)
    )
    if orientation <= 0.0 or not math.isfinite(orientation):
        raise ValueError("four-velocity must be future-directed")
    return u


def project_orthogonal(metric_cov: np.ndarray, vector: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Project ``vector`` orthogonal to a unit timelike ``axis``."""
    return np.asarray(vector, dtype=float) + inner_product(metric_cov, axis, vector) * np.asarray(
        axis, dtype=float
    )


def enforce_acceleration_orthogonality(
    geometry: Geometry, position, four_velocity, acceleration
) -> np.ndarray:
    """Project ``a^μ`` so that ``g_{μν} u^μ a^ν = 0``."""
    coords = np.asarray(position, dtype=float)
    u = _finite_vector(four_velocity, "four-velocity")
    acc = _finite_vector(acceleration, "proper acceleration")
    g = metric(geometry, float(coords[1]), float(coords[2]), float(coords[3]))
    return project_orthogonal(g, acc, u)


def default_spatial_seeds() -> list[np.ndarray]:
    return [
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
    ]


def orthonormalize_tetrad(
    geometry: Geometry,
    position,
    four_velocity,
    spatial_tetrad=None,
) -> np.ndarray:
    """Gram–Schmidt spatial triad orthogonal to ``u``, shape ``(3, 4)``."""
    coords = np.asarray(position, dtype=float)
    u = normalize_four_velocity(geometry, coords, four_velocity)
    g = metric(geometry, float(coords[1]), float(coords[2]), float(coords[3]))
    if spatial_tetrad is None:
        seeds = default_spatial_seeds()
    else:
        frame = np.asarray(spatial_tetrad, dtype=float)
        if frame.shape == (4, 4):
            seeds = [frame[i] for i in range(1, 4)]
        elif frame.shape == (3, 4):
            seeds = [frame[i] for i in range(3)]
        else:
            raise ValueError("spatial tetrad must have shape (3, 4) or (4, 4)")
        seeds = list(seeds) + default_spatial_seeds()
    basis: list[np.ndarray] = []
    for seed in seeds:
        vector = project_orthogonal(g, np.asarray(seed, dtype=float), u)
        for previous in basis:
            vector = vector - inner_product(g, vector, previous) * previous
        norm2 = inner_product(g, vector, vector)
        if norm2 <= 1.0e-18:
            continue
        basis.append(vector / math.sqrt(norm2))
        if len(basis) == 3:
            break
    if len(basis) != 3:
        raise RuntimeError("failed to build a spatial orthonormal triad")
    return np.vstack(basis)


def tetrad_gram(
    geometry: Geometry, position, four_velocity, spatial_tetrad
) -> np.ndarray:
    """Gram matrix of ``(u, e1, e2, e3)``."""
    coords = np.asarray(position, dtype=float)
    g = metric(geometry, float(coords[1]), float(coords[2]), float(coords[3]))
    frame = np.vstack(
        [np.asarray(four_velocity, dtype=float), np.asarray(spatial_tetrad, dtype=float)]
    )
    return frame @ g @ frame.T


def tetrad_orthonormality_error(
    geometry: Geometry, position, four_velocity, spatial_tetrad
) -> float:
    gram = tetrad_gram(geometry, position, four_velocity, spatial_tetrad)
    return float(np.max(np.abs(gram - ETA)))


def raise_index(geometry: Geometry, position, covector) -> np.ndarray:
    coords = np.asarray(position, dtype=float)
    return inverse_metric(geometry, float(coords[1]), float(coords[2]), float(coords[3])) @ np.asarray(
        covector, dtype=float
    )
