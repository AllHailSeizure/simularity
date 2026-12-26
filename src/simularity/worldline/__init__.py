"""Timelike observer worldlines and Fermi–Walker tetrads in Kerr–Schild.

The integrator advances a physical observer through ingoing Cartesian
Kerr–Schild coordinates, including across the outer horizon, and reports
proper time, the orthonormal camera triad, and local tidal eigenvalues.
"""

from simularity.worldline.connection import (
    carter_constant,
    christoffel,
    killing_yano_covariant,
    marck_vector,
    riemann_cov,
    riemann_up,
    tidal_eigenvalues,
    tidal_tensor,
)
from simularity.worldline.integrate import (
    WorldlineResult,
    WorldlineSample,
    default_interior_margin,
    integrate_worldline,
    interior_stop_radius,
)
from simularity.worldline.tetrad import (
    enforce_acceleration_orthogonality,
    four_velocity_norm,
    normalize_four_velocity,
    orthonormalize_tetrad,
    tetrad_orthonormality_error,
)

__all__ = [
    "WorldlineResult",
    "WorldlineSample",
    "carter_constant",
    "christoffel",
    "default_interior_margin",
    "enforce_acceleration_orthogonality",
    "four_velocity_norm",
    "integrate_worldline",
    "interior_stop_radius",
    "killing_yano_covariant",
    "marck_vector",
    "normalize_four_velocity",
    "orthonormalize_tetrad",
    "riemann_cov",
    "riemann_up",
    "tetrad_orthonormality_error",
    "tidal_eigenvalues",
    "tidal_tensor",
]
