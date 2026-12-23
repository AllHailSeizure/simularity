"""Opaque thin-disc geometry and equatorial Kerr–Schild crossings.

This package is the Python/SciPy reference for Milestone 5. It returns
per-pixel physical hit records and makes no display or colour assumptions.
"""

from m5.disc import (
    ThinDisc,
    circular_equatorial_velocity,
    four_velocity_norm,
    ks_disc_four_velocity,
    r_isco,
)
from m5.trace import (
    DiscHit,
    as_cartesian_observer,
    inner_stop_radius,
    outer_stop_radius,
    trace_disc_hit,
    trace_observer_hit,
)

__all__ = [
    "DiscHit",
    "ThinDisc",
    "as_cartesian_observer",
    "circular_equatorial_velocity",
    "four_velocity_norm",
    "inner_stop_radius",
    "ks_disc_four_velocity",
    "outer_stop_radius",
    "r_isco",
    "trace_disc_hit",
    "trace_observer_hit",
]
