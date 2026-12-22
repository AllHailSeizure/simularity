"""Cartesian Kerr–Schild geometry and camera-frame transforms.

The Boyer–Lindquist renderer in ``m1`` and ``m2`` is unchanged. This package
describes the same exterior camera and photon in the ingoing Cartesian
Kerr–Schild chart so later milestones can trace on the spin axis and across
the future horizon.
"""

from m3.camera import CartesianObserver, LocalLaunch
from m3.charts import (
    BLEvent,
    KSEvent,
    bl_to_ks,
    jacobian_bl_to_ks,
    jacobian_ks_to_bl,
    ks_to_bl,
    transform_covector_bl_to_ks,
    transform_covector_ks_to_bl,
    transform_vector_bl_to_ks,
    transform_vector_ks_to_bl,
)
from m3.geometry import (
    Geometry,
    cartesian_distance,
    delta_phi,
    inverse_metric,
    inverse_metric_and_derivatives,
    kerr_radius,
    metric,
    metric_and_derivatives,
)

__all__ = [
    "BLEvent",
    "CartesianObserver",
    "Geometry",
    "KSEvent",
    "LocalLaunch",
    "bl_to_ks",
    "cartesian_distance",
    "delta_phi",
    "inverse_metric",
    "inverse_metric_and_derivatives",
    "jacobian_bl_to_ks",
    "jacobian_ks_to_bl",
    "kerr_radius",
    "ks_to_bl",
    "metric",
    "metric_and_derivatives",
    "transform_covector_bl_to_ks",
    "transform_covector_ks_to_bl",
    "transform_vector_bl_to_ks",
    "transform_vector_ks_to_bl",
]
