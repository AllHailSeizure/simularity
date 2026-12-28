"""Cartesian Kerr–Schild geometry, camera frames and null-geodesic tracing.

This package describes the same exterior camera and photon in the ingoing Cartesian
Kerr–Schild chart, traces those rays, and checks regular propagation across
the future horizon.
"""

from simularity.ks.axial import axial_observer, inclination_sequence, run_axial_checks
from simularity.ks.camera import CartesianObserver, LocalLaunch
from simularity.ks.backend import trace_launch, trace_observer
from simularity.ks.configs import AXIAL_CONFIGS, C7_AXIAL, C7_AXIAL_SOUTH
from simularity.ks.critical import axial_curve_for_observer, axial_shadow_angle
from simularity.ks.integrator import hamiltonian_rhs, hamiltonian_rhs_metric, integrate_hamiltonian
from simularity.ks.trace import (
    CHART_BOYER_LINDQUIST,
    CHART_KERR_SCHILD,
    constants_from_ks,
    invariants_from_ks,
)
from simularity.ks.charts import (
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
from simularity.ks.geometry import (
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
    "AXIAL_CONFIGS",
    "BLEvent",
    "C7_AXIAL",
    "C7_AXIAL_SOUTH",
    "CHART_BOYER_LINDQUIST",
    "CHART_KERR_SCHILD",
    "CartesianObserver",
    "Geometry",
    "axial_curve_for_observer",
    "axial_observer",
    "axial_shadow_angle",
    "KSEvent",
    "LocalLaunch",
    "constants_from_ks",
    "invariants_from_ks",
    "hamiltonian_rhs",
    "inclination_sequence",
    "hamiltonian_rhs_metric",
    "integrate_hamiltonian",
    "trace_launch",
    "trace_observer",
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
    "run_axial_checks",
    "transform_covector_bl_to_ks",
    "transform_covector_ks_to_bl",
    "transform_vector_bl_to_ks",
    "transform_vector_ks_to_bl",
]
