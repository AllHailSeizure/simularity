"""Unpolarized volumetric radiative transfer on Cartesian Kerr–Schild rays."""

from simularity.transfer.camera import (
    TransferImage,
    far_field_observer,
    impact_parameter_grid,
    render_gold_test,
    render_medium_image,
)
from simularity.transfer.fluid import FluidState, TransferCoefficients, TransferMedium
from simularity.transfer.gold2020 import (
    GOLD_EXACT_FLUX_JY,
    GOLD_TESTS,
    GoldAnalyticMedium,
    GoldTestSpec,
    gold_medium,
    gold_test,
)
from simularity.transfer.integrator import (
    DEFAULT_TAU_CUT,
    RayTransferResult,
    accumulate_invariant_step,
    integrate_constant_slab,
    integrate_ray,
)
from simularity.transfer.units import (
    affine_step_cgs,
    gravitational_radius_cm,
    length_unit_cm,
)

__all__ = [
    "DEFAULT_TAU_CUT",
    "GOLD_EXACT_FLUX_JY",
    "GOLD_TESTS",
    "FluidState",
    "GoldAnalyticMedium",
    "GoldTestSpec",
    "RayTransferResult",
    "TransferCoefficients",
    "TransferImage",
    "TransferMedium",
    "accumulate_invariant_step",
    "affine_step_cgs",
    "far_field_observer",
    "gold_medium",
    "gold_test",
    "gravitational_radius_cm",
    "impact_parameter_grid",
    "integrate_constant_slab",
    "integrate_ray",
    "length_unit_cm",
    "render_gold_test",
    "render_medium_image",
]
