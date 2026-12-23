"""Opaque thin-disc geometry, emission and spectral observables.

This package is the Python/SciPy reference for Milestone 5. It returns
per-pixel physical hit records and spectral observables, and makes no
display or colour assumptions.
"""

from m5.disc import (
    ThinDisc,
    circular_equatorial_velocity,
    four_velocity_norm,
    ks_disc_four_velocity,
    r_isco,
)
from m5.flux import (
    effective_temperature,
    newtonian_flux_scale,
    page_thorne_f,
    page_thorne_f_quadrature,
    radiative_flux,
    radiative_flux_quadrature,
)
from m5.observables import (
    FE_KA_REST_KEV,
    DiscHitMap,
    Spectrum,
    angular_emission_factor,
    continuum_bolometric_intensity,
    continuum_spectrum,
    energy_band_map,
    line_bolometric_intensity,
    line_emissivity,
    line_spectrum,
    liouville_bolometric_intensity,
    liouville_specific_intensity,
    observed_flux,
    pinhole_grid,
    pixel_solid_angle,
    trace_disc_image,
)
from m5.trace import (
    DiscHit,
    as_cartesian_observer,
    inner_stop_radius,
    outer_stop_radius,
    trace_disc_hit,
    trace_observer_hit,
)
from m3.backend import BACKEND_CPP, BACKEND_PYTHON

__all__ = [
    "BACKEND_CPP",
    "BACKEND_PYTHON",
    "DiscHit",
    "DiscHitMap",
    "FE_KA_REST_KEV",
    "Spectrum",
    "ThinDisc",
    "angular_emission_factor",
    "as_cartesian_observer",
    "circular_equatorial_velocity",
    "continuum_bolometric_intensity",
    "continuum_spectrum",
    "effective_temperature",
    "energy_band_map",
    "four_velocity_norm",
    "inner_stop_radius",
    "ks_disc_four_velocity",
    "line_bolometric_intensity",
    "line_emissivity",
    "line_spectrum",
    "liouville_bolometric_intensity",
    "liouville_specific_intensity",
    "newtonian_flux_scale",
    "observed_flux",
    "outer_stop_radius",
    "page_thorne_f",
    "page_thorne_f_quadrature",
    "pinhole_grid",
    "pixel_solid_angle",
    "r_isco",
    "radiative_flux",
    "radiative_flux_quadrature",
    "trace_disc_hit",
    "trace_disc_image",
    "trace_observer_hit",
]
