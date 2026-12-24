"""Opaque thin-disc geometry, emission, spectral observables and display.

Transport and spectral observables return per-pixel physical hit records
and make no display or colour assumptions. ``simularity.disc.display`` is the strictly
downstream spectral-to-visual layer on those arrays.
"""

from simularity.disc.disc import (
    ThinDisc,
    circular_equatorial_velocity,
    four_velocity_norm,
    ks_disc_four_velocity,
    r_isco,
)
from simularity.disc.flux import (
    effective_temperature,
    newtonian_flux_scale,
    page_thorne_f,
    page_thorne_f_quadrature,
    radiative_flux,
    radiative_flux_quadrature,
)
from simularity.disc.observables import (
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
from simularity.disc.trace import (
    DiscHit,
    as_cartesian_observer,
    inner_stop_radius,
    outer_stop_radius,
    trace_disc_hit,
    trace_observer_hit,
)
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON
from simularity.disc.display import (
    blackbody_rgb,
    blackbody_xyz,
    bolometric_flux_map,
    false_color_map,
    fe_ka_composite_map,
    order_map,
    redshift_map,
    xyz_to_srgb,
)

__all__ = [
    "BACKEND_CPP",
    "BACKEND_PYTHON",
    "DiscHit",
    "blackbody_rgb",
    "blackbody_xyz",
    "bolometric_flux_map",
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
    "false_color_map",
    "fe_ka_composite_map",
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
    "order_map",
    "outer_stop_radius",
    "page_thorne_f",
    "page_thorne_f_quadrature",
    "pinhole_grid",
    "pixel_solid_angle",
    "r_isco",
    "radiative_flux",
    "radiative_flux_quadrature",
    "redshift_map",
    "trace_disc_hit",
    "trace_disc_image",
    "trace_observer_hit",
    "xyz_to_srgb",
]
