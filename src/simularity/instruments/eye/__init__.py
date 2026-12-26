"""Finite-observer human-eye radiometric camera.

The camera reports physical CIE 1931 radiance and luminance at finite
observer radius, with ND 0–8 attenuation, scotopic/mesopic/photopic
response, retinal clipping and optional ocular glare.
"""

from simularity.instruments.eye.camera import (
    EyeObservation,
    effective_temperature_k,
    observe_archive,
    observe_sky,
    observe_thin_disc,
)
from simularity.instruments.eye.cie import (
    PHOTOPIC_LUMINOUS_EFFICACY,
    SCOTOPIC_LUMINOUS_EFFICACY,
    blackbody_bolometric_radiance,
    blackbody_photopic_luminance,
    blackbody_scotopic_luminance,
    blackbody_xyz,
    blackbody_xyz_and_scotopic,
    liouville_blackbody_wavelength_radiance,
    observed_blackbody_bolometric_radiance,
    observed_blackbody_photopic_luminance,
    observed_blackbody_specific_intensity,
    observed_blackbody_xyz,
    photopic_luminous_efficiency,
    planck_spectral_radiance,
    planck_spectral_radiance_frequency,
    scotopic_luminous_efficiency,
)
from simularity.instruments.eye.nd import ND_PRESETS, nd_transmission, resolve_nd
from simularity.instruments.eye.psf import apply_ocular_psf, ocular_psf_kernel
from simularity.instruments.eye.vision import (
    appearance_rgb,
    mesopic_luminance,
    photopic_adaptation_fraction,
    retinal_saturation_luminance,
    retinal_saturation_mask,
)

__all__ = [
    "EyeObservation",
    "ND_PRESETS",
    "PHOTOPIC_LUMINOUS_EFFICACY",
    "SCOTOPIC_LUMINOUS_EFFICACY",
    "appearance_rgb",
    "apply_ocular_psf",
    "blackbody_bolometric_radiance",
    "blackbody_photopic_luminance",
    "blackbody_scotopic_luminance",
    "blackbody_xyz",
    "blackbody_xyz_and_scotopic",
    "effective_temperature_k",
    "liouville_blackbody_wavelength_radiance",
    "mesopic_luminance",
    "nd_transmission",
    "observe_archive",
    "observe_sky",
    "observe_thin_disc",
    "observed_blackbody_bolometric_radiance",
    "observed_blackbody_photopic_luminance",
    "observed_blackbody_specific_intensity",
    "observed_blackbody_xyz",
    "ocular_psf_kernel",
    "photopic_adaptation_fraction",
    "photopic_luminous_efficiency",
    "planck_spectral_radiance",
    "planck_spectral_radiance_frequency",
    "resolve_nd",
    "retinal_saturation_luminance",
    "retinal_saturation_mask",
    "scotopic_luminous_efficiency",
]
