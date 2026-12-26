"""Scotopic, mesopic and photopic response with retinal clipping.

Low retinal luminance is rod-dominated: the appearance is achromatic
and blue-shifted toward the scotopic peak. High luminance is fully
trichromatic. Bright regions clip cleanly to white at the bare-eye
saturation threshold instead of wrapping or auto-rescaling.
"""

from __future__ import annotations

import math

import numpy as np

from simularity.instruments.eye.cie import (
    CIE_WAVELENGTH_NM,
    CIE_X_BAR,
    CIE_Y_BAR,
    CIE_Z_BAR,
    blackbody_photopic_luminance,
)

# Bare-eye retinal saturation is the photopic luminance of a 1800 K blackbody.
RETINAL_SATURATION_TEMPERATURE_K = 1800.0
SCOTOPIC_CEILING_CD_M2 = 0.005
PHOTOPIC_FLOOR_CD_M2 = 5.0

_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=float,
)


def retinal_saturation_luminance() -> float:
    """Photopic luminance of a 1800 K blackbody, in ``cd m^-2``."""
    return float(blackbody_photopic_luminance(RETINAL_SATURATION_TEMPERATURE_K))


def photopic_adaptation_fraction(luminance):
    """Smooth mesopic weight: 0 = scotopic rods, 1 = photopic cones."""
    values = np.maximum(np.asarray(luminance, dtype=float), 0.0)
    log_l = np.log10(np.maximum(values, 1.0e-12))
    log_lo = math.log10(SCOTOPIC_CEILING_CD_M2)
    log_hi = math.log10(PHOTOPIC_FLOOR_CD_M2)
    weight = (log_l - log_lo) / (log_hi - log_lo)
    weight = np.clip(weight, 0.0, 1.0)
    # Smoothstep keeps the transition C1 at the endpoints.
    return weight * weight * (3.0 - 2.0 * weight)


def mesopic_luminance(photopic, scotopic):
    """Blend photopic and scotopic luminance with the mesopic weight."""
    photopic_arr = np.asarray(photopic, dtype=float)
    scotopic_arr = np.asarray(scotopic, dtype=float)
    weight = photopic_adaptation_fraction(photopic_arr)
    return weight * photopic_arr + (1.0 - weight) * scotopic_arr


def _scotopic_white_xyz() -> np.ndarray:
    """CIE XYZ of the 507 nm scotopic peak, normalised to ``Y = 1``."""
    x_bar = float(np.interp(507.0, CIE_WAVELENGTH_NM, CIE_X_BAR))
    y_bar = float(np.interp(507.0, CIE_WAVELENGTH_NM, CIE_Y_BAR))
    z_bar = float(np.interp(507.0, CIE_WAVELENGTH_NM, CIE_Z_BAR))
    if y_bar <= 0.0:
        return np.array([0.05, 1.0, 0.80], dtype=float)
    return np.array([x_bar / y_bar, 1.0, z_bar / y_bar], dtype=float)


SCOTOPIC_WHITE_XYZ = _scotopic_white_xyz()


def mesopic_xyz(xyz, photopic, scotopic):
    """Desaturate XYZ toward scotopic white as rods take over."""
    values = np.asarray(xyz, dtype=float)
    photopic_arr = np.asarray(photopic, dtype=float)
    scotopic_arr = np.asarray(scotopic, dtype=float)
    weight = photopic_adaptation_fraction(photopic_arr)[..., np.newaxis]
    scotopic_xyz = scotopic_arr[..., np.newaxis] * SCOTOPIC_WHITE_XYZ
    return weight * values + (1.0 - weight) * scotopic_xyz


def retinal_saturation_mask(luminance, *, saturation: float | None = None) -> np.ndarray:
    """True where retinal luminance meets or exceeds bare-eye saturation."""
    threshold = retinal_saturation_luminance() if saturation is None else float(saturation)
    values = np.asarray(luminance, dtype=float)
    return np.isfinite(values) & (values >= threshold)


def clip_saturated_xyz(xyz, luminance, *, saturation: float | None = None) -> np.ndarray:
    """Replace saturated pixels with a white of the saturation luminance."""
    values = np.array(xyz, dtype=float, copy=True)
    mask = retinal_saturation_mask(luminance, saturation=saturation)
    threshold = retinal_saturation_luminance() if saturation is None else float(saturation)
    white = np.array([0.95047, 1.0, 1.08883], dtype=float) * threshold
    values[mask] = white
    return values


def xyz_to_linear_srgb(xyz) -> np.ndarray:
    """Convert CIE XYZ to linear sRGB. Values may lie outside ``[0, 1]``."""
    values = np.asarray(xyz, dtype=float)
    if values.shape[-1] != 3:
        raise ValueError("XYZ values must have a trailing length-3 axis")
    return values @ _XYZ_TO_RGB.T


def appearance_rgb(xyz, luminance, *, exposure: float = 1.0, saturation: float | None = None):
    """Map retinal XYZ to clipped linear appearance RGB.

    ``exposure`` is an explicit linear scale. Saturated pixels become
    white. No automatic exposure or percentile stretch is applied.
    """
    if not math.isfinite(exposure) or exposure < 0.0:
        raise ValueError("exposure must be a non-negative finite number")
    threshold = retinal_saturation_luminance() if saturation is None else float(saturation)
    clipped = clip_saturated_xyz(xyz, luminance, saturation=threshold)
    # Display white is the saturation luminance; values above clip to 1.
    linear = xyz_to_linear_srgb(clipped * (float(exposure) / threshold))
    linear = np.clip(linear, 0.0, 1.0)
    mask = retinal_saturation_mask(luminance, saturation=threshold)
    linear[mask] = 1.0
    return linear
