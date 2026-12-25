"""Nominal circular Gaussian restoring beam for visual comparison.

The 20 μas FWHM beam is a display companion. Quantitative comparisons
use Fourier visibilities and closure phases, not the restored image.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
NOMINAL_BEAM_FWHM_UAS = 20.0


def gaussian_beam_sigma_pixels(fwhm_rad: float, pixel_rad: float) -> float:
    """Gaussian σ in pixels for a circular beam of the given FWHM."""
    if fwhm_rad <= 0.0 or pixel_rad <= 0.0:
        raise ValueError("beam FWHM and pixel scale must be positive")
    return (fwhm_rad * FWHM_TO_SIGMA) / pixel_rad


def convolve_circular_gaussian(
    image: np.ndarray,
    *,
    fwhm_rad: float,
    pixel_rad: float,
) -> np.ndarray:
    """Convolve a square image with a circular Gaussian restoring beam."""
    array = np.asarray(image, dtype=float)
    if array.ndim != 2:
        raise ValueError("beam convolution requires a 2D image")
    sigma = gaussian_beam_sigma_pixels(fwhm_rad, pixel_rad)
    return gaussian_filter(array, sigma=sigma, mode="constant", cval=0.0)


def uas_to_radians(angle_uas: float) -> float:
    """Convert microarcseconds to radians."""
    if not math.isfinite(angle_uas):
        raise ValueError("angle must be finite")
    return float(angle_uas) / 206264806247.09636
