"""Ocular PSF and CIE-style veiling-glare convolution.

The kernel is a compact core plus ``1 / θ^2`` disability-glare wings.
It is non-negative and energy-conserving. Convolution is FFT-based
and uses only numpy. Angular scale is set by the camera field of view.
"""

from __future__ import annotations

import math

import numpy as np

# Optical core: about 1 arcmin, typical of a well-focused eye.
CORE_SIGMA_RAD = math.radians(1.0 / 60.0)
# Softening angle for the 1/θ^2 wing, about 0.5°.
GLARE_SOFTEN_RAD = math.radians(0.5)
# Fraction of energy placed in the veiling-glare wings.
GLARE_FRACTION = 0.12


def _pixel_angle_rad(fov_rad: float, width: int) -> float:
    if not math.isfinite(fov_rad) or not 0.0 < fov_rad < math.pi:
        raise ValueError("angular FOV must lie in (0, π) radians")
    if width < 1:
        raise ValueError("image width must be positive")
    return float(fov_rad) / float(width)


def ocular_psf_kernel(
    shape: tuple[int, int],
    fov_rad: float,
    *,
    core_sigma_rad: float = CORE_SIGMA_RAD,
    glare_soften_rad: float = GLARE_SOFTEN_RAD,
    glare_fraction: float = GLARE_FRACTION,
) -> np.ndarray:
    """Return a centred, energy-normalised ocular PSF for ``shape``."""
    height, width = int(shape[0]), int(shape[1])
    if height < 1 or width < 1:
        raise ValueError("PSF shape must be positive")
    if not math.isfinite(core_sigma_rad) or core_sigma_rad <= 0.0:
        raise ValueError("core sigma must be positive")
    if not math.isfinite(glare_soften_rad) or glare_soften_rad <= 0.0:
        raise ValueError("glare softening angle must be positive")
    if not math.isfinite(glare_fraction) or not 0.0 <= glare_fraction <= 1.0:
        raise ValueError("glare fraction must lie in [0, 1]")
    pixel = _pixel_angle_rad(fov_rad, width)
    yy = (np.arange(height) - height // 2) * pixel
    xx = (np.arange(width) - width // 2) * pixel
    theta = np.hypot(yy[:, None], xx[None, :])
    core = np.exp(-0.5 * np.square(theta / core_sigma_rad))
    wing = 1.0 / (np.square(theta) + glare_soften_rad ** 2)
    core_sum = float(np.sum(core))
    wing_sum = float(np.sum(wing))
    if core_sum <= 0.0 or wing_sum <= 0.0:
        raise ValueError("ocular PSF kernel is degenerate")
    kernel = (1.0 - glare_fraction) * (core / core_sum) + glare_fraction * (wing / wing_sum)
    kernel = np.maximum(kernel, 0.0)
    total = float(np.sum(kernel))
    if total <= 0.0:
        raise ValueError("ocular PSF kernel is degenerate")
    return kernel / total


def _fft_convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    height, width = image.shape
    pad_y = height
    pad_x = width
    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant")
    kernel_pad = np.zeros_like(padded)
    kh, kw = kernel.shape
    y0 = padded.shape[0] // 2 - kh // 2
    x0 = padded.shape[1] // 2 - kw // 2
    kernel_pad[y0 : y0 + kh, x0 : x0 + kw] = kernel
    spectrum = np.fft.rfft2(padded) * np.fft.rfft2(np.fft.ifftshift(kernel_pad))
    convolved = np.fft.irfft2(spectrum, s=padded.shape)
    cropped = convolved[pad_y : pad_y + height, pad_x : pad_x + width]
    return np.maximum(cropped, 0.0)


def apply_ocular_psf(
    image,
    fov_rad: float,
    *,
    enabled: bool = True,
    core_sigma_rad: float = CORE_SIGMA_RAD,
    glare_soften_rad: float = GLARE_SOFTEN_RAD,
    glare_fraction: float = GLARE_FRACTION,
) -> np.ndarray:
    """Convolve a radiance image with the ocular PSF when ``enabled``."""
    values = np.asarray(image, dtype=float)
    if not enabled:
        return np.array(values, dtype=float, copy=True)
    if values.ndim == 2:
        kernel = ocular_psf_kernel(
            values.shape,
            fov_rad,
            core_sigma_rad=core_sigma_rad,
            glare_soften_rad=glare_soften_rad,
            glare_fraction=glare_fraction,
        )
        finite = np.isfinite(values)
        if not np.all(finite):
            cleaned = np.where(finite, np.maximum(values, 0.0), 0.0)
            convolved = _fft_convolve2d(cleaned, kernel)
            convolved[~finite] = np.nan
            return convolved
        return _fft_convolve2d(np.maximum(values, 0.0), kernel)
    if values.ndim == 3:
        channels = [
            apply_ocular_psf(
                values[..., index],
                fov_rad,
                enabled=True,
                core_sigma_rad=core_sigma_rad,
                glare_soften_rad=glare_soften_rad,
                glare_fraction=glare_fraction,
            )
            for index in range(values.shape[-1])
        ]
        return np.stack(channels, axis=-1)
    raise ValueError("ocular PSF expects a 2-D image or a trailing channel axis")
