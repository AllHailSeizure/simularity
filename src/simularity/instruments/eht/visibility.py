"""Complex Fourier visibilities of a calibrated Stokes *I* image.

The radio-interferometric convention used here is

    V(u, v) = ∬ I(x, y) exp(−2π i (u x + v y)) dx dy,

with sky coordinates ``(x, y)`` in radians and baseline coordinates
``(u, v)`` in wavelengths. Equivalently, ``u`` and ``v`` may be supplied
in giga-wavelengths when the sky coordinates are left in radians and the
baseline is multiplied by ``10^9``.

Orientation
-----------
The transfer camera stores row 0 at the maximum image ``+y`` and column
index increasing with image ``+x``. On the inward camera, ``+x`` is
West and ``+y`` is North. Calibrated sky coordinates therefore reverse
the x axis (not the stored flux array), matching the EHT CSV convention
that ``u`` is the East baseline and ``v`` is the North baseline. A
position-angle rotation of the model, if applied, rotates the sky
coordinates before the Fourier sum; it does not rewrite the observed
``(u, v)`` samples.

Zero spacing recovers the total flux: ``V(0, 0) = F_tot``. Direct DFT
evaluation is used at arbitrary ``(u, v)`` so the sampler is not tied to
an FFT grid and is not a Gaussian beam blur.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.transfer.camera import CalibratedTransferImage

UAS_PER_RADIAN = 206264806247.09636
GLAMBDA = 1.0e9
_DFT_CHUNK = 64


@dataclass(frozen=True)
class ImageGrid:
    """Calibrated image samples and their sky coordinates in radians."""

    flux_jy: np.ndarray
    x_rad: np.ndarray
    y_rad: np.ndarray
    pixel_rad: float
    fov_rad: float
    x_pix: np.ndarray | None = None
    y_pix: np.ndarray | None = None

    @property
    def total_flux_jy(self) -> float:
        return float(np.sum(self.flux_jy))


def sky_coords_from_calibrated(image: CalibratedTransferImage) -> ImageGrid:
    """Build East/North sky coordinates for a far-field calibrated map.

    Pixel centres follow :func:`simularity.transfer.camera.impact_parameter_grid`:
    column index increases with camera ``+x`` and row 0 is camera ``+y``.
    For the inward camera, ``+x`` maps to West, ``+y`` to North.
    The angular scale is ``(fov_m / M_geom / size) × r_g / D``;
    the stored width is in coordinate units, not gravitational radii.
    """
    flux = np.asarray(image.jy_per_pixel, dtype=float)
    if flux.ndim != 2 or flux.shape[0] != flux.shape[1]:
        raise ValueError("visibility sampling requires a square Jy/pixel map")
    size = int(flux.shape[0])
    geometric_mass = float(image.geometric_mass)
    if not math.isfinite(geometric_mass) or geometric_mass <= 0.0:
        raise ValueError("geometric mass must be finite and positive")
    fov_m = float(image.image.fov_m) / geometric_mass
    if fov_m <= 0.0 or image.r_g_cm <= 0.0 or image.distance_cm <= 0.0:
        raise ValueError("field of view, r_g and distance must be positive")
    pixel_m = fov_m / size
    scale = image.r_g_cm / image.distance_cm
    half = 0.5 * fov_m
    edges = np.linspace(-half, half, size + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    x_rad = -centres * scale
    y_rad = centres[::-1] * scale
    return ImageGrid(
        flux_jy=flux,
        x_rad=np.asarray(x_rad, dtype=float),
        y_rad=np.asarray(y_rad, dtype=float),
        pixel_rad=pixel_m * scale,
        fov_rad=fov_m * scale,
    )


def image_grid_from_arrays(
    flux_jy: np.ndarray,
    *,
    pixel_rad: float,
    x_positive: str = "east",
    y_positive: str = "north",
) -> ImageGrid:
    """Wrap a square flux map with a uniform angular pixel scale.

    Row 0 is the maximum ``+y`` sample, matching the transfer camera.
    """
    flux = np.asarray(flux_jy, dtype=float)
    if flux.ndim != 2 or flux.shape[0] != flux.shape[1]:
        raise ValueError("flux map must be square")
    if pixel_rad <= 0.0:
        raise ValueError("pixel scale must be positive")
    if x_positive != "east" or y_positive != "north":
        raise ValueError("this sampler expects +x East and +y North")
    size = int(flux.shape[0])
    centres = (np.arange(size) - 0.5 * (size - 1)) * pixel_rad
    return ImageGrid(
        flux_jy=flux,
        x_rad=centres,
        y_rad=centres[::-1],
        pixel_rad=float(pixel_rad),
        fov_rad=float(size * pixel_rad),
    )


def rotate_sky(grid: ImageGrid, position_angle_rad: float) -> ImageGrid:
    """Rotate sky coordinates by a position angle East of North.

    The flux array is unchanged; only the coordinates that enter the
    Fourier kernel are rotated. ``position_angle_rad = 0`` leaves East
    and North coordinates unchanged.
    """
    if not math.isfinite(position_angle_rad):
        raise ValueError("position angle must be finite")
    if position_angle_rad == 0.0:
        return grid
    xx, yy = np.meshgrid(grid.x_rad, grid.y_rad)
    cosine = math.cos(position_angle_rad)
    sine = math.sin(position_angle_rad)
    return ImageGrid(
        flux_jy=grid.flux_jy,
        x_rad=grid.x_rad,
        y_rad=grid.y_rad,
        pixel_rad=grid.pixel_rad,
        fov_rad=grid.fov_rad,
        x_pix=cosine * xx + sine * yy,
        y_pix=-sine * xx + cosine * yy,
    )


def _pixel_coordinates(grid: ImageGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flux = np.asarray(grid.flux_jy, dtype=float).ravel()
    if grid.x_pix is not None and grid.y_pix is not None:
        x = np.asarray(grid.x_pix, dtype=float).ravel()
        y = np.asarray(grid.y_pix, dtype=float).ravel()
        return flux, x, y
    xx, yy = np.meshgrid(grid.x_rad, grid.y_rad)
    return flux, xx.ravel(), yy.ravel()


def sample_visibility(
    grid: ImageGrid,
    u_lambda,
    v_lambda,
) -> np.ndarray:
    """Direct DFT visibilities at arbitrary baselines in wavelengths.

    ``u_lambda`` and ``v_lambda`` may be scalars or arrays of equal shape.
    The returned array is complex128 with the same shape.
    """
    u = np.atleast_1d(np.asarray(u_lambda, dtype=float))
    v = np.atleast_1d(np.asarray(v_lambda, dtype=float))
    if u.shape != v.shape:
        raise ValueError("u and v must have the same shape")
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
        raise ValueError("baseline coordinates must be finite")
    flux, x, y = _pixel_coordinates(grid)
    samples = np.empty(u.size, dtype=np.complex128)
    u_flat = u.ravel()
    v_flat = v.ravel()
    for start in range(0, u_flat.size, _DFT_CHUNK):
        stop = min(start + _DFT_CHUNK, u_flat.size)
        phase = -2.0 * math.pi * (
            u_flat[start:stop, None] * x[None, :] + v_flat[start:stop, None] * y[None, :]
        )
        samples[start:stop] = np.exp(1j * phase) @ flux
    return samples.reshape(u.shape)


def sample_visibility_glambda(grid: ImageGrid, u_glambda, v_glambda) -> np.ndarray:
    """Direct DFT visibilities with baselines supplied in giga-wavelengths."""
    return sample_visibility(
        grid,
        np.asarray(u_glambda, dtype=float) * GLAMBDA,
        np.asarray(v_glambda, dtype=float) * GLAMBDA,
    )


def visibility_amplitudes(visibilities) -> np.ndarray:
    """Stokes *I* visibility amplitudes ``|V|`` in jansky."""
    return np.abs(np.asarray(visibilities, dtype=np.complex128))


def analytic_ring_visibility(flux_jy: float, radius_rad: float, uv_lambda) -> np.ndarray:
    """Thin-ring visibility ``F J_0(2π R |u|)``."""
    from scipy.special import j0

    uv = np.asarray(uv_lambda, dtype=float)
    return flux_jy * j0(2.0 * math.pi * radius_rad * uv)


def ring_null_baselines_lambda(radius_rad: float, n_nulls: int = 2) -> np.ndarray:
    """Baseline lengths of the first ``n_nulls`` thin-ring Bessel nulls."""
    from scipy.special import jn_zeros

    if radius_rad <= 0.0:
        raise ValueError("ring radius must be positive")
    zeros = jn_zeros(0, int(n_nulls))
    return zeros / (2.0 * math.pi * radius_rad)


def sample_separable_visibility(grid: ImageGrid, u_lambda, v_lambda, *,
                                position_angle_rad: float = 0.0,
                                batch_size: int = 256) -> np.ndarray:
    """Exact separable DFT of an axis-aligned sky grid at measured baselines.

    Rotate the baseline covector instead of resampling or rotating pixels.
    This is algebraically the same sum as the direct Fourier sampler,
    with O(batch_size * image_width) rather than O(batch_size * pixels)
    temporary storage. The grid must not already have rotated coordinates.
    """
    if grid.x_pix is not None or grid.y_pix is not None:
        raise ValueError("separable DFT requires the unrotated grid")
    if (not math.isfinite(position_angle_rad) or not isinstance(batch_size, int)
            or isinstance(batch_size, bool) or batch_size<1):
        raise ValueError("finite angle and positive integer batch size required")
    u=np.atleast_1d(np.asarray(u_lambda,float))
    v=np.atleast_1d(np.asarray(v_lambda,float))
    flux=np.asarray(grid.flux_jy,float)
    x=np.asarray(grid.x_rad,float)
    y=np.asarray(grid.y_rad,float)
    if (u.shape!=v.shape or x.ndim!=1 or y.ndim!=1 or flux.shape!=(y.size,x.size)
            or not all(np.all(np.isfinite(a)) for a in (u,v,flux,x,y))):
        raise ValueError("inconsistent or nonfinite DFT grid/baselines")
    c,s=math.cos(position_angle_rad),math.sin(position_angle_rad)
    ue=(c*u-s*v).ravel()
    ve=(s*u+c*v).ravel()
    out=np.empty(ue.size,dtype=complex)
    for start in range(0,ue.size,batch_size):
        stop=min(start+batch_size,ue.size)
        ex=np.exp(-2j*np.pi*ue[start:stop,None]*x[None,:])
        ey=np.exp(-2j*np.pi*ve[start:stop,None]*y[None,:])
        out[start:stop]=np.sum((ex@flux.T)*ey,axis=1)
    return out.reshape(u.shape)
