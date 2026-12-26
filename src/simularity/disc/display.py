"""Downstream spectral-to-visual display of validated thin-disc arrays.

This module never traces rays and never alters transport. It consumes
Disc hit maps, bolometric intensities and Fe Kα band contributions
and returns false-colour diagnostics, energy-band composites and a
physically shifted Planck RGB image.

Visible-light colour uses the observer temperature

    T_obs = g T_emit(r),

a CIE 1931 XYZ integral of the Planck spectrum, and the IEC 61966-2-1
sRGB transform. The default temperature scale is the physical
``(M_solar, mdot_eddington)`` pair. An explicit ``t_max`` remains
available as an override when a caller wants a chosen peak
temperature.

Brightness is an explicit display quantity. The default mode is
visible-light CIE ``Y`` of the shifted Planck spectrum, scaled by the
same angular and Liouville factors, before exposure and tone mapping.
The bolometric mode instead paints bolometric intensity with Planck
chromaticity: CIE XYZ is reduced to chromaticity and the pixel
luminance is the observed bolometric intensity ``g^4 I_emit``.
Automatic and manual HDR exposure act on that linear luminance after
the colour transform.

Physical ``(M_solar, mdot_eddington)`` scaling evaluates the geometric
Page–Thorne profile at unit accretion. The physical rate is carried
only by ``mdot_eddington``. Explicit ``t_max`` scaling still uses the
geometric ``mdot`` that produced the dimensionless profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar

from simularity.disc.disc import ThinDisc
from simularity.disc.flux import effective_temperature
from simularity.disc.observables import (
    FE_KA_REST_KEV,
    DiscHitMap,
    continuum_bolometric_intensity,
    energy_band_map,
)

# SI constants used only by the optional physical (M, Ṁ) temperature scale.
_G_SI = 6.67430e-11
_C_SI = 2.99792458e8
_SIGMA_SB = 5.670374419e-8
_M_SUN = 1.98847e30
_H_PLANCK = 6.62607015e-34
_K_BOLTZMANN = 1.380649e-23
_WIEN_NM_K = 2.897771955e6

# CIE 1931 2° colour-matching samples, 5 nm, 380–780 nm.
# Values follow the CIE tabulated observer; they are sufficient for
# blackbody chromaticity and the sRGB tests in this package.
_CIE_WAVELENGTH_NM = np.arange(380.0, 781.0, 5.0)
_CIE_X = np.array(
    [
        0.001368, 0.002236, 0.004243, 0.007650, 0.014310, 0.023190, 0.043510,
        0.077630, 0.134380, 0.214770, 0.283900, 0.328500, 0.348280, 0.348060,
        0.336200, 0.318700, 0.290800, 0.251100, 0.195360, 0.142100, 0.095640,
        0.057950, 0.032010, 0.014700, 0.004900, 0.002400, 0.009300, 0.029100,
        0.063270, 0.109600, 0.165500, 0.225750, 0.290400, 0.359700, 0.433450,
        0.512050, 0.594500, 0.678400, 0.762100, 0.842500, 0.916300, 0.978600,
        1.026300, 1.056700, 1.062200, 1.045600, 1.002600, 0.938400, 0.854450,
        0.751400, 0.642400, 0.541900, 0.447900, 0.360800, 0.283500, 0.218700,
        0.164900, 0.121200, 0.087400, 0.063600, 0.046770, 0.032900, 0.022700,
        0.015840, 0.011359, 0.008111, 0.005790, 0.004109, 0.002899, 0.002049,
        0.001440, 0.001000, 0.000690, 0.000476, 0.000332, 0.000235, 0.000166,
        0.000117, 0.000083, 0.000059, 0.000042,
    ],
    dtype=float,
)
_CIE_Y = np.array(
    [
        0.000039, 0.000064, 0.000120, 0.000217, 0.000396, 0.000640, 0.001210,
        0.002180, 0.004000, 0.007300, 0.011600, 0.016840, 0.023000, 0.029800,
        0.038000, 0.048000, 0.060000, 0.073900, 0.090980, 0.112600, 0.139020,
        0.169300, 0.208020, 0.258600, 0.323000, 0.407300, 0.503000, 0.608200,
        0.710000, 0.793200, 0.862000, 0.914850, 0.954000, 0.980300, 0.994950,
        1.000000, 0.995000, 0.978600, 0.952000, 0.915400, 0.870000, 0.816300,
        0.757000, 0.694900, 0.631000, 0.566800, 0.503000, 0.441200, 0.381000,
        0.321000, 0.265000, 0.217000, 0.175000, 0.138200, 0.107000, 0.081600,
        0.061000, 0.044580, 0.032000, 0.023200, 0.017000, 0.011920, 0.008210,
        0.005723, 0.004102, 0.002929, 0.002091, 0.001484, 0.001047, 0.000740,
        0.000520, 0.000361, 0.000249, 0.000172, 0.000120, 0.000085, 0.000060,
        0.000042, 0.000030, 0.000021, 0.000015,
    ],
    dtype=float,
)
_CIE_Z = np.array(
    [
        0.006450, 0.010550, 0.020050, 0.036210, 0.067850, 0.110200, 0.207400,
        0.371300, 0.645600, 1.039050, 1.385600, 1.622960, 1.747060, 1.782600,
        1.772110, 1.744100, 1.669200, 1.528100, 1.287640, 1.041900, 0.812950,
        0.616200, 0.465180, 0.353300, 0.272000, 0.212300, 0.158200, 0.111700,
        0.078250, 0.057250, 0.042160, 0.029840, 0.020300, 0.013400, 0.008750,
        0.005750, 0.003900, 0.002750, 0.002100, 0.001800, 0.001650, 0.001400,
        0.001100, 0.001000, 0.000800, 0.000600, 0.000340, 0.000240, 0.000190,
        0.000100, 0.000050, 0.000030, 0.000020, 0.000010, 0.000000, 0.000000,
        0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        0.000000, 0.000000, 0.000000, 0.000000,
    ],
    dtype=float,
)

# IEC 61966-2-1 linear sRGB from CIE XYZ (D65).
_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=float,
)
_D65_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=float)

# Display fiducial: peak disc temperature sits in the visible blackbody range.
FIDUCIAL_T_MAX_K = 6500.0
FIDUCIAL_M_SOLAR = 10.0
FIDUCIAL_MDOT_EDDINGTON = 0.1
BRIGHTNESS_BOLOMETRIC = "bolometric"
BRIGHTNESS_VISIBLE = "visible"
_BRIGHTNESS_LABELS = {
    BRIGHTNESS_BOLOMETRIC: "bolometric_intensity_planck_chromaticity",
    BRIGHTNESS_VISIBLE: "visible_cie_y_planck_chromaticity",
}

_ORDER_COLOURS = (
    (242, 196, 68),
    (64, 196, 196),
    (196, 92, 196),
    (220, 96, 72),
)


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("display parameters must be finite")


def _require_positive(name: str, value: float) -> float:
    _finite(value)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _as_image(array, name: str) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional image")
    return values


def _hit_mask(hit_map: DiscHitMap) -> np.ndarray:
    hit = np.asarray(hit_map.hit, dtype=bool)
    finite = (
        np.isfinite(hit_map.r)
        & np.isfinite(hit_map.g)
        & np.isfinite(hit_map.mu_em)
        & (hit_map.g > 0.0)
        & (hit_map.r > 0.0)
    )
    return hit & finite


def _display_hit_map(hit_map: DiscHitMap) -> DiscHitMap:
    """Drop non-finite hits so downstream observables never see NaN radii."""
    mask = _hit_mask(hit_map)
    if np.array_equal(mask, hit_map.hit):
        return hit_map
    return DiscHitMap(
        mask,
        hit_map.r,
        hit_map.phi,
        hit_map.g,
        hit_map.mu_em,
        hit_map.order,
        hit_map.x,
        hit_map.y,
        hit_map.delta_omega,
        hit_map.fov,
        hit_map.g_inf,
        hit_map.camera_radius,
        hit_map.status,
        hit_map.geometric_mass,
    )


def cie_xyz_from_spectrum(wavelength_nm, spectral_radiance) -> np.ndarray:
    """Integrate a spectral radiance against the CIE 1931 2° observer.

    ``wavelength_nm`` is in nanometres. ``spectral_radiance`` is the SI
    density per metre, matching ``planck_spectral_radiance``. The
    trapezoidal measure is converted to metres so absolute XYZ, including
    CIE ``Y``, is dimensionally consistent.
    """
    wavelength = np.asarray(wavelength_nm, dtype=float)
    radiance = np.asarray(spectral_radiance, dtype=float)
    if wavelength.shape != radiance.shape:
        raise ValueError("wavelength and radiance must share one shape")
    x_bar = np.interp(wavelength, _CIE_WAVELENGTH_NM, _CIE_X, left=0.0, right=0.0)
    y_bar = np.interp(wavelength, _CIE_WAVELENGTH_NM, _CIE_Y, left=0.0, right=0.0)
    z_bar = np.interp(wavelength, _CIE_WAVELENGTH_NM, _CIE_Z, left=0.0, right=0.0)
    wavelength_m = wavelength * 1.0e-9
    trap = np.trapezoid
    return np.array(
        [
            float(trap(radiance * x_bar, wavelength_m)),
            float(trap(radiance * y_bar, wavelength_m)),
            float(trap(radiance * z_bar, wavelength_m)),
        ],
        dtype=float,
    )


def planck_spectral_radiance(wavelength_nm, temperature_k):
    """Planck ``B_λ(T)`` in SI units, wavelength in nanometres."""
    wavelength = np.asarray(wavelength_nm, dtype=float) * 1.0e-9
    temperature = np.asarray(temperature_k, dtype=float)
    wavelength, temperature = np.broadcast_arrays(wavelength, temperature)
    radiance = np.zeros(wavelength.shape, dtype=float)
    valid = (wavelength > 0.0) & (temperature > 0.0) & np.isfinite(wavelength) & np.isfinite(temperature)
    if not np.any(valid):
        return radiance
    lam = wavelength[valid]
    temp = temperature[valid]
    exponent = (_H_PLANCK * _C_SI) / (lam * _K_BOLTZMANN * temp)
    # Wien cutoff: exp(80) already overflows the later colour integrals' scale.
    occupied = exponent < 80.0
    values = np.zeros_like(lam)
    pref = 2.0 * _H_PLANCK * _C_SI ** 2 / np.power(lam, 5)
    values[occupied] = pref[occupied] / np.expm1(exponent[occupied])
    radiance[valid] = values
    return radiance


def blackbody_xyz_unnormalised(temperature_k: float) -> np.ndarray:
    """CIE XYZ of a Planck blackbody, retaining the physical ``Y`` scale."""
    _finite(temperature_k)
    if temperature_k <= 0.0:
        return np.zeros(3, dtype=float)
    radiance = planck_spectral_radiance(_CIE_WAVELENGTH_NM, temperature_k)
    return cie_xyz_from_spectrum(_CIE_WAVELENGTH_NM, radiance)


def blackbody_xyz(temperature_k: float) -> np.ndarray:
    """CIE XYZ of a Planck blackbody at ``temperature_k`` kelvin, with ``Y = 1``."""
    xyz = blackbody_xyz_unnormalised(temperature_k)
    if xyz[1] > 0.0:
        xyz = xyz / xyz[1]
    return xyz


def blackbody_cie_y(temperature_k: float) -> float:
    """CIE 1931 ``Y`` of the Planck spectrum at ``temperature_k`` kelvin."""
    return float(blackbody_xyz_unnormalised(temperature_k)[1])


def blackbody_bolometric_exitance(temperature_k: float) -> float:
    """Hemispheric blackbody exitance ``σ T^4`` in W/m²."""
    _finite(temperature_k)
    if temperature_k <= 0.0:
        return 0.0
    return _SIGMA_SB * float(temperature_k) ** 4


def visible_luminance(temperature_k, bolometric_intensity):
    """CIE ``Y`` of the shifted Planck spectrum with bolometric angular weighting.

    The observed spectrum is a blackbody at ``T_obs`` whose bolometric
    intensity is ``bolometric_intensity``. CIE ``Y`` therefore scales as
    ``I_bolo * Y_bb(T_obs) / (σ T_obs^4 / π)``.
    """
    temperature = np.asarray(temperature_k, dtype=float)
    intensity = np.asarray(bolometric_intensity, dtype=float)
    temperature, intensity = np.broadcast_arrays(temperature, intensity)
    luminance = np.zeros(temperature.shape, dtype=float)
    valid = (
        np.isfinite(temperature)
        & np.isfinite(intensity)
        & (temperature > 0.0)
        & (intensity > 0.0)
    )
    if not np.any(valid):
        return luminance if luminance.shape else float(luminance)
    cie_y = np.array([blackbody_cie_y(float(temp)) for temp in temperature[valid]], dtype=float)
    blackbody_intensity = blackbody_bolometric_exitance(1.0) * np.power(temperature[valid], 4) / math.pi
    luminance[valid] = intensity[valid] * cie_y / blackbody_intensity
    if np.asarray(temperature_k).ndim == 0 and np.asarray(bolometric_intensity).ndim == 0:
        return float(luminance)
    return luminance


def blackbody_chromaticity(temperature_k: float) -> tuple[float, float]:
    """CIE ``(x, y)`` chromaticity of a Planck blackbody."""
    xyz = blackbody_xyz(temperature_k)
    total = float(np.sum(xyz))
    if total <= 0.0:
        return 0.0, 0.0
    return float(xyz[0] / total), float(xyz[1] / total)


def xyz_to_linear_srgb(xyz) -> np.ndarray:
    """Convert CIE XYZ to linear sRGB. Values may lie outside ``[0, 1]``."""
    values = np.asarray(xyz, dtype=float)
    if values.shape[-1] != 3:
        raise ValueError("XYZ values must have a trailing length-3 axis")
    return values @ _XYZ_TO_RGB.T


def linear_srgb_to_srgb(linear) -> np.ndarray:
    """Apply the IEC 61966-2-1 sRGB transfer function."""
    rgb = np.asarray(linear, dtype=float)
    out = np.empty_like(rgb, dtype=float)
    low = rgb <= 0.0031308
    out[low] = 12.92 * rgb[low]
    high = ~low
    out[high] = 1.055 * np.power(np.maximum(rgb[high], 0.0), 1.0 / 2.4) - 0.055
    return out


def xyz_to_srgb(xyz, *, clip: bool = True) -> np.ndarray:
    """CIE XYZ to display sRGB in ``[0, 1]`` when ``clip`` is true."""
    linear = xyz_to_linear_srgb(xyz)
    if clip:
        linear = np.clip(linear, 0.0, None)
    encoded = linear_srgb_to_srgb(np.clip(linear, 0.0, 1.0) if clip else linear)
    if clip:
        encoded = np.clip(encoded, 0.0, 1.0)
    return encoded


def d65_white_srgb() -> np.ndarray:
    """sRGB of the D65 white point, used as a colour-pipeline fixture."""
    return xyz_to_srgb(_D65_XYZ)


def peak_dimensionless_temperature(disc: ThinDisc, *, mdot: float = 1.0, samples: int = 256) -> float:
    """Maximum dimensionless ``T_emit ~ F^{1/4}`` on the radiating disc.

    A logarithmic grid keeps samples dense near ``r_ISCO`` even when
    ``r_out`` is large. The sampled maximum is then refined with a
    bounded scalar search on the neighbouring interval.
    """
    _require_positive("mdot", mdot)
    if samples < 8:
        raise ValueError("temperature peak search requires at least 8 samples")
    outer = float(disc.r_out)
    inner = min(disc.r_isco * (1.0 + 1.0e-6), outer)
    if not outer > inner:
        temperature = float(effective_temperature(disc.M, disc.a_star, outer, mdot=mdot))
        if temperature <= 0.0:
            raise ValueError("disc has no positive emission temperature")
        return temperature
    radii = np.geomspace(inner, outer, samples)
    temperature = np.asarray(effective_temperature(disc.M, disc.a_star, radii, mdot=mdot), dtype=float)
    index = int(np.argmax(temperature))
    peak = float(temperature[index])
    left = float(radii[max(index - 1, 0)])
    right = float(radii[min(index + 1, samples - 1)])
    if right > left:
        def _negative_temperature(radius: float) -> float:
            return -float(effective_temperature(disc.M, disc.a_star, float(radius), mdot=mdot))

        refined = minimize_scalar(
            _negative_temperature,
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1.0e-12},
        )
        candidate = -float(refined.fun)
        if math.isfinite(candidate):
            peak = max(peak, candidate)
    if peak <= 0.0:
        raise ValueError("disc has no positive emission temperature")
    return peak


def temperature_scale_from_tmax(
    disc: ThinDisc,
    t_max: float,
    *,
    mdot: float = 1.0,
) -> float:
    """Scale that maps the peak dimensionless temperature onto ``t_max``."""
    _require_positive("T_max", t_max)
    return float(t_max) / peak_dimensionless_temperature(disc, mdot=mdot)


def eddington_mdot(M_solar: float, *, efficiency: float = 0.1) -> float:
    """Eddington rest-mass accretion rate in kg/s for efficiency ``η``."""
    _require_positive("M_solar", M_solar)
    _require_positive("efficiency", efficiency)
    luminosity = 1.26e31 * float(M_solar)  # 1.26e38 erg/s = 1.26e31 W per solar mass
    return luminosity / (efficiency * _C_SI ** 2)


def unit_mass_flux(flux_geom, geometric_mass: float):
    """Rescale Page–Thorne flux from geometric mass ``M`` onto ``M = 1``.

    At corresponding radii ``r / M``, the dimensionless flux scales as
    ``1 / M^2``. The SI conversion below assumes that unit-mass input.
    """
    _require_positive("geometric mass", geometric_mass)
    return np.asarray(flux_geom, dtype=float) * (float(geometric_mass) ** 2)


def physical_flux_si(flux_geom, M_solar: float, mdot_kg_s: float):
    """Convert geometric Page–Thorne flux to W/m².

    Geometric flux is evaluated at ``M = 1`` with a dimensionless radius.
    The SI conversion is ``F = F_geom (c^6 / G^2) Ṁ / M^2``.
    """
    _require_positive("M_solar", M_solar)
    _require_positive("mdot", mdot_kg_s)
    mass = float(M_solar) * _M_SUN
    scale = (_C_SI ** 6 / _G_SI ** 2) * float(mdot_kg_s) / (mass * mass)
    return np.asarray(flux_geom, dtype=float) * scale


def physical_temperature_k(flux_geom, M_solar: float, mdot_kg_s: float):
    """Stefan–Boltzmann temperature of a geometric flux sample."""
    flux = np.maximum(physical_flux_si(flux_geom, M_solar, mdot_kg_s), 0.0)
    return np.power(flux / _SIGMA_SB, 0.25)


def temperature_scale_from_mass_accretion(
    disc: ThinDisc,
    M_solar: float,
    mdot_eddington: float,
    *,
    mdot: float = 1.0,
    efficiency: float = 0.1,
) -> float:
    """Physical kelvin scale implied by ``(M, Ṁ)`` at the geometric peak.

    The geometric profile is evaluated at unit accretion. ``mdot`` is
    accepted for call compatibility and ignored so the physical rate is
    carried only by ``mdot_eddington``.
    """
    _require_positive("M_solar", M_solar)
    _require_positive("mdot_eddington", mdot_eddington)
    _require_positive("mdot", mdot)
    peak = peak_dimensionless_temperature(disc, mdot=1.0)
    # ``physical_temperature_k`` expects flux evaluated at geometric ``M = 1``.
    flux_peak = float(unit_mass_flux(peak ** 4, disc.M))
    t_peak = float(physical_temperature_k(flux_peak, M_solar, mdot_eddington * eddington_mdot(M_solar, efficiency=efficiency)))
    return t_peak / peak


def resolve_temperature_scale(
    disc: ThinDisc,
    *,
    t_max: float | None = None,
    M_solar: float | None = None,
    mdot_eddington: float | None = None,
    mdot: float = 1.0,
) -> dict:
    """Return the kelvin scale and the knobs that produced it.

    ``t_max`` is an explicit override. When it is omitted,
    ``(M_solar, mdot_eddington)`` set a physical peak temperature.
    Passing both a peak temperature and a physical mass/accretion pair
    is rejected, as is an incomplete physical pair. Non-positive values
    are rejected. Physical mode evaluates the geometric profile at unit
    accretion, so the reported peak is invariant under a change of
    geometric ``mdot``.
    """
    _require_positive("mdot", mdot)
    physical_requested = M_solar is not None or mdot_eddington is not None
    if t_max is not None and physical_requested:
        raise ValueError(
            "temperature scaling accepts either T_max or (M_solar, mdot_eddington), not both"
        )
    if t_max is not None:
        scale = temperature_scale_from_tmax(disc, t_max, mdot=mdot)
        return {
            "mode": "t_max",
            "t_max": float(t_max),
            "M_solar": None,
            "mdot_eddington": None,
            "mdot": float(mdot),
            "scale": scale,
            "peak_dimensionless": peak_dimensionless_temperature(disc, mdot=mdot),
        }
    if M_solar is None or mdot_eddington is None:
        raise ValueError("temperature scaling requires T_max or both M and M_dot")
    scale = temperature_scale_from_mass_accretion(
        disc, M_solar, mdot_eddington, mdot=1.0
    )
    peak = peak_dimensionless_temperature(disc, mdot=1.0)
    return {
        "mode": "mass_accretion",
        "t_max": scale * peak,
        "M_solar": float(M_solar),
        "mdot_eddington": float(mdot_eddington),
        "mdot": 1.0,
        "scale": scale,
        "peak_dimensionless": peak,
    }


def profile_mdot_for_scaling(scaling: dict, mdot: float = 1.0) -> float:
    """Geometric accretion used to evaluate the temperature and intensity maps."""
    if scaling.get("mode") == "mass_accretion":
        return 1.0
    return float(mdot)


def observed_temperature_map(
    hit_map: DiscHitMap,
    disc: ThinDisc,
    *,
    temperature_scale: float,
    mdot: float = 1.0,
) -> np.ndarray:
    """``T_obs = g T_emit(r)`` on hits; zero elsewhere."""
    _require_positive("temperature_scale", temperature_scale)
    _require_positive("mdot", mdot)
    temperature = np.zeros(hit_map.shape, dtype=float)
    mask = _hit_mask(hit_map)
    if not np.any(mask):
        return temperature
    emit = temperature_scale * np.asarray(
        effective_temperature(disc.M, disc.a_star, hit_map.r[mask], mdot=mdot),
        dtype=float,
    )
    temperature[mask] = hit_map.g[mask] * emit
    temperature[~np.isfinite(temperature)] = 0.0
    temperature[temperature < 0.0] = 0.0
    return temperature


def _blackbody_linear_rgb(temperature_k: float) -> np.ndarray:
    xyz = blackbody_xyz(temperature_k)
    linear = xyz_to_linear_srgb(xyz)
    # Keep chromaticity; negative lobes are clipped before luminance scaling.
    linear = np.clip(linear, 0.0, None)
    luma = float(np.dot(linear, np.array([0.2126, 0.7152, 0.0722])))
    if luma <= 0.0:
        return np.zeros(3, dtype=float)
    return linear / luma


def hdr_exposure_scale(
    luminance,
    mask,
    *,
    exposure: float | None = None,
    auto: bool = True,
    percentile: float = 99.0,
    target: float = 0.8,
) -> float:
    """Return the linear exposure that maps HDR luminance onto the display."""
    values = np.asarray(luminance, dtype=float)
    hit = np.asarray(mask, dtype=bool)
    if exposure is not None:
        _finite(exposure)
        if exposure < 0.0:
            raise ValueError("exposure must be non-negative")
        return float(exposure)
    if not auto:
        return 1.0
    _finite(percentile, target)
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must lie in (0, 100]")
    if target <= 0.0:
        raise ValueError("exposure target must be positive")
    sample = values[hit & np.isfinite(values) & (values > 0.0)]
    if sample.size == 0:
        return 1.0
    pivot = float(np.percentile(sample, percentile))
    if pivot <= 0.0:
        return 1.0
    return float(target) / pivot


def reinhard_luminance(luminance) -> np.ndarray:
    """Simple Reinhard tone curve ``Y / (1 + Y)``."""
    values = np.maximum(np.asarray(luminance, dtype=float), 0.0)
    return values / (1.0 + values)


@dataclass(frozen=True)
class DisplayFrame:
    """One display product: 8-bit RGB plus the linear fields that made it."""

    rgb: np.ndarray
    luminance: np.ndarray
    exposure: float
    metadata: dict


def _default_physical_scale(
    t_max: float | None,
    M_solar: float | None,
    mdot_eddington: float | None,
) -> tuple[float | None, float | None, float | None]:
    """Fill the physical display default when no scale was requested."""
    if t_max is None and M_solar is None and mdot_eddington is None:
        return None, FIDUCIAL_M_SOLAR, FIDUCIAL_MDOT_EDDINGTON
    return t_max, M_solar, mdot_eddington


def blackbody_rgb(
    hit_map: DiscHitMap,
    disc: ThinDisc,
    *,
    t_max: float | None = None,
    M_solar: float | None = None,
    mdot_eddington: float | None = None,
    mdot: float = 1.0,
    angular_law: str = "isotropic",
    exposure: float | None = None,
    auto_exposure: bool = True,
    percentile: float = 99.0,
    brightness: str = BRIGHTNESS_VISIBLE,
) -> DisplayFrame:
    """Planck RGB from ``T_obs = g T_emit`` with an explicit brightness mode.

    The default scale is physical ``(M_solar, mdot_eddington) =
    (10, 0.1)`` and the default brightness is visible-light CIE ``Y``.
    Pass ``t_max`` to override the peak temperature, or
    ``brightness="bolometric"`` to paint bolometric intensity with
    Planck chromaticity. ``brightness="visible"`` paints CIE ``Y`` of
    the shifted spectrum, including the same angular and Liouville
    weights. Combining ``t_max`` with a physical mass or accretion
    rate, or supplying only one of ``M_solar`` and ``mdot_eddington``,
    raises ``ValueError``.
    """
    if brightness not in _BRIGHTNESS_LABELS:
        raise ValueError("brightness must be 'bolometric' or 'visible'")
    t_max, M_solar, mdot_eddington = _default_physical_scale(
        t_max, M_solar, mdot_eddington
    )
    hit_map = _display_hit_map(hit_map)
    scaling = resolve_temperature_scale(
        disc,
        t_max=t_max,
        M_solar=M_solar,
        mdot_eddington=mdot_eddington,
        mdot=mdot,
    )
    profile_mdot = profile_mdot_for_scaling(scaling, mdot)
    temperature = observed_temperature_map(
        hit_map, disc, temperature_scale=scaling["scale"], mdot=profile_mdot
    )
    intensity = continuum_bolometric_intensity(
        hit_map, disc, mdot=profile_mdot, angular_law=angular_law
    )
    mask = _hit_mask(hit_map) & (temperature > 0.0) & np.isfinite(intensity) & (intensity > 0.0)
    linear = np.zeros(hit_map.shape + (3,), dtype=float)
    luminance = np.zeros(hit_map.shape, dtype=float)
    if np.any(mask):
        if brightness == BRIGHTNESS_VISIBLE:
            # Geometric intensity follows the dimensionless profile, with
            # T_emit = F^{1/4} and I_geom = F / π. The kelvin scale maps
            # that profile onto the displayed temperature, and SI blackbody
            # radiance is σ T^4 / π, so the matching intensity is
            # σ * scale^4 * I_geom.
            physical_intensity = (
                intensity
                * (float(scaling["scale"]) ** 4)
                * _SIGMA_SB
            )
            luminance[mask] = visible_luminance(temperature[mask], physical_intensity[mask])
        else:
            luminance[mask] = intensity[mask]
        pivot = hdr_exposure_scale(
            luminance,
            mask,
            exposure=None,
            auto=True,
            percentile=percentile,
        )
        if exposure is None:
            scale = pivot if auto_exposure else 1.0
        else:
            _finite(exposure)
            if exposure < 0.0:
                raise ValueError("exposure must be non-negative")
            # Manual exposure is a multiplier on the automatic pivot so
            # physical intensities of order 10^{-6} still reach the display.
            scale = pivot * float(exposure)
        exposed = reinhard_luminance(luminance * scale)
        for j, i in np.ndindex(hit_map.shape):
            if not mask[j, i]:
                continue
            chroma = _blackbody_linear_rgb(float(temperature[j, i]))
            linear[j, i] = chroma * exposed[j, i]
    else:
        scale = 1.0 if exposure is None else float(exposure)
    encoded = linear_srgb_to_srgb(np.clip(linear, 0.0, 1.0))
    rgb = np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)
    metadata = {
        "scaling": scaling,
        "exposure": scale,
        "auto_exposure": bool(auto_exposure and exposure is None),
        "t_obs_min": float(np.min(temperature[mask])) if np.any(mask) else 0.0,
        "t_obs_max": float(np.max(temperature[mask])) if np.any(mask) else 0.0,
        "n_hit": int(np.count_nonzero(mask)),
        "brightness_mode": brightness,
        "brightness": _BRIGHTNESS_LABELS[brightness],
    }
    return DisplayFrame(rgb, luminance, float(scale), metadata)


def _normalise_field(values, mask, *, log: bool, vmin, vmax) -> tuple[np.ndarray, float, float]:
    field = np.array(values, dtype=float, copy=True)
    field[~mask] = np.nan
    sample = field[mask]
    if sample.size == 0:
        return np.zeros(field.shape, dtype=float), 0.0, 1.0
    if log:
        positive = sample[sample > 0.0]
        if positive.size == 0:
            return np.zeros(field.shape, dtype=float), 0.0, 1.0
        lo = float(np.min(positive) if vmin is None else vmin)
        hi = float(np.max(positive) if vmax is None else vmax)
        if lo <= 0.0:
            lo = float(np.min(positive))
        stretched = np.zeros(field.shape, dtype=float)
        valid = mask & np.isfinite(field) & (field > 0.0)
        if hi > lo:
            stretched[valid] = (np.log10(field[valid]) - math.log10(lo)) / (
                math.log10(hi) - math.log10(lo)
            )
        else:
            stretched[valid] = 0.5
        return np.clip(stretched, 0.0, 1.0), lo, hi
    lo = float(np.min(sample) if vmin is None else vmin)
    hi = float(np.max(sample) if vmax is None else vmax)
    stretched = np.zeros(field.shape, dtype=float)
    if hi > lo:
        stretched[mask] = (field[mask] - lo) / (hi - lo)
    else:
        stretched[mask] = 0.5
    return np.clip(stretched, 0.0, 1.0), lo, hi


def _scalar_rgb(unit, mask) -> np.ndarray:
    """Repo heatmap: cyan–magenta ramp used by the frequency-shift diagnostics."""
    rgb = np.zeros(unit.shape + (3,), dtype=np.uint8)
    x = unit[mask]
    rgb[mask] = np.clip(
        np.rint(255.0 * np.column_stack((x, 1.0 - np.abs(2.0 * x - 1.0), 1.0 - x))),
        0,
        255,
    ).astype(np.uint8)
    return rgb


def false_color_map(
    values,
    mask=None,
    *,
    log: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
) -> DisplayFrame:
    """Scientific false-colour image of a scalar field. Non-hits stay black."""
    field = _as_image(values, "values")
    if mask is None:
        hit = np.isfinite(field)
    else:
        hit = np.asarray(mask, dtype=bool) & np.isfinite(field)
        if hit.shape != field.shape:
            raise ValueError("mask must share the image shape")
    unit, lo, hi = _normalise_field(field, hit, log=log, vmin=vmin, vmax=vmax)
    rgb = _scalar_rgb(unit, hit)
    return DisplayFrame(rgb, field, 1.0, {"vmin": lo, "vmax": hi, "log": bool(log)})


def bolometric_flux_map(hit_map: DiscHitMap, disc: ThinDisc, **kwargs) -> DisplayFrame:
    hit_map = _display_hit_map(hit_map)
    intensity = continuum_bolometric_intensity(hit_map, disc, **kwargs)
    return false_color_map(intensity, _hit_mask(hit_map), log=True)


def redshift_map(hit_map: DiscHitMap) -> DisplayFrame:
    return false_color_map(hit_map.g, _hit_mask(hit_map), log=False)


def order_map(hit_map: DiscHitMap) -> DisplayFrame:
    """Discrete colours for crossing order. Misses stay black."""
    rgb = np.zeros(hit_map.shape + (3,), dtype=np.uint8)
    mask = _hit_mask(hit_map)
    order = np.asarray(hit_map.order, dtype=int)
    for value in np.unique(order[mask]) if np.any(mask) else []:
        colour = _ORDER_COLOURS[int(value) % len(_ORDER_COLOURS)]
        rgb[mask & (order == value)] = colour
    luminance = np.where(mask, order.astype(float), 0.0)
    return DisplayFrame(rgb, luminance, 1.0, {"orders": [int(v) for v in np.unique(order[mask])] if np.any(mask) else []})


def fe_ka_band_edges(hit_map: DiscHitMap, *, rest_energy: float = FE_KA_REST_KEV) -> dict:
    """Red-wing and blue-horn energy edges from the hit-map redshift range."""
    _require_positive("rest_energy", rest_energy)
    mask = _hit_mask(hit_map)
    if not np.any(mask):
        return {
            "rest_energy": float(rest_energy),
            "red_wing": (0.5 * rest_energy, rest_energy),
            "blue_horn": (rest_energy, 1.5 * rest_energy),
            "g_min": None,
            "g_max": None,
        }
    g_min = float(np.min(hit_map.g[mask]))
    g_max = float(np.max(hit_map.g[mask]))
    # Keep both intervals strictly valid when every hit is blueshifted,
    # unshifted, or redshifted. Empty bands then render as zeros.
    red_lo = min(max(g_min * rest_energy, 1.0e-6), rest_energy * (1.0 - 1.0e-6))
    blue_hi = max(g_max * rest_energy, rest_energy * (1.0 + 1.0e-6))
    return {
        "rest_energy": float(rest_energy),
        "red_wing": (red_lo, float(rest_energy)),
        "blue_horn": (float(rest_energy), blue_hi),
        "g_min": g_min,
        "g_max": g_max,
    }


def fe_ka_band_maps(
    hit_map: DiscHitMap,
    *,
    rest_energy: float = FE_KA_REST_KEV,
    q: float = 3.0,
    angular_law: str = "isotropic",
) -> dict:
    """Line-band contribution maps for the red wing and the blue horn."""
    hit_map = _display_hit_map(hit_map)
    edges = fe_ka_band_edges(hit_map, rest_energy=rest_energy)
    red = energy_band_map(
        hit_map,
        edges["red_wing"][0],
        edges["red_wing"][1],
        kind="line",
        rest_energy=rest_energy,
        q=q,
        angular_law=angular_law,
    )
    blue = energy_band_map(
        hit_map,
        edges["blue_horn"][0],
        edges["blue_horn"][1],
        kind="line",
        rest_energy=rest_energy,
        q=q,
        angular_law=angular_law,
    )
    return {"edges": edges, "red_wing": red, "blue_horn": blue}


def fe_ka_composite_map(hit_map: DiscHitMap, **kwargs) -> DisplayFrame:
    """RGB composite: red wing in red, blue horn in blue, overlap in magenta."""
    bands = fe_ka_band_maps(hit_map, **kwargs)
    red = np.asarray(bands["red_wing"], dtype=float)
    blue = np.asarray(bands["blue_horn"], dtype=float)
    mask = _hit_mask(hit_map)
    rgb = np.zeros(hit_map.shape + (3,), dtype=np.uint8)
    if np.any(mask):
        red_scale = float(np.max(red[mask])) if np.max(red[mask]) > 0.0 else 1.0
        blue_scale = float(np.max(blue[mask])) if np.max(blue[mask]) > 0.0 else 1.0
        rgb[..., 0] = np.clip(np.rint(255.0 * np.sqrt(np.maximum(red, 0.0) / red_scale)), 0, 255)
        rgb[..., 2] = np.clip(np.rint(255.0 * np.sqrt(np.maximum(blue, 0.0) / blue_scale)), 0, 255)
        rgb[..., 1] = np.clip(np.rint(0.35 * rgb[..., 0] + 0.35 * rgb[..., 2]), 0, 255)
        rgb[~mask] = 0
    luminance = red + blue
    return DisplayFrame(rgb, luminance, 1.0, bands["edges"])


def save_png(path, rgb) -> None:
    """Write an 8-bit RGB PNG."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("PNG export requires an HxWx3 RGB array")
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)


def png_is_valid(path) -> bool:
    """Return whether ``path`` is a non-empty, readable PNG."""
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            return width > 0 and height > 0 and image.mode in {"RGB", "RGBA", "L"}
    except (OSError, ValueError):
        return False


def mosaic(tiles, *, columns: int, pad: int = 2, background=(8, 8, 12)) -> np.ndarray:
    """Lay RGB tiles into a padded mosaic."""
    if columns < 1:
        raise ValueError("mosaic columns must be positive")
    if not tiles:
        raise ValueError("mosaic requires at least one tile")
    arrays = [np.asarray(tile, dtype=np.uint8) for tile in tiles]
    height, width = arrays[0].shape[:2]
    rows = int(math.ceil(len(arrays) / columns))
    canvas = np.zeros(
        (rows * height + (rows + 1) * pad, columns * width + (columns + 1) * pad, 3),
        dtype=np.uint8,
    )
    canvas[...] = background
    for index, tile in enumerate(arrays):
        if tile.shape[:2] != (height, width):
            raise ValueError("mosaic tiles must share one shape")
        row, col = divmod(index, columns)
        y = pad + row * (height + pad)
        x = pad + col * (width + pad)
        canvas[y : y + height, x : x + width] = tile
    return canvas
