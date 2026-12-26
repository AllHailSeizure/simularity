"""CIE 1931 / 1951 radiometry for finite-observer blackbody vision.

Spectral radiance is converted to CIE 1931 XYZ and to photopic and
scotopic luminance in ``cd m^-2``. Observed thin-disc spectra follow
Liouville transport

    I_{ν,obs} = g^3 B_ν(ν / g, T_eff),

which for a blackbody is identical to a Planck spectrum at
``T_obs = g T_eff``. Photopic luminance is

    L_v = 683 lm/W ∫ V(λ) B_λ(λ, T_obs) dλ.

Resolved surface radiance depends only on ``g`` and ``T_eff``.
"""

from __future__ import annotations

import math

import numpy as np

H_PLANCK = 6.62607015e-34
C_SI = 2.99792458e8
K_BOLTZMANN = 1.380649e-23
SIGMA_SB = 5.670374419e-8
PHOTOPIC_LUMINOUS_EFFICACY = 683.0
SCOTOPIC_LUMINOUS_EFFICACY = 1700.0

# CIE 1931 2° colour-matching samples, 5 nm, 380–780 nm.
CIE_WAVELENGTH_NM = np.arange(380.0, 781.0, 5.0)
CIE_X_BAR = np.array(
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
CIE_Y_BAR = np.array(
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
CIE_Z_BAR = np.array(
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
# CIE 1951 scotopic luminous efficiency V'(λ), 5 nm, 380–780 nm.
CIE_V_PRIME = np.array(
    [
        0.000589, 0.001108, 0.002209, 0.004530, 0.009290, 0.01852, 0.03484,
        0.06040, 0.09660, 0.1436, 0.1998, 0.2625, 0.3281, 0.3931, 0.4550,
        0.5130, 0.5670, 0.6200, 0.6760, 0.7340, 0.7930, 0.8510, 0.9040,
        0.9490, 0.9820, 0.9980, 0.9970, 0.9750, 0.9350, 0.8800, 0.8110,
        0.7330, 0.6500, 0.5640, 0.4810, 0.4020, 0.3288, 0.2639, 0.2076,
        0.1602, 0.1212, 0.08990, 0.06550, 0.04690, 0.03315, 0.02312, 0.01593,
        0.01088, 0.007370, 0.004970, 0.003335, 0.002235, 0.001497, 0.001005,
        0.000677, 0.000459, 0.000313, 0.000215, 0.000148, 0.000103, 0.0000715,
        0.0000501, 0.0000353, 0.0000250, 0.0000178, 0.0000127, 0.00000914,
        0.00000660, 0.00000478, 0.00000348, 0.00000255, 0.00000187, 0.00000138,
        0.00000102, 0.00000076, 0.000000567, 0.000000425, 0.000000320,
        0.000000241, 0.000000183, 0.000000139,
    ],
    dtype=float,
)

WAVELENGTH_NM = np.arange(380.0, 781.0, 1.0)
_X_BAR = np.interp(WAVELENGTH_NM, CIE_WAVELENGTH_NM, CIE_X_BAR, left=0.0, right=0.0)
_Y_BAR = np.interp(WAVELENGTH_NM, CIE_WAVELENGTH_NM, CIE_Y_BAR, left=0.0, right=0.0)
_Z_BAR = np.interp(WAVELENGTH_NM, CIE_WAVELENGTH_NM, CIE_Z_BAR, left=0.0, right=0.0)
_V_PRIME = np.interp(WAVELENGTH_NM, CIE_WAVELENGTH_NM, CIE_V_PRIME, left=0.0, right=0.0)
_WAVELENGTH_M = WAVELENGTH_NM * 1.0e-9
_PLANCK_WIEN_CUTOFF = 80.0
_PIXEL_BATCH = 4096


def photopic_luminous_efficiency(wavelength_nm):
    """CIE 1931 photopic ``V(λ)``, identical to ``ȳ(λ)``."""
    wavelength = np.asarray(wavelength_nm, dtype=float)
    return np.interp(wavelength, CIE_WAVELENGTH_NM, CIE_Y_BAR, left=0.0, right=0.0)


def scotopic_luminous_efficiency(wavelength_nm):
    """CIE 1951 scotopic ``V'(λ)``."""
    wavelength = np.asarray(wavelength_nm, dtype=float)
    return np.interp(wavelength, CIE_WAVELENGTH_NM, CIE_V_PRIME, left=0.0, right=0.0)


def planck_spectral_radiance(wavelength_nm, temperature_k):
    """Planck ``B_λ(T)`` in ``W m^-2 sr^-1 m^-1``."""
    wavelength = np.asarray(wavelength_nm, dtype=float) * 1.0e-9
    temperature = np.asarray(temperature_k, dtype=float)
    wavelength, temperature = np.broadcast_arrays(wavelength, temperature)
    radiance = np.zeros(wavelength.shape, dtype=float)
    valid = (
        (wavelength > 0.0)
        & (temperature > 0.0)
        & np.isfinite(wavelength)
        & np.isfinite(temperature)
    )
    if not np.any(valid):
        return radiance
    lam = wavelength[valid]
    temp = temperature[valid]
    exponent = (H_PLANCK * C_SI) / (lam * K_BOLTZMANN * temp)
    occupied = exponent < _PLANCK_WIEN_CUTOFF
    values = np.zeros_like(lam)
    pref = 2.0 * H_PLANCK * C_SI ** 2 / np.power(lam, 5)
    values[occupied] = pref[occupied] / np.expm1(exponent[occupied])
    radiance[valid] = values
    return radiance


def planck_spectral_radiance_frequency(frequency_hz, temperature_k):
    """Planck ``B_ν(T)`` in ``W m^-2 sr^-1 Hz^-1``."""
    frequency = np.asarray(frequency_hz, dtype=float)
    temperature = np.asarray(temperature_k, dtype=float)
    frequency, temperature = np.broadcast_arrays(frequency, temperature)
    radiance = np.zeros(frequency.shape, dtype=float)
    valid = (
        (frequency > 0.0)
        & (temperature > 0.0)
        & np.isfinite(frequency)
        & np.isfinite(temperature)
    )
    if not np.any(valid):
        return radiance
    nu = frequency[valid]
    temp = temperature[valid]
    exponent = (H_PLANCK * nu) / (K_BOLTZMANN * temp)
    occupied = exponent < _PLANCK_WIEN_CUTOFF
    values = np.zeros_like(nu)
    pref = 2.0 * H_PLANCK * np.power(nu, 3) / C_SI ** 2
    values[occupied] = pref[occupied] / np.expm1(exponent[occupied])
    radiance[valid] = values
    return radiance


def liouville_specific_intensity(g, intensity_emit):
    """Observed specific intensity ``I_{ν,obs} = g^3 I_{ν,emit}``."""
    return np.power(np.asarray(g, dtype=float), 3) * np.asarray(intensity_emit, dtype=float)


def liouville_bolometric_intensity(g, intensity_emit):
    """Observed bolometric intensity ``I_obs = g^4 I_emit``."""
    return np.power(np.asarray(g, dtype=float), 4) * np.asarray(intensity_emit, dtype=float)


def observed_blackbody_specific_intensity(frequency_hz, g, temperature_k):
    """Liouville-shifted blackbody ``I_{ν,obs} = g^3 B_ν(ν / g, T_eff)``."""
    g_arr = np.asarray(g, dtype=float)
    temperature = np.asarray(temperature_k, dtype=float)
    frequency = np.asarray(frequency_hz, dtype=float)
    emitted = planck_spectral_radiance_frequency(frequency / g_arr, temperature)
    return liouville_specific_intensity(g_arr, emitted)


def blackbody_bolometric_radiance(temperature_k):
    """Isotropic blackbody radiance ``σ T^4 / π`` in ``W m^-2 sr^-1``."""
    temperature = np.asarray(temperature_k, dtype=float)
    radiance = np.zeros(temperature.shape, dtype=float)
    valid = np.isfinite(temperature) & (temperature > 0.0)
    radiance[valid] = SIGMA_SB * np.power(temperature[valid], 4) / math.pi
    if np.asarray(temperature_k).ndim == 0:
        return float(radiance)
    return radiance


def observed_temperature(g, temperature_k):
    """``T_obs = g T_eff``."""
    return np.asarray(g, dtype=float) * np.asarray(temperature_k, dtype=float)


def _as_temperature_array(temperature_k) -> tuple[np.ndarray, bool]:
    temperature = np.asarray(temperature_k, dtype=float)
    scalar = temperature.ndim == 0
    return np.atleast_1d(temperature), scalar


def _spectrum_stack(temperature_k: np.ndarray) -> np.ndarray:
    """Planck ``B_λ`` on the 1 nm grid, shape ``temperature.shape + (n_λ,)``."""
    wavelength = _WAVELENGTH_M.reshape((1,) * temperature_k.ndim + (-1,))
    temp = temperature_k[..., np.newaxis]
    lam = np.broadcast_to(wavelength, temp.shape[:-1] + (_WAVELENGTH_M.size,))
    radiance = np.zeros(lam.shape, dtype=float)
    valid = (temp > 0.0) & np.isfinite(temp)
    if not np.any(valid):
        return radiance
    exponent = (H_PLANCK * C_SI) / (lam * K_BOLTZMANN * np.maximum(temp, 1.0e-30))
    occupied = valid & (exponent < _PLANCK_WIEN_CUTOFF)
    pref = 2.0 * H_PLANCK * C_SI ** 2 / np.power(lam, 5)
    radiance[occupied] = pref[occupied] / np.expm1(exponent[occupied])
    return radiance


def _integrate_spectrum(spectral_radiance: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weighted = spectral_radiance * weights
    return np.trapezoid(weighted, _WAVELENGTH_M, axis=-1)


def _blackbody_xyz_scotopic(temperature_k) -> tuple[np.ndarray, np.ndarray, bool]:
    """Integrate XYZ and scotopic luminance in bounded pixel batches."""
    temperature, scalar = _as_temperature_array(temperature_k)
    flat = np.asarray(temperature, dtype=float).reshape(-1)
    xyz = np.zeros((flat.size, 3), dtype=float)
    scotopic = np.zeros(flat.size, dtype=float)
    for start in range(0, flat.size, _PIXEL_BATCH):
        stop = min(start + _PIXEL_BATCH, flat.size)
        spectrum = _spectrum_stack(flat[start:stop])
        xyz[start:stop, 0] = PHOTOPIC_LUMINOUS_EFFICACY * _integrate_spectrum(spectrum, _X_BAR)
        xyz[start:stop, 1] = PHOTOPIC_LUMINOUS_EFFICACY * _integrate_spectrum(spectrum, _Y_BAR)
        xyz[start:stop, 2] = PHOTOPIC_LUMINOUS_EFFICACY * _integrate_spectrum(spectrum, _Z_BAR)
        scotopic[start:stop] = SCOTOPIC_LUMINOUS_EFFICACY * _integrate_spectrum(
            spectrum, _V_PRIME
        )
    return xyz.reshape(temperature.shape + (3,)), scotopic.reshape(temperature.shape), scalar


def blackbody_xyz(temperature_k):
    """CIE 1931 XYZ radiance of a blackbody, ``Y`` in ``cd m^-2``."""
    xyz, _, scalar = _blackbody_xyz_scotopic(temperature_k)
    if scalar:
        return xyz[0]
    return xyz


def blackbody_photopic_luminance(temperature_k):
    """Photopic luminance ``L_v = 683 ∫ V(λ) B_λ(λ, T) dλ`` in ``cd m^-2``."""
    xyz = blackbody_xyz(temperature_k)
    luminance = np.asarray(xyz, dtype=float)[..., 1]
    if np.asarray(temperature_k).ndim == 0:
        return float(luminance)
    return luminance


def blackbody_scotopic_luminance(temperature_k):
    """Scotopic luminance ``L'_v = 1700 ∫ V'(λ) B_λ(λ, T) dλ`` in ``cd m^-2``."""
    _, scotopic, scalar = _blackbody_xyz_scotopic(temperature_k)
    if scalar:
        return float(scotopic.reshape(-1)[0])
    return scotopic


def blackbody_xyz_and_scotopic(temperature_k):
    """Return CIE XYZ and scotopic luminance from one batched integration."""
    xyz, scotopic, scalar = _blackbody_xyz_scotopic(temperature_k)
    if scalar:
        return xyz[0], float(scotopic.reshape(-1)[0])
    return xyz, scotopic


def observed_blackbody_xyz(g, temperature_k):
    """Observed CIE XYZ of a redshifted blackbody at finite ``r_o``."""
    return blackbody_xyz(observed_temperature(g, temperature_k))


def observed_blackbody_photopic_luminance(g, temperature_k):
    """Observed photopic luminance of a redshifted blackbody."""
    return blackbody_photopic_luminance(observed_temperature(g, temperature_k))


def observed_blackbody_scotopic_luminance(g, temperature_k):
    """Observed scotopic luminance of a redshifted blackbody."""
    return blackbody_scotopic_luminance(observed_temperature(g, temperature_k))


def observed_blackbody_xyz_and_scotopic(g, temperature_k):
    """Observed XYZ and scotopic luminance from one batched integration."""
    return blackbody_xyz_and_scotopic(observed_temperature(g, temperature_k))


def observed_blackbody_bolometric_radiance(g, temperature_k):
    """Observed bolometric radiance ``g^4 σ T_eff^4 / π``."""
    emit = blackbody_bolometric_radiance(temperature_k)
    observed = liouville_bolometric_intensity(g, emit)
    if np.asarray(g).ndim == 0 and np.asarray(temperature_k).ndim == 0:
        return float(observed)
    return observed


def xyz_from_spectral_radiance(wavelength_nm, spectral_radiance) -> np.ndarray:
    """Integrate a spectral radiance against the CIE 1931 2° observer."""
    wavelength = np.asarray(wavelength_nm, dtype=float)
    radiance = np.asarray(spectral_radiance, dtype=float)
    if wavelength.shape != radiance.shape:
        raise ValueError("wavelength and radiance must share one shape")
    x_bar = np.interp(wavelength, CIE_WAVELENGTH_NM, CIE_X_BAR, left=0.0, right=0.0)
    y_bar = np.interp(wavelength, CIE_WAVELENGTH_NM, CIE_Y_BAR, left=0.0, right=0.0)
    z_bar = np.interp(wavelength, CIE_WAVELENGTH_NM, CIE_Z_BAR, left=0.0, right=0.0)
    wavelength_m = wavelength * 1.0e-9
    return PHOTOPIC_LUMINOUS_EFFICACY * np.array(
        [
            float(np.trapezoid(radiance * x_bar, wavelength_m)),
            float(np.trapezoid(radiance * y_bar, wavelength_m)),
            float(np.trapezoid(radiance * z_bar, wavelength_m)),
        ],
        dtype=float,
    )


def liouville_blackbody_wavelength_radiance(wavelength_nm, g: float, temperature_k: float):
    """Observed ``I_λ`` from ``I_{ν,obs} = g^3 B_ν(ν / g, T_eff)``."""
    wavelength_m = np.asarray(wavelength_nm, dtype=float) * 1.0e-9
    frequency = C_SI / wavelength_m
    intensity_nu = observed_blackbody_specific_intensity(frequency, g, temperature_k)
    return intensity_nu * C_SI / np.square(wavelength_m)
