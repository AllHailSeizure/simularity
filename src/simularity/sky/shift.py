"""Finite-observer sky redshift, Liouville scaling, and CIE radiance.

``g_sky = E_obs / E_inf = (-k_μ u_obs^μ) / (-k_t)`` in asymptotically
flat Kerr–Schild / Boyer–Lindquist coordinates. Specific intensity
obeys the Liouville invariant ``I_ν / ν^3``, so a star with effective
temperature ``T_eff`` is observed as

    I_{ν,obs} = g_sky^3 B_ν(ν / g_sky, T_eff).
"""

from __future__ import annotations

import math

import numpy as np

from simularity.disc.display import (
    cie_xyz_from_spectrum,
    planck_spectral_radiance,
)

# Maximum luminous efficacy of the CIE 1931 2° observer.
KM_LM_PER_W = 683.0
# Extra-atmospheric Johnson V = 0 illuminance.
JOHNSON_V0_LUX = 2.54e-6
_CIE_WAVELENGTH_NM = np.arange(380.0, 781.0, 5.0)


def g_sky(e_obs, e_inf):
    """``g_sky = E_obs / E_inf``."""
    e_obs = np.asarray(e_obs, dtype=float)
    e_inf = np.asarray(e_inf, dtype=float)
    if np.any(~np.isfinite(e_obs)) or np.any(~np.isfinite(e_inf)) or np.any(e_inf == 0.0):
        raise ValueError("g_sky requires finite energies and nonzero E_inf")
    ratio = e_obs / e_inf
    if ratio.ndim == 0:
        return float(ratio)
    return ratio


def g_sky_from_photon(p_cov, u_obs, e_inf=None):
    """Exact finite-observer ``g_sky`` from a photon four-momentum.

    ``p_cov`` is the covariant photon momentum and ``u_obs`` is the
    observer four-velocity. ``E_obs = -k_μ u^μ``. If ``e_inf`` is
    omitted, the conserved Killing energy ``E_inf = -k_t`` is used.
    """
    p_cov = np.asarray(p_cov, dtype=float)
    u_obs = np.asarray(u_obs, dtype=float)
    e_obs = -np.sum(p_cov * u_obs, axis=-1)
    if e_inf is None:
        e_inf = -p_cov[..., 0]
    return g_sky(e_obs, e_inf)


def g_sky_static_schwarzschild(r_obs, mass: float = 1.0):
    """Static finite-``r_o`` Schwarzschild factor ``1 / sqrt(1 - 2M/r_o)``."""
    r_obs = np.asarray(r_obs, dtype=float)
    mass = float(mass)
    if np.any(r_obs <= 2.0 * mass):
        raise ValueError("static observer must sit outside the Schwarzschild horizon")
    factor = 1.0 / np.sqrt(1.0 - 2.0 * mass / r_obs)
    if factor.ndim == 0:
        return float(factor)
    return factor


def minkowski_doppler(beta, source_direction):
    """Relativistic Doppler factor for a boosted Minkowski observer.

    ``source_direction`` points from the observer toward the source.
    Motion toward the source blueshifts the incoming photon.
    """
    beta = np.asarray(beta, dtype=float)
    direction = np.asarray(source_direction, dtype=float)
    if beta.shape != (3,):
        raise ValueError("beta must have three components")
    speed2 = float(beta @ beta)
    if speed2 >= 1.0:
        raise ValueError("beta must be subluminal")
    if direction.shape[-1] != 3:
        raise ValueError("source_direction must end with three components")
    norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    unit = direction / norm
    gamma = 1.0 / math.sqrt(1.0 - speed2)
    factor = gamma * (1.0 + np.sum(unit * beta, axis=-1))
    if np.ndim(factor) == 0:
        return float(factor)
    return factor


def aberrate_direction(beta, source_direction):
    """Relativistic aberration of a source direction into the observer frame."""
    beta = np.asarray(beta, dtype=float)
    direction = np.asarray(source_direction, dtype=float)
    speed2 = float(beta @ beta)
    if speed2 >= 1.0:
        raise ValueError("beta must be subluminal")
    if speed2 == 0.0:
        norm = np.linalg.norm(direction, axis=-1, keepdims=True)
        return direction / norm
    gamma = 1.0 / math.sqrt(1.0 - speed2)
    unit = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    beta_hat = beta / math.sqrt(speed2)
    cosine = np.sum(unit * beta_hat, axis=-1, keepdims=True)
    n_par = cosine * beta_hat
    n_perp = unit - n_par
    denom = 1.0 + np.sum(unit * beta, axis=-1, keepdims=True)
    observed = (n_par + beta) / denom + n_perp / (gamma * denom)
    observed = observed / np.linalg.norm(observed, axis=-1, keepdims=True)
    return observed


def planck_nu(frequency_hz, temperature_k):
    """Planck ``B_ν(T)`` in SI units."""
    frequency = np.asarray(frequency_hz, dtype=float)
    wavelength_nm = 2.99792458e17 / frequency
    # B_ν = B_λ * λ^2 / c
    b_lambda = planck_spectral_radiance(wavelength_nm, temperature_k)
    wavelength_m = wavelength_nm * 1.0e-9
    return b_lambda * wavelength_m ** 2 / 2.99792458e8


def liouville_intensity(frequency_hz, g, temperature_k):
    """``I_{ν,obs} = g^3 B_ν(ν / g, T_eff)``."""
    g = np.asarray(g, dtype=float)
    if np.any(g <= 0.0) or np.any(~np.isfinite(g)):
        raise ValueError("g_sky must be positive and finite")
    return np.power(g, 3) * planck_nu(np.asarray(frequency_hz, dtype=float) / g, temperature_k)


def shifted_blackbody_xyz(temperature_k, g) -> np.ndarray:
    """CIE 1931 XYZ of a Liouville-shifted blackbody, with ``Y`` in cd m^-2.

    For a Planck spectrum the shifted radiance equals a blackbody at
    ``T_obs = g T_eff``. The 683 lm/W factor converts SI spectral
    radiance into photopic luminance.
    """
    temperature_k = float(temperature_k)
    g = float(g)
    if temperature_k <= 0.0 or g <= 0.0:
        return np.zeros(3, dtype=float)
    # Direct spectral integral of g^3 B_λ_shift, then scale to luminance.
    wavelength = _CIE_WAVELENGTH_NM
    # λ_obs corresponds to emitted λ_obs * g because ν_obs = g ν_emit
    # and B_λ,obs(λ) = g^5 B_λ(λ g, T) for wavelength radiance.
    emitted = planck_spectral_radiance(wavelength * g, temperature_k)
    observed = np.power(g, 5) * emitted
    xyz = cie_xyz_from_spectrum(wavelength, observed)
    return KM_LM_PER_W * xyz


def star_observed_xyz(temperature_k, g, flux, delta_omega_sr) -> np.ndarray:
    """Observed CIE XYZ radiance of a catalog star in one pixel.

    Catalog ``flux`` is the Pogson relative flux with unit at Johnson
    V = 0. The emitted Planck spectrum is scaled so the unshifted
    photopic luminance matches that catalog illuminance, then the
    Liouville-shifted spectrum is integrated to CIE XYZ.
    """
    temperature_k = float(temperature_k)
    g = float(g)
    flux = float(flux)
    delta_omega_sr = float(delta_omega_sr)
    if delta_omega_sr <= 0.0:
        raise ValueError("pixel solid angle must be positive")
    if not np.isfinite(temperature_k) or temperature_k <= 0.0:
        temperature_k = 5772.0
    if g <= 0.0:
        return np.zeros(3, dtype=float)
    wavelength = _CIE_WAVELENGTH_NM
    emitted = planck_spectral_radiance(wavelength, temperature_k)
    emitted_xyz = KM_LM_PER_W * cie_xyz_from_spectrum(wavelength, emitted)
    if emitted_xyz[1] <= 0.0:
        return np.zeros(3, dtype=float)
    target_y = JOHNSON_V0_LUX * flux / delta_omega_sr
    scale = target_y / emitted_xyz[1]
    observed = np.power(g, 5) * planck_spectral_radiance(wavelength * g, temperature_k)
    return KM_LM_PER_W * cie_xyz_from_spectrum(wavelength, observed) * scale


def scale_sky_xyz(xyz, g):
    """Apply the integrated Liouville factor ``g^4`` to linear XYZ radiance."""
    xyz = np.asarray(xyz, dtype=float)
    g = np.asarray(g, dtype=float)
    return xyz * np.power(g, 4)[..., None]


def combined_sky_radiance_xyz(background_xyz, star_xyz, g):
    """Shifted background plus star radiance, both in CIE XYZ cd m^-2."""
    background = scale_sky_xyz(background_xyz, g)
    stars = np.asarray(star_xyz, dtype=float)
    return background + stars
