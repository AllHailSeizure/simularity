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
    blackbody_xyz_unnormalised,
    cie_xyz_from_spectrum,
    planck_spectral_radiance,
)

# Maximum luminous efficacy of the CIE 1931 2° observer.
KM_LM_PER_W = 683.0
# Extra-atmospheric Johnson V = 0 illuminance.
JOHNSON_V0_LUX = 2.54e-6
_CIE_WAVELENGTH_NM = np.arange(380.0, 781.0, 5.0)
_PLANCK_T_MIN_K = 800.0
_PLANCK_T_MAX_K = 60000.0
_PLANCK_T_GRID = np.geomspace(_PLANCK_T_MIN_K, _PLANCK_T_MAX_K, 4096)
_PLANCK_CHROMA = None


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


def shifted_blackbody_xyz(temperature_k, g, *, backend: str | None = None) -> np.ndarray:
    """CIE 1931 XYZ of a Liouville-shifted blackbody, with ``Y`` in cd m^-2.

    For a Planck spectrum the shifted radiance equals a blackbody at
    ``T_obs = g T_eff``. The 683 lm/W factor converts SI spectral
    radiance into photopic luminance.
    """
    temperature_k = float(temperature_k)
    g = float(g)
    if temperature_k <= 0.0 or g <= 0.0:
        return np.zeros(3, dtype=float)
    from simularity.sky.backend import BACKEND_CPP, require_backend

    if require_backend(backend) == BACKEND_CPP:
        from simularity.ks.backend import native_module

        return np.asarray(native_module().shifted_blackbody_xyz(temperature_k, g), dtype=float)
    # Direct spectral integral of g^3 B_λ_shift, then scale to luminance.
    wavelength = _CIE_WAVELENGTH_NM
    # λ_obs corresponds to emitted λ_obs * g because ν_obs = g ν_emit
    # and B_λ,obs(λ) = g^5 B_λ(λ g, T) for wavelength radiance.
    emitted = planck_spectral_radiance(wavelength * g, temperature_k)
    observed = np.power(g, 5) * emitted
    xyz = cie_xyz_from_spectrum(wavelength, observed)
    return KM_LM_PER_W * xyz


def star_observed_xyz(temperature_k, g, flux, delta_omega_sr, *, backend: str | None = None) -> np.ndarray:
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
    from simularity.sky.backend import BACKEND_CPP, require_backend

    if require_backend(backend) == BACKEND_CPP:
        from simularity.ks.backend import native_module

        return np.asarray(
            native_module().star_observed_xyz(temperature_k, g, flux, delta_omega_sr),
            dtype=float,
        )
    wavelength = _CIE_WAVELENGTH_NM
    emitted = planck_spectral_radiance(wavelength, temperature_k)
    emitted_xyz = KM_LM_PER_W * cie_xyz_from_spectrum(wavelength, emitted)
    if emitted_xyz[1] <= 0.0:
        return np.zeros(3, dtype=float)
    target_y = JOHNSON_V0_LUX * flux / delta_omega_sr
    scale = target_y / emitted_xyz[1]
    observed = np.power(g, 5) * planck_spectral_radiance(wavelength * g, temperature_k)
    return KM_LM_PER_W * cie_xyz_from_spectrum(wavelength, observed) * scale


def _planck_chroma_table() -> np.ndarray:
    global _PLANCK_CHROMA
    if _PLANCK_CHROMA is None:
        chroma = np.empty((len(_PLANCK_T_GRID), 2), dtype=float)
        for index, temperature in enumerate(_PLANCK_T_GRID):
            xyz = blackbody_xyz_unnormalised(float(temperature))
            chroma[index] = xyz[:2] / float(np.sum(xyz))
        _PLANCK_CHROMA = chroma
    return _PLANCK_CHROMA


def planck_temperature_from_xyz(xyz) -> float:
    """Infer a Planck ``T_eff`` from CIE chromaticity, clamped to the locus."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3,) or np.any(~np.isfinite(xyz)):
        return 5772.0
    total = float(np.sum(xyz))
    if total <= 0.0 or xyz[1] <= 0.0:
        return 5772.0
    chroma = xyz[:2] / total
    distance = np.sum((_planck_chroma_table() - chroma) ** 2, axis=1)
    temperature = float(_PLANCK_T_GRID[int(np.argmin(distance))])
    return float(np.clip(temperature, _PLANCK_T_MIN_K, _PLANCK_T_MAX_K))


def _shift_one_xyz(xyz, g, temperature_k) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=float)
    g = float(g)
    if g == 1.0:
        return xyz.copy()
    if g <= 0.0 or not np.isfinite(g) or np.any(~np.isfinite(xyz)) or float(np.sum(xyz)) <= 0.0:
        return np.zeros(3, dtype=float)
    if temperature_k is None:
        temperature_k = planck_temperature_from_xyz(xyz)
    temperature_k = float(temperature_k)
    if not np.isfinite(temperature_k) or temperature_k <= 0.0:
        temperature_k = 5772.0
    temperature_k = float(np.clip(temperature_k, _PLANCK_T_MIN_K, _PLANCK_T_MAX_K))
    emitted = shifted_blackbody_xyz(temperature_k, 1.0, backend="python")
    shifted = shifted_blackbody_xyz(temperature_k, g, backend="python")
    if np.any(emitted <= 0.0):
        return np.zeros(3, dtype=float)
    # Scale the shifted Planck XYZ so g = 1 recovers the input radiance.
    return xyz * (shifted / emitted)


def scale_sky_xyz(xyz, g, background_teff_k=None, *, backend: str | None = None, workers: int | None = None):
    """Spectrally shift linear CIE XYZ radiance with the Liouville invariant.

    Each pixel is matched to a Planck ``T_eff`` from its chromaticity
    unless ``background_teff_k`` is given. The emitted spectrum is scaled
    so ``g = 1`` recovers the input XYZ, then the Liouville-shifted
    spectrum is integrated to CIE XYZ.
    """
    xyz = np.asarray(xyz, dtype=float)
    g = np.asarray(g, dtype=float)
    if xyz.shape[-1] != 3:
        raise ValueError("xyz must end with three CIE components")
    if np.any(g <= 0.0) or np.any(~np.isfinite(g)):
        raise ValueError("g_sky must be positive and finite")
    from simularity.sky.backend import BACKEND_CPP, default_workers, require_backend

    backend = require_backend(backend)
    if backend == BACKEND_CPP:
        from simularity.ks.backend import native_module

        teff = None if background_teff_k is None else np.asarray(background_teff_k, dtype=float)
        leading = xyz.shape[:-1]
        g_b = np.broadcast_to(np.asarray(g, dtype=float), leading if leading else (1,))
        teff_b = None if teff is None else np.broadcast_to(teff, leading if leading else (1,))
        native = native_module()
        flat = native.scale_sky_xyz(
            np.ascontiguousarray(np.reshape(xyz, (-1, 3)), dtype=float),
            np.ascontiguousarray(np.reshape(g_b, -1), dtype=float),
            None
            if teff_b is None
            else np.ascontiguousarray(np.reshape(teff_b, -1), dtype=float),
            workers=default_workers(workers),
        )
        out = np.asarray(flat, dtype=np.float64).reshape(xyz.shape)
        if xyz.ndim == 1:
            return out.reshape(3)
        return out
    teff = None if background_teff_k is None else np.asarray(background_teff_k, dtype=float)
    if xyz.ndim == 1:
        temperature = None if teff is None else float(np.asarray(teff).reshape(-1)[0])
        return _shift_one_xyz(xyz, float(np.asarray(g).reshape(-1)[0]), temperature)

    leading = xyz.shape[:-1]
    g_b = np.broadcast_to(g, leading)
    if teff is None:
        teff_b = None
    else:
        teff_b = np.broadcast_to(teff, leading)
    # C-contiguous output keeps reshape(-1, 3) attached to the returned array
    # even when the input is Fortran-ordered or has transposed spatial axes.
    out = np.empty(xyz.shape, dtype=np.float64)
    flat_xyz = np.reshape(xyz, (-1, 3))
    flat_g = np.reshape(g_b, -1)
    flat_t = None if teff_b is None else np.reshape(teff_b, -1)
    flat_out = out.reshape(-1, 3)
    for index, pixel in enumerate(flat_xyz):
        temperature = None if flat_t is None else float(flat_t[index])
        flat_out[index] = _shift_one_xyz(pixel, float(flat_g[index]), temperature)
    return out


def combined_sky_radiance_xyz(
    background_xyz, star_xyz, g, background_teff_k=None, *, backend: str | None = None, workers: int | None = None
):
    """Shifted background plus star radiance, both in CIE XYZ cd m^-2."""
    background = scale_sky_xyz(
        background_xyz,
        g,
        background_teff_k=background_teff_k,
        backend=backend,
        workers=workers,
    )
    stars = np.asarray(star_xyz, dtype=float)
    return background + stars
