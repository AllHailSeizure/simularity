"""Physical-unit bridge for invariant radiative transfer.

Geodesic integration stays in geometric ``G = c = 1`` units. Optical depth
and invariant intensity are accumulated with Gold et al. (2020) affine
parameter ``λ``, defined by ``dx^μ / dλ = k^μ`` and ``ν = -k_μ u^μ``.

Simularity's camera stores a dimensionless wavevector ``p_μ`` with
``-p · u_obs = 1``. Code frequency is therefore a ratio to the observed
frequency ``ν_obs``. Two conversions sit between a geometric step
``dλ_geom`` and the Gold affine step:

1. Length. A geometric coordinate interval is restored with
   ``r_g = G M_phys / c²``:
   ``dℓ_cm = (r_g / M_geom) dλ_geom``.
2. Frequency normalisation. Gold's ``k^μ`` carries the physical frequency,
   so ``ds → ν dλ`` and
   ``dλ_phys = dℓ_cm / ν_unit``,
   where ``ν_unit`` is the frequency that corresponds to code frequency 1.
   With the camera normalisation that frequency is ``ν_obs``.

Together,

    dλ_phys = (r_g / M_geom) dλ_geom / ν_obs.

The invariant increments are then ``dτ = (ν α_ν) dλ_phys`` and
``dℐ = (j_ν / ν²) dλ_phys``, with ``ν = ν_obs (-p · u)`` the local
comoving frequency in Hz. Observed intensity is recovered from the
invariant ``ℐ = I_ν / ν³`` by ``I_{ν,obs} = ν_obs³ ℐ``.

Dropping ``r_g`` or the ``1/ν_obs`` factor changes ``τ`` by many orders of
magnitude; both factors are required by the unit tests.
"""

from __future__ import annotations

import math

import numpy as np

# CODATA / IAU constants in cgs. c is an exact SI definition.
C_CM_S = 2.99792458e10
G_CGS = 6.6743e-8
M_SUN_G = 1.98847e33
JY_CGS = 1.0e-23
E_ESU = 4.80320425e-10
M_ELECTRON_G = 9.1093837015e-28
M_PROTON_G = 1.67262192369e-24
K_BOLTZMANN = 1.380649e-16
H_PLANCK = 6.62607015e-27
PARSEC_CM = 3.0856775814913673e18

# Standard 230 GHz observing frequency and a fiducial M87* bridge.
NU_230GHZ_HZ = 2.30e11
M87_MASS_MSUN = 6.5e9
M87_DISTANCE_PC = 16.8e6
M87_DISTANCE_CM = M87_DISTANCE_PC * PARSEC_CM
M87_INCLINATION_DEG = 163.0

# Gold et al. (2020) published source values. The paper quotes
# M = 6e11 cm ~ 4e6 M_sun and D = 2.4e22 cm ~ 7.78 kpc.
GOLD_MASS_CM = 6.0e11
GOLD_DISTANCE_CM = 2.4e22
GOLD_NU_OBS_HZ = 2.30e11
GOLD_NU_PIVOT_HZ = 2.30e11
GOLD_CN0 = 3.0e-18  # C n0 in erg cm^-3 s^-1 sr^-1 Hz^-1


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("unit-conversion parameters must be finite")


def gravitational_radius_cm(mass_g: float) -> float:
    """``r_g = G M / c²`` in cm for a mass in grams."""
    _finite(mass_g)
    if mass_g <= 0.0:
        raise ValueError("mass must be positive")
    return G_CGS * mass_g / (C_CM_S * C_CM_S)


def gravitational_radius_cm_from_msun(mass_msun: float) -> float:
    """``r_g = G M / c²`` in cm for a mass in solar masses."""
    _finite(mass_msun)
    if mass_msun <= 0.0:
        raise ValueError("mass must be positive")
    return gravitational_radius_cm(mass_msun * M_SUN_G)


def length_unit_cm(r_g_cm: float, geometric_mass: float) -> float:
    """Centimetres per geometric coordinate unit, ``r_g / M_geom``."""
    _finite(r_g_cm, geometric_mass)
    if r_g_cm <= 0.0:
        raise ValueError("gravitational radius must be positive")
    if geometric_mass <= 0.0:
        raise ValueError("geometric mass must be positive")
    return r_g_cm / geometric_mass


def affine_step_cgs(
    dlam_geom: float,
    *,
    r_g_cm: float,
    geometric_mass: float,
    nu_unit_hz: float,
) -> float:
    """Gold affine step ``dλ_phys = (r_g / M_geom) dλ_geom / ν_unit``.

    ``dlam_geom`` is the geometric Hamiltonian step for the dimensionless
    wavevector. ``nu_unit_hz`` is the physical frequency of code frequency 1.
    """
    _finite(dlam_geom, r_g_cm, geometric_mass, nu_unit_hz)
    if dlam_geom < 0.0:
        raise ValueError("affine step must be non-negative")
    if nu_unit_hz <= 0.0:
        raise ValueError("frequency unit must be positive")
    return length_unit_cm(r_g_cm, geometric_mass) * dlam_geom / nu_unit_hz


def jansky_from_cgs(flux_cgs: float) -> float:
    """Convert a specific flux from cgs to jansky."""
    _finite(flux_cgs)
    return flux_cgs / JY_CGS


def sky_solid_angle_scale(
    camera_radius: float, geometric_mass: float, r_g_cm: float, distance_cm: float
) -> float:
    """Sky-to-camera solid-angle factor ``((r_o / M) r_g / D)²``."""
    _finite(camera_radius, geometric_mass, r_g_cm, distance_cm)
    if camera_radius <= 0.0 or geometric_mass <= 0.0 or r_g_cm <= 0.0 or distance_cm <= 0.0:
        raise ValueError("camera radius, mass, r_g and distance must be positive")
    return ((camera_radius / geometric_mass) * r_g_cm / distance_cm) ** 2


def jansky_per_pixel(
    intensity_nu: np.ndarray | float,
    solid_angle: np.ndarray | float,
    sky_scale: float,
) -> np.ndarray | float:
    """Specific flux per pixel in jansky, ``I_ν ΔΩ_sky / 10^{-23}``."""
    intensity = np.asarray(intensity_nu, dtype=float)
    omega = np.asarray(solid_angle, dtype=float)
    flux = intensity * omega * sky_scale / JY_CGS
    if np.isscalar(intensity_nu) and np.isscalar(solid_angle):
        return float(flux)
    return flux


def brightness_temperature_rj(intensity_nu, nu_hz: float):
    """Rayleigh–Jeans brightness temperature ``T_b = I_ν c² / (2 k_B ν²)``."""
    _finite(nu_hz)
    if nu_hz <= 0.0:
        raise ValueError("frequency must be positive")
    intensity = np.asarray(intensity_nu, dtype=float)
    temperature = intensity * (C_CM_S * C_CM_S) / (2.0 * K_BOLTZMANN * nu_hz * nu_hz)
    if np.isscalar(intensity_nu):
        return float(temperature)
    return temperature


def brightness_temperature_planck(intensity_nu, nu_hz: float):
    """Exact Planck brightness temperature inverted from ``B_ν(T_b) = I_ν``.

    Non-positive intensity maps to ``0 K``. The inversion uses ``expm1`` and
    stays finite for both the Rayleigh–Jeans and Wien regimes.
    """
    _finite(nu_hz)
    if nu_hz <= 0.0:
        raise ValueError("frequency must be positive")
    intensity = np.asarray(intensity_nu, dtype=float)
    pref = 2.0 * H_PLANCK * nu_hz ** 3 / (C_CM_S * C_CM_S)
    photon_temp = H_PLANCK * nu_hz / K_BOLTZMANN
    out = np.zeros_like(intensity, dtype=float)
    positive = intensity > 0.0
    ratio = np.zeros_like(intensity, dtype=float)
    ratio[positive] = pref / intensity[positive]
    # B_ν = pref / (e^x - 1) ⇒ e^x - 1 = pref / I ⇒ x = log1p(pref / I)
    x = np.log1p(np.maximum(ratio, 0.0))
    valid = positive & (x > 0.0) & np.isfinite(x)
    out[valid] = photon_temp / x[valid]
    if np.isscalar(intensity_nu):
        return float(out)
    return out
