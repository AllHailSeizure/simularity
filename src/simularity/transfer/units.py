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

# CODATA / IAU constants in cgs. c is an exact SI definition.
C_CM_S = 2.99792458e10
G_CGS = 6.6743e-8
M_SUN_G = 1.98847e33
JY_CGS = 1.0e-23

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
