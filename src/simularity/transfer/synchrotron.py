"""Relativistic thermal synchrotron emission, absorption and pitch angle.

The unpolarized evaluator depends only on a :class:`FluidState`, a covariant
wavevector and a comoving frequency. It never inspects the plasma model that
produced the sample, so a later polarized Stokes solver can reuse the same
``u^μ`` and ``b^μ``.

Thermal Stokes-I emissivity follows Leung, Gammie & Noble (2011, ApJ 737, 21,
Eq. 72; also Eq. 78 of the preprint) as restated by Pandya et al. (2016,
ApJ 822, 34, Eq. 24):

    j_ν = n_e √2 π e² ν_s / (3 K₂(1/Θ_e) c)
          × (X^{1/2} + 2^{11/12} X^{1/6})² exp(−X^{1/3}),

    X ≡ ν / ν_s,    ν_s ≡ (2/9) ν_c Θ_e² sin θ_B,    ν_c ≡ e B / (2 π m_e c).

Absorption is Kirchhoff's law with the exact Planck function,
``α_ν = j_ν / B_ν(T_e)``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import kve

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.units import (
    C_CM_S,
    E_ESU,
    H_PLANCK,
    K_BOLTZMANN,
    M_ELECTRON_G,
)

# 2^{11/12} in the Leung / Pandya fitting formula.
_LEUNG_MID_COEFF = 2.0 ** (11.0 / 12.0)
# Prefactor √2 π e² / (3 c) without the n_e ν_s / K₂ factors.
_LEUNG_PREFACTOR = math.sqrt(2.0) * math.pi * E_ESU * E_ESU / (3.0 * C_CM_S)
# exp(-x) is flushed once x exceeds this; the fitting formula is already zero.
_EXP_CUTOFF = 700.0
# Rayleigh–Jeans switch for x = hν / kT.
_PLANCK_RJ_SWITCH = 1.0e-5


def cyclotron_frequency_hz(b_gauss: float) -> float:
    """Electron cyclotron frequency ``ν_c = e B / (2 π m_e c)`` in Hz."""
    if not math.isfinite(b_gauss):
        raise ValueError("magnetic field must be finite")
    if b_gauss <= 0.0:
        return 0.0
    return E_ESU * b_gauss / (2.0 * math.pi * M_ELECTRON_G * C_CM_S)


def electron_temperature_k(theta_e: float) -> float:
    """``T_e = Θ_e m_e c² / k_B`` in kelvin."""
    if not math.isfinite(theta_e) or theta_e < 0.0:
        raise ValueError("dimensionless temperature must be finite and non-negative")
    return theta_e * M_ELECTRON_G * C_CM_S * C_CM_S / K_BOLTZMANN


def planck_nu(nu_hz: float, temperature_k: float) -> float:
    """Exact Planck function ``B_ν(T)`` in erg s⁻¹ cm⁻² Hz⁻¹ sr⁻¹.

    Small ``x = hν/kT`` uses the Rayleigh–Jeans expansion. Large ``x`` uses
    the Wien tail so ``expm1`` never overflows.
    """
    if not math.isfinite(nu_hz) or not math.isfinite(temperature_k):
        raise ValueError("frequency and temperature must be finite")
    if nu_hz <= 0.0 or temperature_k <= 0.0:
        return 0.0
    x = H_PLANCK * nu_hz / (K_BOLTZMANN * temperature_k)
    pref = 2.0 * H_PLANCK * nu_hz ** 3 / (C_CM_S * C_CM_S)
    if x < _PLANCK_RJ_SWITCH:
        # B_ν = (2 ν² kT / c²) (1 - x/2 + x²/12 - ...)
        return (2.0 * nu_hz * nu_hz * K_BOLTZMANN * temperature_k / (C_CM_S * C_CM_S)) * (
            1.0 - 0.5 * x + (x * x) / 12.0
        )
    if x > _EXP_CUTOFF:
        return pref * math.exp(-x)
    return pref / math.expm1(x)


def _log_bessel_k2_inverse(theta_e: float) -> float:
    """``log(1 / K₂(1/Θ_e))`` from the exponentially scaled Bessel function.

    ``kve(2, x) = exp(x) K₂(x)``, so ``log(1/K₂(x)) = x − log(kve(2, x))``.
    The logarithm stays finite for every positive ``Θ_e`` that SciPy can
    evaluate, including the cold tail where ``exp(1/Θ_e)`` would overflow.
    """
    if theta_e <= 0.0:
        return -math.inf
    arg = 1.0 / theta_e
    if not math.isfinite(arg):
        return math.inf
    scaled = float(kve(2, arg))
    if scaled <= 0.0 or not math.isfinite(scaled):
        return -math.inf
    return arg - math.log(scaled)


def magnetic_field_gauss(
    geometry: Geometry, x: float, y: float, z: float, b_up: np.ndarray
) -> float:
    """Comoving field strength ``B = sqrt(max(0, b_μ b^μ))`` in gauss."""
    b_up = np.asarray(b_up, dtype=float)
    g = metric(geometry, x, y, z)
    b2 = float(b_up @ g @ b_up)
    if not math.isfinite(b2) or b2 <= 0.0:
        return 0.0
    return math.sqrt(b2)


def pitch_angle_sine(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    k_cov: np.ndarray,
    u_up: np.ndarray,
    b_up: np.ndarray,
) -> float:
    """Comoving ``sin θ_B`` from the Lorentz-invariant contraction.

        cos θ_B = (k_μ b^μ) / ((−k_μ u^μ) √(b_μ b^μ)),
        sin θ_B = √max(0, 1 − cos² θ_B).

    ``B = 0`` or a vanishing frequency ratio returns ``0``. The cosine is
    clamped to ``[−1, 1]`` so the returned sine always lies in ``[0, 1]``.
    """
    k_cov = np.asarray(k_cov, dtype=float)
    u_up = np.asarray(u_up, dtype=float)
    b_up = np.asarray(b_up, dtype=float)
    if k_cov.shape != (4,) or u_up.shape != (4,) or b_up.shape != (4,):
        raise ValueError("wavevector, four-velocity and magnetic four-vector must have four components")
    b_gauss = magnetic_field_gauss(geometry, x, y, z, b_up)
    if b_gauss <= 0.0:
        return 0.0
    nu_ratio = -float(k_cov @ u_up)
    if nu_ratio <= 0.0 or not math.isfinite(nu_ratio):
        return 0.0
    cosine = float(k_cov @ b_up) / (nu_ratio * b_gauss)
    if not math.isfinite(cosine):
        return 0.0
    cosine = max(-1.0, min(1.0, cosine))
    sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return max(0.0, min(1.0, sine))


def thermal_synchrotron_emissivity(
    nu_hz: float,
    n_e: float,
    theta_e: float,
    b_gauss: float,
    sin_theta_b: float,
) -> float:
    """Leung / Pandya thermal Stokes-I emissivity ``j_ν`` in cgs.

    Returns zero for vanishing density, field, temperature or pitch-angle
    sine, and for frequencies so far above ``ν_s`` that the fitting formula
    underflows.
    """
    if not all(math.isfinite(v) for v in (nu_hz, n_e, theta_e, b_gauss, sin_theta_b)):
        raise ValueError("synchrotron parameters must be finite")
    if nu_hz <= 0.0 or n_e <= 0.0 or theta_e <= 0.0 or b_gauss <= 0.0:
        return 0.0
    sine = max(0.0, min(1.0, sin_theta_b))
    if sine <= 0.0:
        return 0.0
    log_inv_k2 = _log_bessel_k2_inverse(theta_e)
    if not math.isfinite(log_inv_k2):
        return 0.0
    nu_c = cyclotron_frequency_hz(b_gauss)
    nu_s = (2.0 / 9.0) * nu_c * theta_e * theta_e * sine
    if nu_s <= 0.0 or not math.isfinite(nu_s):
        return 0.0
    x_ratio = nu_hz / nu_s
    if x_ratio <= 0.0 or not math.isfinite(x_ratio):
        return 0.0
    # Combine 1/K₂(1/Θ_e) with exp(−X^{1/3}) in log space so a cold
    # Maxwellian (large 1/Θ_e) cannot overflow an intermediate exponential.
    log_x = math.log(x_ratio)
    x_cbrt = math.exp(log_x / 3.0) if log_x < 3.0 * _EXP_CUTOFF else math.inf
    log_shape = _log_leung_shape(log_x)
    if not math.isfinite(log_shape):
        return 0.0
    log_j = (
        math.log(n_e)
        + math.log(_LEUNG_PREFACTOR)
        + math.log(nu_s)
        + log_inv_k2
        + 2.0 * log_shape
        - x_cbrt
    )
    if log_j == -math.inf or log_j < -_EXP_CUTOFF:
        return 0.0
    if not math.isfinite(log_j):
        return 0.0
    try:
        j_nu = math.exp(log_j)
    except OverflowError:
        raise OverflowError(
            "thermal synchrotron emissivity overflowed float64"
        ) from None
    if j_nu < 0.0:
        return 0.0
    return j_nu


def _log_leung_shape(log_x: float) -> float:
    """``log(X^{1/2} + 2^{11/12} X^{1/6})`` without overflowing either power."""
    # Factor X^{1/6}: shape = X^{1/6} (X^{1/3} + 2^{11/12}).
    log_sixth = log_x / 6.0
    if log_x / 3.0 > _EXP_CUTOFF:
        # X^{1/3} overflows; the later exp(−X^{1/3}) still kills j_ν.
        return math.inf
    inner = math.exp(log_x / 3.0) + _LEUNG_MID_COEFF
    if inner <= 0.0 or not math.isfinite(inner):
        return -math.inf
    return log_sixth + math.log(inner)


def thermal_synchrotron_absorptivity(
    nu_hz: float,
    n_e: float,
    theta_e: float,
    b_gauss: float,
    sin_theta_b: float,
) -> float:
    """Kirchhoff absorptivity ``α_ν = j_ν / B_ν(T_e)``."""
    j_nu = thermal_synchrotron_emissivity(nu_hz, n_e, theta_e, b_gauss, sin_theta_b)
    if j_nu <= 0.0:
        return 0.0
    brightness = planck_nu(nu_hz, electron_temperature_k(theta_e))
    if brightness <= 0.0:
        return 0.0
    alpha = j_nu / brightness
    if not math.isfinite(alpha) or alpha < 0.0:
        return 0.0
    return alpha


class ThermalSynchrotronEmission:
    """Comoving thermal synchrotron ``(j_ν, α_ν)`` on a :class:`FluidState`.

    The evaluator reads ``n_e``, ``Θ_e``, ``u^μ`` and ``b^μ`` from the fluid
    sample and the local metric. It does not know how those fields were
    produced.
    """

    def __init__(self, geometry: Geometry) -> None:
        self.geometry = geometry

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        if fluid.n_e <= 0.0 or fluid.theta_e <= 0.0 or nu_hz <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        b_gauss = magnetic_field_gauss(
            self.geometry, fluid.x, fluid.y, fluid.z, fluid.b_up
        )
        sine = pitch_angle_sine(
            self.geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, fluid.b_up
        )
        j_nu = thermal_synchrotron_emissivity(
            nu_hz, fluid.n_e, fluid.theta_e, b_gauss, sine
        )
        if j_nu <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        brightness = planck_nu(nu_hz, electron_temperature_k(fluid.theta_e))
        if brightness <= 0.0:
            return TransferCoefficients(j_nu, 0.0)
        alpha_nu = j_nu / brightness
        if not math.isfinite(alpha_nu) or alpha_nu < 0.0:
            return TransferCoefficients(j_nu, 0.0)
        return TransferCoefficients(j_nu, alpha_nu)


def synchrotron_emission(geometry: Geometry) -> ThermalSynchrotronEmission:
    """Bind a thermal synchrotron evaluator to one spacetime."""
    return ThermalSynchrotronEmission(geometry)
