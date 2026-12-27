"""Relativistic thermal and kappa-distribution synchrotron transfer.

The unpolarized evaluator depends only on a :class:`FluidState`, a covariant
wavevector and a comoving frequency. It never inspects the plasma model that
produced the sample, so a later polarized Stokes solver can reuse the same
``u^μ`` and ``b^μ``.

The explicitly approximate thermal Stokes-I fit follows Leung, Gammie & Noble (2011, ApJ 737, 21,
Eq. 72; also Eq. 78 of the preprint) as restated by Pandya et al. (2016,
ApJ 822, 34, Eq. 24):

    j_ν = n_e √2 π e² ν_s / (3 K₂(1/Θ_e) c)
          × (X^{1/2} + 2^{11/12} X^{1/6})² exp(−X^{1/3}),

    X ≡ ν / ν_s,    ν_s ≡ (2/9) ν_c Θ_e² sin θ_B,    ν_c ≡ e B / (2 π m_e c).

Thermal absorption is Kirchhoff's law with the exact Planck function,
``α_ν = j_ν / B_ν(T_e)``.

Kappa-distribution Stokes-I coefficients follow the symphony fitting
formulae of Pandya et al. (2016, ApJ 822, 34, Eqs. 29–30 and 35–42).
Emissivity and self-absorption are independent fits: ``α_ν`` is never
formed as ``j_ν / B_ν``. The width ``w`` defaults to ``Θ_e``. Finite
``κ`` must satisfy ``κ > 3``. The limit ``κ → ∞`` recovers the thermal
Maxwell–Jüttner evaluator exactly.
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


def leung_thermal_fit_emissivity(
    nu_hz: float,
    n_e: float,
    theta_e: float,
    b_gauss: float,
    sin_theta_b: float,
) -> float:
    """Approximate Leung / Pandya thermal Stokes-I emissivity in cgs.

    Explicit legacy fit, including cold extrapolation; not a physical reference.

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


def leung_thermal_fit_absorptivity(
    nu_hz: float,
    n_e: float,
    theta_e: float,
    b_gauss: float,
    sin_theta_b: float,
) -> float:
    """Kirchhoff absorption using the explicit approximate Leung fit."""
    j_nu = leung_thermal_fit_emissivity(nu_hz, n_e, theta_e, b_gauss, sin_theta_b)
    if j_nu <= 0.0:
        return 0.0
    brightness = planck_nu(nu_hz, electron_temperature_k(theta_e))
    if brightness <= 0.0:
        return 0.0
    alpha = j_nu / brightness
    if not math.isfinite(alpha) or alpha < 0.0:
        return 0.0
    return alpha


def thermal_synchrotron_coefficients(
    nu_hz: float, n_e: float, theta_e: float, b_gauss: float, sin_theta_b: float
) -> tuple[float, float]:
    """Strict thermal Stokes-I pair, using the validated table when available.

    Outside the table, reject the Leung frequency-dependent cold-risk
    region; the remaining Leung approximation is not an accuracy guarantee.
    The historical zero-density/field/temperature/frequency and exact-parallel
    conventions are retained. See the explicit legacy fit for extrapolation.
    """
    from simularity.transfer.thermal_table import thermal_fit_status, thermal_table_coefficients

    if not all(math.isfinite(v) for v in (nu_hz, n_e, theta_e, b_gauss, sin_theta_b)):
        raise ValueError("synchrotron parameters must be finite")
    if nu_hz <= 0 or n_e <= 0 or theta_e <= 0 or b_gauss <= 0:
        return 0.0, 0.0
    sine = max(0.0, min(1.0, sin_theta_b))
    if sine == 0:
        return 0.0, 0.0
    ratio = nu_hz / cyclotron_frequency_hz(b_gauss)
    status = thermal_fit_status(theta_e, ratio, sine)
    if status == "table":
        return thermal_table_coefficients(nu_hz, n_e, theta_e, b_gauss, sine)
    if status == "cold_risk":
        raise ValueError(
            f"unsupported cold thermal synchrotron regime: theta_e={theta_e:.17g}, "
            f"nu/nu_c={ratio:.17g}, folded pitch={math.degrees(math.asin(sine)):.17g} deg; "
            "outside validated table, Leung fit risks order-unity error"
        )
    j_nu = leung_thermal_fit_emissivity(nu_hz, n_e, theta_e, b_gauss, sine)
    if j_nu <= 0:
        return 0.0, 0.0
    brightness = planck_nu(nu_hz, electron_temperature_k(theta_e))
    alpha = j_nu / brightness if brightness > 0 else 0.0
    return j_nu, alpha if math.isfinite(alpha) and alpha >= 0 else 0.0


def thermal_synchrotron_emissivity(
    nu_hz: float, n_e: float, theta_e: float, b_gauss: float, sin_theta_b: float
) -> float:
    """Thermal Stokes-I emissivity with strict cold-regime routing."""
    return thermal_synchrotron_coefficients(nu_hz, n_e, theta_e, b_gauss, sin_theta_b)[0]


def thermal_synchrotron_absorptivity(
    nu_hz: float, n_e: float, theta_e: float, b_gauss: float, sin_theta_b: float
) -> float:
    """Thermal Kirchhoff absorption with strict cold-regime routing."""
    return thermal_synchrotron_coefficients(nu_hz, n_e, theta_e, b_gauss, sin_theta_b)[1]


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
        j_nu, alpha_nu = thermal_synchrotron_coefficients(
            nu_hz, fluid.n_e, fluid.theta_e, b_gauss, sine
        )
        return TransferCoefficients(j_nu, alpha_nu)


def synchrotron_emission(geometry: Geometry) -> ThermalSynchrotronEmission:
    """Bind a thermal synchrotron evaluator to one spacetime."""
    return ThermalSynchrotronEmission(geometry)


def _require_kappa(kappa: float) -> None:
    """Reject non-thermal ``κ`` that cannot support the symphony fits."""
    if math.isinf(kappa) and kappa > 0.0:
        return
    if not math.isfinite(kappa) or kappa <= 3.0:
        raise ValueError("kappa must be greater than 3")


def _kappa_width(theta_e: float, kappa_width: float | None) -> float:
    if kappa_width is None:
        width = theta_e
    else:
        if not math.isfinite(kappa_width):
            raise ValueError("kappa width must be finite")
        width = kappa_width
    if width < 0.0:
        raise ValueError("kappa width must be non-negative")
    return width


def _log_bridge(log_low: float, log_high: float, exponent: float) -> float:
    """Log of the smooth asymptotic bridge, without exponentiating its inputs."""
    if exponent <= 0.0 or not math.isfinite(exponent):
        return -math.inf
    if math.isnan(log_low) or math.isnan(log_high):
        return -math.inf
    # Factor out the smaller asymptote before the log-sum-exp. Either
    # asymptote can exceed float64 even when their bridge is representable.
    smaller = min(log_low, log_high)
    if not math.isfinite(smaller):
        return smaller
    delta = abs(log_low - log_high)
    return smaller - math.log1p(math.exp(-exponent * delta)) / exponent


def _exp_kappa_coefficient(log_value: float) -> float:
    if math.isnan(log_value):
        return 0.0
    # Apply the cgs prefactor before exponentiating. Let exp itself handle
    # genuine underflow, including representable subnormals.
    try:
        value = math.exp(log_value)
    except OverflowError:
        raise OverflowError("kappa synchrotron coefficient overflowed float64") from None
    if not math.isfinite(value):
        raise OverflowError("kappa synchrotron coefficient overflowed float64")
    return value


def _beta_continued_fraction(a: float, b: float, x: float, y: float) -> float:
    """Incomplete-beta continued fraction, evaluated with modified Lentz."""
    def floor(value: float) -> float:
        return math.copysign(max(abs(value), 1.0e-300), value)

    # y = 1-x is supplied separately so it remains accurate near x=1.
    c = 1.0
    d = 1.0 / floor((1.0 - b + (a + b) * y) / (a + 1.0))
    result = d
    for m in range(1, 10001):
        m2 = 2.0 * m
        term = (m / (a + m2)) * ((b - m) / (a - 1.0 + m2)) * x
        d = 1.0 / floor(1.0 + term * d)
        c = floor(1.0 + term / c)
        result *= d * c
        term = -((a + m) / (a + m2)) * ((a + b + m) / (a + 1.0 + m2)) * x
        d = 1.0 / floor(1.0 + term * d)
        c = floor(1.0 + term / c)
        change = d * c
        result *= change
        if abs(change - 1.0) <= 1.0e-15:
            return result
    raise ArithmeticError("kappa incomplete-beta continued fraction did not converge")


def _log_beta(a: float, b: float) -> float:
    if a < 1000.0:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    # For large a and the fixed b=4/3, use the log-Gamma ratio's
    # Bernoulli-polynomial expansion through O(a^-3), avoiding cancellation.
    inv_a = 1.0 / a
    log_ratio = (
        b * math.log(a)
        + b * (b - 1.0) / 2.0 * inv_a
        - b * (2.0 * b - 1.0) * (b - 1.0) / 12.0 * inv_a**2
        + b**2 * (b - 1.0)**2 / 12.0 * inv_a**3
    )
    return math.lgamma(b) - log_ratio


def _kappa_hypergeometric_logs(kappa: float, width: float) -> tuple[float, float]:
    """Log of 2F1 and log of the factor weighted by (kappa*width)^(kappa-10/3).

    With q=kappa*width, a=kappa-1/3 and b=4/3, Euler's integral
    gives 2F1(a, a+b; a+1; -q) = a*q^(-a)*B_x(a,b), x=q/(1+q).
    Evaluate the incomplete beta from whichever end is stable rather than
    subtracting two huge hypergeometric connection terms. Compute log(x)
    and log(1-x) separately so an x rounded to unity loses no information.
    """
    if width == 0.0:
        return 0.0, -math.inf
    if width < 0.0 or not math.isfinite(width):
        return math.nan, math.nan
    a = kappa - 1.0 / 3.0
    b = 4.0 / 3.0
    log_q = math.log(kappa) + math.log(width)
    if log_q >= 0.0:
        inverse_q = math.exp(-log_q)
        log_x = -math.log1p(inverse_q)
        log_y = -log_q + log_x
    else:
        q = math.exp(log_q)
        log_y = -math.log1p(q)
        log_x = log_q + log_y
    x = math.exp(log_x)
    y = math.exp(log_y)
    if y >= (b + 1.0) / (a + b + 2.0):
        log_cf = math.log(_beta_continued_fraction(a, b, x, y))
        log_value = (a + b) * log_y + log_cf
        # Combine the compensating powers algebraically:
        # (kappa-10/3)*log(q) - (kappa+1)*log(1+q).
        log_weighted = (a + b) * log_x - (13.0 / 3.0) * log_q + log_cf
    else:
        log_beta = _log_beta(a, b)
        log_complement = (
            b * log_y + a * log_x - log_beta
            + math.log(_beta_continued_fraction(b, a, y, x)) - math.log(b)
        )
        log_factor = math.log(a) + log_beta + math.log(-math.expm1(log_complement))
        log_value = log_factor - a * log_q
        log_weighted = log_factor - 3.0 * log_q
    return log_value, log_weighted


def _kappa_log_hypergeometric(kappa: float, width: float) -> float:
    """Logarithm of the symphony hypergeometric factor."""
    return _kappa_hypergeometric_logs(kappa, width)[0]


def _kappa_hypergeometric(kappa: float, width: float) -> float:
    """The symphony hypergeometric factor."""
    return math.exp(_kappa_log_hypergeometric(kappa, width))


def _kappa_log_dimensionless_emissivity(
    log_x: float, sine: float, kappa: float
) -> float:
    log_sine = math.log(sine)
    log_n_low = (
        math.log(4.0 * math.pi)
        + math.lgamma(kappa - 4.0 / 3.0)
        - (7.0 / 3.0) * math.log(3.0)
        - math.lgamma(kappa - 2.0)
    )
    log_n_high = (
        ((kappa - 1.0) / 2.0) * math.log(3.0)
        + math.log(kappa - 2.0)
        + math.log(kappa - 1.0)
        - math.log(4.0)
        + math.lgamma(kappa / 4.0 - 1.0 / 3.0)
        + math.lgamma(kappa / 4.0 + 4.0 / 3.0)
    )
    log_j_low = log_x / 3.0 + log_sine + log_n_low
    log_j_high = -(kappa - 2.0) / 2.0 * log_x + log_sine + log_n_high
    return _log_bridge(log_j_low, log_j_high, 3.0 * kappa ** (-1.5))


def _kappa_log_dimensionless_absorptivity(
    log_x: float, kappa: float, width: float
) -> float:
    _, log_weighted_hyp = _kappa_hypergeometric_logs(kappa, width)
    if not math.isfinite(log_weighted_hyp):
        return -math.inf
    # Keep the hypergeometric factor in log space through the compensating
    # power (w kappa)^{kappa - 10/3} and the high-frequency bridge.
    log_width_kappa = math.log(width) + math.log(kappa)
    log_a_low = (
        (-2.0 / 3.0) * log_x
        + (1.0 / 6.0) * math.log(3.0)
        + math.log(10.0 / 41.0)
        + math.log(2.0 * math.pi)
        + math.log(kappa - 2.0)
        + math.log(kappa - 1.0)
        + math.log(kappa)
        - math.log(3.0 * kappa - 1.0)
        + math.lgamma(5.0 / 3.0)
        + log_weighted_hyp
    )
    # By the Gamma recurrence, 2 Gamma(2 + kappa/2)/(kappa + 2) - 1
    # equals Gamma(1 + kappa/2) - 1. The latter's logarithm is stable
    # even when Gamma itself overflows.
    log_gamma = math.lgamma(1.0 + kappa / 2.0)
    log_gamma_minus_one = log_gamma + math.log(-math.expm1(-log_gamma))
    log_a_high = (
        -(1.0 + kappa) / 2.0 * log_x
        + 1.5 * math.log(math.pi)
        - math.log(3.0)
        + math.log(kappa - 2.0)
        + math.log(kappa - 1.0)
        + math.log(kappa)
        - 3.0 * log_width_kappa
        + log_gamma_minus_one
        + math.log((3.0 / kappa) ** (19.0 / 4.0) + 3.0 / 5.0)
    )
    exponent = (-7.0 / 4.0 + 8.0 / 5.0 * kappa) ** (-43.0 / 50.0)
    return _log_bridge(log_a_low, log_a_high, exponent)


def _kappa_log_frequency_ratio(
    nu_hz: float, b_gauss: float, sine: float, kappa: float, width: float
) -> tuple[float, float]:
    log_nu_c = (
        math.log(E_ESU) + math.log(b_gauss) - math.log(2.0 * math.pi)
        - math.log(M_ELECTRON_G) - math.log(C_CM_S)
    )
    log_x = (
        math.log(nu_hz) - log_nu_c - 2.0 * (math.log(width) + math.log(kappa))
        - math.log(sine)
    )
    return log_nu_c, log_x


def kappa_synchrotron_emissivity(
    nu_hz: float,
    n_e: float,
    theta_e: float,
    b_gauss: float,
    sin_theta_b: float,
    kappa: float,
    kappa_width: float | None = None,
) -> float:
    """Pandya / symphony kappa Stokes-I emissivity ``j_ν`` in cgs.

    ``κ = +∞`` returns the thermal Maxwell–Jüttner emissivity. Finite
    ``κ`` must be greater than 3. ``kappa_width`` defaults to ``Θ_e``.
    """
    _require_kappa(kappa)
    if math.isinf(kappa):
        return thermal_synchrotron_emissivity(
            nu_hz, n_e, theta_e, b_gauss, sin_theta_b
        )
    if not all(math.isfinite(v) for v in (nu_hz, n_e, theta_e, b_gauss, sin_theta_b)):
        raise ValueError("synchrotron parameters must be finite")
    width = _kappa_width(theta_e, kappa_width)
    if nu_hz <= 0.0 or n_e <= 0.0 or width <= 0.0 or b_gauss <= 0.0:
        return 0.0
    sine = max(0.0, min(1.0, sin_theta_b))
    if sine <= 0.0:
        return 0.0
    log_nu_c, log_x = _kappa_log_frequency_ratio(nu_hz, b_gauss, sine, kappa, width)
    log_j_s = _kappa_log_dimensionless_emissivity(log_x, sine, kappa)
    log_j_nu = (
        math.log(n_e) + 2.0 * math.log(E_ESU) + log_nu_c
        - math.log(C_CM_S) + log_j_s
    )
    return _exp_kappa_coefficient(log_j_nu)


def kappa_synchrotron_absorptivity(
    nu_hz: float,
    n_e: float,
    theta_e: float,
    b_gauss: float,
    sin_theta_b: float,
    kappa: float,
    kappa_width: float | None = None,
) -> float:
    """Pandya / symphony kappa Stokes-I self-absorption ``α_ν`` in cgs.

    The absorptivity is the independent symphony fit, never ``j_ν / B_ν``.
    ``κ = +∞`` returns the thermal Kirchhoff absorptivity.
    """
    _require_kappa(kappa)
    if math.isinf(kappa):
        return thermal_synchrotron_absorptivity(
            nu_hz, n_e, theta_e, b_gauss, sin_theta_b
        )
    if not all(math.isfinite(v) for v in (nu_hz, n_e, theta_e, b_gauss, sin_theta_b)):
        raise ValueError("synchrotron parameters must be finite")
    width = _kappa_width(theta_e, kappa_width)
    if nu_hz <= 0.0 or n_e <= 0.0 or width <= 0.0 or b_gauss <= 0.0:
        return 0.0
    sine = max(0.0, min(1.0, sin_theta_b))
    if sine <= 0.0:
        return 0.0
    _, log_x = _kappa_log_frequency_ratio(nu_hz, b_gauss, sine, kappa, width)
    log_a_s = _kappa_log_dimensionless_absorptivity(log_x, kappa, width)
    log_alpha = (
        math.log(n_e) + 2.0 * math.log(E_ESU) - math.log(nu_hz)
        - math.log(M_ELECTRON_G) - math.log(C_CM_S) + log_a_s
    )
    return _exp_kappa_coefficient(log_alpha)


class KappaSynchrotronEmission:
    """Comoving kappa-distribution ``(j_ν, α_ν)`` on a :class:`FluidState`.

    The evaluator reads ``n_e``, ``Θ_e``, ``u^μ`` and ``b^μ`` from the fluid
    sample. ``Θ_e`` is the default kappa width. Absorption is the independent
    non-Kirchhoff fit unless ``κ`` is infinite, in which case the thermal
    Maxwell–Jüttner evaluator is used.
    """

    def __init__(
        self,
        geometry: Geometry,
        kappa: float,
        kappa_width: float | None = None,
    ) -> None:
        _require_kappa(kappa)
        if kappa_width is not None:
            if not math.isfinite(kappa_width) or kappa_width < 0.0:
                raise ValueError("kappa width must be finite and non-negative")
        self.geometry = geometry
        self.kappa = float(kappa)
        self.kappa_width = None if kappa_width is None else float(kappa_width)

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        if fluid.n_e <= 0.0 or nu_hz <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        width = fluid.theta_e if self.kappa_width is None else self.kappa_width
        if not math.isinf(self.kappa) and width <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        if math.isinf(self.kappa) and fluid.theta_e <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        b_gauss = magnetic_field_gauss(
            self.geometry, fluid.x, fluid.y, fluid.z, fluid.b_up
        )
        sine = pitch_angle_sine(
            self.geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, fluid.b_up
        )
        j_nu = kappa_synchrotron_emissivity(
            nu_hz,
            fluid.n_e,
            fluid.theta_e,
            b_gauss,
            sine,
            self.kappa,
            self.kappa_width,
        )
        alpha_nu = kappa_synchrotron_absorptivity(
            nu_hz,
            fluid.n_e,
            fluid.theta_e,
            b_gauss,
            sine,
            self.kappa,
            self.kappa_width,
        )
        if j_nu <= 0.0 and alpha_nu <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        return TransferCoefficients(max(j_nu, 0.0), max(alpha_nu, 0.0))


def kappa_synchrotron_emission(
    geometry: Geometry, kappa: float, kappa_width: float | None = None
) -> KappaSynchrotronEmission:
    """Bind a kappa-distribution synchrotron evaluator to one spacetime."""
    return KappaSynchrotronEmission(geometry, kappa, kappa_width)
