"""Strict, bounded thermal Stokes-I coefficient table.

The independent numerical harmonic-sum table is deliberately opt-in. It is
not routed implicitly through the approximate Leung fit or the ray renderer.
Use :func:`thermal_fit_status` to distinguish the numerical table's domain
and the approximate fit's frequency-dependent cold-risk region. Neither
status certifies the hot fit to a specified accuracy.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from simularity.transfer import _thermal_table_data as _data
from simularity.transfer.synchrotron import cyclotron_frequency_hz, electron_temperature_k, planck_nu
from simularity.transfer.units import C_CM_S, E_ESU

# Coordinates: logarithmic theta_e, nu/nu_c, folded angle in degrees.
TABLE_DOMAIN = _data.DOMAIN_BOUNDS
TABLE_CHECKSUM = _data.CHECKSUM


@lru_cache(maxsize=1)
def _grid():
    split = _data.FINE_COUNT * _data.FINE_SHAPE[0] * _data.FINE_SHAPE[1]
    values = np.asarray(_data.LOG_VALUES, dtype=float) / _data.SCALE
    fine = values[:split].reshape(_data.FINE_COUNT, *_data.FINE_SHAPE)
    coarse = values[split:].reshape(_data.T_COUNT - _data.FINE_COUNT, *_data.COARSE_SHAPE)
    t = np.linspace(math.log(_data.GRID_BOUNDS[0][0]), math.log(_data.GRID_BOUNDS[0][1]), _data.T_COUNT)
    rf = np.linspace(*_data.FINE_BOUNDS[0], _data.FINE_SHAPE[0])
    af = np.linspace(*_data.FINE_BOUNDS[1], _data.FINE_SHAPE[1])
    rc = np.linspace(*_data.GRID_BOUNDS[1], _data.COARSE_SHAPE[0])
    ac = np.linspace(*_data.GRID_BOUNDS[2], _data.COARSE_SHAPE[1])
    return t, (rf, af, fine), (rc, ac, coarse)


def _coordinates(theta_e: float, ratio: float, sine: float):
    if not all(math.isfinite(v) for v in (theta_e, ratio, sine)) or theta_e <= 0 or ratio <= 0 or not 0 <= sine <= 1:
        raise ValueError("require positive finite theta_e, nu/nu_c and pitch sine in [0, 1]")
    angle = math.degrees(math.asin(sine))
    return theta_e, ratio, angle


def _inside(coords):
    # Numeric tolerance only to accommodate roundoff in asin(sin(angle)) at
    # an exact mathematical boundary. No physical extrapolation.
    return all(lo - 1e-12 * max(1.0, abs(lo)) <= v <= hi + 1e-12 * max(1.0, abs(hi))
               for v, (lo, hi) in zip(coords, TABLE_DOMAIN))


def thermal_fit_status(theta_e: float, ratio: float, sin_theta_b: float) -> str:
    """Return 'table', 'cold_risk', 'unsupported_angle' or 'approximate_fit'.

    The cold-risk threshold is the Leung et al. order-unity-error estimate,
    not a hard accuracy limit. 'approximate_fit' does not mean verified.
    The exact parallel angle is not represented by the numerical table.
    """
    coords = _coordinates(theta_e, ratio, sin_theta_b)
    if _inside(coords):
        return "table"
    if sin_theta_b == 0:
        return "unsupported_angle"
    # Evaluate in logarithms to avoid overflow for extreme positive ratios.
    return "cold_risk" if math.log(theta_e) < -.2 * (math.log(ratio) - math.log(sin_theta_b)) else "approximate_fit"


def _weights(grid, x):
    step = (float(grid[-1]) - float(grid[0])) / (len(grid) - 1)
    index = max(0, min(len(grid) - 4, math.ceil((x - float(grid[0])) / step) - 2))
    p = (x - (float(grid[0]) + index * step)) / step
    weights = (
        -(p-1)*(p-2)*(p-3)/6,
        p*(p-2)*(p-3)/2,
        -p*(p-1)*(p-3)/2,
        p*(p-1)*(p-2)/6,
    )
    return index, weights


def thermal_table_log_coefficient(theta_e: float, ratio: float, sin_theta_b: float) -> float:
    """Log of dimensionless j c / (n_e e² ν_c); reject all out-of-domain inputs."""
    coords = _coordinates(theta_e, ratio, sin_theta_b)
    if not _inside(coords):
        raise ValueError("thermal coefficient outside validated numerical table domain")
    # Only boundary roundoff may be clamped.
    bounded = tuple(min(hi, max(lo, v)) for v, (lo, hi) in zip(coords, TABLE_DOMAIN))
    t_axis, fine, coarse = _grid()
    i, w = _weights(t_axis, math.log(bounded[0]))
    value = 0.0
    # Interpolate spatial coordinates within each temperature plane, then
    # interpolate in temperature. The fine-to-coarse stencil is continuous
    # at plane boundaries without a physical-model blend.
    for it in range(i, i + 4):
        if it < _data.FINE_COUNT:
            ratio_axis, angle_axis, values = fine
            slice_index = it
        else:
            ratio_axis, angle_axis, values = coarse
            slice_index = it - _data.FINE_COUNT
        j, y = _weights(ratio_axis, bounded[1])
        k, z = _weights(angle_axis, bounded[2])
        value += w[it-i] * float(np.einsum("j,k,jk", y, z, values[slice_index, j:j+4, k:k+4]))
    return value


def thermal_table_coefficients(nu_hz: float, n_e: float, theta_e: float,
                               b_gauss: float, sin_theta_b: float) -> tuple[float, float]:
    """Return (j in cgs per Hz per sr, alpha in cm⁻¹), with no extrapolation.

    Classical incoherent magnetobremsstrahlung in a weakly dispersive plasma;
    the caller must establish that regime. Absorption uses exact Kirchhoff.
    """
    if not all(math.isfinite(v) for v in (nu_hz, n_e, theta_e, b_gauss, sin_theta_b)):
        raise ValueError("thermal table parameters must be finite")
    if nu_hz <= 0 or n_e < 0 or b_gauss <= 0:
        raise ValueError("require positive frequency and field and nonnegative density")
    nc = cyclotron_frequency_hz(b_gauss)
    logj = thermal_table_log_coefficient(theta_e, nu_hz / nc, sin_theta_b)
    j = n_e * E_ESU**2 * nc / C_CM_S * math.exp(logj)
    brightness = planck_nu(nu_hz, electron_temperature_k(theta_e))
    if not math.isfinite(j) or brightness <= 0 or not math.isfinite(brightness):
        raise ValueError("thermal table physical coefficient not representable")
    alpha = j / brightness
    if not math.isfinite(alpha):
        raise ValueError("thermal table absorption not representable")
    return j, alpha
