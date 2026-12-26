"""Johnson photometry, Gaia colour transforms, and B-V to T_eff.

Relative flux uses the Pogson scale with Johnson V = 0 as the unit:

    F / F(V=0) = 10 ** (-0.4 V)

Effective temperature follows Ballesteros (2012), EPL 97, 34008:

    T_eff = 4600 K * [1 / (0.92 (B-V) + 1.7) + 1 / (0.92 (B-V) + 0.62)]

Gaia DR3 G and BP-RP map onto Johnson V with the G-V polynomial in
Gaia DR3 documentation Table 5.9 (Riello et al. 2021). B-V uses the
Gaia-team G-B relation combined with that G-V polynomial. Both
transforms are applied only inside the Table 5.10 colour intervals.
"""

from __future__ import annotations

import numpy as np

# Ballesteros (2012) is calibrated on nearby stars with roughly
# -0.4 <= B-V <= 2.0. Outside that interval the formula is left unused.
BV_TEFF_MIN = -0.40
BV_TEFF_MAX = 2.00

# Gaia DR3 Table 5.9: G - V as a cubic in x = BP - RP.
_G_MINUS_V = (-0.02704, 0.01424, -0.2156, 0.01426)

# B-V(x) from (G-V) minus the Gaia-team G-B polynomial.
_B_MINUS_V = (-0.04152, 0.70164, 0.1448, -0.05292, 0.006061)

# Table 5.10 applicability: open intervals on BP-RP.
GAIA_GV_COLOR_MIN = -0.50
GAIA_GV_COLOR_MAX = 5.00
GAIA_GB_COLOR_MIN = -0.50
GAIA_GB_COLOR_MAX = 4.00
# B-V needs both G-V and G-B, so it uses the stricter G-B interval.
GAIA_COLOR_MIN = GAIA_GB_COLOR_MIN
GAIA_COLOR_MAX = GAIA_GB_COLOR_MAX


def _gaia_color_in_range(bp_rp, lo: float, hi: float) -> np.ndarray:
    return np.isfinite(bp_rp) & (bp_rp > lo) & (bp_rp < hi)


def _as_float_array(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def flux_from_magnitude(mag) -> np.ndarray:
    """Relative flux on the Pogson scale, unit at magnitude 0."""
    mag = _as_float_array(mag)
    return np.power(10.0, -0.4 * mag)


def ballesteros_teff(b_v) -> np.ndarray:
    """Ballesteros (2012) effective temperature in kelvin from Johnson B-V.

    Non-finite colours and colours outside ``[BV_TEFF_MIN, BV_TEFF_MAX]``
    return NaN.
    """
    b_v = _as_float_array(b_v)
    teff = np.full(b_v.shape, np.nan, dtype=float)
    valid = np.isfinite(b_v) & (b_v >= BV_TEFF_MIN) & (b_v <= BV_TEFF_MAX)
    x = b_v[valid]
    teff[valid] = 4600.0 * (1.0 / (0.92 * x + 1.7) + 1.0 / (0.92 * x + 0.62))
    return teff


def gaia_g_to_johnson_v(g_mag, bp_rp) -> np.ndarray:
    """Johnson V from Gaia DR3 G and BP-RP (Table 5.9).

    The G-V polynomial is applied only for ``-0.5 < BP-RP < 5``.
    Missing or out-of-range colours keep G as a V proxy.
    """
    g_mag = _as_float_array(g_mag)
    bp_rp = _as_float_array(bp_rp)
    v_mag = np.array(g_mag, dtype=float, copy=True)
    valid = np.isfinite(g_mag) & _gaia_color_in_range(
        bp_rp, GAIA_GV_COLOR_MIN, GAIA_GV_COLOR_MAX
    )
    x = bp_rp[valid]
    g_minus_v = (
        _G_MINUS_V[0]
        + _G_MINUS_V[1] * x
        + _G_MINUS_V[2] * x * x
        + _G_MINUS_V[3] * x * x * x
    )
    v_mag[valid] = g_mag[valid] - g_minus_v
    return v_mag


def gaia_bp_rp_to_b_v(bp_rp) -> np.ndarray:
    """Approximate Johnson B-V from Gaia DR3 BP-RP.

    Valid only where both G-V and G-B apply, ``-0.5 < BP-RP < 4``.
    Missing or out-of-range colours return NaN.
    """
    bp_rp = _as_float_array(bp_rp)
    b_v = np.full(bp_rp.shape, np.nan, dtype=float)
    valid = _gaia_color_in_range(bp_rp, GAIA_GB_COLOR_MIN, GAIA_GB_COLOR_MAX)
    x = bp_rp[valid]
    b_v[valid] = (
        _B_MINUS_V[0]
        + _B_MINUS_V[1] * x
        + _B_MINUS_V[2] * x * x
        + _B_MINUS_V[3] * x * x * x
        + _B_MINUS_V[4] * x * x * x * x
    )
    return b_v
