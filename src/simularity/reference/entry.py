"""Convert every reference input once, at the working precision.

Most floats enter through the shortest round-tripping decimal. Charged
geometry inputs also preserve binary64 distinctions at the spin–charge bound.
Pass specified decimals (``0.9``, ``0.2``) as strings or exact mpmath numbers.
"""

from __future__ import annotations

from fractions import Fraction

import mpmath as mp


def to_mpf(value, dps: int | None = None) -> mp.mpf:
    """Return ``value`` as an mpmath number at the current working precision.

    Strings and integers are converted exactly. Floats are converted with
    ``mp.mpf(repr(value))`` when ``repr`` round-trips, which is the exact
    decimal for the short constants used in the fixtures, and with the exact
    binary value otherwise. The result is the only copy the solver uses.
    """
    if dps is not None:
        mp.mp.dps = dps
    if isinstance(value, mp.mpf):
        return +value
    if isinstance(value, str):
        return mp.mpf(value)
    if isinstance(value, int):
        return mp.mpf(value)
    if isinstance(value, float):
        text = repr(value)
        try:
            if float(text) == value:
                return mp.mpf(text)
        except ValueError:
            pass
        return mp.mpf(value)
    raise TypeError(f"cannot convert {type(value).__name__} at the reference boundary")


def convert_many(values, dps: int) -> tuple:
    mp.mp.dps = dps
    return tuple(to_mpf(v) for v in values)


def geometry_values(M, a, charge, dps: int) -> tuple:
    """Use decimal fixtures as specified and preserve charged float triples.

    Rounding each member of a scaled Pythagorean triple to a separate
    decimal can change which side of the bound it falls on. Preserve the
    binary inputs unless their shortest decimals give exact equality.
    """
    values = (M, a, charge)
    if charge and all(isinstance(x, (int, float)) and mp.isfinite(x) for x in values):
        m, s, q = (Fraction(str(x)) for x in values)
        if m*m != s*s + q*q:
            mp.mp.dps = dps
            return tuple(mp.mpf(x) for x in values)
    return convert_many(values, dps)
