"""Convert every reference input once, at the working precision.

Binary64 values are accepted only through their shortest decimal
representation when that representation round-trips, and otherwise through
the exact binary value. Configuration parameters that were specified as
decimals (``0.9``, ``0.2``) must be passed as strings or as exact mpmath
numbers so a float ``a`` is never multiplied in before the conversion.
"""

from __future__ import annotations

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
