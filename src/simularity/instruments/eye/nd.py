"""Neutral-density attenuation for the finite-observer eye camera.

Optical density ``ND`` runs from ``0`` (bare eye) through ``8``
(solar / welding visor). Transmission is ``10 ** (-ND)``. Named
presets cover bare-eye, sunglasses and solar/welding visor settings.
Camera ND stays outside ``config.json`` and ``manifest_json``.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

ND_MIN = 0.0
ND_MAX = 8.0

ND_PRESETS: Mapping[str, float] = {
    "bare_eye": 0.0,
    "bare-eye": 0.0,
    "sunglasses": 1.0,
    "solar_visor": 5.0,
    "solar-visor": 5.0,
    "welding_visor": 8.0,
    "welding-visor": 8.0,
    "solar_welding_visor": 8.0,
}


def resolve_nd(nd) -> float:
    """Return a finite optical density in ``[0, 8]``.

    ``nd`` may be a number or a named preset such as ``bare_eye``,
    ``sunglasses``, ``solar_visor`` or ``welding_visor``.
    """
    if isinstance(nd, str):
        key = nd.strip().lower().replace(" ", "_")
        if key not in ND_PRESETS:
            raise ValueError(f"unknown ND preset: {nd}")
        value = float(ND_PRESETS[key])
    else:
        try:
            value = float(nd)
        except (TypeError, ValueError) as exc:
            raise ValueError("ND must be a finite number or a named preset") from exc
    if not math.isfinite(value):
        raise ValueError("ND must be a finite number or a named preset")
    if value < ND_MIN or value > ND_MAX:
        raise ValueError("ND must lie between 0 and 8")
    return value


def nd_transmission(nd) -> float:
    """Intensity transmission ``10 ** (-ND)``."""
    return 10.0 ** (-resolve_nd(nd))


def apply_nd(values, nd):
    """Attenuate a radiometric field by the ND transmission."""
    return np.asarray(values, dtype=float) * nd_transmission(nd)
