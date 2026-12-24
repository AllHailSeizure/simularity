"""Configurations C0–C9 and frozen reproducibility parameters.

All angles in the public tables are degrees; values stored here are radians
except where a field name ends in ``_deg``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Configuration:
    """One Boyer–Lindquist camera configuration.

    ``M``, ``a`` and ``charge`` are in geometrized units. C0 uses a fiducial length with
    ``M = a = 0`` and ``r_o = 50`` fiducial units.
    """

    name: str
    spacetime: str
    M: float
    a: float
    r_o: float
    theta_o: float
    fov: float
    phi_o: float = 0.0
    charge: float = 0.0

    @property
    def a_star(self) -> float:
        if self.M == 0.0:
            return 0.0
        return self.a / self.M

    @property
    def flat(self) -> bool:
        return self.M == self.a == self.charge == 0.0


def _deg(value: float) -> float:
    return math.radians(value)


# Decimal strings are the exact inputs. Floats below are the binary64 values
# of those decimals (0.5 and 0.9 are not dyadic, which the reference converts
# from decimal text, not from a pre-rounded product).
CONFIGS: dict[str, Configuration] = {
    "C0": Configuration("C0", "flat", 0.0, 0.0, 50.0, _deg(90.0), _deg(60.0)),
    "C1": Configuration("C1", "schwarzschild", 1.0, 0.0, 50.0, _deg(90.0), _deg(60.0)),
    "C2": Configuration("C2", "schwarzschild", 1.0, 0.0, 10.0, _deg(90.0), _deg(120.0)),
    "C3": Configuration("C3", "kerr", 1.0, 0.9, 50.0, _deg(90.0), _deg(60.0)),
    "C4": Configuration("C4", "kerr", 1.0, 0.9, 10.0, _deg(90.0), _deg(120.0)),
    "C5": Configuration("C5", "kerr", 1.0, -0.9, 50.0, _deg(90.0), _deg(60.0)),
    "C6": Configuration("C6", "kerr", 1.0, 0.9, 50.0, _deg(60.0), _deg(60.0)),
    "C7": Configuration("C7", "kerr", 1.0, 0.9, 50.0, _deg(5.0), _deg(60.0)),
    "C8": Configuration("C8", "kerr", 1.0, 0.5, 50.0, _deg(90.0), _deg(60.0)),
    "C9": Configuration("C9", "kerr", 1.0, 0.5, 50.0, _deg(60.0), _deg(60.0)),
}

CONFIG_ORDER = tuple(f"C{i}" for i in range(10))

# Horizontal image angles of the critical curve, in degrees. Recomputed with
# the continuous photon-shell bisection at image azimuth 0 and π. A uniform
# azimuth table shifts the prograde tip by much more than the last digit.
# Image +x is +e_(φ); the photon-direction n_φ angle is the opposite sign.
CRITICAL_EXTENTS_DEG = {
    "C6": {"image_x_neg": -3.514053811404714, "image_x_pos": 7.3810689112702015},
    "C7": {"image_x_neg": -5.327817264300202, "image_x_pos": 5.724213238412501},
    "C9": {"image_x_neg": -4.775952805881982, "image_x_pos": 6.735779373715285},
}

# Geometric capture counts from Audit 3, Bonus 4. Independent of the integrator.
GEOMETRIC_CAPTURE = {
    "C0": {512: 0, 1024: 0},
    "C1": {512: 6456, 1024: 25904},
    "C2": {512: 18916, 1024: 75640},
    "C3": {512: 6080, 1024: 24346},
    "C4": {512: 18662, 1024: 74646},
    "C5": {512: 6080, 1024: 24346},
    "C6": {512: 6002, 1024: 24010},
    "C7": {512: 5788, 1024: 23160},
    "C8": {512: 6372, 1024: 25512},
    "C9": {512: 6350, 1024: 25416},
}

# Checkerboard painted on the distant sky. Fixed so two runs encode the same PNG.
CHECKERBOARD = {
    "phi_o": 0.0,
    "orientation": (
        "Sky polar angle theta_inf is the Boyer-Lindquist colatitude at infinity. "
        "Sky azimuth phi_inf increases in the coordinate +phi direction. "
        "phi_o = 0 for every configuration."
    ),
    "n_phi_tiles": 12,
    "n_theta_tiles": 6,
    "seam": (
        "phi is reduced into [0, 2*pi) by a floor modulus. A boundary belongs to "
        "the tile on its upper side; phi = 0 and phi = 2*pi are the same edge and "
        "belong to tile 0."
    ),
    "pole_rule": (
        "If min(theta, pi-theta) < 1e-8 rad the pixel is the pole colour and is "
        "not assigned a phi tile. Crossing a pole in the integrator adds pi to phi."
    ),
    "labels": (
        "Each light tile carries the bitmap label R{row}C{col} centred on the tile, "
        "drawn in angular coordinates with a 5x7 bitmap font. No image-space filtering."
    ),
    "sampling": "one ray at the pixel centre; no supersampling and no reconstruction filter",
    "encoding": "8-bit RGB PNG, lossless, no gamma transform",
    "light_tile_rgb": (230, 230, 230),
    "dark_tile_rgb": (40, 40, 40),
    "label_rgb": (10, 10, 10),
    "captured_rgb": (0, 0, 0),
    "unresolved_rgb": (255, 0, 0),
    "pole_rgb": (255, 0, 255),
    "class_mask": "separate PNG, escaped=255, captured=0, critical=64, unresolved=128",
}

# Validation integrator candidates. SciPy may raise rtol to 100 * eps.
VALIDATION_RTOL = 1e-13
VALIDATION_ATOL = 1e-14

# V4 compares a 100x rtol tightening at fixed atol. Both ends sit above the
# SciPy floor 100*eps ≈ 2.22e-14, so the factor of 100 is the effective one.
V4_RTOL_LOOSE = 1e-11
V4_RTOL_TIGHT = 1e-13

# R5 printed fixtures (M = 1, phi_o = 0). Higher-precision regenerations live
# next to the reference and are compared before the renderer is certified.
R5_FIXTURES = (
    {"config": "C3", "x": "0.2", "y": "0", "theta": "1.570796326794897", "phi": "3.653524646492817"},
    {"config": "C5", "x": "-0.2", "y": "0", "theta": "1.570796326794897", "phi": "-3.653524646492817"},
    {"config": "C4", "x": "0.8", "y": "0", "theta": "1.570796326794897", "phi": "4.306769405211392"},
    {"config": "C6", "x": "0.2", "y": "0.1", "theta": "2.224071138588914", "phi": "3.518663482525494"},
    {"config": "C7", "x": "0.2", "y": "0.1", "theta": "2.882922289998577", "phi": "4.831790922257473"},
    {"config": "C9", "x": "0.2", "y": "0.1", "theta": "2.212654221801165", "phi": "3.485980194653607"},
)

R1_TABLE = (
    # alpha_deg, b/M, delta_phi
    (6, "5.334195804", "6.32074458745"),
    (10, "8.861446459", "3.68021705449"),
    (30, "25.51551815", "2.78484784377"),
    (90, "51.03103631", "1.61242431224"),
    (120, "44.19417382", "1.07108756139"),
    (170, "8.861446459", "0.178141371174"),
)
