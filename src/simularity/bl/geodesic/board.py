"""Labelled checkerboard on the asymptotic sky.

Parameters are fixed in ``simularity.bl.geodesic.configs.CHECKERBOARD``. One sky direction maps
to one colour: there is no image-space filter and no supersampling. Captured
pixels are black and unresolved pixels are red, so a dark tile cannot hide
a false shadow.
"""

from __future__ import annotations

import math

from simularity.bl.geodesic.configs import CHECKERBOARD

# 5×7 bitmap, top row first. 1 is ink.
_GLYPHS = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
}

_TILE_THETA = math.pi / CHECKERBOARD["n_theta_tiles"]
_TILE_PHI = 2.0 * math.pi / CHECKERBOARD["n_phi_tiles"]
_POLE = 1e-8
# The label block occupies this fraction of the tile's azimuthal width.
_LABEL_FRACTION = 0.62


def _wrap_phi(phi: float) -> float:
    two_pi = 2.0 * math.pi
    phi = math.fmod(phi, two_pi)
    if phi < 0.0:
        phi += two_pi
    return phi


def tile_index(theta: float, phi: float) -> tuple[int, int]:
    """Return ``(row, column)``. The boundary belongs to the upper tile."""
    row = int(math.floor(theta / _TILE_THETA))
    row = min(CHECKERBOARD["n_theta_tiles"] - 1, max(0, row))
    col = int(math.floor(_wrap_phi(phi) / _TILE_PHI))
    col = min(CHECKERBOARD["n_phi_tiles"] - 1, max(0, col))
    return row, col


def _label_hit(theta: float, phi: float, row: int, col: int) -> bool:
    text = f"R{row}C{col}"
    # Cells: 5 per glyph, plus one blank column between glyphs.
    width_cells = 5 * len(text) + (len(text) - 1)
    unit = _LABEL_FRACTION * _TILE_PHI / width_cells
    theta_c = (row + 0.5) * _TILE_THETA
    phi_c = (col + 0.5) * _TILE_PHI
    dphi = _wrap_phi(phi - phi_c + math.pi) - math.pi
    dth = theta - theta_c
    u = dphi / unit + width_cells / 2.0
    v = dth / unit + 3.5  # 7 rows, centred
    cu = int(math.floor(u))
    cv = int(math.floor(v))
    if cv < 0 or cv >= 7 or cu < 0 or cu >= width_cells:
        return False
    # Walk glyphs and the single-cell gaps.
    cursor = 0
    for index, char in enumerate(text):
        if cursor <= cu < cursor + 5:
            bit = _GLYPHS[char][cv][cu - cursor]
            return bit == "1"
        cursor += 5
        if index != len(text) - 1:
            if cu == cursor:
                return False
            cursor += 1
    return False


def sky_colour(theta: float | None, phi: float | None, ray_class: str) -> tuple[int, int, int]:
    """8-bit RGB for one asymptotic direction, or for a non-escaped ray."""
    if ray_class == "critical":
        return (255, 190, 0)
    if ray_class == "unresolved":
        return CHECKERBOARD["unresolved_rgb"]
    if ray_class == "captured":
        return CHECKERBOARD["captured_rgb"]
    if theta is None or phi is None or not math.isfinite(theta) or not math.isfinite(phi):
        return CHECKERBOARD["unresolved_rgb"]
    if min(theta, math.pi - theta) < _POLE:
        return CHECKERBOARD["pole_rgb"]
    row, col = tile_index(theta, phi)
    if (row + col) % 2 == 0 and _label_hit(theta, phi, row, col):
        return CHECKERBOARD["label_rgb"]
    if (row + col) % 2 == 0:
        return CHECKERBOARD["light_tile_rgb"]
    return CHECKERBOARD["dark_tile_rgb"]


def class_value(ray_class: str) -> int:
    if ray_class == "critical":
        return 64
    if ray_class == "captured":
        return 0
    if ray_class == "unresolved":
        return 128
    return 255
