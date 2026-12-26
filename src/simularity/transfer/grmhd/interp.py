"""Trilinear interpolation of GRMHD primitives on the native dump grid.

Azimuth is periodic. The poles ``θ = 0, π`` are reflecting: scalar
primitives and the radial/azimuthal vector components are even, while the
colatitude components ``U2`` and ``B2`` are odd.
"""

from __future__ import annotations

import math

import numpy as np

# Primitive order: RHO, UU, U1, U2, U3, B1, B2, B3.
POLAR_ODD = (3, 6)


def cell_centers(start: float, dx: float, n: int) -> np.ndarray:
    """Cell-centre native coordinates for one axis."""
    return start + (np.arange(n, dtype=float) + 0.5) * dx


def _reflect_theta(j: int, n2: int) -> tuple[int, float]:
    """Map a possibly ghost θ index back onto the grid."""
    sign = 1.0
    while j < 0 or j >= n2:
        if j < 0:
            j = -1 - j
            sign = -sign
        elif j >= n2:
            j = 2 * n2 - 1 - j
            sign = -sign
    return j, sign


def _wrap_phi(k: int, n3: int) -> int:
    return k % n3


def _bracket(centers: np.ndarray, value: float) -> tuple[int, int, float]:
    """Return neighbouring centre indices and the interpolation weight."""
    n = int(centers.size)
    if n == 1:
        return 0, 0, 0.0
    dx = float(centers[1] - centers[0])
    f = (value - float(centers[0])) / dx
    i0 = math.floor(f)
    weight = f - i0
    return i0, i0 + 1, weight


def _sample_primitive(
    primitives: np.ndarray, i: int, j: int, k: int
) -> np.ndarray:
    n1, n2, n3, _ = primitives.shape
    i_clamped = min(n1 - 1, max(0, i))
    j_mapped, sign = _reflect_theta(j, n2)
    k_wrapped = _wrap_phi(k, n3)
    sample = np.array(primitives[i_clamped, j_mapped, k_wrapped], dtype=float, copy=True)
    if sign < 0.0:
        for index in POLAR_ODD:
            sample[index] = -sample[index]
    return sample


def interpolate_primitives(
    primitives: np.ndarray,
    startx: tuple[float, float, float],
    dx: tuple[float, float, float],
    x1: float,
    x2: float,
    x3: float,
) -> np.ndarray:
    """Trilinear sample of the eight primitives at a native location."""
    primitives = np.asarray(primitives, dtype=float)
    if primitives.ndim != 4 or primitives.shape[-1] < 8:
        raise ValueError("primitives must have shape (n1, n2, n3, n_prim>=8)")
    n1, n2, n3, _ = primitives.shape
    c1 = cell_centers(startx[0], dx[0], n1)
    c2 = cell_centers(startx[1], dx[1], n2)
    # Periodic φ uses the unwrapped native coordinate; centres stay on the dump grid.
    period = dx[2] * n3
    x3_wrapped = startx[2] + math.fmod(x3 - startx[2], period)
    if x3_wrapped < startx[2]:
        x3_wrapped += period
    c3 = cell_centers(startx[2], dx[2], n3)

    i0, i1, t1 = _bracket(c1, x1)
    j0, j1, t2 = _bracket(c2, x2)
    # φ bracket must wrap: if x3 is past the last centre, the neighbour is cell 0.
    if n3 == 1:
        k0, k1, t3 = 0, 0, 0.0
    else:
        f3 = (x3_wrapped - float(c3[0])) / dx[2]
        k0 = math.floor(f3)
        t3 = f3 - k0
        k1 = k0 + 1

    corners = []
    for di, ti in ((i0, 1.0 - t1), (i1, t1)):
        for dj, tj in ((j0, 1.0 - t2), (j1, t2)):
            for dk, tk in ((k0, 1.0 - t3), (k1, t3)):
                weight = ti * tj * tk
                corners.append(weight * _sample_primitive(primitives, di, dj, dk))
    return np.sum(corners, axis=0)
