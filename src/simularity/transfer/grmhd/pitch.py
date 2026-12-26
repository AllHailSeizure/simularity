"""Covariant fluid-frame pitch angle for GRMHD radiative transfer.

The unpolarized integrator supplies a Cartesian Kerr–Schild covariant
wavevector ``k_μ`` and a :class:`~simularity.transfer.fluid.FluidState`.
The fluid-frame frequency is proportional to ``−k_μ u^μ``. The pitch
angle between the photon and the magnetic field in that frame is

    cos θ_B = (k_μ b^μ) / ((−k_μ u^μ) √(b_μ b^μ)),
    sin θ_B = √max(0, 1 − cos² θ_B).

``b² ≤ 0`` and a vanishing frequency ratio return ``sin θ_B = 0``.
The cosine is clamped to ``[−1, 1]`` so a photon travelling along
``b^μ`` yields ``sin θ_B = 0`` without a NaN. Cartesian lengths follow
``geometry.M``; four-vector components stay those of the dump chart, so
the contractions above are unchanged at corresponding events.
"""

from __future__ import annotations

import math

import numpy as np

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.fluid import FluidState


def _four(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (4,):
        raise ValueError(f"{name} must have four components")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def fluid_frame_frequency_ratio(k_cov: np.ndarray, u_up: np.ndarray) -> float:
    """``ν_em / ν_unit = −k_μ u^μ`` for a camera-normalised wavevector."""
    k_cov = _four(k_cov, "k_cov")
    u_up = _four(u_up, "u_up")
    ratio = -float(k_cov @ u_up)
    if not math.isfinite(ratio):
        return 0.0
    return ratio


def magnetic_norm_squared(
    geometry: Geometry, x: float, y: float, z: float, b_up: np.ndarray
) -> float:
    """``b_μ b^μ`` in Cartesian Kerr–Schild coordinates."""
    b_up = _four(b_up, "b_up")
    gcov = metric(geometry, x, y, z)
    value = float(b_up @ gcov @ b_up)
    if not math.isfinite(value):
        return 0.0
    return value


def pitch_angle_cosine(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    k_cov: np.ndarray,
    u_up: np.ndarray,
    b_up: np.ndarray,
) -> float:
    """Comoving ``cos θ_B`` from the Lorentz-invariant contraction.

    Returns ``0`` when ``b² ≤ 0`` or the fluid-frame frequency vanishes.
    """
    k_cov = _four(k_cov, "k_cov")
    u_up = _four(u_up, "u_up")
    b_up = _four(b_up, "b_up")
    b2 = magnetic_norm_squared(geometry, x, y, z, b_up)
    if b2 <= 0.0:
        return 0.0
    nu_ratio = fluid_frame_frequency_ratio(k_cov, u_up)
    if nu_ratio <= 0.0:
        return 0.0
    cosine = float(k_cov @ b_up) / (nu_ratio * math.sqrt(b2))
    if not math.isfinite(cosine):
        return 0.0
    return max(-1.0, min(1.0, cosine))


def grmhd_pitch_angle_sine(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    k_cov: np.ndarray,
    u_up: np.ndarray,
    b_up: np.ndarray,
) -> float:
    """Comoving ``sin θ_B``, guarded at ``b² ≤ 0`` and ``k ∥ b``."""
    b2 = magnetic_norm_squared(geometry, x, y, z, b_up)
    if b2 <= 0.0:
        return 0.0
    nu_ratio = fluid_frame_frequency_ratio(k_cov, u_up)
    if nu_ratio <= 0.0:
        return 0.0
    cosine = pitch_angle_cosine(geometry, x, y, z, k_cov, u_up, b_up)
    sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return max(0.0, min(1.0, sine))


def fluid_pitch_angle_sine(
    geometry: Geometry, fluid: FluidState, k_cov: np.ndarray
) -> float:
    """``sin θ_B`` of a :class:`FluidState` sample."""
    return grmhd_pitch_angle_sine(
        geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, fluid.b_up
    )
