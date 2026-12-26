"""Pure ingoing Kerr-Schild frame states and tetrad orthonormality.

A stored frame never carries exterior Boyer-Lindquist camera keys.
The metric used for the Gram check is the Cartesian Kerr-Schild metric
at ``(x, y, z)`` with the frame's scene mass, spin and charge.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from simularity.ks.geometry import ETA, Geometry, kerr_radius, metric
from simularity.sequence.schema import TETRAD_KEYS, SequenceError, validate_frame

# Camera construction already demands 1e-10; keep the same gate here.
TETRAD_ATOL = 1e-10


def scene_geometry(scene: Mapping[str, Any] | None = None) -> Geometry:
    """Build the Kerr-Newman geometry recorded on a frame scene."""
    payload = {} if scene is None else dict(scene)
    mass = float(payload.get("M", 1.0))
    spin = float(payload.get("spin", 0.0))
    charge = float(payload.get("charge", 0.0))
    return Geometry(mass, spin, charge)


def frame_tetrad(frame: Mapping[str, Any]) -> np.ndarray:
    """Return the 4x4 tetrad with rows ``(u, e1, e2, e3)``."""
    validated = validate_frame(frame)
    return np.vstack([np.asarray(validated[key], dtype=float) for key in TETRAD_KEYS])


def tetrad_gram(frame: Mapping[str, Any]) -> np.ndarray:
    """Return ``g_{μν} e_a^μ e_b^ν`` for the frame tetrad, including ``u``."""
    validated = validate_frame(frame)
    geometry = scene_geometry(validated["scene"])
    g = metric(geometry, validated["x"], validated["y"], validated["z"])
    tetrad = np.vstack([np.asarray(validated[key], dtype=float) for key in TETRAD_KEYS])
    return tetrad @ g @ tetrad.T


def tetrad_residual(frame: Mapping[str, Any]) -> float:
    """Maximum absolute departure of the tetrad Gram matrix from ``η``."""
    gram = tetrad_gram(frame)
    return float(np.max(np.abs(gram - ETA)))


def check_tetrad_orthonormal(frame: Mapping[str, Any], *, atol: float = TETRAD_ATOL) -> float:
    """Raise ``SequenceError`` unless the KS tetrad is orthonormal.

    Checks ``g_{μν} u^μ u^ν = -1`` and ``g_{μν} e_a^μ e_b^ν = η_{ab}``.
    """
    residual = tetrad_residual(frame)
    if residual > atol:
        raise SequenceError(
            f"Kerr-Schild tetrad is not orthonormal (residual {residual:.3e} > {atol:.3e})"
        )
    return residual


def check_sequence_tetrads(sequence: Mapping[str, Any], *, atol: float = TETRAD_ATOL) -> list[float]:
    """Validate every frame tetrad in a sequence document."""
    from simularity.sequence.schema import validate_sequence

    validated = validate_sequence(sequence)
    return [check_tetrad_orthonormal(frame, atol=atol) for frame in validated["frames"]]


def frame_kerr_radius(frame: Mapping[str, Any]) -> float:
    """Boyer-Lindquist radius of a stored KS event, for diagnostics only."""
    validated = validate_frame(frame)
    geometry = scene_geometry(validated["scene"])
    return kerr_radius(validated["x"], validated["y"], validated["z"], geometry.a)
