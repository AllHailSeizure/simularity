"""Fluid-state and emission contracts for volumetric transfer.

The unpolarized integrator never inspects a plasma model. It asks a
:class:`TransferMedium` for a :class:`FluidState` and for comoving
``(j_ν, α_ν)``. A later polarized solver can reuse the same fluid
contract: four-velocity, density, temperature and magnetic four-vector
are already part of :class:`FluidState`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


def _as_four_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (4,):
        raise ValueError(f"{name} must have four components")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class FluidState:
    """Local plasma sample in Cartesian Kerr–Schild coordinates.

    ``u_up`` is the fluid four-velocity. ``b_up`` is the magnetic
    four-vector in the same chart; unpolarized models may leave it zero.
    ``n_e`` is the electron density in cm⁻³ when a physical density is
    defined, otherwise a dimensionless proxy. ``theta_e`` is the
    dimensionless electron temperature ``k T_e / m_e c²``.
    """

    x: float
    y: float
    z: float
    u_up: np.ndarray
    n_e: float = 0.0
    theta_e: float = 0.0
    b_up: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def __post_init__(self) -> None:
        object.__setattr__(self, "u_up", _as_four_vector(self.u_up, "u_up"))
        object.__setattr__(self, "b_up", _as_four_vector(self.b_up, "b_up"))
        if not all(math.isfinite(v) for v in (self.x, self.y, self.z, self.n_e, self.theta_e)):
            raise ValueError("fluid-state coordinates and scalars must be finite")
        if self.n_e < 0.0:
            raise ValueError("density must be non-negative")


@dataclass(frozen=True)
class TransferCoefficients:
    """Comoving unpolarized transfer coefficients at one frequency."""

    j_nu: float
    alpha_nu: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.j_nu) or not math.isfinite(self.alpha_nu):
            raise ValueError("transfer coefficients must be finite")
        if self.alpha_nu < 0.0:
            raise ValueError("absorptivity must be non-negative")


class TransferMedium(Protocol):
    """Evaluator contract shared by analytic tests and later plasma models."""

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        """Return the local fluid sample at a Cartesian event."""

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        """Comoving ``(j_ν, α_ν)`` at the fluid-frame frequency ``ν`` in Hz."""


class EmissionModel(Protocol):
    """Alias kept for callers that speak in emission-model language."""

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        """Comoving ``(j_ν, α_ν)`` at the fluid-frame frequency ``ν`` in Hz."""


def require_transfer_geometry(geometry, medium, observer=None) -> None:
    """Reject inconsistent documented spacetime metadata before tracing.

    Custom geometry-free evaluators remain supported. Built-in geometries
    are compared by their values rather than object identity.
    """
    from simularity.ks.geometry import Geometry
    from simularity.transfer.gold2020 import GoldAnalyticMedium

    if observer is not None and observer.geometry != geometry:
        raise ValueError("transfer observer and propagation geometry must match")
    if isinstance(medium, GoldAnalyticMedium) and medium.geometry() != geometry:
        raise ValueError("transfer medium and propagation geometry must match")
    for component in (
        medium, getattr(medium, "plasma", None),
        getattr(medium, "emission", None), getattr(medium, "_emission", None),
    ):
        declared = getattr(component, "geometry", None)
        if isinstance(declared, Geometry) and declared != geometry:
            raise ValueError("transfer medium or emission and propagation geometry must match")
