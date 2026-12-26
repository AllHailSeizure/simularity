"""Pluggable electron-distribution emissivity for GRMHD transfer.

The core integrator never inspects the electron distribution. It asks an
emission evaluator for comoving ``(j_ν, α_ν)``. Thermal synchrotron with
the Mościbrodzka ``R_high`` / ``R_low`` temperatures is the default; a
later non-thermal κ-electron model can implement the same protocol
without changing the GRMHD transfer path.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from simularity.ks.geometry import Geometry
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.synchrotron import (
    KappaSynchrotronEmission,
    ThermalSynchrotronEmission,
)


class ElectronDistribution(Protocol):
    """Comoving unpolarized ``(j_ν, α_ν)`` from a fluid sample."""

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        """Return emissivity and absorptivity at the fluid-frame frequency."""


class CallableElectronDistribution:
    """Adapter that accepts a callable or a coefficients object."""

    def __init__(self, evaluator) -> None:
        if evaluator is None:
            raise ValueError("electron-distribution evaluator is required")
        self.evaluator = evaluator

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        if hasattr(self.evaluator, "coefficients"):
            result = self.evaluator.coefficients(fluid, k_cov, nu_hz)
        elif callable(self.evaluator):
            result = self.evaluator(fluid, k_cov, nu_hz)
        else:
            raise TypeError(
                "electron distribution must be callable or expose coefficients()"
            )
        return _as_coefficients(result)


def _as_coefficients(result) -> TransferCoefficients:
    if isinstance(result, TransferCoefficients):
        return result
    if isinstance(result, tuple) and len(result) == 2:
        return TransferCoefficients(float(result[0]), float(result[1]))
    if isinstance(result, dict) and "j_nu" in result and "alpha_nu" in result:
        return TransferCoefficients(float(result["j_nu"]), float(result["alpha_nu"]))
    raise TypeError(
        "electron distribution must return TransferCoefficients, (j_nu, alpha_nu), "
        "or a mapping with those keys"
    )


def bind_electron_distribution(
    emission, geometry: Geometry
) -> ElectronDistribution:
    """Default to thermal synchrotron; otherwise wrap the supplied evaluator."""
    if emission is None:
        return ThermalSynchrotronEmission(geometry)
    if isinstance(emission, CallableElectronDistribution):
        return emission
    if hasattr(emission, "coefficients"):
        return emission
    if callable(emission):
        return CallableElectronDistribution(emission)
    raise TypeError(
        "electron distribution must be callable or expose coefficients()"
    )


def thermal_synchrotron_distribution(geometry: Geometry) -> ThermalSynchrotronEmission:
    """Default thermal synchrotron evaluator bound to one spacetime."""
    return ThermalSynchrotronEmission(geometry)


def kappa_synchrotron_distribution(
    geometry: Geometry, kappa: float, kappa_width: float | None = None
) -> KappaSynchrotronEmission:
    """Kappa-distribution synchrotron evaluator bound to one spacetime."""
    return KappaSynchrotronEmission(geometry, kappa, kappa_width)
