"""Jet-sheath selection for the Illinois KHARMA v3 MAD GRMHD library.

This is a phenomenological emission mask, not a new GRMHD solver or a
claim that every zone above a floor is free from numerical contamination.
The geometric floor prescription and magnetization ceiling are those of
Dhruv et al. (2025), ApJS 277, 16, Appendix C
(https://doi.org/10.3847/1538-4365/adaea6). Sampled density and internal
energy must lie safely above the respective radial floors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.grmhd.coords import native_to_ks
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.grmhd.plasma import magnetization

V3_DENSITY_FLOOR = 1.0e-5
V3_ENERGY_FLOOR = 1.0e-7
V3_SIGMA_CEILING = 100.0


@dataclass
class MadJetSheathPlasma(GrmhdPlasma):
    """Radiating subset of a MAD snapshot, with the usual R_high/R_low heating.

    The unbound criterion uses fluid specific enthalpy h = 1 + gamma * UU/RHO
    and the covariant time component of the fluid four-velocity: -h*u_t > 1.
    Only samples within the open sigma interval may emit. A configurable
    polar-axis exclusion is in physical KS colatitude radians, not native
    coordinate X2. Floor safety factors multiply the published geometric
    floors in code units, independent of physical M_unit scaling.

    The selected fluid supplies the same FluidState contract as the ordinary
    GRMHD plasma. The electron distribution (thermal or nonthermal) is
    supplied by the caller independently.
    """

    # Keep the inherited sigma_cut diagnostic synchronized with sigma_max;
    # this model has an explicit two-sided magnetization window.
    sigma_cut: float = field(init=False, default=10.0)
    sigma_min: float = 0.1
    sigma_max: float = 10.0
    polar_axis_min_rad: float = math.radians(2.0)
    density_floor_factor: float = 2.0
    energy_floor_factor: float = 2.0

    def __post_init__(self) -> None:
        values = (
            self.sigma_min, self.sigma_max, self.polar_axis_min_rad,
            self.density_floor_factor, self.energy_floor_factor,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("MAD jet-sheath cut parameters must be finite")
        if not 0.0 <= self.sigma_min < self.sigma_max <= V3_SIGMA_CEILING:
            raise ValueError("require 0 <= sigma_min < sigma_max <= 100")
        if not 0.0 < self.polar_axis_min_rad < math.pi / 2:
            raise ValueError("polar_axis_min_rad must be in (0, pi/2)")
        if self.density_floor_factor < 1.0 or self.energy_floor_factor < 1.0:
            raise ValueError("floor safety factors must be at least 1")
        if not math.isfinite(self.dump.gamma) or self.dump.gamma <= 1.0:
            raise ValueError("MAD jet-sheath enthalpy requires gamma > 1")
        if self.r_high <= 0.0 or self.r_low <= 0.0 or self.gamma_electron <= 1.0:
            raise ValueError('MAD sheath heating requires positive R_high/R_low and gamma_electron > 1')
        if self.geometry.charge != 0.0:
            raise ValueError('MAD GRMHD snapshots require uncharged Kerr geometry')
        self.sigma_cut = self.sigma_max
        super().__post_init__()

    def _preflight_emission(
        self, x1: float, x2: float, x3: float, rho: float, uu: float
    ) -> bool:
        r, theta, _ = native_to_ks(self.dump.coords, x1, x2, x3)
        if not math.isfinite(r) or r <= 0.0:
            return False
        if not self.polar_axis_min_rad < theta < math.pi - self.polar_axis_min_rad:
            return False
        rho_floor = self.density_floor_factor * V3_DENSITY_FLOOR * r**(-1.5)
        uu_floor = self.energy_floor_factor * V3_ENERGY_FLOOR * r**(-2.5)
        return rho > rho_floor and uu > uu_floor

    def _emission_allowed(
        self, x: float, y: float, z: float, rho: float, uu: float, u_up: np.ndarray, b2: float
    ) -> bool:
        sigma = magnetization(rho, b2)
        if not self.sigma_min < sigma < self.sigma_max:
            return False
        u_t = float(metric(self.geometry, x, y, z)[0] @ u_up)
        h = 1.0 + self.dump.gamma * uu / rho
        bernoulli = -h * u_t
        return math.isfinite(bernoulli) and bernoulli > 1.0

    def sheath_metadata(self) -> dict:
        """Record the local emission selection and heating used by a run."""
        return {
            "criterion": "-h*u_t > 1",
            "sigma_min": float(self.sigma_min),
            "sigma_max": float(self.sigma_max),
            "polar_axis_min_rad": float(self.polar_axis_min_rad),
            "density_floor_factor": float(self.density_floor_factor),
            "energy_floor_factor": float(self.energy_floor_factor),
            "density_floor": V3_DENSITY_FLOOR,
            "density_floor_power": -1.5,
            "energy_floor": V3_ENERGY_FLOOR,
            "energy_floor_power": -2.5,
            "R_high": float(self.r_high),
            "R_low": float(self.r_low),
            "gamma_electron": float(self.gamma_electron),
            "gamma_proton": float(self.gamma_proton),
            "gamma_bulk": float(self.dump.gamma),
        }


@dataclass(frozen=True)
class MadJetSheathMedium(GrmhdMedium):
    """GRMHD jet sheath using any compatible electron distribution."""

    plasma: MadJetSheathPlasma

    def __post_init__(self) -> None:
        if not isinstance(self.plasma, MadJetSheathPlasma):
            raise ValueError('MAD jet-sheath medium requires MadJetSheathPlasma')
        super().__post_init__()

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        # A rejected zone is a true emission/absorption mask, even if a
        # caller supplies an evaluator that does not check zero density.
        if fluid.n_e <= 0.0 or fluid.theta_e <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        return super().coefficients(fluid, k_cov, nu_hz)


def mad_jet_sheath_medium(path, *, verify_pinned: bool = True, **kwargs) -> MadJetSheathMedium:
    """Load the pinned MAD dump and bind a caller-supplied electron distribution.

    Without an explicit emission evaluator this uses thermal synchrotron.
    A nonthermal kappa evaluator can be supplied through the same protocol;
    neither the fluid selection nor the dump reader depends on its implementation.
    For a different, independently verified iharm-layout dump, pass
    ``verify_pinned=False`` explicitly (the v3 floor prescription still applies).
    """
    emission = kwargs.pop("emission", None)
    if verify_pinned:
        from simularity.transfer.grmhd.mad_provenance import read_verified_sample

        dump = read_verified_sample(path)
        geometry = kwargs.pop("geometry", None)
        if geometry is None:
            geometry = Geometry(1.0, dump.coords.a)
        plasma = MadJetSheathPlasma(dump, geometry, **kwargs)
    else:
        plasma = MadJetSheathPlasma.from_file(path, **kwargs)
    return MadJetSheathMedium(plasma, emission=emission)
