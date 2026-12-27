"""Magnetized FluidState adapter for GRMHD dumps.

The plasma returns a :class:`~simularity.transfer.fluid.FluidState` and
nothing else. Emission is a pluggable electron-distribution evaluator
(thermal synchrotron by default), and the unpolarized integrator never
inspects the dump layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.grmhd.coords import cartesian_to_native
from simularity.transfer.grmhd.emission import bind_electron_distribution
from simularity.transfer.grmhd.hdf5 import GrmhdDump, read_dump
from simularity.transfer.grmhd.interp import interpolate_primitives
from simularity.transfer.grmhd.pitch import fluid_pitch_angle_sine
from simularity.transfer.grmhd.plasma import (
    DEFAULT_R_HIGH,
    DEFAULT_R_LOW,
    DEFAULT_SIGMA_CUT,
    GAMMA_ELECTRON,
    GAMMA_PROTON,
    CodeUnits,
    cartesian_four_vectors,
    electron_theta,
    magnetization,
    plasma_beta,
    temperature_ratio,
)
from simularity.transfer.units import M87_MASS_MSUN

_VACUUM_U = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("GRMHD adapter parameters must be finite")


def _normalize_timelike(
    geometry: Geometry, x: float, y: float, z: float, u_up: np.ndarray
) -> np.ndarray:
    gcov = metric(geometry, x, y, z)
    norm = float(u_up @ gcov @ u_up)
    if not math.isfinite(norm) or norm >= 0.0:
        raise ValueError("four-velocity is not timelike")
    return u_up / math.sqrt(-norm)


def _project_orthogonal(
    geometry: Geometry, x: float, y: float, z: float, b_up: np.ndarray, u_up: np.ndarray
) -> np.ndarray:
    gcov = metric(geometry, x, y, z)
    return b_up + float(b_up @ gcov @ u_up) * u_up


@dataclass
class GrmhdPlasma:
    """Interpolated GRMHD plasma on Cartesian Kerr–Schild coordinates.

    Species indices default to relativistic electrons (4/3) and
    nonrelativistic protons (5/3), independent of the dump bulk EOS.
    Specify different species indices explicitly for other heating models.
    """

    dump: GrmhdDump
    geometry: Geometry
    mass_msun: float = M87_MASS_MSUN
    m_unit_g: float = 1.0e26
    r_high: float = DEFAULT_R_HIGH
    r_low: float = DEFAULT_R_LOW
    sigma_cut: float = DEFAULT_SIGMA_CUT
    gamma_electron: float = GAMMA_ELECTRON
    gamma_proton: float = GAMMA_PROTON

    def __post_init__(self) -> None:
        _finite(
            self.mass_msun,
            self.m_unit_g,
            self.r_high,
            self.r_low,
            self.sigma_cut,
            self.gamma_electron,
            self.gamma_proton,
        )
        if self.gamma_electron <= 1.0 or self.gamma_proton <= 1.0:
            raise ValueError("species adiabatic indices must exceed 1")
        if self.sigma_cut <= 0.0:
            raise ValueError("sigma_cut must be positive")
        if self.geometry.flat or self.geometry.charge != 0.0:
            raise ValueError("GRMHD dumps require an uncharged Kerr geometry")
        spin = self.geometry.a / self.geometry.M
        if abs(spin - self.dump.coords.a) > 1.0e-10:
            raise ValueError("geometry spin does not match the dump")
        self.units = CodeUnits(self.mass_msun, self.m_unit_g)

    @classmethod
    def from_file(cls, path, **kwargs) -> "GrmhdPlasma":
        dump = read_dump(path)
        geometry = kwargs.pop("geometry", None)
        if geometry is None:
            geometry = Geometry(1.0, dump.coords.a)
        return cls(dump, geometry, **kwargs)

    def _vacuum(self, x: float, y: float, z: float) -> FluidState:
        return FluidState(x, y, z, _VACUUM_U.copy(), n_e=0.0, theta_e=0.0)

    def native_coordinates(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        return cartesian_to_native(self.dump.coords, self.geometry, x, y, z)

    def _sample_at_native(self, x: float, y: float, z: float):
        """Return the interpolated primitives with the coordinate map used for them."""
        try:
            native = self.native_coordinates(x, y, z)
        except (ValueError, RuntimeError):
            return None
        if not self.dump.contains_native(*native):
            return None
        return native, interpolate_primitives(
            self.dump.primitives, self.dump.startx, self.dump.dx, *native
        )

    def interpolated_primitives(self, x: float, y: float, z: float) -> np.ndarray | None:
        sample = self._sample_at_native(x, y, z)
        return None if sample is None else sample[1]

    def _preflight_emission(
        self, x1: float, x2: float, x3: float, rho: float, uu: float
    ) -> bool:
        return True

    def _emission_allowed(
        self, x: float, y: float, z: float, rho: float, uu: float, u_up: np.ndarray, b2: float
    ) -> bool:
        return magnetization(rho, b2) <= self.sigma_cut

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        # Preserve custom interpolation hooks while reusing the native map
        # for the built-in implementation (including the MAD subclass).
        native = None
        interpolation = self.interpolated_primitives
        if getattr(interpolation, "__func__", None) is _DEFAULT_INTERPOLATION:
            sampled = self._sample_at_native(x, y, z)
            if sampled is None:
                return self._vacuum(x, y, z)
            native, primitives = sampled
        else:
            primitives = interpolation(x, y, z)
            if primitives is None:
                return self._vacuum(x, y, z)
        rho = float(primitives[0])
        uu = float(primitives[1])
        if rho <= 0.0 or not np.all(np.isfinite(primitives)):
            return self._vacuum(x, y, z)
        x1, x2, x3 = native if native is not None else self.native_coordinates(x, y, z)
        if not self._preflight_emission(x1, x2, x3, rho, uu):
            return self._vacuum(x, y, z)
        try:
            u_up, b_up, b2 = cartesian_four_vectors(
                self.dump.coords, self.geometry, x1, x2, x3, primitives
            )
            u_up = _normalize_timelike(self.geometry, x, y, z, u_up)
            b_up = _project_orthogonal(self.geometry, x, y, z, b_up, u_up)
        except (ValueError, np.linalg.LinAlgError):
            return self._vacuum(x, y, z)
        if not self._emission_allowed(x, y, z, rho, uu, u_up, b2):
            return FluidState(x, y, z, u_up, n_e=0.0, theta_e=0.0, b_up=np.zeros(4))
        n_e = self.units.electron_density(rho)
        beta = plasma_beta(uu, b2, self.dump.gamma)
        ratio = temperature_ratio(beta, self.r_high, self.r_low)
        theta_e = electron_theta(
            uu, rho, ratio, self.gamma_proton, gamma_electron=self.gamma_electron
        )
        b_up = b_up * self.units.b_unit
        return FluidState(x, y, z, u_up, n_e=n_e, theta_e=theta_e, b_up=b_up)


_DEFAULT_INTERPOLATION = GrmhdPlasma.interpolated_primitives


@dataclass(frozen=True)
class GrmhdMedium:
    """Transfer adapter: GRMHD fluid plus a pluggable emission evaluator.

    ``emission`` defaults to thermal synchrotron. Any object with
    ``coefficients(fluid, k_cov, nu_hz)``, or a callable with that
    signature, can be supplied so a later non-thermal distribution does
    not touch the core integrator.
    """

    plasma: GrmhdPlasma
    emission: object | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "emission",
            bind_electron_distribution(self.emission, self.plasma.geometry),
        )

    @property
    def r_max(self) -> float:
        """Dump outer radius in gravitational units."""
        return float(self.plasma.dump.r_out)

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        return self.plasma.fluid_state(x, y, z)

    def pitch_angle_sine(self, fluid: FluidState, k_cov: np.ndarray) -> float:
        """Fluid-frame ``sin θ_B`` from ``k_μ`` and ``b^μ``."""
        return fluid_pitch_angle_sine(self.plasma.geometry, fluid, k_cov)

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        return self.emission.coefficients(fluid, k_cov, nu_hz)


def grmhd_medium(path, **kwargs) -> GrmhdMedium:
    """Build a GRMHD transfer medium from a dump path and plasma keywords."""
    emission = kwargs.pop("emission", None)
    plasma = GrmhdPlasma.from_file(path, **kwargs)
    return GrmhdMedium(plasma, emission=emission)
