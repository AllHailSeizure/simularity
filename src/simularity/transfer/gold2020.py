"""Gold et al. (2020) analytic isotropic transfer tests.

The published models specify a Kerr spacetime, a Gaussian density, a
covariant four-velocity with vanishing radial and polar components, and
power-law emissivity and absorptivity. Camera, mass, distance and
frequency follow Section 3.2 of Gold et al., ApJ 897, 148.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.metric import sigma_delta
from simularity.ks.geometry import Geometry
from simularity.ks.trace import bl_colatitude
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.units import GOLD_CN0, GOLD_NU_PIVOT_HZ

GOLD_SPIN_INCLINATION_DEG = 60.0
GOLD_CAMERA_RADIUS_M = 1000.0
GOLD_FAR_CAMERA_RADIUS_M = 1.0e4
GOLD_FOV_M = 30.0
GOLD_PRODUCTION_SIZE = 128
GOLD_HORIZON_GAP_M = 1.0e-4
GOLD_R_MAX_M = 80.0
GOLD_Q = 0.5
GOLD_BETA = 2.5

# Published EXACT total fluxes in jansky (Gold et al. 2020, Table 2).
GOLD_EXACT_FLUX_JY = {
    1: 1.6465,
    2: 1.4360,
    3: 0.4418,
    4: 0.2710,
    5: 0.0255,
}


@dataclass(frozen=True)
class GoldTestSpec:
    """One row of Gold et al. (2020) Table 1, plus shared camera data."""

    index: int
    absorption: float
    spectral_index: float
    scale_height: float
    ell0: float
    spin: float

    @property
    def geometric_mass(self) -> float:
        return 1.0

    def geometry(self) -> Geometry:
        return Geometry(self.geometric_mass, self.spin * self.geometric_mass, 0.0)


GOLD_TESTS = {
    1: GoldTestSpec(1, 0.0, -3.0, 0.0, 0.0, 0.9),
    2: GoldTestSpec(2, 0.0, -2.0, 0.0, 1.0, 0.0),
    3: GoldTestSpec(3, 0.0, 0.0, 10.0 / 3.0, 1.0, 0.9),
    4: GoldTestSpec(4, 1.0e5, 0.0, 10.0 / 3.0, 1.0, 0.9),
    5: GoldTestSpec(5, 1.0e6, 0.0, 100.0 / 3.0, 1.0, 0.9),
}


def gold_test(index: int) -> GoldTestSpec:
    try:
        return GOLD_TESTS[int(index)]
    except KeyError as err:
        raise ValueError("Gold test index must be 1, 2, 3, 4 or 5") from err


def _bl_contravariant_metric(M: float, a: float, r: float, theta: float) -> tuple[float, float, float]:
    """Return Boyer–Lindquist ``(g^{tt}, g^{tφ}, g^{φφ})`` including the axis."""
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)
    sigma, delta = sigma_delta(M, a, r, cos_th, 0.0)
    if sigma == 0.0 or delta == 0.0:
        raise ValueError("metric evaluated on a coordinate singularity")
    a2 = a * a
    r2 = r * r
    big_a = (r2 + a2) ** 2 - delta * a2 * sin_th * sin_th
    gtt = -big_a / (sigma * delta)
    gtphi = -(2.0 * M * a * r) / (sigma * delta)
    if sin_th == 0.0:
        gphph = math.inf
    else:
        gphph = 1.0 / (sigma * sin_th * sin_th) - a2 / (sigma * delta)
    return gtt, gtphi, gphph


def gold_density_ratio(r: float, theta: float, scale_height: float, geometric_mass: float = 1.0) -> float:
    """``n / n0 = exp{ -1/2 [(r / 10 M)² + z²] }`` with ``z = h cos θ``."""
    z = scale_height * math.cos(theta)
    radial = r / (10.0 * geometric_mass)
    return math.exp(-0.5 * (radial * radial + z * z))


def gold_angular_momentum(r: float, theta: float, ell0: float) -> float:
    """Dimensionless Gold profile ℓ/M at radius r/M (Gold et al., Eq. 6)."""
    radius_cyl = r * math.sin(theta)
    if radius_cyl <= 0.0 or ell0 == 0.0:
        return 0.0
    return ell0 * (radius_cyl ** (1.0 + GOLD_Q)) / (1.0 + radius_cyl)


def gold_four_velocity_ks(
    geometry: Geometry, x: float, y: float, z: float, ell0: float
) -> np.ndarray:
    """Cartesian Kerr–Schild four-velocity of the Gold fluid.

    The published covariant velocity is ``u_μ = ū (-1, 0, 0, ℓ)``
    (Gold et al. 2020, Eq. 7). Radial and polar BL components vanish, so
    ``ℓ0 = 0`` is a non-rotating fluid with ``u^r = u^θ = 0``, matching
    Test 1's spacetime-only asymmetry. ``u^T = u^t`` and
    ``(u^x, u^y, u^z) = (-y u^φ, x u^φ, 0)``.
    """
    if geometry.flat:
        raise ValueError("Gold velocity requires positive geometric mass")
    r, theta, _sin_th = bl_colatitude(geometry, x, y, z)
    # The published profile uses lengths in units of M; the BL metric
    # contraction requires coordinate angular momentum with units of length.
    ell = geometry.M * gold_angular_momentum(r / geometry.M, theta, ell0)
    gtt, gtphi, gphph = _bl_contravariant_metric(geometry.M, geometry.a, r, theta)
    if math.isinf(gphph):
        norm = -(gtt)
        u_bar = 1.0 / math.sqrt(norm)
        u_t = u_bar * (-gtt)
        u_phi = u_bar * (-gtphi)
    else:
        quadratic = gtt - 2.0 * gtphi * ell + gphph * ell * ell
        if quadratic >= 0.0:
            raise ValueError("Gold four-velocity is not timelike")
        u_bar = 1.0 / math.sqrt(-quadratic)
        u_t = u_bar * (-gtt + gtphi * ell)
        u_phi = u_bar * (-gtphi + gphph * ell)
    return np.array([u_t, -y * u_phi, x * u_phi, 0.0], dtype=float)


@dataclass(frozen=True)
class GoldAnalyticMedium:
    """Isotropic Gold fluid as a :class:`TransferMedium`."""

    spec: GoldTestSpec
    r_max: float = GOLD_R_MAX_M
    cn0: float = GOLD_CN0
    nu_pivot_hz: float = GOLD_NU_PIVOT_HZ

    def geometry(self) -> Geometry:
        return self.spec.geometry()

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        geometry = self.geometry()
        r, theta, _ = bl_colatitude(geometry, x, y, z)
        r_plus = geometry.outer_horizon()
        if r <= r_plus or r >= self.r_max * geometry.M:
            u_up = np.array([1.0, 0.0, 0.0, 0.0])
            return FluidState(x, y, z, u_up, n_e=0.0)
        density = gold_density_ratio(r, theta, self.spec.scale_height, geometry.M)
        try:
            u_up = gold_four_velocity_ks(geometry, x, y, z, self.spec.ell0)
        except ValueError:
            return FluidState(x, y, z, np.array([1.0, 0.0, 0.0, 0.0]), n_e=0.0)
        return FluidState(x, y, z, u_up, n_e=density)

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        if fluid.n_e <= 0.0 or nu_hz <= 0.0:
            return TransferCoefficients(0.0, 0.0)
        ratio = nu_hz / self.nu_pivot_hz
        j_nu = self.cn0 * fluid.n_e * (ratio ** (-self.spec.spectral_index))
        if self.spec.absorption == 0.0:
            alpha_nu = 0.0
        else:
            # Published source function S_ν = (ν/ν_p)^β / A, so α_ν = j_ν / S_ν.
            source = (ratio ** GOLD_BETA) / self.spec.absorption
            alpha_nu = j_nu / source
        return TransferCoefficients(j_nu, alpha_nu)


def gold_medium(index: int, *, r_max: float = GOLD_R_MAX_M) -> GoldAnalyticMedium:
    return GoldAnalyticMedium(gold_test(index), r_max=r_max)
