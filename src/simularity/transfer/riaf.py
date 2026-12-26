"""Analytic 3D radiatively inefficient accretion flow in Kerr–Schild coordinates.

The plasma returns a :class:`FluidState` and nothing else. Emission lives in
:mod:`simularity.transfer.synchrotron`, and the unpolarized integrator never
inspects either model. A later polarized solver can reuse the same
``n_e``, ``Θ_e``, ``u^μ`` and ``b^μ``.

Density and temperature follow the smooth power-law RIAF of Broderick and
later semi-analytic Kerr models: a radial power law with a Gaussian vertical
scale height ``H/R``. The four-velocity interpolates sub-Keplerian rotation
and radial infall (Pu et al. 2016; Tiede et al. 2020), with Keplerian flow
plunging inside the ISCO at conserved ISCO energy and angular momentum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mpmath as mp
import numpy as np

from simularity.bl.geodesic.metric import metric_at
from simularity.disc.disc import r_isco
from simularity.ks.charts import jacobian_bl_to_ks, transform_vector_bl_to_ks
from simularity.ks.geometry import Geometry, delta_phi, metric, time_shift_derivative
from simularity.ks.trace import bl_colatitude
from simularity.transfer.fluid import EmissionModel, FluidState, TransferCoefficients
from simularity.transfer.synchrotron import ThermalSynchrotronEmission
from simularity.transfer.units import C_CM_S, M_PROTON_G

B_FIELD_TOROIDAL = "toroidal"
B_FIELD_HELICAL = "helical"
B_FIELD_VERTICAL = "vertical"
B_FIELD_GEOMETRIES = (B_FIELD_TOROIDAL, B_FIELD_HELICAL, B_FIELD_VERTICAL)

B_NORM_DIRECT = "direct"
B_NORM_BETA = "beta"
B_NORM_MODES = (B_NORM_DIRECT, B_NORM_BETA)

RIAF_HORIZON_GAP_M = 1.0e-4
_AXIS_SIN = 1.0e-12
_SEED_FLOOR = 1.0e-30
_HORIZON_TRANSFORM_GAP_M = 0.05


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("RIAF parameters must be finite")


def keplerian_angular_velocity(M: float, a: float, r: float) -> float:
    """Prograde circular angular velocity ``Ω_K = √M / (r^{3/2} + a √M)``."""
    _finite(M, a, r)
    if M <= 0.0 or r <= 0.0:
        raise ValueError("Keplerian angular velocity requires positive mass and radius")
    return math.sqrt(M) / (r * math.sqrt(r) + a * math.sqrt(M))


def _omega_quadratic(metric_state, omega: float) -> float:
    return (
        metric_state.g_tt
        + 2.0 * omega * metric_state.g_tphi
        + omega * omega * metric_state.g_phph
    )


def _allowed_omega_interval(metric_state) -> tuple[float, float]:
    """Open interval of stationary angular velocities that stay timelike."""
    a = metric_state.g_phph
    b = 2.0 * metric_state.g_tphi
    c = metric_state.g_tt
    if a <= 0.0:
        raise ValueError("azimuthal metric component must be positive")
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        raise ValueError("no timelike stationary orbit at this event")
    root = math.sqrt(disc)
    omega_lo = (-b - root) / (2.0 * a)
    omega_hi = (-b + root) / (2.0 * a)
    if omega_lo > omega_hi:
        omega_lo, omega_hi = omega_hi, omega_lo
    return omega_lo, omega_hi


def _zamo_omega(metric_state) -> float:
    """Zero-angular-momentum angular velocity ``Ω = −g_{tφ} / g_{φφ}``."""
    return -metric_state.g_tphi / metric_state.g_phph


def _subkeplerian_omega(metric_state, omega_k: float, kappa_k: float) -> float:
    """Interpolate from ZAMO to Keplerian so the orbit stays timelike.

    Inside the ergosphere a raw ``κ_K Ω_K`` can fall below the minimum
    allowed angular velocity. Mixing from the ZAMO value keeps
    ``κ_K = 1`` Keplerian and ``κ_K < 1`` sub-Keplerian.
    """
    omega = _zamo_omega(metric_state) + kappa_k * (omega_k - _zamo_omega(metric_state))
    return _clamp_omega(metric_state, omega)


def _clamp_omega(metric_state, omega: float) -> float:
    """Keep ``Ω`` inside the ergosphere's allowed timelike window."""
    omega_lo, omega_hi = _allowed_omega_interval(metric_state)
    span = omega_hi - omega_lo
    margin = max(1.0e-12, 1.0e-6 * span)
    return min(max(omega, omega_lo + margin), omega_hi - margin)


def _circular_ut_uphi(metric_state, omega: float) -> tuple[float, float]:
    omega = _clamp_omega(metric_state, omega)
    quadratic = _omega_quadratic(metric_state, omega)
    if quadratic >= 0.0:
        raise ValueError("circular orbit is not timelike")
    u_t = 1.0 / math.sqrt(-quadratic)
    return u_t, omega * u_t


def _conserved_from_velocity(metric_state, u_t: float, u_phi: float) -> tuple[float, float]:
    energy = -(metric_state.g_tt * u_t + metric_state.g_tphi * u_phi)
    angular = metric_state.g_tphi * u_t + metric_state.g_phph * u_phi
    return energy, angular


def _ut_uphi_from_el(metric_state, energy: float, angular: float) -> tuple[float, float]:
    det = metric_state.g_tt * metric_state.g_phph - metric_state.g_tphi * metric_state.g_tphi
    if det == 0.0:
        raise ValueError("stationary metric block is singular")
    u_t = (metric_state.g_phph * (-energy) - metric_state.g_tphi * angular) / det
    u_phi = (-metric_state.g_tphi * (-energy) + metric_state.g_tt * angular) / det
    return u_t, u_phi


def _ur_infall(metric_state, u_t: float, u_phi: float, energy: float, angular: float) -> float:
    """Boyer–Lindquist ``u^r < 0`` from ``u_μ u^μ = −1`` with ``u^θ = 0``."""
    radicand = -1.0 + energy * u_t - angular * u_phi
    if radicand < 0.0:
        if radicand > -1.0e-12:
            radicand = 0.0
        else:
            raise ValueError("radial geodesic is not allowed at this event")
    return -math.sqrt(radicand / metric_state.g_rr)


def _metric_state(geometry: Geometry, r: float, theta: float):
    sin_th = math.sin(theta)
    cos_th = math.cos(theta)
    if abs(sin_th) < _AXIS_SIN:
        sin_th = _AXIS_SIN if theta < 0.5 * math.pi else -_AXIS_SIN
        # metric_at uses sin², so the sign of a tiny sine does not matter.
        sin_th = abs(sin_th)
    return metric_at(geometry.M, geometry.a, r, sin_th, cos_th, geometry.charge)


def _keplerian_branch(
    geometry: Geometry, r: float, kappa_k: float
) -> tuple[float, float]:
    """Equatorial Keplerian ``(u^r, Ω)`` with an ISCO plunge."""
    risco = r_isco(geometry.M, geometry.a / geometry.M)
    if r >= risco:
        state = metric_at(geometry.M, geometry.a, r, 1.0, 0.0, geometry.charge)
        omega_k = keplerian_angular_velocity(geometry.M, geometry.a, r)
        return 0.0, _subkeplerian_omega(state, omega_k, kappa_k)
    state_isco = metric_at(geometry.M, geometry.a, risco, 1.0, 0.0, geometry.charge)
    omega_isco = _subkeplerian_omega(
        state_isco,
        keplerian_angular_velocity(geometry.M, geometry.a, risco),
        kappa_k,
    )
    u_t_isco, u_phi_isco = _circular_ut_uphi(state_isco, omega_isco)
    energy, angular = _conserved_from_velocity(state_isco, u_t_isco, u_phi_isco)
    state = metric_at(geometry.M, geometry.a, r, 1.0, 0.0, geometry.charge)
    u_t, u_phi = _ut_uphi_from_el(state, energy, angular)
    u_r = _ur_infall(state, u_t, u_phi, energy, angular)
    omega = 0.0 if u_t == 0.0 else u_phi / u_t
    return u_r, omega


def _freefall_branch(geometry: Geometry, r: float, theta: float) -> tuple[float, float]:
    """Zero-angular-momentum free fall ``(u^r, Ω)`` with ``E = 1``, ``L = 0``."""
    state = _metric_state(geometry, r, theta)
    u_t, u_phi = _ut_uphi_from_el(state, 1.0, 0.0)
    u_r = _ur_infall(state, u_t, u_phi, 1.0, 0.0)
    omega = 0.0 if u_t == 0.0 else u_phi / u_t
    return u_r, omega


def riaf_four_velocity_bl(
    geometry: Geometry,
    r: float,
    theta: float,
    *,
    kappa_k: float,
    kappa_ff: float,
) -> np.ndarray:
    """Boyer–Lindquist ``(u^t, u^r, u^θ, u^φ)`` of the mixed RIAF flow."""
    u_r_k, omega_k = _keplerian_branch(geometry, r, kappa_k)
    u_r_ff, omega_ff = _freefall_branch(geometry, r, theta)
    u_r = u_r_k + kappa_ff * (u_r_ff - u_r_k)
    omega = omega_k + (1.0 - kappa_k) * (omega_ff - omega_k)
    state = _metric_state(geometry, r, theta)
    omega = _clamp_omega(state, omega)
    angular_block = _omega_quadratic(state, omega)
    rhs = -1.0 - state.g_rr * u_r * u_r
    if rhs >= 0.0:
        # A large mixed radial speed can exhaust the remaining norm budget.
        # Scale the infall so the flow remains future-directed and timelike.
        max_ur2 = max(0.0, -0.05 / state.g_rr)
        u_r = -math.sqrt(max_ur2) if u_r < 0.0 else math.sqrt(max_ur2)
        rhs = -1.0 - state.g_rr * u_r * u_r
    if angular_block >= 0.0 or rhs >= 0.0:
        raise ValueError("RIAF four-velocity is not timelike")
    u_t = math.sqrt(rhs / angular_block)
    return np.array([u_t, u_r, 0.0, omega * u_t], dtype=float)


def _phi_of(geometry: Geometry, x: float, y: float, r: float) -> float:
    psi = math.atan2(r * y - geometry.a * x, r * x + geometry.a * y)
    if geometry.flat or geometry.a == 0.0:
        return psi
    return psi + delta_phi(geometry, r)


def _near_horizon(geometry: Geometry, r: float) -> bool:
    return (r - geometry.outer_horizon()) < _HORIZON_TRANSFORM_GAP_M * geometry.M


def _mp_delta_phi(geometry: Geometry, r: mp.mpf) -> mp.mpf:
    if geometry.a == 0.0:
        return mp.mpf("0")
    r_plus, r_minus = geometry.horizons()
    gap = r_plus - r_minus
    if gap == 0.0:
        return mp.mpf(geometry.a) / (r - geometry.M)
    return mp.mpf(geometry.a) / gap * mp.log1p(gap / (r - r_plus))


def _mp_metric(geometry: Geometry, r, theta):
    """Covariant/contravariant BL metric components in the current mpmath context."""
    mass = mp.mpf(geometry.M)
    spin = mp.mpf(geometry.a)
    charge = mp.mpf(geometry.charge)
    sin_th = mp.sin(theta)
    cos_th = mp.cos(theta)
    if sin_th == 0:
        sin_th = mp.mpf(_AXIS_SIN)
    sin2 = sin_th * sin_th
    sigma = r * r + spin * spin * cos_th * cos_th
    delta = r * r - 2 * mass * r + spin * spin + charge * charge
    a2 = spin * spin
    r2 = r * r
    big_a = (r2 + a2) ** 2 - delta * a2 * sin2
    g_tt = (a2 * sin2 - delta) / sigma
    drag = 2 * mass * spin * r - spin * charge * charge
    g_tphi = -drag * sin2 / sigma
    g_rr = sigma / delta
    g_phph = big_a * sin2 / sigma
    return g_tt, g_tphi, g_rr, g_phph, delta, sigma


def _mp_omega_bounds(g_tt, g_tphi, g_phph):
    disc = 4 * g_tphi * g_tphi - 4 * g_phph * g_tt
    root = mp.sqrt(disc)
    omega_lo = (-2 * g_tphi - root) / (2 * g_phph)
    omega_hi = (-2 * g_tphi + root) / (2 * g_phph)
    if omega_lo > omega_hi:
        omega_lo, omega_hi = omega_hi, omega_lo
    return omega_lo, omega_hi


def _mp_clamp_omega(omega, g_tt, g_tphi, g_phph):
    omega_lo, omega_hi = _mp_omega_bounds(g_tt, g_tphi, g_phph)
    span = omega_hi - omega_lo
    margin = mp.mpf('1e-12') if span > mp.mpf('1e-6') else span * mp.mpf('1e-6')
    if omega < omega_lo + margin:
        return omega_lo + margin
    if omega > omega_hi - margin:
        return omega_hi - margin
    return omega


def _mp_kepler_omega(mass, spin, r):
    return mp.sqrt(mass) / (r * mp.sqrt(r) + spin * mp.sqrt(mass))


def _mp_ut_uphi_from_el(g_tt, g_tphi, g_phph, energy, angular):
    det = g_tt * g_phph - g_tphi * g_tphi
    u_t = (g_phph * (-energy) - g_tphi * angular) / det
    u_phi = (-g_tphi * (-energy) + g_tt * angular) / det
    return u_t, u_phi


def _mp_ur_infall(g_rr, u_t, u_phi, energy, angular):
    radicand = -1 + energy * u_t - angular * u_phi
    if radicand < 0:
        radicand = mp.mpf('0')
    return -mp.sqrt(radicand / g_rr)


def _mp_riaf_velocity_bl(geometry: Geometry, r, theta, kappa_k, kappa_ff):
    """High-precision BL four-velocity used only near the horizon."""
    mass = mp.mpf(geometry.M)
    spin = mp.mpf(geometry.a)
    risco = mp.mpf(r_isco(geometry.M, geometry.a / geometry.M))
    kappa_k = mp.mpf(kappa_k)
    kappa_ff = mp.mpf(kappa_ff)
    # Keplerian branch, evaluated on the equator.
    if r >= risco:
        g_tt, g_tphi, g_rr, g_phph, _, _ = _mp_metric(geometry, r, mp.pi / 2)
        omega_zamo = -g_tphi / g_phph
        omega_kep = _mp_kepler_omega(mass, spin, r)
        omega_k = _mp_clamp_omega(
            omega_zamo + kappa_k * (omega_kep - omega_zamo), g_tt, g_tphi, g_phph
        )
        u_r_k = mp.mpf('0')
    else:
        g_tt, g_tphi, g_rr, g_phph, _, _ = _mp_metric(geometry, risco, mp.pi / 2)
        omega_zamo = -g_tphi / g_phph
        omega_kep = _mp_kepler_omega(mass, spin, risco)
        omega_isco = _mp_clamp_omega(
            omega_zamo + kappa_k * (omega_kep - omega_zamo), g_tt, g_tphi, g_phph
        )
        quad = g_tt + 2 * omega_isco * g_tphi + omega_isco * omega_isco * g_phph
        u_t_isco = 1 / mp.sqrt(-quad)
        u_phi_isco = omega_isco * u_t_isco
        energy = -(g_tt * u_t_isco + g_tphi * u_phi_isco)
        angular = g_tphi * u_t_isco + g_phph * u_phi_isco
        g_tt, g_tphi, g_rr, g_phph, _, _ = _mp_metric(geometry, r, mp.pi / 2)
        u_t, u_phi = _mp_ut_uphi_from_el(g_tt, g_tphi, g_phph, energy, angular)
        u_r_k = _mp_ur_infall(g_rr, u_t, u_phi, energy, angular)
        omega_k = u_phi / u_t
    # Local free fall.
    g_tt, g_tphi, g_rr, g_phph, _, _ = _mp_metric(geometry, r, theta)
    u_t_ff, u_phi_ff = _mp_ut_uphi_from_el(g_tt, g_tphi, g_phph, mp.mpf('1'), mp.mpf('0'))
    u_r_ff = _mp_ur_infall(g_rr, u_t_ff, u_phi_ff, mp.mpf('1'), mp.mpf('0'))
    omega_ff = u_phi_ff / u_t_ff
    u_r = u_r_k + kappa_ff * (u_r_ff - u_r_k)
    omega = omega_k + (1 - kappa_k) * (omega_ff - omega_k)
    omega = _mp_clamp_omega(omega, g_tt, g_tphi, g_phph)
    angular_block = g_tt + 2 * omega * g_tphi + omega * omega * g_phph
    rhs = -1 - g_rr * u_r * u_r
    if rhs >= 0:
        max_ur2 = mp.mpf('0.05') / g_rr
        u_r = -mp.sqrt(max_ur2) if u_r < 0 else mp.sqrt(max_ur2)
        rhs = -1 - g_rr * u_r * u_r
    if angular_block >= 0 or rhs >= 0:
        raise ValueError("RIAF four-velocity is not timelike")
    u_t = mp.sqrt(rhs / angular_block)
    return u_t, u_r, mp.mpf('0'), omega * u_t


def _push_bl_velocity_mp(geometry: Geometry, r, theta, phi, u_bl) -> np.ndarray:
    mass = mp.mpf(geometry.M)
    spin = mp.mpf(geometry.a)
    charge = mp.mpf(geometry.charge)
    delta = r * r - 2 * mass * r + spin * spin + charge * charge
    d_t_dr = (2 * mass * r - charge * charge) / delta
    dpsi_dr = spin / delta
    psi = phi - _mp_delta_phi(geometry, r)
    sin_th = mp.sin(theta)
    cos_th = mp.cos(theta)
    cos_psi = mp.cos(psi)
    sin_psi = mp.sin(psi)
    x = (r * cos_psi - spin * sin_psi) * sin_th
    y = (r * sin_psi + spin * cos_psi) * sin_th
    jac = mp.matrix(4, 4)
    jac[0, 0] = 1
    jac[0, 1] = d_t_dr
    jac[1, 1] = sin_th * cos_psi - y * dpsi_dr
    jac[1, 2] = (r * cos_psi - spin * sin_psi) * cos_th
    jac[1, 3] = -y
    jac[2, 1] = sin_th * sin_psi + x * dpsi_dr
    jac[2, 2] = (r * sin_psi + spin * cos_psi) * cos_th
    jac[2, 3] = x
    jac[3, 1] = cos_th
    jac[3, 2] = -r * sin_th
    vec = mp.matrix(u_bl)
    pushed = jac * vec
    return np.array([float(pushed[i]) for i in range(4)], dtype=float)


def _riaf_four_velocity_ks_near_horizon(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    r: float,
    theta: float,
    *,
    kappa_k: float,
    kappa_ff: float,
) -> np.ndarray:
    """Near-horizon KS four-velocity computed entirely in extended precision."""
    with mp.workdps(40):
        rr = mp.mpf(r)
        th = mp.mpf(theta)
        u_bl = _mp_riaf_velocity_bl(geometry, rr, th, kappa_k, kappa_ff)
        if x == 0.0 and y == 0.0:
            mass = mp.mpf(geometry.M)
            spin = mp.mpf(geometry.a)
            charge = mp.mpf(geometry.charge)
            delta = rr * rr - 2 * mass * rr + spin * spin + charge * charge
            d_t_dr = (2 * mass * rr - charge * charge) / delta
            u_t_ks = u_bl[0] + d_t_dr * u_bl[1]
            u_z = u_bl[1] if z >= 0.0 else -u_bl[1]
            return np.array([float(u_t_ks), 0.0, 0.0, float(u_z)], dtype=float)
        phi = mp.mpf(_phi_of(geometry, x, y, r))
        return _push_bl_velocity_mp(geometry, rr, th, phi, u_bl)


def _normalize_timelike(geometry: Geometry, x: float, y: float, z: float, u_up: np.ndarray) -> np.ndarray:
    g = metric(geometry, x, y, z)
    norm = float(u_up @ g @ u_up)
    if not math.isfinite(norm) or norm >= 0.0:
        raise ValueError("four-velocity is not timelike")
    return u_up / math.sqrt(-norm)


def riaf_four_velocity_ks(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    *,
    kappa_k: float,
    kappa_ff: float,
) -> np.ndarray:
    """Cartesian Kerr–Schild four-velocity, renormalized to ``u_μ u^μ = −1``."""
    r, theta, _sin_th = bl_colatitude(geometry, x, y, z)
    if _near_horizon(geometry, r):
        u_ks = _riaf_four_velocity_ks_near_horizon(
            geometry, x, y, z, r, theta, kappa_k=kappa_k, kappa_ff=kappa_ff
        )
        return _normalize_timelike(geometry, x, y, z, u_ks)
    u_bl = riaf_four_velocity_bl(
        geometry, r, theta, kappa_k=kappa_k, kappa_ff=kappa_ff
    )
    if x == 0.0 and y == 0.0:
        d_t_dr = 0.0 if geometry.flat else time_shift_derivative(geometry, r)
        u_t_ks = u_bl[0] + d_t_dr * u_bl[1]
        u_z = u_bl[1] if z >= 0.0 else -u_bl[1]
        u_ks = np.array([u_t_ks, 0.0, 0.0, u_z], dtype=float)
    else:
        phi = _phi_of(geometry, x, y, r)
        jacobian = jacobian_bl_to_ks(geometry, r, theta, phi)
        u_ks = transform_vector_bl_to_ks(jacobian, u_bl)
    return _normalize_timelike(geometry, x, y, z, np.asarray(u_ks, dtype=float))


def _project_orthogonal(
    geometry: Geometry, x: float, y: float, z: float, seed: np.ndarray, u_up: np.ndarray
) -> np.ndarray:
    g = metric(geometry, x, y, z)
    seed_dot_u = float(seed @ g @ u_up)
    return seed + seed_dot_u * u_up


def magnetic_four_vector_ks(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    u_up: np.ndarray,
    b_gauss: float,
    geometry_name: str,
    *,
    helical_pitch: float = 0.5,
) -> np.ndarray:
    """Magnetic four-vector orthogonal to ``u`` with ``√(b_μ b^μ) = B``."""
    if b_gauss <= 0.0:
        return np.zeros(4)
    if geometry_name not in B_FIELD_GEOMETRIES:
        raise ValueError("magnetic geometry must be toroidal, helical or vertical")
    toroidal = np.array([0.0, -y, x, 0.0], dtype=float)
    vertical = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    if geometry_name == B_FIELD_TOROIDAL:
        seed = toroidal
    elif geometry_name == B_FIELD_VERTICAL:
        seed = vertical
    else:
        seed = toroidal + helical_pitch * vertical
    projected = _project_orthogonal(geometry, x, y, z, seed, u_up)
    # A second projection removes residual u·b from near-horizon roundoff.
    projected = _project_orthogonal(geometry, x, y, z, projected, u_up)
    g = metric(geometry, x, y, z)
    norm2 = float(projected @ g @ projected)
    if not math.isfinite(norm2) or norm2 <= _SEED_FLOOR:
        # Axisymmetric toroidal field vanishes on the spin axis.
        return np.zeros(4)
    return projected * (b_gauss / math.sqrt(norm2))


@dataclass(frozen=True)
class RiafPlasma:
    """Smooth analytic RIAF supplying :class:`FluidState` samples only."""

    geometry: Geometry
    n_e0: float = 1.0e5
    n_index: float = 1.5
    theta_e0: float = 20.0
    theta_index: float = 0.84
    scale_height: float = 0.5
    r_ref: float = 1.0
    r_max: float = 40.0
    kappa_k: float = 0.7
    kappa_ff: float = 0.3
    b_geometry: str = B_FIELD_TOROIDAL
    b_norm: str = B_NORM_DIRECT
    b0: float = 30.0
    b_index: float = 1.0
    plasma_beta: float = 1.0
    ion_temperature_ratio: float = 3.0
    helical_pitch: float = 0.5
    horizon_gap: float = RIAF_HORIZON_GAP_M

    def __post_init__(self) -> None:
        if self.geometry.flat:
            raise ValueError("RIAF plasma requires a black-hole spacetime")
        if self.geometry.charge != 0.0:
            raise ValueError("RIAF plasma requires uncharged Kerr")
        _finite(
            self.n_e0,
            self.n_index,
            self.theta_e0,
            self.theta_index,
            self.scale_height,
            self.r_ref,
            self.r_max,
            self.kappa_k,
            self.kappa_ff,
            self.b0,
            self.b_index,
            self.plasma_beta,
            self.ion_temperature_ratio,
            self.helical_pitch,
            self.horizon_gap,
        )
        if self.n_e0 < 0.0 or self.theta_e0 < 0.0:
            raise ValueError("density and temperature scales must be non-negative")
        if self.scale_height <= 0.0 or self.r_ref <= 0.0 or self.r_max <= 0.0:
            raise ValueError("scale height, reference radius and outer radius must be positive")
        if self.b_geometry not in B_FIELD_GEOMETRIES:
            raise ValueError("magnetic geometry must be toroidal, helical or vertical")
        if self.b_norm not in B_NORM_MODES:
            raise ValueError("magnetic normalisation must be direct or beta")
        if self.b_norm == B_NORM_BETA and self.plasma_beta <= 0.0:
            raise ValueError("plasma beta must be positive")
        if self.horizon_gap <= 0.0:
            raise ValueError("horizon gap must be positive")
        a_star = self.geometry.a / self.geometry.M
        if abs(a_star) >= 1.0:
            raise ValueError("RIAF ISCO requires |a_star| < 1")

    @property
    def r_stop(self) -> float:
        return self.geometry.outer_horizon() + self.horizon_gap * self.geometry.M

    @property
    def r_isco(self) -> float:
        return r_isco(self.geometry.M, self.geometry.a / self.geometry.M)

    def in_domain(self, r: float) -> bool:
        return self.r_stop < r < self.r_max * self.geometry.M

    def electron_density(self, r: float, theta: float) -> float:
        """``n_e = n_{e0} (r/r_ref)^{−n} exp[−½ (z / (H R))²]``."""
        if not self.in_domain(r):
            return 0.0
        radial = (r / (self.r_ref * self.geometry.M)) ** (-self.n_index)
        cyl = r * math.sin(theta)
        if cyl <= 0.0:
            vertical = 0.0 if self.scale_height < math.inf else 1.0
        else:
            height = (r * math.cos(theta)) / (self.scale_height * cyl)
            vertical = math.exp(-0.5 * height * height)
        return self.n_e0 * radial * vertical

    def theta_e(self, r: float, theta: float) -> float:
        """Dimensionless electron temperature ``Θ_e = Θ_{e0} (r/r_ref)^{−γ}``."""
        del theta
        if r <= 0.0:
            return 0.0
        return self.theta_e0 * (r / (self.r_ref * self.geometry.M)) ** (-self.theta_index)

    def electron_temperature_k(self, r: float, theta: float) -> float:
        from simularity.transfer.synchrotron import electron_temperature_k

        return electron_temperature_k(self.theta_e(r, theta))

    def magnetic_strength(self, r: float, theta: float, n_e: float) -> float:
        """Comoving ``B`` in gauss from ``B_0`` or plasma ``β``."""
        if not self.in_domain(r):
            return 0.0
        if self.b_norm == B_NORM_BETA and n_e <= 0.0:
            return 0.0
        if self.b_norm == B_NORM_DIRECT:
            return self.b0 * (r / (self.r_ref * self.geometry.M)) ** (-self.b_index)
        # β = P_gas / P_mag with P_mag = B²/8π and ion pressure n_e m_p c² Θ_p.
        theta_p = self.ion_temperature_ratio * self.theta_e(r, theta)
        pressure = n_e * M_PROTON_G * C_CM_S * C_CM_S * theta_p
        return math.sqrt(max(0.0, 8.0 * math.pi * pressure / self.plasma_beta))

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        r, theta, _ = bl_colatitude(self.geometry, x, y, z)
        if not self.in_domain(r):
            return FluidState(x, y, z, np.array([1.0, 0.0, 0.0, 0.0]), n_e=0.0, theta_e=0.0)
        n_e = self.electron_density(r, theta)
        theta_e = self.theta_e(r, theta)
        u_up = riaf_four_velocity_ks(
            self.geometry,
            x,
            y,
            z,
            kappa_k=self.kappa_k,
            kappa_ff=self.kappa_ff,
        )
        b_up = magnetic_four_vector_ks(
            self.geometry,
            x,
            y,
            z,
            u_up,
            self.magnetic_strength(r, theta, n_e),
            self.b_geometry,
            helical_pitch=self.helical_pitch,
        )
        return FluidState(x, y, z, u_up, n_e=n_e, theta_e=theta_e, b_up=b_up)


@dataclass(frozen=True)
class RiafMedium:
    """Transfer adapter: RIAF fluid plus a decoupled emission evaluator."""

    plasma: RiafPlasma
    emission: EmissionModel | None = None

    def __post_init__(self) -> None:
        if self.emission is None:
            object.__setattr__(
                self, "emission", ThermalSynchrotronEmission(self.plasma.geometry)
            )

    @property
    def r_max(self) -> float:
        return self.plasma.r_max

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        return self.plasma.fluid_state(x, y, z)

    def coefficients(
        self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float
    ) -> TransferCoefficients:
        return self.emission.coefficients(fluid, k_cov, nu_hz)


def riaf_medium(**kwargs) -> RiafMedium:
    """Build an RIAF transfer medium from plasma keyword arguments."""
    geometry = kwargs.pop("geometry")
    plasma = RiafPlasma(geometry, **kwargs)
    return RiafMedium(plasma)
