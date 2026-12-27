"""GRMHD primitive reconstruction, units and electron thermodynamics.

Four-velocity and magnetic four-vector reconstruction follows the HARM
normal-observer convention used by iharm3d dumps. Physical scaling uses
an explicit gravitational radius ``r_g = G M_BH / c²``. Electron
temperature uses the Mościbrodzka ``R_high`` / ``R_low`` prescription.
"""

from __future__ import annotations

import math

import numpy as np

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.grmhd.coords import (
    CoordinateMap,
    jacobian_native_to_cartesian,
    jacobian_native_to_ks,
    native_to_ks,
)
from simularity.transfer.units import (
    C_CM_S,
    M_ELECTRON_G,
    M_PROTON_G,
    M_SUN_G,
    gravitational_radius_cm_from_msun,
)

GAMMA_ELECTRON = 4.0 / 3.0
GAMMA_PROTON = 5.0 / 3.0
DEFAULT_SIGMA_CUT = 1.0
DEFAULT_R_HIGH = 10.0
DEFAULT_R_LOW = 1.0


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("plasma parameters must be finite")


def spherical_ks_metric(mass: float, a: float, r: float, theta: float) -> np.ndarray:
    """Covariant spherical ingoing Kerr–Schild metric."""
    _finite(mass, a, r, theta)
    if r <= 0.0:
        raise ValueError("spherical Kerr-Schild radius must be positive")
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)
    s2 = sin_th * sin_th
    rho2 = r * r + a * a * cos_th * cos_th
    gcov = np.zeros((4, 4), dtype=float)
    gcov[0, 0] = -1.0 + 2.0 * mass * r / rho2
    gcov[0, 1] = gcov[1, 0] = 2.0 * mass * r / rho2
    gcov[0, 3] = gcov[3, 0] = -2.0 * a * mass * r * s2 / rho2
    gcov[1, 1] = 1.0 + 2.0 * mass * r / rho2
    gcov[1, 3] = gcov[3, 1] = -a * s2 * (1.0 + 2.0 * mass * r / rho2)
    gcov[2, 2] = rho2
    gcov[3, 3] = s2 * (rho2 + a * a * s2 * (1.0 + 2.0 * mass * r / rho2))
    return gcov


def native_metric(
    coords: CoordinateMap, x1: float, x2: float, x3: float
) -> tuple[np.ndarray, np.ndarray]:
    """Covariant and contravariant native-chart metric."""
    r, theta, _ = native_to_ks(coords, x1, x2, x3)
    gcov_ks = spherical_ks_metric(coords.mass, coords.a, r, theta)
    jac = jacobian_native_to_ks(coords, x1, x2, x3)
    gcov = jac.T @ gcov_ks @ jac
    gcon = np.linalg.inv(gcov)
    return gcov, gcon


def reconstruct_four_velocity(
    gcov: np.ndarray, gcon: np.ndarray, u_prim: np.ndarray
) -> np.ndarray:
    """Four-velocity from HARM primitives ``ũ^i``."""
    u_prim = np.asarray(u_prim, dtype=float)
    udotu = 0.0
    for i in range(3):
        for j in range(3):
            udotu += float(gcov[i + 1, j + 1]) * float(u_prim[i]) * float(u_prim[j])
    ufac = math.sqrt(-1.0 / float(gcon[0, 0]) * (1.0 + abs(udotu)))
    u_up = np.zeros(4, dtype=float)
    u_up[0] = -ufac * float(gcon[0, 0])
    for i in range(3):
        u_up[i + 1] = float(u_prim[i]) - ufac * float(gcon[0, i + 1])
    return u_up


def reconstruct_magnetic_field(
    gcov: np.ndarray, u_up: np.ndarray, b_prim: np.ndarray
) -> np.ndarray:
    """Magnetic four-vector orthogonal to ``u`` from HARM ``B^i``."""
    b_prim = np.asarray(b_prim, dtype=float)
    u_cov = gcov @ u_up
    udotb = float(u_cov[1] * b_prim[0] + u_cov[2] * b_prim[1] + u_cov[3] * b_prim[2])
    b_up = np.zeros(4, dtype=float)
    b_up[0] = udotb
    if u_up[0] == 0.0:
        raise ValueError("four-velocity time component vanished")
    for i in range(3):
        b_up[i + 1] = (float(b_prim[i]) + udotb * float(u_up[i + 1])) / float(u_up[0])
    return b_up


def transform_vector(jacobian: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Push a contravariant vector through a coordinate Jacobian."""
    return np.asarray(jacobian, dtype=float) @ np.asarray(vector, dtype=float)


def native_four_vectors(
    coords: CoordinateMap,
    x1: float,
    x2: float,
    x3: float,
    primitives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return native ``(u^μ, b^μ, b²)`` from interpolated primitives."""
    primitives = np.asarray(primitives, dtype=float)
    gcov, gcon = native_metric(coords, x1, x2, x3)
    u_up = reconstruct_four_velocity(gcov, gcon, primitives[2:5])
    b_up = reconstruct_magnetic_field(gcov, u_up, primitives[5:8])
    b2 = float(b_up @ gcov @ b_up)
    return u_up, b_up, max(b2, 0.0)


def cartesian_four_vectors(
    coords: CoordinateMap,
    geometry: Geometry,
    x1: float,
    x2: float,
    x3: float,
    primitives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Native reconstruction pushed into Cartesian Kerr–Schild."""
    u_native, b_native, b2 = native_four_vectors(coords, x1, x2, x3, primitives)
    jac = jacobian_native_to_cartesian(coords, x1, x2, x3)
    # Dump charts use M = 1. Transfer Cartesian lengths are those dump
    # lengths times ``geometry.M``, and Kerr–Schild time scales with the
    # same factor so the dimensionless metric is unchanged at corresponding
    # points. Four-velocity is ``dx^μ / dτ``, so the length factors cancel
    # and ``u^μ`` keeps the dump Cartesian components. The magnetic
    # four-vector is stored so that ``√(b_μ b^μ)`` is the field strength;
    # that invariant is likewise unchanged, so ``b^μ`` keeps the dump
    # Cartesian components. Scaling only the spatial Jacobian rows would
    # make a static sample spacelike whenever ``geometry.M != 1``.
    if geometry.M <= 0.0:
        raise ValueError("GRMHD four-vectors require a Kerr geometry")
    u_cart = transform_vector(jac, u_native)
    b_cart = transform_vector(jac, b_native)
    return u_cart, b_cart, b2


class CodeUnits:
    """Physical GRMHD units from ``(M_BH, M_unit)`` with explicit ``r_g``."""

    def __init__(self, mass_msun: float, m_unit_g: float) -> None:
        _finite(mass_msun, m_unit_g)
        if mass_msun <= 0.0 or m_unit_g <= 0.0:
            raise ValueError("black-hole mass and M_unit must be positive")
        self.mass_msun = float(mass_msun)
        self.mass_g = float(mass_msun) * M_SUN_G
        self.m_unit_g = float(m_unit_g)
        self.r_g_cm = gravitational_radius_cm_from_msun(self.mass_msun)
        self.l_unit_cm = self.r_g_cm
        self.rho_unit = self.m_unit_g / (self.l_unit_cm**3)
        self.u_unit = self.rho_unit * C_CM_S * C_CM_S
        self.b_unit = C_CM_S * math.sqrt(4.0 * math.pi * self.rho_unit)

    def electron_density(self, rho_code: float) -> float:
        """``n_e = ρ RHO_unit / m_p`` in cm⁻³."""
        _finite(rho_code)
        if rho_code <= 0.0:
            return 0.0
        return rho_code * self.rho_unit / M_PROTON_G


def plasma_beta(uu: float, b2: float, gamma: float) -> float:
    """``β = P_gas / P_mag = 2 (γ − 1) UU / b²``."""
    _finite(uu, b2, gamma)
    if b2 <= 0.0:
        return math.inf
    return 2.0 * (gamma - 1.0) * uu / b2


def temperature_ratio(beta: float, r_high: float, r_low: float) -> float:
    """Mościbrodzka ratio ``R = R_high β²/(1+β²) + R_low/(1+β²)``."""
    _finite(r_high, r_low)
    if r_high <= 0.0 or r_low <= 0.0:
        raise ValueError("R_high and R_low must be positive")
    if not math.isfinite(beta):
        return r_high
    beta2 = beta * beta
    return r_high * beta2 / (1.0 + beta2) + r_low / (1.0 + beta2)


def electron_theta(
    uu: float,
    rho: float,
    ratio: float,
    gamma_proton: float,
    gamma_electron: float = GAMMA_ELECTRON,
) -> float:
    """Dimensionless electron temperature ``Θ_e = k T_e / m_e c²``."""
    _finite(uu, rho, ratio, gamma_proton, gamma_electron)
    if rho <= 0.0 or uu <= 0.0:
        return 0.0
    denom = (gamma_electron - 1.0) * ratio + (gamma_proton - 1.0)
    if denom <= 0.0:
        raise ValueError("adiabatic indices must exceed 1")
    theta_unit = (
        (M_PROTON_G / M_ELECTRON_G)
        * (gamma_electron - 1.0)
        * (gamma_proton - 1.0)
        / denom
    )
    return (uu / rho) * theta_unit


def magnetization(rho: float, b2: float) -> float:
    """Magnetization ``σ = b² / ρ`` in code units."""
    _finite(rho, b2)
    if rho <= 0.0:
        return math.inf
    return b2 / rho


def cartesian_norm(geometry: Geometry, x: float, y: float, z: float, vector: np.ndarray) -> float:
    """``g_μν v^μ v^ν`` in Cartesian Kerr–Schild coordinates."""
    gcov = metric(geometry, x, y, z)
    return float(np.asarray(vector, dtype=float) @ gcov @ np.asarray(vector, dtype=float))
