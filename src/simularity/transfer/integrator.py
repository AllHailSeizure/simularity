"""Single-pass backward invariant transfer along Cartesian null geodesics.

Camera rays are traced into the past. Optical depth is accumulated from
the camera,

    τ(λ) = ∫_0^λ (ν α_ν) dλ',
    ℐ     = ∫ e^{-τ(λ)} (j_ν / ν²) dλ,

so the observed invariant intensity never integrates ``dℐ/dλ`` backward
through an optically thick source. The ray stops once ``τ`` reaches a
configurable cutoff (default 25). Full trajectories are not stored for a
later forward pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.ks.geometry import Geometry, kerr_radius
from simularity.ks.integrator import hamiltonian_rhs, kerr_radius_of, pack_state
from simularity.transfer.backend import (
    BACKEND_CPP,
    BACKEND_PYTHON,
    default_backend,
    native_medium,
    require_backend,
    resolve_grmhd_backend,
)
from simularity.transfer.fluid import TransferMedium, require_transfer_geometry

DEFAULT_TAU_CUT = 25.0
DEFAULT_RTOL = 1e-8
DEFAULT_ATOL = 1e-10
# Relative midpoint vs composite-midpoint opacity estimate used only once
# a subinterval is predicted to reach the optical-depth cutoff.
CUTOFF_QUADRATURE_RTOL = 1e-4


@dataclass(frozen=True)
class RayTransferResult:
    """Invariant intensity and optical depth of one camera ray."""

    intensity_invariant: float
    optical_depth: float
    intensity_nu: float
    stop: str
    n_steps: int
    r_min: float


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("transfer parameters must be finite")


def accumulate_invariant_step(
    intensity: float,
    tau: float,
    j_inv: float,
    alpha_inv: float,
    dlam_phys: float,
) -> tuple[float, float]:
    """Advance ``(ℐ, τ)`` across one step with piecewise-constant coefficients.

    The formal solution on a constant-coefficient interval is used, so a
    thick slab recovers ``ℐ → (B_ν / ν³) (1 - e^{-τ})`` without an Euler
    bias. ``dlam_phys`` is the Gold affine step from
    :func:`simularity.transfer.units.affine_step_cgs`.
    """
    from simularity.ks.backend import native_module
    return native_module().accumulate_invariant_step(intensity, tau, j_inv, alpha_inv, dlam_phys)


def integrate_constant_slab(
    *,
    j_nu: float,
    alpha_nu: float,
    nu_hz: float,
    path_cm: float,
    tau_cut: float = DEFAULT_TAU_CUT,
    n_steps: int = 64,
) -> tuple[float, float]:
    """Invariant intensity of a uniform slab of physical thickness ``path_cm``.

    The fluid is at rest, so ``ν`` is constant and ``dλ = ds / ν``. Returns
    ``(ℐ, τ)`` after the optional optical-depth cutoff.
    """
    from simularity.ks.backend import native_module
    return native_module().integrate_constant_slab(j_nu, alpha_nu, nu_hz, path_cm, tau_cut, n_steps)


def integrate_ray(
    geometry: Geometry,
    state0: np.ndarray,
    observer_u: np.ndarray,
    medium: TransferMedium,
    *,
    r_g_cm: float,
    nu_obs_hz: float,
    r_obs: float,
    r_stop: float,
    r_escape: float | None = None,
    tau_cut: float = DEFAULT_TAU_CUT,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    lam_max: float = 2.0e4,
    n_sub: int = 1,
    r_emit: float | None = None,
    backend: str | None = None,
    observer=None,
) -> RayTransferResult:
    """Trace one camera ray backward and accumulate ``(τ, ℐ)`` in one pass."""
    require_transfer_geometry(geometry, medium, observer)
    from simularity.transfer.grmhd.medium import GrmhdMedium

    if isinstance(medium, GrmhdMedium):
        backend = resolve_grmhd_backend(backend, medium)
    else:
        backend = require_backend(backend)
    from simularity.ks.backend import native_module

    native = native_module()
    payload = native.integrate_transfer_ray_state(
        native.Geometry(geometry.M, geometry.a, geometry.charge),
        np.asarray(state0, dtype=float),
        np.asarray(observer_u, dtype=float),
        native_medium(medium),
        r_g_cm=r_g_cm,
        nu_obs_hz=nu_obs_hz,
        r_obs=r_obs,
        r_stop=r_stop,
        r_escape=r_escape,
        tau_cut=tau_cut,
        rtol=rtol,
        atol=atol,
        lam_max=lam_max,
        n_sub=n_sub,
        r_emit=r_emit,
    )
    return RayTransferResult(
        intensity_invariant=float(payload["intensity_invariant"]),
        optical_depth=float(payload["optical_depth"]),
        intensity_nu=float(payload["intensity_nu"]),
        stop=str(payload["stop"]),
        n_steps=int(payload["n_steps"]),
        r_min=float(payload["r_min"]),
    )


def launch_state(observer, direction) -> np.ndarray:
    """Pack the Cartesian camera launch used by the transfer integrator."""
    launch = observer.launch(direction)
    return pack_state(
        observer.event.T, observer.event.x, observer.event.y, observer.event.z, launch.p_cov
    )
