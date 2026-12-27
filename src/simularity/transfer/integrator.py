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
from scipy.integrate import solve_ivp

from simularity.ks.geometry import Geometry, kerr_radius
from simularity.ks.integrator import hamiltonian_rhs, kerr_radius_of, pack_state
from simularity.ks.trace import constants_from_ks
from simularity.transfer.backend import (
    BACKEND_CPP,
    BACKEND_PYTHON,
    default_backend,
    grmhd_custom_emission,
    native_available,
    native_camera,
    native_medium,
    require_backend,
    resolve_grmhd_backend,
)
from simularity.transfer.fluid import TransferMedium, require_transfer_geometry
from simularity.transfer.units import affine_step_cgs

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
    _finite(intensity, tau, j_inv, alpha_inv, dlam_phys)
    if dlam_phys < 0.0:
        raise ValueError("affine step must be non-negative")
    if alpha_inv < 0.0:
        raise ValueError("invariant absorptivity must be non-negative")
    if dlam_phys == 0.0:
        return intensity, tau
    dtau = alpha_inv * dlam_phys
    atten = math.exp(-tau)
    if alpha_inv > 0.0:
        intensity += atten * (j_inv / alpha_inv) * (-math.expm1(-dtau))
    else:
        intensity += atten * j_inv * dlam_phys
    return intensity, tau + dtau


def _clip_step_to_cutoff(
    tau: float, alpha_inv: float, dlam_phys: float, tau_cut: float
) -> float:
    """Shorten a step so the accumulated optical depth stops at ``tau_cut``."""
    if alpha_inv <= 0.0 or tau >= tau_cut:
        return 0.0 if tau >= tau_cut else dlam_phys
    remaining = tau_cut - tau
    max_step = remaining / alpha_inv
    return min(dlam_phys, max_step)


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
    _finite(j_nu, alpha_nu, nu_hz, path_cm, tau_cut)
    if nu_hz <= 0.0 or path_cm < 0.0 or n_steps < 1:
        raise ValueError("slab frequency, path and step count are invalid")
    if tau_cut <= 0.0:
        raise ValueError("optical-depth cutoff must be positive")
    intensity = 0.0
    tau = 0.0
    ds = path_cm / n_steps
    dlam = ds / nu_hz
    j_inv = j_nu / (nu_hz * nu_hz)
    alpha_inv = nu_hz * alpha_nu
    for _ in range(n_steps):
        if tau >= tau_cut:
            break
        step = _clip_step_to_cutoff(tau, alpha_inv, dlam, tau_cut)
        intensity, tau = accumulate_invariant_step(
            intensity, tau, j_inv, alpha_inv, step
        )
        if step < dlam:
            break
    return intensity, tau


def _max_step(geometry: Geometry, state: np.ndarray) -> float:
    radius = kerr_radius_of(geometry, state)
    mass = geometry.M if geometry.M > 0.0 else 1.0
    if geometry.flat:
        return 0.5 * max(radius, 1.0)
    gap = radius - geometry.outer_horizon()
    if gap < 0.2 * mass:
        return max(1.0e-4 * mass, 0.25 * gap)
    if radius < 6.0 * mass:
        return 0.05 * mass
    if radius < 20.0 * mass:
        return 0.15 * mass
    if radius < 80.0 * mass:
        return 0.4 * mass
    # Outside the Gold emission cutoff the geodesic only has to stay accurate.
    return min(8.0 * mass, 0.02 * radius)


def _rhs_backward(geometry: Geometry):
    def rhs(_lam, state):
        dT, dx, dy, dz, dpT, dpx, dpy, dpz = hamiltonian_rhs(
            geometry,
            float(state[1]),
            float(state[2]),
            float(state[3]),
            float(state[4]),
            float(state[5]),
            float(state[6]),
            float(state[7]),
        )
        return -np.array([dT, dx, dy, dz, dpT, dpx, dpy, dpz])

    return rhs


def _future_outward(geometry: Geometry, state: np.ndarray) -> bool:
    try:
        return constants_from_ks(
            geometry, float(state[1]), float(state[2]), float(state[3]), state[4:]
        ).p_r < -1e-8
    except (ValueError, RuntimeError):
        return False


def _radius(geometry: Geometry, state: np.ndarray) -> float:
    return kerr_radius(float(state[1]), float(state[2]), float(state[3]), geometry.a)


def _has_escaped(
    geometry: Geometry,
    state: np.ndarray,
    *,
    lam: float,
    r_escape: float,
    start_radius: float,
    seen_inside: bool,
) -> bool:
    """True once a camera ray has returned to the escape sphere."""
    if lam <= 0.0:
        return False
    radius = _radius(geometry, state)
    if radius < r_escape:
        return False
    if seen_inside:
        return _future_outward(geometry, state)
    return radius > start_radius + 1e-6 or radius >= r_escape


def _boundary_time(geometry, dense, start, end, radius, *, inward):
    """Locate the first bracketed radial crossing on the accepted interpolant."""
    def crossed(t):
        r = _radius(geometry, dense(t))
        return r <= radius if inward else r >= radius

    if crossed(start):
        return start
    lo, hi = start, end
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if crossed(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _sample_invariants(
    geometry: Geometry,
    medium: TransferMedium,
    state: np.ndarray,
    observer_u: np.ndarray,
    nu_obs_hz: float,
) -> tuple[float, float, float]:
    """Return ``(j_inv, α_inv, ν_em)`` at one geodesic sample."""
    x, y, z = float(state[1]), float(state[2]), float(state[3])
    k_cov = np.asarray(state[4:], dtype=float)
    fluid = medium.fluid_state(x, y, z)
    # Frequency ratio ν_em / ν_obs = -p · u for the camera-normalised wavevector.
    nu_ratio = -float(k_cov @ fluid.u_up)
    if nu_ratio <= 0.0 or not math.isfinite(nu_ratio):
        return 0.0, 0.0, 0.0
    # Observer normalisation is imposed at launch; keep the argument live.
    if observer_u.shape != (4,):
        raise ValueError("observer four-velocity must have four components")
    nu_em = nu_obs_hz * nu_ratio
    coeffs = medium.coefficients(fluid, k_cov, nu_em)
    j_inv = coeffs.j_nu / (nu_em * nu_em)
    alpha_inv = nu_em * coeffs.alpha_nu
    return j_inv, alpha_inv, nu_em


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
        if grmhd_custom_emission(medium) or observer is None:
            backend = BACKEND_PYTHON
        else:
            backend = resolve_grmhd_backend(backend, medium)
    elif backend is None:
        # The native ray entry point needs the camera that launched ``state0``.
        # Callers that omit the observer keep the Python reference path.
        backend = BACKEND_CPP if observer is not None and native_available() else BACKEND_PYTHON
    else:
        backend = require_backend(backend)
    if backend == BACKEND_CPP:
        if observer is None:
            raise ValueError("backend='cpp' integrate_ray requires the camera observer")
        from simularity.ks.backend import native_module

        native = native_module()
        payload = native.integrate_transfer_ray(
            native_camera(observer),
            np.asarray(state0, dtype=float),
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
    _finite(r_g_cm, nu_obs_hz, r_obs, r_stop, tau_cut, rtol, atol, lam_max)
    if tau_cut <= 0.0:
        raise ValueError("optical-depth cutoff must be positive")
    if r_g_cm <= 0.0 or nu_obs_hz <= 0.0:
        raise ValueError("gravitational radius and observed frequency must be positive")
    if n_sub < 1:
        raise ValueError("substep count must be positive")
    state = np.asarray(state0, dtype=float).copy()
    if state.shape != (8,):
        raise ValueError("state must be (T, x, y, z, p_T, p_x, p_y, p_z)")
    observer_u = np.asarray(observer_u, dtype=float)
    if r_escape is None:
        r_escape = r_obs

    intensity = 0.0
    tau = 0.0
    lam = 0.0
    n_steps = 0
    seen_inside = False
    r_min = kerr_radius(float(state[1]), float(state[2]), float(state[3]), geometry.a)
    stop = "affine_limit"
    rhs = _rhs_backward(geometry)
    start_radius = r_min
    mass_geom = geometry.M if geometry.M > 0.0 else 1.0

    while lam < lam_max - 1e-15:
        radius = kerr_radius_of(geometry, state)
        r_min = min(r_min, radius)
        if radius < start_radius - 1e-6 * mass_geom:
            seen_inside = True
        if not geometry.flat and radius <= r_stop:
            stop = "capture"
            break
        if tau >= tau_cut:
            stop = "tau_cut"
            break
        if _has_escaped(
            geometry,
            state,
            lam=lam,
            r_escape=r_escape,
            start_radius=start_radius,
            seen_inside=seen_inside,
        ):
            stop = "escape"
            break

        chunk = _max_step(geometry, state)
        t_end = min(lam_max, lam + chunk)
        def capture_event(_t, y):
            return _radius(geometry, y) - r_stop

        capture_event.terminal = True
        capture_event.direction = -1
        solution = solve_ivp(
            rhs,
            (lam, t_end),
            state,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            dense_output=True,
            max_step=chunk,
            events=None if geometry.flat else capture_event,
        )
        if solution.y.size == 0:
            stop = "solver_failure"
            break
        t_samples = solution.t
        for index in range(len(t_samples) - 1):
            t0 = float(t_samples[index])
            t1 = float(t_samples[index + 1])
            if t1 <= t0:
                continue
            dense = solution.sol
            for sub in range(n_sub):
                lam_start = t0 + sub / n_sub * (t1 - t0)
                lam_end = t0 + (sub + 1) / n_sub * (t1 - t0)
                sb = dense(lam_end)
                r_end = _radius(geometry, sb)
                captured = (not geometry.flat) and r_end <= r_stop
                if captured:
                    lam_end = _boundary_time(geometry, dense, lam_start, lam_end, r_stop,
                                             inward=True)
                    sb = dense(lam_end)
                    r_end = _radius(geometry, sb)
                seen_end = seen_inside or (
                    r_end < start_radius - 1e-6 * mass_geom
                )
                escaped = (not captured) and _has_escaped(
                    geometry, sb, lam=lam_end, r_escape=r_escape,
                    start_radius=start_radius, seen_inside=seen_end,
                )
                if escaped:
                    lam_end = _boundary_time(geometry, dense, lam_start, lam_end, r_escape,
                                             inward=False)
                    sb = dense(lam_end)
                # Recompute coefficients on the *retained* interval whenever
                # a trial midpoint predicts an optical-depth cutoff. If the
                # opacity falls after shortening, continue over the remainder.
                physical_per_geom = affine_step_cgs(
                    1.0, r_g_cm=r_g_cm,
                    geometric_mass=geometry.M if geometry.M > 0.0 else 1.0,
                    nu_unit_hz=nu_obs_hz,
                )
                def sample_at(t):
                    mid = dense(t)
                    if r_emit is not None and _radius(geometry, mid) > r_emit:
                        return 0.0, 0.0
                    j_inv, alpha_inv, _nu = _sample_invariants(
                        geometry, medium, mid, observer_u, nu_obs_hz
                    )
                    return j_inv, alpha_inv

                cursor = lam_start
                refining = False
                step_limit = math.inf
                while cursor < lam_end and tau < tau_cut:
                    full_step = (lam_end - cursor) * physical_per_geom
                    step = min(full_step, step_limit)
                    clipped_before = False
                    for _ in range(64):
                        midpoint = cursor + 0.5 * (step / physical_per_geom)
                        j_inv, alpha_inv = sample_at(midpoint)
                        clipped = _clip_step_to_cutoff(tau, alpha_inv, step, tau_cut)
                        if clipped < step and step - clipped > 1e-12 * step:
                            refining = True
                            if r_emit is not None and _radius(geometry, dense(cursor)) > r_emit:
                                # Locate entry to the known emitter instead
                                # of repeatedly taking microscopic vacuum steps.
                                cursor = _boundary_time(geometry, dense, cursor, midpoint,
                                                        r_emit, inward=True)
                                n_steps += 1
                                break
                            # The first estimate also handles constant-opacity
                            # slabs exactly. If a further resampled estimate
                            # contracts slowly, make geometric progress instead
                            # of exhausting fixed-point iterations near a root.
                            step = min(clipped, 0.5 * step) if clipped_before else clipped
                            clipped_before = True
                            continue
                        if refining and step > 0.0:
                            # Check the opacity integral on the retained
                            # interval. A cutoff found by clipping a coarse
                            # midpoint alone can be badly biased for gradients.
                            quarter = 0.25 * (step / physical_per_geom)
                            _, a_left = sample_at(cursor + quarter)
                            _, a_right = sample_at(cursor + 3.0 * quarter)
                            average = 0.5 * a_left + 0.5 * a_right
                            if abs(average - alpha_inv) > CUTOFF_QUADRATURE_RTOL * max(
                                average, alpha_inv
                            ):
                                step *= 0.5
                                continue
                        intensity, tau = accumulate_invariant_step(
                            intensity, tau, j_inv, alpha_inv, clipped
                        )
                        if clipped < step:
                            tau = tau_cut
                        next_cursor = min(lam_end, cursor + clipped / physical_per_geom)
                        if step == full_step and clipped >= step:
                            next_cursor = lam_end
                        if tau_cut - tau <= 8 * math.ulp(tau_cut):
                            tau = tau_cut
                        if next_cursor <= cursor and tau < tau_cut:
                            raise RuntimeError("optical-depth cutoff cannot be resolved")
                        cursor = next_cursor
                        n_steps += 1
                        if refining:
                            step_limit = 2.0 * step
                        break
                    else:
                        raise RuntimeError("optical-depth cutoff did not converge")
                if tau >= tau_cut:
                    lam_end = cursor
                    sb = dense(lam_end)
                r_here = _radius(geometry, sb)
                r_min = min(r_min, r_here)
                if r_here < start_radius - 1e-6 * mass_geom:
                    seen_inside = True
                if tau >= tau_cut:
                    stop = "tau_cut"
                    state = sb
                    lam = lam_end
                    break
                if captured or (not geometry.flat and r_here <= r_stop):
                    stop = "capture"
                    state = sb
                    lam = lam_end
                    break
                if escaped:
                    stop = "escape"
                    state = sb
                    lam = lam_end
                    break
            else:
                continue
            break
        else:
            state = np.array(solution.y[:, -1], dtype=float)
            lam = float(solution.t[-1])
            if solution.status == 1:
                stop = "capture"
                break
            if solution.status < 0:
                stop = "solver_failure"
                break
            continue
        break
    else:
        stop = "affine_limit"

    intensity_nu = (nu_obs_hz ** 3) * intensity
    return RayTransferResult(
        intensity_invariant=intensity,
        optical_depth=tau,
        intensity_nu=intensity_nu,
        stop=stop,
        n_steps=n_steps,
        r_min=r_min,
    )


def launch_state(observer, direction) -> np.ndarray:
    """Pack the Cartesian camera launch used by the transfer integrator."""
    launch = observer.launch(direction)
    return pack_state(
        observer.event.T, observer.event.x, observer.event.y, observer.event.z, launch.p_cov
    )
