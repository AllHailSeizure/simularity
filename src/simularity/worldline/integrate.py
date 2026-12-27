"""Timelike worldline integration with Fermi–Walker tetrad transport.

The observer state is stored in ingoing Cartesian Kerr–Schild coordinates
as ``(T, x, y, z, u^μ, e1^μ, e2^μ, e3^μ)``. Geodesic motion uses the
Hamiltonian field of the covariant four-momentum. A user-supplied proper
acceleration ``a^μ`` is projected orthogonal to ``u`` and drives both the
worldline, ``∇_u u = a``, and Fermi–Walker transport of the spatial triad.
Zero acceleration recovers parallel transport.

Integration proceeds in proper time ``τ`` and stops at a clean interior
margin: ``r > ε`` for geodesic motion and ``r > r₋ + ε`` when the
acceleration is nonzero.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp

from simularity.ks.geometry import (
    Geometry,
    inverse_metric,
    kerr_radius,
    metric,
)
from simularity.ks.integrator import hamiltonian_rhs_metric
from simularity.worldline.connection import (
    christoffel,
    kerr_radius_of,
    tidal_eigenvalues,
)
from simularity.worldline.tetrad import (
    enforce_acceleration_orthogonality,
    four_velocity_norm,
    normalize_four_velocity,
    orthonormalize_tetrad,
    tetrad_orthonormality_error,
)

Acceleration = Callable[..., np.ndarray]


@dataclass(frozen=True)
class WorldlineSample:
    """One proper-time sample of an observer worldline."""

    tau: float
    position: np.ndarray
    four_velocity: np.ndarray
    spatial_tetrad: np.ndarray
    radius: float
    tidal_eigenvalues: np.ndarray
    four_velocity_norm: float
    tetrad_error: float


@dataclass
class WorldlineResult:
    """Integrated observer worldline and tetrad history."""

    success: bool
    stop: str
    samples: list[WorldlineSample]
    tau: np.ndarray
    position: np.ndarray
    four_velocity: np.ndarray
    spatial_tetrad: np.ndarray
    tidal_eigenvalues: np.ndarray
    message: str = ""

    @property
    def T(self) -> np.ndarray:
        return self.position[:, 0]

    @property
    def x(self) -> np.ndarray:
        return self.position[:, 1]

    @property
    def y(self) -> np.ndarray:
        return self.position[:, 2]

    @property
    def z(self) -> np.ndarray:
        return self.position[:, 3]


def default_interior_margin(geometry: Geometry) -> float:
    # Use the spacetime's own length scale, including for M < 1.
    # Minkowski space alone has no intrinsic mass scale.
    return 1.0e-3 if geometry.flat else 1.0e-3 * geometry.M


def interior_stop_radius(
    geometry: Geometry, *, accelerated: bool, margin: float | None = None
) -> float:
    """Innermost allowed Kerr radius, or zero for unbounded Minkowski space."""
    eps = default_interior_margin(geometry) if margin is None else float(margin)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("interior margin must be positive")
    if geometry.flat:
        return 0.0
    if accelerated:
        return geometry.horizons()[1] + eps
    return eps


def _acceleration_is_nonzero(acceleration) -> bool:
    array = np.asarray(acceleration, dtype=float)
    if array.shape != (4,):
        raise ValueError("proper acceleration must have four components")
    return bool(np.any(array != 0.0))


def _evaluate_acceleration(
    acceleration,
    tau: float,
    position: np.ndarray,
    four_velocity: np.ndarray,
) -> np.ndarray:
    if acceleration is None:
        return np.zeros(4)
    if callable(acceleration):
        try:
            value = acceleration(tau, position, four_velocity)
        except TypeError:
            value = acceleration(tau)
        return np.asarray(value, dtype=float)
    return np.asarray(acceleration, dtype=float)


def _pack_state(position, momentum, spatial_tetrad) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(position, dtype=float),
            np.asarray(momentum, dtype=float),
            np.asarray(spatial_tetrad, dtype=float).reshape(12),
        ]
    )


def _unpack_state(state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    position = np.array(state[0:4], dtype=float)
    momentum = np.array(state[4:8], dtype=float)
    spatial = np.array(state[8:20], dtype=float).reshape(3, 4)
    return position, momentum, spatial


def _sample_from_state(
    geometry: Geometry,
    tau: float,
    state: np.ndarray,
    *,
    compute_tides: bool,
) -> WorldlineSample:
    position, momentum, spatial = _unpack_state(state)
    ginv = inverse_metric(geometry, float(position[1]), float(position[2]), float(position[3]))
    four_velocity = ginv @ momentum
    radius = kerr_radius(float(position[1]), float(position[2]), float(position[3]), geometry.a)
    tides = (
        tidal_eigenvalues(geometry, position, four_velocity, spatial)
        if compute_tides
        else np.full(3, np.nan)
    )
    return WorldlineSample(
        tau=float(tau),
        position=position,
        four_velocity=four_velocity,
        spatial_tetrad=spatial,
        radius=float(radius),
        tidal_eigenvalues=tides,
        four_velocity_norm=four_velocity_norm(geometry, position, four_velocity),
        tetrad_error=tetrad_orthonormality_error(
            geometry, position, four_velocity, spatial
        ),
    )


def integrate_worldline(
    geometry: Geometry,
    position,
    four_velocity,
    *,
    tetrad=None,
    acceleration: Acceleration | np.ndarray | None = None,
    tau_max: float = 100.0,
    n_samples: int = 65,
    sample_times=None,
    rtol: float = 1.0e-13,
    atol: float = 1.0e-14,
    interior_margin: float | None = None,
    compute_tides: bool = True,
    max_step: float = np.inf,
    backend: str = "python",
) -> WorldlineResult:
    """Integrate a timelike observer and Fermi–Walker tetrad.

    ``acceleration`` may be ``None`` (geodesic), a coordinate 4-vector, a
    callable ``a(τ)``, or a callable ``a(τ, position, four_velocity)``.
    The returned samples keep the integrated tetrad; they are not
    re-orthonormalised after the fact. A delayed acceleration callback may
    start a powered phase only outside the powered interior margin. Like
    other time-dependent forcing, rapid on/off changes must be resolved by
    the supplied max_step if the adaptive solver would miss them.
    ``backend="cpp"`` integrates each phase and its dense samples natively;
    tidal diagnostics use the same reference postprocessing.
    """
    if backend not in {"python", "cpp"}:
        raise ValueError("backend must be 'python' or 'cpp'")
    position = np.asarray(position, dtype=float)
    if position.shape != (4,) or not np.all(np.isfinite(position)):
        raise ValueError("position must be a finite (T, x, y, z) vector")
    if not math.isfinite(tau_max) or tau_max <= 0.0:
        raise ValueError("tau_max must be positive")
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    four_velocity = normalize_four_velocity(geometry, position, four_velocity)
    spatial = orthonormalize_tetrad(geometry, position, four_velocity, tetrad)
    initial_acceleration = enforce_acceleration_orthogonality(
        geometry,
        position,
        four_velocity,
        _evaluate_acceleration(acceleration, 0.0, position, four_velocity),
    )
    accelerated = _acceleration_is_nonzero(initial_acceleration)
    r_stop = interior_stop_radius(
        geometry, accelerated=accelerated, margin=interior_margin
    )
    r0 = kerr_radius_of(geometry, position)
    if not geometry.flat and r0 <= r_stop:
        raise ValueError("initial radius is inside the interior stop margin")

    g0 = metric(geometry, float(position[1]), float(position[2]), float(position[3]))
    momentum0 = g0 @ four_velocity
    state0 = _pack_state(position, momentum0, spatial)

    def rhs(tau, state):
        pos, mom, triad = _unpack_state(state)
        x, y, z = float(pos[1]), float(pos[2]), float(pos[3])
        ginv = inverse_metric(geometry, x, y, z)
        u = ginv @ mom
        acc = enforce_acceleration_orthogonality(
            geometry,
            pos,
            u,
            _evaluate_acceleration(acceleration, float(tau), pos, u),
        )
        _, dp_geo = hamiltonian_rhs_metric(geometry, x, y, z, mom)
        g = metric(geometry, x, y, z)
        dp = dp_geo + g @ acc
        gamma = christoffel(geometry, x, y, z)
        transported = np.empty((3, 4))
        for i in range(3):
            transported[i] = -np.einsum("mab,a,b->m", gamma, u, triad[i])
            transported[i] += float(acc @ g @ triad[i]) * u
        return np.concatenate([u, dp, transported.reshape(12)])

    def make_radius_event(stop_radius):
        def radius_event(_tau, state):
            return kerr_radius(
                float(state[1]), float(state[2]), float(state[3]), geometry.a
            ) - stop_radius

        radius_event.terminal = True
        radius_event.direction = -1.0
        return radius_event

    def activation_event(tau, state):
        # A phase boundary, not a mutation during a trial RHS call. Its sign
        # depends solely on the supplied state and proper time, so root
        # localization can evaluate either side in any order.
        pos, mom, _ = _unpack_state(state)
        u = inverse_metric(geometry, *pos[1:4]) @ mom
        acc = enforce_acceleration_orthogonality(
            geometry,
            pos,
            u,
            _evaluate_acceleration(acceleration, float(tau), pos, u),
        )
        return -1.0 if _acceleration_is_nonzero(acc) else 1.0

    activation_event.terminal = True
    activation_event.direction = -1.0

    powered_stop = interior_stop_radius(
        geometry, accelerated=True, margin=interior_margin
    )

    def solve_segment(start_tau, start_state, stop_radius, *, watch_activation):
        if backend == "cpp":
            from simularity.ks.backend import native_module

            native = native_module()
            if acceleration is None:
                callback = None
            elif callable(acceleration):
                callback = lambda tau, pos, u: _evaluate_acceleration(acceleration, tau, pos, u)
            else:
                callback = np.asarray(acceleration, dtype=float)
            result = native.integrate_worldline_segment(
                native.Geometry(geometry.M, geometry.a, geometry.charge),
                np.asarray(start_state, dtype=float), start_tau, float(tau_max),
                stop_radius, callback, watch_activation, float(rtol), float(atol), float(max_step),
            )
            # A native startup failure may precede the first dense-history
            # entry. Match the reference exception path instead of exposing
            # an evaluator that cannot even return the initial sample.
            if not result.success and result.t == start_tau:
                raise RuntimeError(result.failure or "native worldline integration failed at startup")
            names = ["interior", "activation"] if watch_activation else ["interior"]
            t_events = [np.array([result.t]) if result.event == name else np.empty(0) for name in names]
            y_events = [result.evaluate(result.t)[None, :] if result.event == name else np.empty((0, 20)) for name in names]
            return SimpleNamespace(t=np.array([start_tau, result.t]), t_events=t_events,
                                   y_events=y_events, sol=result.evaluate,
                                   success=result.success, message=result.failure)
        events = [] if geometry.flat else [make_radius_event(stop_radius)]
        if watch_activation:
            events.append(activation_event)
        return solve_ivp(
            rhs,
            (start_tau, float(tau_max)),
            start_state,
            method="DOP853",
            rtol=float(rtol),
            atol=float(atol),
            events=events,
            dense_output=True,
            max_step=float(max_step),
        )

    if sample_times is None:
        t_eval = np.linspace(0.0, float(tau_max), int(n_samples))
    else:
        t_eval = np.asarray(sample_times, dtype=float)
        if t_eval.ndim != 1 or t_eval.size == 0:
            raise ValueError("sample_times must be a non-empty 1-d array")
        if np.any(t_eval < 0.0) or np.any(np.diff(t_eval) < 0.0):
            raise ValueError("sample_times must be non-decreasing and non-negative")

    try:
        # Once acceleration actually activates on the trajectory, retain the
        # powered margin even if the observer later coasts. With a delayed
        # callback, first solve until the activation boundary or the geodesic
        # interior margin, then start a separate powered phase if allowed.
        watch_activation = (
            not geometry.flat and acceleration is not None and not accelerated and powered_stop > r_stop
        )
        solution = solve_segment(
            0.0, state0, r_stop, watch_activation=watch_activation
        )
        segments = [solution]
        activation_inside_margin = False
        if watch_activation and len(solution.t_events[1]):
            switch_tau = float(solution.t_events[1][-1])
            switch_state = solution.y_events[1][-1]
            r_stop = powered_stop
            switch_r = kerr_radius(
                float(switch_state[1]), float(switch_state[2]),
                float(switch_state[3]), geometry.a
            )
            if switch_r <= r_stop:
                # The observer reached the activation time while geodesic,
                # but may not start an accelerated phase inside this margin.
                activation_inside_margin = True
            elif switch_tau < tau_max:
                solution = solve_segment(
                    switch_tau, switch_state, r_stop, watch_activation=False
                )
                segments.append(solution)
    except (RuntimeError, ValueError) as err:
        sample = _sample_from_state(geometry, 0.0, state0, compute_tides=compute_tides)
        return WorldlineResult(
            success=False,
            stop="failure",
            samples=[sample],
            tau=np.array([0.0]),
            position=sample.position[None, :],
            four_velocity=sample.four_velocity[None, :],
            spatial_tetrad=sample.spatial_tetrad[None, :, :],
            tidal_eigenvalues=sample.tidal_eigenvalues[None, :],
            message=str(err),
        )

    hit_interior = activation_inside_margin or bool(
        solution.t_events and len(solution.t_events[0])
    )
    tau_end = float(solution.t[-1])
    if not geometry.flat and not hit_interior:
        final_state = solution.sol(tau_end)
        final_r = kerr_radius(
            float(final_state[1]), float(final_state[2]), float(final_state[3]), geometry.a
        )
        radius_tol = 1.0e-12 * max(
            r_stop, 1.0 if geometry.flat else geometry.M
        )
        if final_r <= r_stop + radius_tol:
            hit_interior = True
    # Evaluate the dense solution only inside its actual time interval.
    # Absolute time slack can cause severe extrapolation on small scales.
    times = t_eval[t_eval <= tau_end]
    if times.size == 0 or times[0] != 0.0:
        times = np.concatenate([[0.0], times])
    if times[-1] < tau_end:
        times = np.concatenate([times, [tau_end]])

    def sample_state(tau):
        for segment in segments[:-1]:
            if tau <= segment.t[-1]:
                return segment.sol(tau)
        return segments[-1].sol(tau)

    samples = [
        _sample_from_state(
            geometry,
            float(tau),
            sample_state(float(tau)),
            compute_tides=compute_tides,
        )
        for tau in times
    ]
    if hit_interior:
        stop = "interior"
        success = True
        message = ""
    elif solution.success and tau_end >= tau_max:
        stop = "tau_max"
        success = True
        message = ""
    else:
        stop = "failure"
        success = False
        message = solution.message

    return WorldlineResult(
        success=success,
        stop=stop,
        samples=samples,
        tau=np.array([sample.tau for sample in samples]),
        position=np.vstack([sample.position for sample in samples]),
        four_velocity=np.vstack([sample.four_velocity for sample in samples]),
        spatial_tetrad=np.stack([sample.spatial_tetrad for sample in samples]),
        tidal_eigenvalues=np.vstack([sample.tidal_eigenvalues for sample in samples]),
        message=message,
    )
