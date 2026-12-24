"""Cartesian Kerr–Schild Hamiltonian integrator for null geodesics.

Time orientation
----------------
The state stores the **future-directed** covariant photon momentum
``p_μ``, matching :meth:`simularity.ks.camera.CartesianObserver.launch` and
:class:`simularity.ks.camera.LocalLaunch`. Two orientations share that state:

* ``forward`` — future-directed. The affine parameter ``λ`` increases
  into the future. Used for horizon-crossing checks.
* ``backward`` — past-directed camera rays. ``λ`` increases into the
  past, so the coordinate field is minus the future Hamiltonian field
  and the momentum field flips with it. This is the orientation used
  to trace a camera ray back to the sky.

Hamiltonian
-----------
With ``H = (1/2) g^{μν} p_μ p_ν`` the future field is

    dx^μ / dλ = g^{μν} p_ν,
    dp_μ / dλ = -(1/2) (∂_μ g^{αβ}) p_α p_β.

The metric is stationary, ``∂_T g^{αβ} = 0``, so ``p_T = -E`` is
conserved. Spatial derivatives come from
:func:`simularity.ks.geometry.inverse_metric_and_derivatives`.

State
-----
``(T, x, y, z, p_T, p_x, p_y, p_z)``.

Error controls
--------------
DOP853 with requested ``rtol`` / ``atol``. SciPy clamps ``rtol`` below
``100 ε``; both values are recorded. ``lam_max`` and ``nfev_max`` bound
the affine interval and the right-hand-side budget. ``max_step`` caps
the DOP853 step; the default leaves the step unrestricted.

Stop conditions
---------------
Callers supply terminal events (handoff radius, pre-horizon sample,
interior radius). Exhausting ``lam_max`` or ``nfev_max``, hitting the
Kerr ring ``r = 0``, or an integrator failure is a numerical stop, not
capture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy import finfo
from scipy import __version__ as SCIPY_VERSION
from scipy.integrate import solve_ivp

from simularity.ks.geometry import (
    Geometry,
    axial_angular_momentum,
    inverse_metric,
    inverse_metric_and_derivatives,
    kerr_radius,
    killing_energy,
)

_EPS = float(finfo(float).eps)
RTOL_FLOOR = 100.0 * _EPS
STATE_SIZE = 8
ORIENTATIONS = ("forward", "backward")


def effective_rtol(rtol: float) -> float:
    return max(float(rtol), RTOL_FLOOR)


@dataclass
class CartesianDiagnostics:
    """Step counts and conservation errors for one Cartesian ray."""

    rtol_requested: float
    rtol_effective: float
    atol: list[float]
    scipy_version: str
    orientation: str
    n_steps: int = 0
    n_eval: int = 0
    samples: int = 0
    null_max: float = 0.0
    e_max_abs: float = 0.0
    l_max_abs: float = 0.0
    q_max_abs: float = 0.0
    e0: float = 0.0
    l0: float = 0.0
    q0: float = 0.0
    r_min: float = math.inf


@dataclass
class IntegrationResult:
    """Terminal state of one Hamiltonian integration."""

    success: bool
    state: np.ndarray
    lam: float
    diagnostics: CartesianDiagnostics
    event: str | None = None
    failure: str | None = None
    r: float | None = None


def hamiltonian_rhs_metric(
    geometry: Geometry, x: float, y: float, z: float, p_cov: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Future Hamiltonian field from ``inverse_metric_and_derivatives``.

    Returns ``(dx^μ/dλ, dp_μ/dλ)``.
    """
    ginv, dginv = inverse_metric_and_derivatives(geometry, x, y, z)
    p = np.asarray(p_cov, dtype=float)
    dx = ginv @ p
    dp = np.array([-0.5 * float(p @ dginv[mu] @ p) for mu in range(4)])
    return dx, dp


def hamiltonian_rhs(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    p_t: float,
    p_x: float,
    p_y: float,
    p_z: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Future field ``(dT, dx, dy, dz, dp_T, dp_x, dp_y, dp_z)``.

    The scalar kernel matches :func:`hamiltonian_rhs_metric` and is the
    form used by the integrator.
    """
    if geometry.flat:
        return -p_t, p_x, p_y, p_z, 0.0, 0.0, 0.0, 0.0
    r = kerr_radius(x, y, z, geometry.a)
    if r == 0.0:
        raise ValueError("Cartesian Kerr-Schild metric is singular at the Kerr ring r = 0")
    M = geometry.M
    a = geometry.a
    q2 = geometry.charge * geometry.charge
    if a == 0.0:
        drx, dry, drz = x / r, y / r, z / r
    else:
        tmp = x * x + y * y + z * z - a * a
        scale = math.hypot(tmp, 2.0 * a * z)
        drx = x * r / scale
        dry = y * r / scale
        drz = z * (scale + x * x + y * y + z * z + a * a) / (2.0 * r * scale)
    polar = r ** 4 + a * a * z * z
    numer = (2.0 * M * r - q2) * r * r
    two_h = numer / polar
    H = 0.5 * two_h
    denom = r * r + a * a
    ell_x = (r * x + a * y) / denom
    ell_y = (r * y - a * x) / denom
    ell_z = z / r
    # ℓ^T = -1, ℓ^i = ℓ_i, so ℓ·p = -p_T + ℓ_x p_x + ℓ_y p_y + ℓ_z p_z.
    ell_dot_p = -p_t + ell_x * p_x + ell_y * p_y + ell_z * p_z
    two_h_ell_p = two_h * ell_dot_p
    dT = -p_t + two_h_ell_p
    dx = p_x - two_h_ell_p * ell_x
    dy = p_y - two_h_ell_p * ell_y
    dz = p_z - two_h_ell_p * ell_z
    d_numer_dr = 6.0 * M * r * r - 2.0 * q2 * r
    d_polar_dr = 4.0 * r ** 3
    d_two_h_dr = (d_numer_dr * polar - numer * d_polar_dr) / (polar * polar)
    d_two_h_dz = -numer * (2.0 * a * a * z) / (polar * polar)
    dH = (
        0.5 * d_two_h_dr * drx,
        0.5 * d_two_h_dr * dry,
        0.5 * (d_two_h_dr * drz + d_two_h_dz),
    )
    dr = (drx, dry, drz)
    dp_spatial = []
    for i in range(3):
        d_denom = 2.0 * r * dr[i]
        d_ell_x = (
            (dr[i] * x + (r if i == 0 else 0.0) + (a if i == 1 else 0.0)) * denom
            - (r * x + a * y) * d_denom
        ) / (denom * denom)
        d_ell_y = (
            (dr[i] * y + (r if i == 1 else 0.0) - (a if i == 0 else 0.0)) * denom
            - (r * y - a * x) * d_denom
        ) / (denom * denom)
        d_ell_z = ((1.0 if i == 2 else 0.0) * r - z * dr[i]) / (r * r)
        dell_dot_p = d_ell_x * p_x + d_ell_y * p_y + d_ell_z * p_z
        dp_spatial.append(dH[i] * ell_dot_p * ell_dot_p + two_h * ell_dot_p * dell_dot_p)
    return dT, dx, dy, dz, 0.0, dp_spatial[0], dp_spatial[1], dp_spatial[2]


def pack_state(T: float, x: float, y: float, z: float, p_cov) -> np.ndarray:
    p = np.asarray(p_cov, dtype=float)
    if p.shape != (4,):
        raise ValueError("covariant momentum must have four components")
    return np.array([T, x, y, z, p[0], p[1], p[2], p[3]], dtype=float)


def kerr_radius_of(geometry: Geometry, state: np.ndarray) -> float:
    return kerr_radius(float(state[1]), float(state[2]), float(state[3]), geometry.a)


def _sample_conservation(
    geometry: Geometry,
    state: np.ndarray,
    diag: CartesianDiagnostics,
    q_of_state,
) -> None:
    p = state[4:]
    ginv = inverse_metric(geometry, float(state[1]), float(state[2]), float(state[3]))
    null = float(p @ ginv @ p)
    energy = killing_energy(p)
    angular = axial_angular_momentum(p, float(state[1]), float(state[2]))
    diag.samples += 1
    diag.null_max = max(diag.null_max, abs(null))
    diag.e_max_abs = max(diag.e_max_abs, abs(energy - diag.e0))
    diag.l_max_abs = max(diag.l_max_abs, abs(angular - diag.l0))
    try:
        diag.r_min = min(diag.r_min, kerr_radius_of(geometry, state))
    except ValueError:
        pass
    if q_of_state is not None:
        try:
            q_now = float(q_of_state(state))
        except (ValueError, RuntimeError, ZeroDivisionError):
            return
        if math.isfinite(q_now):
            diag.q_max_abs = max(diag.q_max_abs, abs(q_now - diag.q0))


def integrate_hamiltonian(
    geometry: Geometry,
    state0: np.ndarray,
    *,
    orientation: str = "forward",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    lam_max: float = 1.0e6,
    nfev_max: int = 250_000,
    events: list | None = None,
    q_of_state=None,
    stop_on_ring: bool = True,
    max_step: float = np.inf,
) -> IntegrationResult:
    """Integrate the Cartesian Hamiltonian from ``state0``.

    ``events`` are SciPy event callables ``event(λ, state)``. The first
    event that fires ends the integration. A ring event is appended when
    ``stop_on_ring`` is true and the spacetime is not flat.
    """
    if orientation not in ORIENTATIONS:
        raise ValueError("orientation must be 'forward' or 'backward'")
    state0 = np.asarray(state0, dtype=float)
    if state0.shape != (STATE_SIZE,):
        raise ValueError("state must be (T, x, y, z, p_T, p_x, p_y, p_z)")
    atol_vector = [float(atol)] * STATE_SIZE
    p0 = state0[4:]
    diag = CartesianDiagnostics(
        rtol_requested=float(rtol),
        rtol_effective=effective_rtol(rtol),
        atol=list(atol_vector),
        scipy_version=SCIPY_VERSION,
        orientation=orientation,
        e0=killing_energy(p0),
        l0=axial_angular_momentum(p0, float(state0[1]), float(state0[2])),
    )
    if q_of_state is not None:
        try:
            diag.q0 = float(q_of_state(state0))
        except (ValueError, RuntimeError, ZeroDivisionError):
            diag.q0 = 0.0
    sign = 1.0 if orientation == "forward" else -1.0
    nfev_box = [0]

    def rhs(_lam, state):
        nfev_box[0] += 1
        if nfev_box[0] > nfev_max:
            raise RuntimeError("field-evaluation budget exhausted")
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
        return sign * np.array([dT, dx, dy, dz, dpT, dpx, dpy, dpz])

    user_events = list(events or [])
    ring_event = None
    if stop_on_ring and not geometry.flat:
        def ring_event(_lam, state):
            try:
                return kerr_radius_of(geometry, state) - 1e-14
            except ValueError:
                return -1.0

        ring_event.terminal = True
        ring_event.direction = -1.0
        user_events.append(ring_event)

    _sample_conservation(geometry, state0, diag, q_of_state)
    try:
        sol = solve_ivp(
            rhs,
            (0.0, float(lam_max)),
            state0,
            method="DOP853",
            rtol=rtol,
            atol=atol_vector,
            events=user_events or None,
            dense_output=False,
            max_step=float(max_step),
        )
    except (RuntimeError, ValueError) as err:
        diag.n_eval = nfev_box[0]
        return IntegrationResult(
            success=False,
            state=state0.copy(),
            lam=0.0,
            diagnostics=diag,
            failure=str(err),
            r=_safe_radius(geometry, state0),
        )

    diag.n_steps = max(len(sol.t) - 1, 0)
    diag.n_eval = int(sol.nfev)
    if sol.y.size:
        for column in range(sol.y.shape[1]):
            _sample_conservation(geometry, sol.y[:, column], diag, q_of_state)

    if sol.status < 0:
        last = sol.y[:, -1] if sol.y.size else state0
        return IntegrationResult(
            success=False,
            state=np.array(last, dtype=float),
            lam=float(sol.t[-1]) if len(sol.t) else 0.0,
            diagnostics=diag,
            failure=sol.message,
            r=_safe_radius(geometry, last),
        )

    fired_name = None
    state = sol.y[:, -1].copy()
    lam = float(sol.t[-1])
    if sol.t_events:
        for index, times in enumerate(sol.t_events):
            if len(times):
                state = sol.y_events[index][-1].copy()
                lam = float(times[-1])
                if ring_event is not None and index == len(user_events) - 1:
                    fired_name = "ring"
                    return IntegrationResult(
                        success=False,
                        state=state,
                        lam=lam,
                        diagnostics=diag,
                        event=fired_name,
                        failure="reached the Kerr ring r = 0",
                        r=_safe_radius(geometry, state),
                    )
                fired_name = getattr(user_events[index], "name", f"event_{index}")
                break

    if fired_name is None and lam >= lam_max - 1e-15:
        return IntegrationResult(
            success=False,
            state=state,
            lam=lam,
            diagnostics=diag,
            failure="step budget exhausted",
            r=_safe_radius(geometry, state),
        )
    _sample_conservation(geometry, state, diag, q_of_state)
    return IntegrationResult(
        success=True,
        state=state,
        lam=lam,
        diagnostics=diag,
        event=fired_name,
        r=_safe_radius(geometry, state),
    )


def _safe_radius(geometry: Geometry, state: np.ndarray) -> float | None:
    try:
        return kerr_radius_of(geometry, state)
    except ValueError:
        return None


def radius_event(geometry: Geometry, radius: float, *, direction: float, name: str):
    """Terminal event when the Kerr radius crosses ``radius``."""

    def event(_lam, state):
        return kerr_radius_of(geometry, state) - radius

    event.direction = float(direction)
    event.terminal = True
    event.name = name
    return event
