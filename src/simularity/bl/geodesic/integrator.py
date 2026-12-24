"""DOP853 integration of the backward canonical Hamiltonian ray.

SciPy clamps ``rtol`` below ``100 * eps``. Requested and effective tolerances,
the SciPy version, the absolute-tolerance vector and the step count are
returned on every ray. Warnings are not filtered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import __version__ as SCIPY_VERSION
from scipy.integrate import solve_ivp
from numpy import finfo

from simularity.bl.geodesic.hamiltonian import POLE_EPSILON, carter_K, shifted_field, shifted_contraction
from simularity.bl.geodesic.metric import horizon_discriminant, outer_horizon
from simularity.bl.geodesic.polar import PolarContinuationError, continue_bl_polar_cap, is_axis_crossing
from simularity.bl.geodesic.potentials import radial_offset

_EPS = float(finfo(float).eps)
RTOL_FLOOR = 100.0 * _EPS


def effective_rtol(rtol: float) -> float:
    return max(float(rtol), RTOL_FLOOR)


@dataclass
class TraceDiagnostics:
    rtol_requested: float
    rtol_effective: float
    atol: list[float]
    scipy_version: str
    n_steps: int = 0
    n_eval: int = 0
    k_max_abs: float = 0.0
    k_max_rel: float = 0.0
    h_max: float = 0.0
    k0: float = 0.0
    samples: int = 0
    pole_crossings: int = 0
    equator_crossings: int = 0


@dataclass
class TraceResult:
    ray_class: str
    theta: float | None = None
    phi: float | None = None
    turn: float | None = None
    handoff_r: float | None = None
    handoff_theta: float | None = None
    handoff_phi: float | None = None
    handoff_p_theta: float | None = None
    w_final: float | None = None
    w_error: float | None = None
    failure: str | None = None
    diagnostics: TraceDiagnostics | None = None
    E: float = 0.0
    L: float = 0.0
    Q: float = 0.0
    K: float = 0.0


def _angles(chi: float, hemisphere: int, freeze: bool) -> tuple[float, float, float]:
    if freeze:
        return math.pi / 2.0, 1.0, 0.0
    sin_theta = math.sin(chi)
    cos_theta = hemisphere * math.cos(chi)
    theta = chi if hemisphere > 0 else math.pi - chi
    return theta, sin_theta, cos_theta


def integrate_backward(
    M: float,
    a: float,
    r_o: float,
    theta_o: float,
    phi_o: float,
    p_r: float,
    p_theta: float,
    E: float,
    L: float,
    Q: float,
    K: float,
    ray_class: str,
    turn: float | None,
    rtol: float,
    atol: float,
    handoff_r: float,
    lam_max: float = 1.0e6,
    sample_captured: bool = False,
    charge: float = 0.0,
) -> TraceResult:
    """Trace one ray. Escaped rays are integrated to ``handoff_r`` and then
    the caller attaches the tail. Captured rays are integrated only when a
    constraint sample before the horizon is requested.
    """
    atol_vector = [float(atol)] * 5
    diag = TraceDiagnostics(
        rtol_requested=float(rtol),
        rtol_effective=effective_rtol(rtol),
        atol=list(atol_vector),
        scipy_version=SCIPY_VERSION,
        k0=float(K),
    )
    result = TraceResult(
        ray_class=ray_class,
        turn=turn,
        diagnostics=diag,
        E=E,
        L=L,
        Q=Q,
        K=K,
    )
    if ray_class == "captured" and not sample_captured:
        return result
    if ray_class not in ("escaped", "captured"):
        result.failure = "unclassified"
        return result

    freeze = abs(theta_o - math.pi / 2.0) <= 1e-14 and abs(p_theta) <= 1e-14
    if theta_o <= math.pi / 2.0:
        hemisphere = 1
        chi = math.pi / 2.0 if freeze else theta_o
        p_chi = 0.0 if freeze else p_theta
    else:
        hemisphere = -1
        chi = math.pi - theta_o
        p_chi = -p_theta
    hemisphere_box = [hemisphere]
    # Evolve r−M directly. Repeatedly subtracting M from an evolved r
    # quantizes the near-horizon gap and stalls adaptive error control.
    disc = horizon_discriminant(M, a, charge)
    offset = radial_offset(M, a, E, L)
    y = np.array([r_o - M, chi, phi_o, p_r, p_chi], dtype=float)
    lam = 0.0

    def rhs(_t, state):
        return shifted_field(
            M, a, E, L,
            float(state[0]), float(state[1]), float(state[3]), float(state[4]),
            hemisphere_box[0], freeze, disc, offset,
        )

    def handoff_event(_t, state):
        # r increases through the handoff only on the final outward leg.
        return state[0] - (handoff_r - M)

    handoff_event.direction = 1.0
    handoff_event.terminal = True

    def capture_event(_t, state):
        if M <= 0.0:
            return 1.0
        r_plus = outer_horizon(M, a, charge)
        # Stay a finite distance off the horizon. The prograde photon orbit can
        # lie close to r_+, so this stop is used only for rays already classified
        # as captured; escaped rays are not given this event.
        return state[0] - (math.sqrt(disc) + min(0.2, 0.5 * (r_o - r_plus)))

    capture_event.direction = -1.0
    capture_event.terminal = True

    def pole_event(_t, state):
        return state[1] - POLE_EPSILON

    pole_event.direction = -1.0
    pole_event.terminal = True

    def equator_event(_t, state):
        return state[1] - math.pi / 2.0

    equator_event.direction = 1.0
    equator_event.terminal = True

    # Index 0 is always the handoff. Captured rays swap in the horizon stop
    # so a plunging ray does not run into the Boyer–Lindquist singularity.
    if ray_class == "captured":
        primary_event = capture_event
    else:
        primary_event = handoff_event
    if freeze:
        events = [primary_event]
    else:
        events = [primary_event, pole_event, equator_event]

    def absorb(sol):
        diag.n_steps += max(len(sol.t) - 1, 0)
        diag.n_eval += int(sol.nfev)
        if sol.y.shape[1] == 0:
            return
        for column in range(sol.y.shape[1]):
            _sample(sol.y[:, column])

    def _sample(state):
        gap, chi_s, _phi, pr_s, pchi_s = (float(v) for v in state)
        theta, sin_theta, cos_theta = _angles(chi_s, hemisphere_box[0], freeze)
        if sin_theta < 1e-10:
            return
        p_th = 0.0 if freeze else hemisphere_box[0] * pchi_s
        k_now = carter_K(a, E, L, p_th, sin_theta)
        h_now = shifted_contraction(M, a, E, L, gap, sin_theta, cos_theta, pr_s, p_th, disc, offset)
        diag.samples += 1
        diag.k_max_abs = max(diag.k_max_abs, abs(k_now - K))
        scale = max(abs(K), 1e-30)
        diag.k_max_rel = max(diag.k_max_rel, abs(k_now - K) / scale)
        e2 = E * E if E != 0.0 else 1.0
        diag.h_max = max(diag.h_max, abs(h_now) / e2)

    _sample(y)
    finished = False
    for _segment in range(100000):
        if lam >= lam_max:
            result.failure = "step budget exhausted"
            result.ray_class = "unresolved"
            return result
        sol = solve_ivp(
            rhs,
            (lam, lam_max),
            y,
            method="DOP853",
            rtol=rtol,
            atol=atol_vector,
            events=events,
            dense_output=False,
        )
        absorb(sol)
        if sol.status < 0:
            last = sol.y[:, -1] if sol.y.size else y
            chi_now = float(last[1])
            p_chi_now = float(last[4])
            # A near-edge ray can reach the pole only after a long affine time.
            # DOP853 then cannot place the χ = ε root: the required step is
            # smaller than the spacing of λ. The state is already on the cap,
            # so finish the crossing analytically and continue.
            if (not freeze) and chi_now < 1e-6 and p_chi_now > 0.0:
                y = np.array(last, dtype=float)
                lam = float(sol.t[-1]) if len(sol.t) else lam
                lam_box = [lam]
                try:
                    _handle_polar_cap(
                        M, a, E, L, y, hemisphere_box, lam_box, rtol, atol_vector[0], charge
                    )
                except PolarContinuationError as err:
                    result.failure = f"polar continuation failed: {err}"
                    result.ray_class = "unresolved"
                    return result
                lam = lam_box[0]
                diag.pole_crossings += 1
                continue
            result.failure = (
                f"{sol.message} at r={float(last[0]) + M:.6e} χ={chi_now:.6e} "
                f"p_χ={p_chi_now:.6e} λ={float(sol.t[-1]) if len(sol.t) else lam:.6e}"
            )
            result.ray_class = "unresolved"
            return result
        lam = float(sol.t[-1])
        y = sol.y[:, -1].copy()
        fired = [len(ev) > 0 for ev in sol.t_events]
        if fired[0]:
            y = sol.y_events[0][-1].copy()
            theta, _sin_theta, _cos_theta = _angles(float(y[1]), hemisphere_box[0], freeze)
            result.handoff_r = float(y[0]) + M
            result.handoff_theta = theta
            result.handoff_phi = float(y[2])
            result.handoff_p_theta = 0.0 if freeze else hemisphere_box[0] * float(y[4])
            finished = True
            break
        if not freeze and len(fired) > 1 and fired[1]:
            y = sol.y_events[1][-1].copy()
            lam_box = [lam]
            try:
                _handle_polar_cap(
                    M, a, E, L, y, hemisphere_box, lam_box, rtol, atol_vector[0], charge
                )
            except PolarContinuationError as err:
                result.failure = f"polar continuation failed: {err}"
                result.ray_class = "unresolved"
                return result
            lam = lam_box[0]
            diag.pole_crossings += 1
            continue
        if not freeze and len(fired) > 2 and fired[2]:
            y = sol.y_events[2][-1].copy()
            y[1] = math.pi / 2.0
            y[4] = -float(y[4])
            hemisphere_box[0] = -hemisphere_box[0]
            diag.equator_crossings += 1
            continue
        # No event and the solver stopped at lam_max.
        result.failure = "step budget exhausted"
        result.ray_class = "unresolved"
        return result
    if not finished:
        result.failure = "event budget exhausted"
        result.ray_class = "unresolved"
    return result


def _handle_polar_cap(M, a, E, L, y, hemisphere_box, lam_box, rtol, atol, charge):
    """Finish a polar encounter: axis crossing if ``L = 0``, otherwise a turn."""
    if is_axis_crossing(L):
        _cross_pole(M, a, y, hemisphere_box, lam_box)
        return
    gap, chi, phi, p_r, p_chi, dlam = continue_bl_polar_cap(
        M,
        a,
        E,
        L,
        float(y[0]),
        float(y[1]),
        float(y[2]),
        float(y[3]),
        float(y[4]),
        hemisphere_box[0],
        rtol,
        atol,
        charge,
    )
    y[0] = gap
    y[1] = chi
    y[2] = phi
    y[3] = p_r
    y[4] = p_chi
    lam_box[0] += dlam


def _cross_pole(M, a, y, hemisphere_box, lam_box):
    """Reflect χ through the pole and add the φ → φ+π jump.

    Reserved for genuine axis crossings (``L_z = 0``). The event stops at
    ``χ = ε``. The missing piece is a straight crossing in the local
    tangent plane: χ returns to ``ε`` and φ jumps by π.
    """
    chi = float(y[1])
    p_chi = float(y[4])
    r = float(y[0]) + M
    cos_theta = hemisphere_box[0] * math.cos(max(chi, POLE_EPSILON))
    sigma = r * r + a * a * cos_theta * cos_theta
    speed = abs(p_chi) / sigma if sigma != 0.0 else 0.0
    if speed < 1e-30:
        speed = 1e-30
    # |dχ/dλ| = |p_χ| / Σ while χ is decreasing.
    dlam = 2.0 * max(chi, POLE_EPSILON) / speed
    y[1] = POLE_EPSILON
    y[2] = float(y[2]) + math.pi
    y[4] = -p_chi
    lam_box[0] += dlam
