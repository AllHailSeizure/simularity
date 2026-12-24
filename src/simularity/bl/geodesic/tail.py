"""Regular ``u = 1/r`` continuation of an escaped ray to infinity.

Backward Mino time ``s`` obeys

    du/ds = w,
    dw/ds = B u + 3 M K u² - 2 (a² Q + charge² K) u³,

with ``B = a² E² - L² - Q`` and ``w → -E`` at ``u = 0``. The angular equations
are the separated Carter equations in the same parameter, with the backward
sign ``dθ/ds = -p_θ``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

from simularity.bl.geodesic.hamiltonian import POLE_EPSILON
from simularity.bl.geodesic.polar import PolarContinuationError, continue_tail_polar_cap, is_axis_crossing


def _w2(E: float, B: float, M: float, K: float, a: float, Q: float, u: float, charge: float = 0.0) -> float:
    return E * E + B * u * u + 2.0 * M * K * u ** 3 - (a * a * Q + charge * charge * K) * u ** 4


def extend_to_infinity(
    M: float,
    a: float,
    E: float,
    L: float,
    Q: float,
    K: float,
    r: float,
    theta: float,
    phi: float,
    p_theta: float,
    rtol: float,
    atol: float,
    charge: float = 0.0,
) -> dict:
    """Integrate the regular tail from ``r`` to ``u = 0``.

    The ray must already be on the final outward leg (``w < 0``).
    """
    if r <= 0.0:
        raise ValueError("tail handoff radius must be positive")
    u0 = 1.0 / r
    B = a * a * E * E - L * L - Q
    rad = _w2(E, B, M, K, a, Q, u0, charge)
    if rad <= 0.0:
        raise RuntimeError("tail first integral is not positive at handoff")
    w0 = -math.sqrt(rad)
    # State (u, w, chi, p_chi, phi) plus a hemisphere flag closed over.
    if theta <= math.pi / 2.0:
        hemisphere = 1
        chi = theta
        p_chi = p_theta
    else:
        hemisphere = -1
        chi = math.pi - theta
        p_chi = -p_theta
    freeze = abs(theta - math.pi / 2.0) <= 1e-14 and abs(p_theta) <= 1e-14
    if freeze:
        chi = math.pi / 2.0
        p_chi = 0.0
        hemisphere = 1

    lam = 0.0
    # Mino time to infinity is about u/E.
    lam_max = max(10.0 * u0 / max(E, 1e-6), 1.0)
    y = np.array([u0, w0, chi, p_chi, phi], dtype=float)
    n_steps = 0
    n_eval = 0
    crossings = 0

    def field(t, y, hemisphere_box):
        u, w, chi_s, p_chi_s, _phi = y
        hemisphere = hemisphere_box[0]
        if freeze:
            sin_theta = 1.0
            cos_theta = 0.0
            p_theta_s = 0.0
            dchi = 0.0
            dp_chi = 0.0
        else:
            sin_theta = math.sin(chi_s) if chi_s > POLE_EPSILON else POLE_EPSILON
            cos_theta = hemisphere * math.cos(chi_s)
            p_theta_s = hemisphere * p_chi_s
            sigma = (1.0 / u) ** 2 + a * a * cos_theta * cos_theta if u != 0.0 else 1.0
            # dθ/ds = -p_θ, dχ/ds = -p_χ because p_χ = hemisphere * p_θ and dθ = hemisphere dχ.
            dchi = -p_chi_s
            # dp_θ/ds = -Θ'/2, dp_χ/ds = hemisphere * dp_θ/ds.
            # Θ' = -2 a² E² sin cos + 2 L² cos / sin³
            s2 = sin_theta * sin_theta
            theta_prime = -2.0 * a * a * E * E * sin_theta * cos_theta
            if L != 0.0:
                theta_prime += 2.0 * L * L * cos_theta / (sin_theta * s2)
            dp_theta = -0.5 * theta_prime
            dp_chi = hemisphere * dp_theta
            _ = sigma
        dw = B * u + 3.0 * M * K * u * u - 2.0 * (a * a * Q + charge * charge * K) * u ** 3
        delta_u = 1.0 - 2.0 * M * u + (a * a + charge * charge) * u * u
        radial_phi = a * u * (2.0 * M * E - (a * L + charge * charge * E) * u) / delta_u
        dphi = -radial_phi - L / (sin_theta * sin_theta)
        return (w, dw, dchi, dp_chi, dphi)

    hemisphere_box = [hemisphere]

    def rhs(t, y):
        return field(t, y, hemisphere_box)

    def pole_event(t, y):
        return y[2] - POLE_EPSILON

    pole_event.direction = -1.0
    pole_event.terminal = True

    def equator_event(t, y):
        return y[2] - math.pi / 2.0

    equator_event.direction = 1.0
    equator_event.terminal = True

    def done_event(t, y):
        return y[0]

    done_event.direction = -1.0
    done_event.terminal = True

    events = [done_event] if freeze else [done_event, pole_event, equator_event]
    reached = False
    w_final = None
    for _segment in range(10000):
        sol = solve_ivp(
            rhs,
            (lam, lam_max),
            y,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            events=events,
            dense_output=False,
        )
        n_steps += max(len(sol.t) - 1, 0)
        n_eval += int(sol.nfev)
        if sol.status < 0:
            last = sol.y[:, -1] if sol.y.size else y
            chi_now = float(last[2])
            p_chi_now = float(last[3])
            if (not freeze) and chi_now < 1e-6 and p_chi_now > 0.0 and not is_axis_crossing(L):
                try:
                    cap = continue_tail_polar_cap(
                        M, a, E, L, Q, K,
                        float(last[0]), float(last[1]), chi_now, p_chi_now, float(last[4]),
                        hemisphere_box[0], rtol, atol, charge,
                    )
                except PolarContinuationError as err:
                    raise RuntimeError(f"polar continuation failed: {err}") from err
                n_eval += int(cap["n_eval"])
                y = np.array([cap["u"], cap["w"], cap["chi"], cap["p_chi"], cap["phi"]], dtype=float)
                lam = float(sol.t[-1]) + float(cap["ds"]) if len(sol.t) else lam + float(cap["ds"])
                crossings += 1
                if cap["reached_u0"]:
                    y[0] = 0.0
                    reached = True
                    w_final = float(y[1])
                    break
                continue
            raise RuntimeError(f"tail integrator failed: {sol.message}")
        y = sol.y[:, -1].copy()
        lam = float(sol.t[-1])
        if sol.t_events and len(sol.t_events[0]):
            # u = 0.
            y = sol.y_events[0][-1].copy()
            y[0] = 0.0
            reached = True
            w_final = float(y[1])
            break
        if not freeze and sol.t_events and len(sol.t_events) > 1 and len(sol.t_events[1]):
            y = sol.y_events[1][-1].copy()
            if not is_axis_crossing(L):
                try:
                    cap = continue_tail_polar_cap(
                        M, a, E, L, Q, K,
                        float(y[0]), float(y[1]), float(y[2]), float(y[3]), float(y[4]),
                        hemisphere_box[0], rtol, atol, charge,
                    )
                except PolarContinuationError as err:
                    raise RuntimeError(f"polar continuation failed: {err}") from err
                n_eval += int(cap["n_eval"])
                y[0] = cap["u"]
                y[1] = cap["w"]
                y[2] = cap["chi"]
                y[3] = cap["p_chi"]
                y[4] = cap["phi"]
                lam += float(cap["ds"])
                crossings += 1
                if cap["reached_u0"]:
                    y[0] = 0.0
                    reached = True
                    w_final = float(y[1])
                    break
                continue
            # Genuine axis crossing (L = 0): analytic passage, φ → φ+π.
            # dχ/ds = -p_χ, and p_χ > 0 while χ is decreasing.
            p_chi_s = float(y[3])
            speed = abs(p_chi_s) if abs(p_chi_s) > 1e-30 else 1e-30
            # s-time to go in and back out. u, w barely move; advance them linearly.
            ds = 2.0 * POLE_EPSILON / speed
            rates = np.asarray(rhs(lam, y), dtype=float)
            u = float(y[0])
            du = float(rates[0])
            # The nudge is not an ODE event. If u = 0 falls inside that step,
            # keep the infinity endpoint and the polar sky.
            if u <= 0.0 or (du < 0.0 and u + ds * du <= 0.0):
                ds_inf = (-u / du) if (u > 0.0 and du < 0.0) else 0.0
                y = y + ds_inf * rates
                y[0] = 0.0
                y[2] = 0.0
                lam += ds_inf
                reached = True
                w_final = float(y[1])
                crossings += 1
                break
            y = y + ds * rates
            y[2] = POLE_EPSILON
            y[3] = -p_chi_s
            y[4] = float(y[4]) + math.pi
            lam += ds
            crossings += 1
            continue
        if not freeze and sol.t_events and len(sol.t_events) > 2 and len(sol.t_events[2]):
            y = sol.y_events[2][-1].copy()
            # χ = π/2 exactly at the event. Flip the nearer pole.
            y[2] = math.pi / 2.0
            y[3] = -float(y[3])
            hemisphere_box[0] = -hemisphere_box[0]
            continue
        break
    if not reached:
        raise RuntimeError("tail did not reach u = 0")
    chi = float(y[2])
    hemisphere = hemisphere_box[0]
    if freeze:
        theta_f = math.pi / 2.0
    elif hemisphere > 0:
        theta_f = chi
    else:
        theta_f = math.pi - chi
    return {
        "theta": theta_f,
        "phi": float(y[4]),
        "w": w_final,
        "w_target": -E,
        "n_steps": n_steps,
        "n_eval": n_eval,
        "pole_crossings": crossings,
        "reached_u0": True,
    }
