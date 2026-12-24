"""Regular polar-cap continuation for near-axis geodesics.

Boyer–Lindquist ``(χ, φ)`` is singular on the spin axis. A ray with
``L_z = 0`` crosses the axis and the azimuth jumps by ``π``. A ray with
nonzero axial angular momentum feels ``-L_z² cot²θ`` and turns before the
axis, accumulating a continuous azimuth. The cap integrator therefore
switches to Cartesian coordinates ``(X, Y) = (χ cos φ, χ sin φ)`` and
resolves the turn together with that azimuth. The coordinate jump is
reserved for genuine axis crossings.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

from simularity.bl.geodesic.hamiltonian import POLE_EPSILON
from simularity.bl.geodesic.metric import horizon_discriminant
from simularity.bl.geodesic.potentials import radial_offset

# Leave the regular chart once χ is safely outside the BL/tail pole floor.
_CHI_FLOOR = 1e-18
_CAP_TIME_BL = 1.0e3
_CAP_TIME_TAIL = 10.0


class PolarContinuationError(RuntimeError):
    """The polar turn could not be continued to a valid outgoing state."""


def is_axis_crossing(L: float) -> bool:
    """True only for a genuine meridional ray that can reach the axis."""
    return L == 0.0


def _to_regular(chi: float, p_chi: float, phi: float, L: float) -> tuple[float, float, float, float]:
    chi = max(float(chi), _CHI_FLOOR)
    cosine = math.cos(phi)
    sine = math.sin(phi)
    x = chi * cosine
    y = chi * sine
    p_x = (x / chi) * p_chi - (y / (chi * chi)) * L
    p_y = (y / chi) * p_chi + (x / (chi * chi)) * L
    return x, y, p_x, p_y


def _from_regular(x: float, y: float, p_x: float, p_y: float) -> tuple[float, float, float]:
    chi = math.hypot(x, y)
    phi = math.atan2(y, x)
    if chi == 0.0:
        return 0.0, math.hypot(p_x, p_y), phi
    p_chi = (x * p_x + y * p_y) / chi
    return chi, p_chi, phi


def _regular_rates(chi: float, x: float, y: float, dchi: float, dphi: float) -> tuple[float, float]:
    return (x / chi) * dchi - y * dphi, (y / chi) * dchi + x * dphi


def _regular_momentum_rates(
    chi: float,
    x: float,
    y: float,
    p_chi: float,
    dp_chi: float,
    dx: float,
    dy: float,
    dchi: float,
    L: float,
) -> tuple[float, float]:
    d_xc = dx / chi - x * dchi / (chi * chi)
    d_yc = dy / chi - y * dchi / (chi * chi)
    d_ycc = dy / (chi * chi) - 2.0 * y * dchi / (chi ** 3)
    d_xcc = dx / (chi * chi) - 2.0 * x * dchi / (chi ** 3)
    dp_x = d_xc * p_chi + (x / chi) * dp_chi - L * d_ycc
    dp_y = d_yc * p_chi + (y / chi) * dp_chi + L * d_xcc
    return dp_x, dp_y


def _bl_raw_field(M, a, E, L, gap, chi, p_r, p_chi, hemisphere, disc, offset):
    st = math.sin(chi) if chi > 0.0 else _CHI_FLOOR
    ct = hemisphere * math.cos(chi)
    p_theta = hemisphere * p_chi
    r = gap + M
    sigma = r * r + a * a * ct * ct
    delta = gap * gap - disc
    potential = E * gap * (gap + 2.0 * M) + offset
    ratio = potential / delta
    angular = L / st - a * E * st
    two_h = (delta * p_r * p_r + p_theta * p_theta + angular * angular - potential * ratio) / sigma
    dr = -delta * p_r / sigma
    dphi = -(a * ratio + angular / st) / sigma
    dp_r = (gap * (p_r * p_r + ratio * ratio) - 2.0 * r * E * ratio - r * two_h) / sigma
    dchi = -p_chi / sigma
    dp_theta = ct * (a * a * st * two_h - angular * (L / (st * st) + a * E)) / sigma
    return dr, dchi, dphi, dp_r, hemisphere * dp_theta


def _tail_raw_field(M, a, E, L, Q, K, charge, u, chi, p_chi, hemisphere):
    st = math.sin(chi) if chi > 0.0 else _CHI_FLOOR
    ct = hemisphere * math.cos(chi)
    dchi = -p_chi
    s2 = st * st
    theta_prime = -2.0 * a * a * E * E * st * ct
    if L != 0.0:
        theta_prime += 2.0 * L * L * ct / (st * s2)
    dp_chi = hemisphere * (-0.5 * theta_prime)
    b_coeff = a * a * E * E - L * L - Q
    dw = b_coeff * u + 3.0 * M * K * u * u - 2.0 * (a * a * Q + charge * charge * K) * u ** 3
    delta_u = 1.0 - 2.0 * M * u + (a * a + charge * charge) * u * u
    radial_phi = a * u * (2.0 * M * E - (a * L + charge * charge * E) * u) / delta_u
    dphi = -radial_phi - L / s2
    w_unused = None
    _ = w_unused
    return dchi, dp_chi, dphi, dw


def continue_bl_polar_cap(
    M: float,
    a: float,
    E: float,
    L: float,
    gap: float,
    chi: float,
    phi: float,
    p_r: float,
    p_chi: float,
    hemisphere: int,
    rtol: float,
    atol: float,
    charge: float = 0.0,
) -> tuple[float, float, float, float, float, float]:
    """Continue a nonzero-``L`` polar turn in regular coordinates.

    Returns ``(gap, chi, phi, p_r, p_chi, dλ)`` on the outgoing side of the
    cap. Raises :class:`PolarContinuationError` if the turn cannot be
    established.
    """
    if is_axis_crossing(L):
        raise PolarContinuationError("regular polar continuation is reserved for L ≠ 0")
    disc = horizon_discriminant(M, a, charge)
    offset = radial_offset(M, a, E, L)
    x, y, p_x, p_y = _to_regular(chi, p_chi, phi, L)
    # Carry the incoming unwrapped azimuth. Reconstructing φ with atan2
    # would discard the winding already accumulated before the cap.
    state = np.array([gap, p_r, x, y, p_x, p_y, float(phi)], dtype=float)
    leave_chi = max(POLE_EPSILON, float(chi))

    def rhs(_t, current):
        gap_s, p_r_s, x_s, y_s, p_x_s, p_y_s = (float(v) for v in current[:6])
        chi_s, p_chi_s, _phi_s = _from_regular(x_s, y_s, p_x_s, p_y_s)
        if chi_s < _CHI_FLOOR:
            raise PolarContinuationError("nonzero-L ray reached the coordinate axis")
        dr, dchi, dphi, dp_r, dp_chi = _bl_raw_field(
            M, a, E, L, gap_s, chi_s, p_r_s, p_chi_s, hemisphere, disc, offset
        )
        dx, dy = _regular_rates(chi_s, x_s, y_s, dchi, dphi)
        dp_x, dp_y = _regular_momentum_rates(chi_s, x_s, y_s, p_chi_s, dp_chi, dx, dy, dchi, L)
        return (dr, dp_r, dx, dy, dp_x, dp_y, dphi)

    def p_chi_of(current):
        _chi, p_chi_s, _phi = _from_regular(float(current[2]), float(current[3]), float(current[4]), float(current[5]))
        return p_chi_s

    lam = 0.0
    if p_chi > 0.0:
        def turn_event(_t, current):
            return p_chi_of(current)

        turn_event.direction = -1.0
        turn_event.terminal = True
        turned = solve_ivp(
            rhs,
            (0.0, _CAP_TIME_BL),
            state,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            events=[turn_event],
        )
        if turned.status < 0 or not turned.t_events or not len(turned.t_events[0]):
            raise PolarContinuationError("polar turn was not reached in the regular chart")
        state = turned.y_events[0][-1].copy()
        lam = float(turned.t_events[0][-1])

    def leave_event(_t, current):
        return math.hypot(float(current[2]), float(current[3])) - leave_chi

    leave_event.direction = 1.0
    leave_event.terminal = True
    left = solve_ivp(
        rhs,
        (lam, lam + _CAP_TIME_BL),
        state,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        events=[leave_event],
    )
    if left.status < 0 or not left.t_events or not len(left.t_events[0]):
        raise PolarContinuationError("polar continuation did not leave the cap")
    final = left.y_events[0][-1]
    chi_f, p_chi_f, _phi_principal = _from_regular(float(final[2]), float(final[3]), float(final[4]), float(final[5]))
    phi_f = float(final[6])
    if not all(math.isfinite(v) for v in (final[0], chi_f, phi_f, final[1], p_chi_f)):
        raise PolarContinuationError("polar continuation returned a non-finite state")
    return float(final[0]), chi_f, phi_f, float(final[1]), p_chi_f, float(left.t_events[0][-1])


def continue_tail_polar_cap(
    M: float,
    a: float,
    E: float,
    L: float,
    Q: float,
    K: float,
    u: float,
    w: float,
    chi: float,
    p_chi: float,
    phi: float,
    hemisphere: int,
    rtol: float,
    atol: float,
    charge: float = 0.0,
) -> dict:
    """Continue a nonzero-``L`` tail turn, or finish at ``u = 0`` inside the cap."""
    if is_axis_crossing(L):
        raise PolarContinuationError("regular polar continuation is reserved for L ≠ 0")
    x, y, p_x, p_y = _to_regular(chi, p_chi, phi, L)
    state = np.array([u, w, x, y, p_x, p_y, float(phi)], dtype=float)
    leave_chi = max(POLE_EPSILON, float(chi))

    def rhs(_t, current):
        u_s, w_s, x_s, y_s, p_x_s, p_y_s = (float(v) for v in current[:6])
        chi_s, p_chi_s, _phi_s = _from_regular(x_s, y_s, p_x_s, p_y_s)
        if chi_s < _CHI_FLOOR:
            raise PolarContinuationError("nonzero-L ray reached the coordinate axis")
        dchi, dp_chi, dphi, dw = _tail_raw_field(
            M, a, E, L, Q, K, charge, u_s, chi_s, p_chi_s, hemisphere
        )
        dx, dy = _regular_rates(chi_s, x_s, y_s, dchi, dphi)
        dp_x, dp_y = _regular_momentum_rates(chi_s, x_s, y_s, p_chi_s, dp_chi, dx, dy, dchi, L)
        return (w_s, dw, dx, dy, dp_x, dp_y, dphi)

    def p_chi_of(current):
        _chi, p_chi_s, _phi = _from_regular(float(current[2]), float(current[3]), float(current[4]), float(current[5]))
        return p_chi_s

    def done_event(_t, current):
        return float(current[0])

    done_event.direction = -1.0
    done_event.terminal = True

    s = 0.0
    n_eval = 0
    if p_chi > 0.0:
        def turn_event(_t, current):
            return p_chi_of(current)

        turn_event.direction = -1.0
        turn_event.terminal = True
        turned = solve_ivp(
            rhs,
            (0.0, _CAP_TIME_TAIL),
            state,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            events=[done_event, turn_event],
        )
        n_eval += int(turned.nfev)
        if turned.t_events and len(turned.t_events[0]):
            final = turned.y_events[0][-1]
            chi_f, p_chi_f, _phi_principal = _from_regular(float(final[2]), float(final[3]), float(final[4]), float(final[5]))
            phi_f = float(final[6])
            return {
                "u": 0.0,
                "w": float(final[1]),
                "chi": chi_f,
                "p_chi": p_chi_f,
                "phi": phi_f,
                "ds": float(turned.t_events[0][-1]),
                "reached_u0": True,
                "n_eval": n_eval,
            }
        if turned.status < 0 or not turned.t_events or not len(turned.t_events[1]):
            raise PolarContinuationError("polar turn was not reached in the regular tail chart")
        state = turned.y_events[1][-1].copy()
        s = float(turned.t_events[1][-1])

    def leave_event(_t, current):
        return math.hypot(float(current[2]), float(current[3])) - leave_chi

    leave_event.direction = 1.0
    leave_event.terminal = True
    left = solve_ivp(
        rhs,
        (s, s + _CAP_TIME_TAIL),
        state,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        events=[done_event, leave_event],
    )
    n_eval += int(left.nfev)
    if left.t_events and len(left.t_events[0]) and (
        not left.t_events[1] or left.t_events[0][-1] <= left.t_events[1][-1]
    ):
        final = left.y_events[0][-1]
        chi_f, p_chi_f, _phi_principal = _from_regular(float(final[2]), float(final[3]), float(final[4]), float(final[5]))
        phi_f = float(final[6])
        return {
            "u": 0.0,
            "w": float(final[1]),
            "chi": chi_f,
            "p_chi": p_chi_f,
            "phi": phi_f,
            "ds": float(left.t_events[0][-1]),
            "reached_u0": True,
            "n_eval": n_eval,
        }
    if left.status < 0 or not left.t_events or not len(left.t_events[1]):
        raise PolarContinuationError("polar continuation did not leave the tail cap")
    final = left.y_events[1][-1]
    chi_f, p_chi_f, _phi_principal = _from_regular(float(final[2]), float(final[3]), float(final[4]), float(final[5]))
    phi_f = float(final[6])
    if not all(math.isfinite(v) for v in (final[0], final[1], chi_f, phi_f, p_chi_f)):
        raise PolarContinuationError("polar continuation returned a non-finite tail state")
    return {
        "u": float(final[0]),
        "w": float(final[1]),
        "chi": chi_f,
        "p_chi": p_chi_f,
        "phi": phi_f,
        "ds": float(left.t_events[1][-1]),
        "reached_u0": False,
        "n_eval": n_eval,
    }
