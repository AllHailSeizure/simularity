"""Kerr–Newman sky directions by integrating the Boyer–Lindquist Hamiltonian.

This is a second implementation of the reference, mathematically distinct from
the separated Mino-time quadrature in ``simularity.reference.kerr``. Derivatives of the
Hamiltonian are taken with ``mpmath.diff``, not with the renderer's closed
form and not with the quadrature's factored radial integral. It exists to
regenerate the R5 fixtures before that quadrature is allowed to certify the
renderer.
"""

from __future__ import annotations

import mpmath as mp

from simularity.reference.entry import geometry_values, to_mpf
from simularity.reference.kerr import ReferenceError, _direction_from_pinhole, _launch


# Dormand–Prince 5(4), Hairer & Wanner. Rational coefficients, converted once.
def _q(num: str, den: str) -> mp.mpf:
    return mp.mpf(num) / mp.mpf(den)


_C = [mp.mpf(0), _q("1", "5"), _q("3", "10"), _q("4", "5"), _q("8", "9"), mp.mpf(1), mp.mpf(1)]
_A = [
    [],
    [_q("1", "5")],
    [_q("3", "40"), _q("9", "40")],
    [_q("44", "45"), _q("-56", "15"), _q("32", "9")],
    [_q("19372", "6561"), _q("-25360", "2187"), _q("64448", "6561"), _q("-212", "729")],
    [_q("9017", "3168"), _q("-355", "33"), _q("46732", "5247"), _q("49", "176"), _q("-5103", "18656")],
    [_q("35", "384"), mp.mpf(0), _q("500", "1113"), _q("125", "192"), _q("-2187", "6784"), _q("11", "84")],
]
_B5 = [_q("35", "384"), mp.mpf(0), _q("500", "1113"), _q("125", "192"), _q("-2187", "6784"), _q("11", "84"), mp.mpf(0)]
_B4 = [
    _q("5179", "57600"),
    mp.mpf(0),
    _q("7571", "16695"),
    _q("393", "640"),
    _q("-92097", "339200"),
    _q("187", "2100"),
    _q("1", "40"),
]
_E = [_B5[i] - _B4[i] for i in range(7)]


def _dot(coeffs, vectors):
    out = [mp.mpf(0) for _ in vectors[0]]
    for c, v in zip(coeffs, vectors):
        if c == 0:
            continue
        for i, vi in enumerate(v):
            out[i] += c * vi
    return out


def _axpy(y, h, acc):
    return [y[i] + h * acc[i] for i in range(len(y))]


def _hamiltonian(M, a, E, L, r, theta, p_r, p_theta, charge=0):
    st = mp.sin(theta)
    ct = mp.cos(theta)
    s2 = st * st
    if s2 == 0:
        raise ReferenceError("ODE reference hit a coordinate pole")
    sigma = r * r + a * a * ct * ct
    delta = r * r - 2 * M * r + a * a + charge**2
    if delta == 0 or sigma == 0:
        raise ReferenceError("ODE reference hit a horizon or the ring")
    big_a = (r * r + a * a) ** 2 - delta * a * a * s2
    pt = -E
    gtt = -big_a / (sigma * delta)
    gtph = -a * (2 * M * r - charge**2) / (sigma * delta)
    grr = delta / sigma
    gth = 1 / sigma
    gph = 1 / (sigma * s2) - a * a / (sigma * delta)
    return mp.mpf("0.5") * (
        gtt * pt * pt + 2 * gtph * pt * L + grr * p_r * p_r + gth * p_theta * p_theta + gph * L * L
    )


def _field(M, a, E, L, charge=0):
    """Backward affine field ``(dr, dθ, dφ, dp_r, dp_θ)`` via ``mp.diff``."""

    def f(_t, y):
        r, theta, _phi, p_r, p_theta = y

        def H_r(rr):
            return _hamiltonian(M, a, E, L, rr, theta, p_r, p_theta, charge)

        def H_th(tt):
            return _hamiltonian(M, a, E, L, r, tt, p_r, p_theta, charge)

        def H_pr(pp):
            return _hamiltonian(M, a, E, L, r, theta, pp, p_theta, charge)

        def H_pt(pp):
            return _hamiltonian(M, a, E, L, r, theta, p_r, pp, charge)

        def H_pphi(pp):
            return _hamiltonian(M, a, E, pp, r, theta, p_r, p_theta, charge)

        dH_dr = mp.diff(H_r, r)
        dH_dth = mp.diff(H_th, theta)
        dH_dpr = mp.diff(H_pr, p_r)
        dH_dpt = mp.diff(H_pt, p_theta)
        dH_dL = mp.diff(H_pphi, L)
        # Future field is (∂H/∂p, -∂H/∂x). Backward flips the coordinate part.
        return [-dH_dpr, -dH_dpt, -dH_dL, dH_dr, dH_dth]

    return f


def _dp_step(f, t, y, h):
    ks = []
    k1 = f(t, y)
    ks.append(k1)
    for stage in range(1, 7):
        acc = _dot(_A[stage], ks)
        ys = _axpy(y, h, acc)
        ks.append(f(t + _C[stage] * h, ys))
    y5 = _axpy(y, h, _dot(_B5, ks))
    err = _dot(_E, ks)
    return y5, err


def _scale(err, y, h, rtol, atol):
    worst = mp.mpf(0)
    for e, yi in zip(err, y):
        denom = atol + rtol * abs(yi)
        worst = max(worst, abs(h * e) / denom)
    return worst


def integrate_to_handoff(M, a, E, L, y0, handoff, rtol, atol, max_steps=20000, charge=0):
    """Integrate the backward ray until ``r`` crosses ``handoff`` outward."""
    f = _field(M, a, E, L, charge)
    t = mp.mpf(0)
    y = list(y0)
    h = mp.mpf("1e-2")
    p_r0 = y[3]
    for _ in range(max_steps):
        if y[0] >= handoff and y[3] < 0:
            return t, y
        # Do not step past a likely handoff once the ray is outgoing.
        if y[3] < 0:
            # dr/dλ ≈ -∂H/∂p_r is positive. Cap the step so r does not jump far.
            h = min(h, max((handoff - y[0]) / max(abs(y[3]), mp.mpf("1e-6")), mp.mpf("1e-6")))
        y_new, err = _dp_step(f, t, y, h)
        err_norm = _scale(err, y, h, rtol, atol)
        if err_norm <= 1:
            # Reject a step that crosses the handoff by a large amount; bisect.
            if y[3] < 0 and y[0] < handoff <= y_new[0]:
                # Linear interpolation in r is enough at this tolerance: one
                # accepted step is already inside the local error bound, and
                # the handoff state is only a starting point for the regular tail.
                span = y_new[0] - y[0]
                frac = (handoff - y[0]) / span if span != 0 else mp.mpf(1)
                y = [y[i] + frac * (y_new[i] - y[i]) for i in range(len(y))]
                y[0] = handoff
                t = t + frac * h
                return t, y
            t = t + h
            y = y_new
            if abs(mp.sin(y[1])) < mp.mpf("1e-8"):
                raise ReferenceError("ODE reference approached a pole; this fixture should not")
            h = h * min(mp.mpf(5), max(mp.mpf("0.2"), mp.mpf("0.9") * (1 / err_norm) ** mp.mpf("0.2"))) if err_norm > 0 else h * 2
        else:
            h = h * max(mp.mpf("0.2"), mp.mpf("0.9") * (1 / err_norm) ** mp.mpf("0.2"))
        if h < mp.mpf("1e-18"):
            raise ReferenceError("ODE reference step size collapsed")
    raise ReferenceError("ODE reference did not reach the handoff")


def _tail_field(M, a, E, L, Q, K, charge=0):
    B = a * a * E * E - L * L - Q

    def f(_s, y):
        u, w, theta, p_theta, _phi = y
        st = mp.sin(theta)
        ct = mp.cos(theta)
        s2 = st * st
        dw = B * u + 3 * M * K * u * u - 2 * (a * a * Q + charge**2 * K) * u ** 3
        # dθ/ds = -p_θ, dp_θ/ds = -Θ'/2, Θ' = -a² E² sin 2θ + 2 L² cos / sin³
        dtheta = -p_theta
        theta_prime = -2 * a * a * E * E * st * ct
        if L != 0:
            theta_prime += 2 * L * L * ct / (st * s2)
        dp_theta = -theta_prime / 2
        delta_u = 1 - 2 * M * u + (a * a + charge**2) * u * u
        dphi = -a * u * (2 * M * E - (a * L + charge**2 * E) * u) / delta_u - L / s2
        return [w, dw, dtheta, dp_theta, dphi]

    return f


def integrate_tail(M, a, E, L, Q, K, r, theta, phi, p_theta, rtol, atol, charge=0):
    u0 = 1 / r
    B = a * a * E * E - L * L - Q
    w2 = E * E + B * u0 * u0 + 2 * M * K * u0 ** 3 - (a * a * Q + charge**2 * K) * u0 ** 4
    if w2 <= 0:
        raise ReferenceError("ODE tail first integral is not positive")
    y = [u0, -mp.sqrt(w2), theta, p_theta, phi]
    f = _tail_field(M, a, E, L, Q, K, charge)
    s = mp.mpf(0)
    h = u0 / max(E, mp.mpf("1e-6")) / 20
    for _ in range(20000):
        if y[0] <= 0:
            y[0] = mp.mpf(0)
            return y
        h = min(h, max(y[0] / max(E, mp.mpf("1e-6")), mp.mpf("1e-18")))
        y_new, err = _dp_step(f, s, y, h)
        err_norm = _scale(err, y, h, rtol, atol)
        if err_norm <= 1:
            if y[0] > 0 >= y_new[0]:
                span = y_new[0] - y[0]
                frac = (mp.mpf(0) - y[0]) / span if span != 0 else mp.mpf(1)
                y = [y[i] + frac * (y_new[i] - y[i]) for i in range(len(y))]
                y[0] = mp.mpf(0)
                return y
            s = s + h
            y = y_new
            if err_norm > 0:
                h = h * min(mp.mpf(5), max(mp.mpf("0.2"), mp.mpf("0.9") * (1 / err_norm) ** mp.mpf("0.2")))
            else:
                h = h * 2
        else:
            h = h * max(mp.mpf("0.2"), mp.mpf("0.9") * (1 / err_norm) ** mp.mpf("0.2"))
    raise ReferenceError("ODE tail did not reach u = 0")


def sky_pinhole_ode(M, a, r_o, theta_o, phi_o, x, y, dps: int = 20, charge=0):
    """Regenerate one pinhole sky direction with the Hamiltonian ODE."""
    mp.mp.dps = dps
    M, a, charge = geometry_values(M, a, charge, dps)
    r_o = to_mpf(r_o, dps)
    theta_o = to_mpf(theta_o, dps)
    phi_o = to_mpf(phi_o, dps)
    x = to_mpf(x, dps)
    y = to_mpf(y, dps)
    n_r, n_theta, n_phi = _direction_from_pinhole(x, y)
    launch = _launch(M, a, r_o, theta_o, n_r, n_theta, n_phi, tangential=False, charge=charge)
    if launch["p_r"] <= 0:
        raise ReferenceError("ODE fixture helper expects an inward-traced pinhole ray")
    y0 = [r_o, theta_o, phi_o, launch["p_r"], launch["p_theta"]]
    handoff = max(4 * r_o, mp.mpf(200))
    rtol = mp.mpf(10) ** (-(dps - 6))
    atol = mp.mpf(10) ** (-(dps - 4))
    _t, y = integrate_to_handoff(M, a, launch["E"], launch["L"], y0, handoff, rtol, atol, charge=charge)
    tail = integrate_tail(
        M, a, launch["E"], launch["L"], launch["Q"], launch["K"],
        y[0], y[1], y[2], y[4], rtol, atol, charge=charge,
    )
    return {
        "theta": tail[2],
        "phi": tail[4],
        "w": tail[1],
        "E": launch["E"],
        "class": "escaped",
    }
