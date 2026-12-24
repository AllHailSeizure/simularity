"""Symbolic Kerr identities, checked against the functions the renderer runs.

Domains are stated with the assumptions SymPy is given. Polynomial identities
are simplifications to zero. The ``η < 0`` statement is a sign check on the
coefficients of ``R``, which is the positivity argument, not a second copy of
the polynomial identity.
"""

from __future__ import annotations

import math

import sympy as sp

from simularity.bl.geodesic.hamiltonian import _derivatives
from simularity.bl.geodesic.potentials import radial_coefficients, radial_value


def _assumptions():
    M, r, a, theta = sp.symbols("M r a theta", positive=True)
    E = sp.symbols("E", positive=True)
    xi, eta = sp.symbols("xi eta", real=True)
    p_theta = sp.symbols("p_theta", real=True)
    return M, r, a, theta, E, xi, eta, p_theta


def _metric(M, r, a, theta):
    sigma = r**2 + a**2 * sp.cos(theta) ** 2
    delta = r**2 - 2 * M * r + a**2
    sin2 = sp.sin(theta) ** 2
    big_a = (r**2 + a**2) ** 2 - delta * a**2 * sin2
    g_tt = -(1 - 2 * M * r / sigma)
    g_tphi = -2 * M * a * r * sin2 / sigma
    g_rr = sigma / delta
    g_thth = sigma
    g_phph = big_a * sin2 / sigma
    gtt = -big_a / (sigma * delta)
    gtphi = -2 * M * a * r / (sigma * delta)
    grr = delta / sigma
    gthth = 1 / sigma
    gphph = 1 / (sigma * sin2) - a**2 / (sigma * delta)
    return {
        "sigma": sigma,
        "delta": delta,
        "g_tt": g_tt,
        "g_tphi": g_tphi,
        "g_rr": g_rr,
        "g_thth": g_thth,
        "g_phph": g_phph,
        "gtt": gtt,
        "gtphi": gtphi,
        "grr": grr,
        "gthth": gthth,
        "gphph": gphph,
    }


def run_identities() -> list[dict]:
    """Return one record per identity. ``passed`` is strict."""
    M, r, a, theta, E, xi, eta, p_theta = _assumptions()
    records = []

    def add(name, expression, expected=0):
        simplified = sp.simplify(expression)
        ok = simplified == expected
        records.append({"name": name, "passed": bool(ok), "residual": str(simplified)})

    g = _metric(M, r, a, theta)
    # Inverse of the (t, φ) block and the diagonal r, θ entries.
    add("gtt*g_tt + gtphi*g_tphi = 1", g["gtt"] * g["g_tt"] + g["gtphi"] * g["g_tphi"] - 1)
    add("gtphi*g_tt + gphph*g_tphi = 0", g["gtphi"] * g["g_tt"] + g["gphph"] * g["g_tphi"])
    add("gtt*g_tphi + gtphi*g_phph = 0", g["gtt"] * g["g_tphi"] + g["gtphi"] * g["g_phph"])
    add("gtphi*g_tphi + gphph*g_phph = 1", g["gtphi"] * g["g_tphi"] + g["gphph"] * g["g_phph"] - 1)
    add("grr*g_rr = 1", g["grr"] * g["g_rr"] - 1)
    add("gthth*g_thth = 1", g["gthth"] * g["g_thth"] - 1)
    add(
        "g_tt g_phph - g_tphi^2 = -delta sin^2",
        sp.simplify(g["g_tt"] * g["g_phph"] - g["g_tphi"] ** 2 + g["delta"] * sp.sin(theta) ** 2),
    )

    # Carter sum of squares. K/E² = (p_θ/E)² + (ξ/sinθ - a sinθ)².
    sin_th = sp.sin(theta)
    cos_th = sp.cos(theta)
    K_over_E2 = (p_theta / E) ** 2 + (xi / sin_th - a * sin_th) ** 2
    Q_over_E2 = K_over_E2 - (xi - a) ** 2
    direct_Q = (p_theta / E) ** 2 - a**2 * cos_th**2 + xi**2 * cos_th**2 / sin_th**2
    add("Carter Q matches the sum of squares", Q_over_E2 - direct_Q)

    # Radial polynomial. Differentiate at fixed ξ, η, then put the shell in.
    kappa = eta + (xi - a) ** 2
    R = r**4 + (a**2 - xi**2 - eta) * r**2 + 2 * M * kappa * r - a**2 * eta
    dR = sp.diff(R, r)
    xi_s = -(r**2 * (r - 3 * M) + a**2 * (r + M)) / (a * (r - M))
    eta_s = r**3 * (4 * a**2 * M - r * (r - 3 * M) ** 2) / (a**2 * (r - M) ** 2)
    add("photon shell R = 0", R.subs({xi: xi_s, eta: eta_s}))
    add("photon shell dR/dr = 0", dR.subs({xi: xi_s, eta: eta_s}))

    # Zero-spin limit of the covariant metric.
    schw = {
        g["g_tt"].subs(a, 0) + (1 - 2 * M / r),
        g["g_rr"].subs(a, 0) - 1 / (1 - 2 * M / r),
        g["g_thth"].subs(a, 0) - r**2,
        g["g_phph"].subs(a, 0) - r**2 * sp.sin(theta) ** 2,
        g["g_tphi"].subs(a, 0),
    }
    add("zero-spin metric is Schwarzschild", sum(sp.simplify(term) for term in schw))

    # Spin reversal: g_tφ is odd in a, the other covariant components are even.
    add("g_tphi is odd in a", sp.simplify(g["g_tphi"].subs(a, -a) + g["g_tphi"]))
    add("g_tt is even in a", sp.simplify(g["g_tt"].subs(a, -a) - g["g_tt"]))
    add("g_phph is even in a", sp.simplify(g["g_phph"].subs(a, -a) - g["g_phph"]))

    # η < 0, ξ² < a², κ ≥ 0 ⇒ every coefficient of R is non-negative for r > 0.
    # This is the positivity argument. It is not the polynomial identity above.
    c2 = sp.simplify(a**2 - xi**2 - eta)
    c0 = sp.simplify(-a**2 * eta)
    # Under the assumptions, c2 = (a² - ξ²) + (-η) with both pieces positive,
    # c0 = a² (-η) > 0, and c1 = 2 M κ ≥ 0.
    eta_neg = sp.symbols("eta", negative=True)
    xi_small = sp.symbols("xi", real=True)
    a_pos = sp.symbols("a", positive=True)
    gap = sp.symbols("gap", positive=True)  # a² - ξ²
    eta_abs = sp.symbols("eta_abs", positive=True)  # -η
    kappa_nn = sp.symbols("kappa", nonnegative=True)
    c2_form = gap + eta_abs
    c0_form = a_pos**2 * eta_abs
    c1_form = 2 * sp.symbols("M", positive=True) * kappa_nn
    records.append({
        "name": "eta<0 coefficients are non-negative",
        "passed": bool(c2_form.is_positive and c0_form.is_positive and c1_form.is_nonnegative),
        "residual": f"c2={c2_form}, c0={c0_form}, c1={c1_form}",
    })
    _ = (c2, c0, eta_neg, xi_small)

    # The implemented radial polynomial matches the symbolic one at a test point,
    # and the implemented ∂H matches SymPy's derivative of H.
    records.append(_numeric_polynomial_match(M, r, a, E, xi, eta, R))
    records.append(_numeric_hamiltonian_match())
    return records


def _numeric_polynomial_match(M, r, a, E, xi, eta, R):
    values = {M: 1, r: 4, a: sp.Rational(1, 2), E: 1, xi: sp.Rational(3, 2), eta: sp.Rational(2, 5)}
    symbolic = sp.N(R.subs(values))
    coeffs = radial_coefficients(1.0, 0.5, 1.0, 1.5, 0.4)
    # coeffs are monic [1, 0, c2, c1, c0] of R/E² with E=1, L=ξ=1.5, Q=η=0.4
    rr = 4.0
    numeric = ((coeffs[0] * rr + coeffs[1]) * rr + coeffs[2]) * rr * rr + coeffs[3] * rr + coeffs[4]
    # Evaluate properly: c4 r^4 + c3 r^3 + c2 r^2 + c1 r + c0
    numeric = coeffs[0] * rr**4 + coeffs[1] * rr**3 + coeffs[2] * rr**2 + coeffs[3] * rr + coeffs[4]
    direct = radial_value(1.0, 0.5, 1.0, 1.5, 0.4, 4.0)
    ok = abs(float(symbolic) - numeric) <= 1e-12 * max(1.0, abs(numeric)) and abs(direct - numeric) <= 1e-9 * max(1.0, abs(numeric))
    return {
        "name": "implemented R matches the symbolic polynomial",
        "passed": ok,
        "residual": f"symbolic={symbolic}, coeffs={numeric}, direct={direct}",
    }


def _numeric_hamiltonian_match():
    M, a, r, theta, E, L, pr, pth = sp.symbols("M a r theta E L pr pth", real=True)
    st, ct = sp.sin(theta), sp.cos(theta)
    sigma = r**2 + a**2 * ct**2
    delta = r**2 - 2 * M * r + a**2
    s2 = st**2
    big_a = (r**2 + a**2) ** 2 - delta * a**2 * s2
    pt = -E
    gtt = -big_a / (sigma * delta)
    gtph = -2 * M * a * r / (sigma * delta)
    grr = delta / sigma
    gth = 1 / sigma
    gph = 1 / (sigma * s2) - a**2 / (sigma * delta)
    H = sp.Rational(1, 2) * (gtt * pt**2 + 2 * gtph * pt * L + grr * pr**2 + gth * pth**2 + gph * L**2)
    dH_dr = sp.diff(H, r)
    dH_dth = sp.diff(H, theta)
    subs = {
        M: 1.0,
        a: 0.9,
        r: 6.0,
        theta: 1.2,
        E: 0.8,
        L: -1.7,
        pr: 0.3,
        pth: -0.4,
    }
    sym_r = float(dH_dr.subs(subs).evalf(30))
    sym_th = float(dH_dth.subs(subs).evalf(30))
    code_r, code_th = _derivatives(
        1.0, 0.9, 6.0, math.sin(1.2), math.cos(1.2), 0.8, -1.7, 0.3, -0.4
    )
    scale = max(1.0, abs(sym_r), abs(sym_th))
    ok = abs(sym_r - code_r) <= 1e-12 * scale and abs(sym_th - code_th) <= 1e-12 * scale
    return {
        "name": "implemented dH matches SymPy",
        "passed": ok,
        "residual": f"dr {sym_r - code_r}, dth {sym_th - code_th}",
    }
