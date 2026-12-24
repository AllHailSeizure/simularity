"""High-precision Kerr–Newman sky directions from separated Mino-time quadrature.

No code is imported from the renderer's integrator, tail or Hamiltonian. Every
input is converted once at entry. Turning roots are factored before the
square root is taken. Imaginary parts above working-precision roundoff are
rejected. Precision convergence is checked before a binary64 value is returned.
"""

from __future__ import annotations

import mpmath as mp

from simularity.reference.entry import geometry_values, to_mpf


class ReferenceError(RuntimeError):
    pass


def _dps(dps: int) -> None:
    mp.mp.dps = dps


def _require_real(value, what: str):
    if isinstance(value, mp.mpc) or (hasattr(value, "imag") and value.imag != 0):
        imag = mp.im(value)
        real = mp.re(value)
        tol = mp.mpf(10) ** (-(mp.mp.dps - 8))
        scale = max(1, abs(real))
        if abs(imag) > tol * scale:
            raise ReferenceError(f"unexplained imaginary part in {what}: {value}")
        return real
    return value


# ---------------------------------------------------------------------------
# Tetrad and launch. Duplicated here on purpose: the reference does not call
# the renderer's camera.
# ---------------------------------------------------------------------------

def _trig(theta):
    if theta <= mp.pi / 2:
        return mp.sin(theta), mp.cos(theta)
    chi = mp.pi - theta
    return mp.sin(chi), -mp.cos(chi)


def _outer_horizon(M, a, charge):
    if not all(map(mp.isfinite, (M, a, charge))) or M < 0:
        raise ReferenceError("invalid black-hole parameters")
    disc = M*M - (a*a + charge*charge)
    if abs(disc) <= 4 * mp.eps * M*M:
        return M
    if disc < 0:
        raise ReferenceError("spin and charge exceed the extremal bound")
    return M + mp.sqrt(disc)


def _tetrad(M, a, r, theta, charge=0):
    if r <= _outer_horizon(M, a, charge):
        raise ReferenceError("observer must be exterior to the outer horizon")
    st, ct = _trig(theta)
    s2 = st * st
    c2 = ct * ct
    sigma = r * r + a * a * c2
    delta = r * r - 2 * M * r + a * a + charge**2
    big_a = (r * r + a * a) ** 2 - delta * a * a * s2
    g_tt = -(1 - (2 * M * r - charge**2) / sigma)
    g_tphi = -a * (2 * M * r - charge**2) * s2 / sigma
    g_rr = sigma / delta
    g_thth = sigma
    g_phph = big_a * s2 / sigma
    if g_tt >= 0:
        raise ReferenceError("observer is not outside the ergosphere")
    ut = 1 / mp.sqrt(-g_tt)
    e_r_r = mp.sqrt(delta / sigma)
    e_th_th = 1 / mp.sqrt(sigma)
    e_ph_ph = mp.sqrt(-g_tt) / (st * mp.sqrt(delta))
    e_ph_t = -g_tphi / g_tt * e_ph_ph
    return {
        "g_tt": g_tt,
        "g_tphi": g_tphi,
        "g_rr": g_rr,
        "g_thth": g_thth,
        "g_phph": g_phph,
        "ut": ut,
        "e_r_r": e_r_r,
        "e_th_th": e_th_th,
        "e_ph_t": e_ph_t,
        "e_ph_ph": e_ph_ph,
        "sigma": sigma,
        "delta": delta,
        "st": st,
        "ct": ct,
    }


def _launch(M, a, r, theta, n_r, n_theta, n_phi, tangential: bool, charge=0):
    """Future-directed covariant momentum. ``n_*`` is the photon direction."""
    frame = _tetrad(M, a, r, theta, charge)
    p_t_up = frame["ut"] + n_phi * frame["e_ph_t"]
    p_r_up = n_r * frame["e_r_r"]
    p_th_up = n_theta * frame["e_th_th"]
    p_ph_up = n_phi * frame["e_ph_ph"]
    p_t = frame["g_tt"] * p_t_up + frame["g_tphi"] * p_ph_up
    p_r = frame["g_rr"] * p_r_up
    p_theta = frame["g_thth"] * p_th_up
    p_phi = frame["g_tphi"] * p_t_up + frame["g_phph"] * p_ph_up
    E = -p_t
    L = p_phi
    st, ct = frame["st"], frame["ct"]
    if tangential or n_r == 0:
        # Enforce p_r = 0 and R(r_o) = 0 algebraically.
        p_r = mp.mpf(0)
        P = E * (r * r + a * a) - a * L
        K = P * P / frame["delta"]
        Q = K - (L - a * E) ** 2
        if a == 0:
            # K − L² loses the entire polar amplitude near the equator.
            Q = p_theta**2 + (L * ct / st)**2
    else:
        cot = ct / st
        Q = p_theta ** 2 - a * a * E * E * ct * ct + L * L * cot * cot
        K = Q + (L - a * E) ** 2
    return {
        "E": E,
        "L": L,
        "Q": Q,
        "K": K,
        "p_r": p_r,
        "p_theta": p_theta,
        "p_t": -E,
        "st": st,
        "ct": ct,
        "theta": theta,
    }


def _direction_from_pinhole(x, y):
    norm = mp.sqrt(1 + x * x + y * y)
    return 1 / norm, y / norm, -x / norm


# ---------------------------------------------------------------------------
# Radial potential
# ---------------------------------------------------------------------------

def _R(M, a, E, L, K, r, charge=0):
    P = E * (r * r + a * a) - a * L
    delta = r * r - 2 * M * r + a * a + charge**2
    return P * P - delta * K


def _R_derivs(M, a, E, L, K, r):
    P = E * (r * r + a * a) - a * L
    Pp = 2 * E * r
    dDelta = 2 * r - 2 * M
    Rp = 2 * P * Pp - dDelta * K
    Rpp = 2 * Pp * Pp + 4 * E * P - 2 * K
    return Rp, Rpp


def _radial_roots(M, a, E, L, Q, charge=0):
    K = Q + (L - a * E) ** 2
    # R = E² r^4 + 0 r³ + c2 r² + c1 r + c0
    a2 = a * a
    c2 = 2 * E * E * a2 - 2 * E * a * L - K
    # Re-expand to be sure: P = E r² + E a² - a L
    # P² = E² r^4 + 2 E (E a² - a L) r² + (E a² - a L)²
    # Δ K = K r² - 2 M K r + (a² + charge²) K
    c2 = 2 * E * (E * a2 - a * L) - K
    c1 = 2 * M * K
    c0 = (E * a2 - a * L) ** 2 - (a2 + charge**2) * K
    coeffs = [E * E, mp.mpf(0), c2, c1, c0]
    roots = mp.polyroots(coeffs, maxsteps=200, extraprec=mp.mp.prec)
    real_roots = []
    # A quartic has complex conjugate roots as well as real ones. A large
    # imaginary part means the root is not real and is discarded. A tiny
    # imaginary part is roundoff: drop it only after _require_real accepts
    # it, and the caller still requires R(root) ≈ 0.
    tol = mp.mpf(10) ** (-(mp.mp.dps - 8))
    for z in roots:
        imag = mp.im(z) if hasattr(z, "imag") else mp.mpf(0)
        scale = max(1, abs(mp.re(z)))
        if abs(imag) > tol * scale:
            continue
        real_roots.append(_require_real(z, "radial root"))
    return real_roots, K


def _bracket(M, a, E, L, K, r_t, z):
    Rp, Rpp = _R_derivs(M, a, E, L, K, r_t)
    # R(r_t+z)/z = R' + R''/2 z + 4 E² r_t z² + E² z³
    return Rp + Rpp / 2 * z + 4 * E * E * r_t * z * z + E * E * z ** 3


def _quad_from_root(M, a, E, L, K, r_t, r_hi, moment: str, charge):
    """∫_{r_t}^{r_hi} w(r) dr/sqrt(R) with the simple root at ``r_t`` factored.

    ``moment`` is ``"s"`` (w = 1) or ``"phi"`` (w = a((2 M r - charge²) E - a L)/Δ).
    """
    if r_hi < r_t:
        raise ReferenceError("radial leg is mis-ordered")
    span = r_hi - r_t
    if span == 0:
        return mp.mpf(0)

    def integrand(s):
        z = s * s
        rad = _bracket(M, a, E, L, K, r_t, z)
        rad = _require_real(rad, "factored radial bracket")
        if rad <= 0:
            raise ReferenceError("factored radial bracket is not positive")
        base = 2 / mp.sqrt(rad)
        if moment == "s":
            return base
        r = r_t + z
        delta = r * r - 2 * M * r + a * a + charge**2
        return base * a * ((2 * M * r - charge**2) * E - a * L) / delta

    return mp.quad(integrand, [mp.mpf(0), mp.sqrt(span)])


def _w2(E, L, Q, K, a, M, u, charge=0):
    B = a * a * E * E - L * L - Q
    return E * E + B * u * u + 2 * M * K * u ** 3 - (a * a * Q + charge**2 * K) * u ** 4


def _quad_to_infinity(M, a, E, L, Q, K, r_split, moment: str, charge):
    """∫_{r_split}^{∞} w(r) dr/sqrt(R) via u = 1/r."""
    u_split = 1 / r_split

    def integrand(u):
        rad = _w2(E, L, Q, K, a, M, u, charge)
        rad = _require_real(rad, "asymptotic radial radicand")
        if rad <= 0:
            raise ReferenceError("asymptotic radicand is not positive")
        root = mp.sqrt(rad)
        if moment == "s":
            return 1 / root
        delta_u = 1 - 2 * M * u + (a * a + charge**2) * u * u
        return a * u * (2 * M * E - (a * L + charge**2 * E) * u) / (delta_u * root)

    return mp.quad(integrand, [mp.mpf(0), u_split])


def _leg(M, a, E, L, Q, K, r_lo, r_hi, moment: str, lo_is_root: bool, charge):
    """Integral from r_lo up to r_hi, or to infinity when ``r_hi`` is None."""
    if r_hi is None:
        if lo_is_root:
            r_split = r_lo + max(mp.mpf(1), abs(r_lo))
            near = _quad_from_root(M, a, E, L, K, r_lo, r_split, moment, charge)
            far = _quad_to_infinity(M, a, E, L, Q, K, r_split, moment, charge)
            return near + far
        return _quad_to_infinity(M, a, E, L, Q, K, r_lo, moment, charge)
    if lo_is_root:
        return _quad_from_root(M, a, E, L, K, r_lo, r_hi, moment, charge)
    # Regular closed interval. Used only when a root is not sitting on it.
    def integrand(r):
        rad = _R(M, a, E, L, K, r, charge)
        rad = _require_real(rad, "radial radicand")
        if rad <= 0:
            raise ReferenceError("radial radicand is not positive")
        base = 1 / mp.sqrt(rad)
        if moment == "s":
            return base
        delta = r * r - 2 * M * r + a * a + charge**2
        return base * a * ((2 * M * r - charge**2) * E - a * L) / delta

    return mp.quad(integrand, [r_lo, r_hi])


# ---------------------------------------------------------------------------
# Angular motion
# ---------------------------------------------------------------------------

def _U_coeffs(a, E, L, Q):
    """U(μ) = A4 μ⁴ + A2 μ² + A0, with (dμ/dσ)² = U."""
    A4 = -(a * a) * E * E
    A2 = a * a * E * E - Q - L * L
    A0 = Q
    return A4, A2, A0


def _U(A4, A2, A0, mu):
    return (A4 * mu * mu + A2) * mu * mu + A0


def _turning_band(A4, A2, A0, mu0):
    """Return (mu_a, mu_b, kind) for the allowed band containing ``mu0``.

    ``kind`` is ``"equatorial"``, ``"fixed"``, ``"separatrix"`` or ``"oscillatory"``.
    """
    # Quadratic in ν = μ²: A4 ν² + A2 ν + A0 = 0.
    if A4 == 0:
        # Schwarzschild. U = A0 + A2 μ², A2 = -(Q+L²), A0 = Q.
        if A0 == 0 and A2 == 0:
            return mp.mpf(0), mp.mpf(0), "fixed"
        if A2 == 0:
            raise ReferenceError("degenerate Schwarzschild polar potential")
        # U = A2 (μ² - ν) with the physical root where U>=0.
        # A2 is negative for Q>0, L real: U = Q - (Q+L²) μ² ≥ 0 for |μ| ≤ μ_m.
        nu = -A0 / A2
        if nu < 0:
            raise ReferenceError("no real polar turning point")
        mu_m = mp.sqrt(min(nu, mp.mpf(1)))
        if abs(mu0) <= mu_m + mp.mpf(10) ** (-(mp.mp.dps - 6)):
            return -mu_m, mu_m, "oscillatory"
        raise ReferenceError("launch colatitude is outside the polar well")
    disc = A2 * A2 - 4 * A4 * A0
    disc = _require_real(disc, "polar discriminant")
    if disc < 0:
        raise ReferenceError("polar discriminant is negative")
    sqrt_disc = mp.sqrt(disc)
    nu_a = (-A2 - sqrt_disc) / (2 * A4)
    nu_b = (-A2 + sqrt_disc) / (2 * A4)
    nus = sorted([nu_a, nu_b])
    # Allowed ν are those with U>=0. Because A4<0, U>=0 between the roots
    # when both are positive, or between 0 and the positive root when one is.
    roundoff = mp.mpf(10) ** (-(mp.mp.dps - 8))
    positive = [nu for nu in nus if nu > -roundoff]
    # η = 0 is a root at μ = 0. A0 is Q, so it is zero for that ray, but an
    # equatorial launch has cos(π/2) at working-precision noise and A0 is a
    # few units in the last place rather than a bitwise zero. The other root
    # is then large and negative, so the smaller sorted root is not the one
    # near zero. Compare A0 and both roots with the roundoff scale.
    a0_scale = max(mp.mpf(1), abs(A2), abs(A4))
    root_at_origin = abs(A0) <= roundoff * a0_scale or any(abs(nu) <= roundoff for nu in nus)
    if root_at_origin:
        # Binary64 π/2 is about 1e-16 off the exact equator. A launch that
        # close, on the η = 0 root, is the equatorial equilibrium. A real
        # off-equatorial separatrix sits well above 1e-14.
        if abs(mu0) <= max(roundoff, mp.mpf("1e-14")):
            return mp.mpf(0), mp.mpf(0), "equatorial"
        return mp.mpf(0), mp.mpf(0), "separatrix"
    # Ordinary: one positive root ν_m ≤ 1, motion |μ| ≤ sqrt(ν_m).
    # Vortical: two positive roots, motion in (sqrt(ν_lo), sqrt(ν_hi)).
    pos = [nu for nu in nus if nu > 0]
    if len(pos) == 1 or (len(pos) == 2 and pos[0] <= mp.mpf(10) ** (-(mp.mp.dps - 10))):
        nu_m = pos[-1]
        mu_m = mp.sqrt(nu_m)
        return -mu_m, mu_m, "oscillatory"
    if len(pos) == 2:
        mu_lo = mp.sqrt(pos[0])
        mu_hi = mp.sqrt(pos[1])
        if mu0 >= 0:
            return mu_lo, mu_hi, "oscillatory"
        return -mu_hi, -mu_lo, "oscillatory"
    raise ReferenceError("unclassified polar potential")


def _W_oscillatory(a, E, L, Q, mu_a, mu_b, mu):
    """U(μ) / ((μ-μ_a)(μ_b-μ)), positive on the open turning interval."""
    A4, A2, A0 = _U_coeffs(a, E, L, Q)
    if A4 == 0:
        # U = (Q+L²) (μ_m² - μ²) and (μ_b - μ)(μ - μ_a) = μ_m² - μ².
        return Q + L * L
    # U = A4 (μ² - μ_a²)(μ² - μ_b²) when the band is a symmetric or vortical
    # pair of the even polynomial. Check the endpoint product.
    # (μ-μ_a)(μ_b-μ) vs the factored quartic is handled by evaluating the
    # ratio through a polynomial derivative identity at the endpoints and the
    # closed form away from them.
    # Closed form: U = A4 (μ - r1)(μ - r2)(μ - r3)(μ - r4).
    # For an even U the roots are ±sqrt(ν). The two roots bounding this band
    # are mu_a and mu_b, and the other two are -mu_b_partner.
    # Symmetric band mu_a = -mu_b: U = -A4 (mu_b² - μ²) (μ² - ν_other)
    # and (μ-μ_a)(μ_b-μ) = mu_b² - μ², so W = -A4 (μ² - ν_other).
    if abs(mu_a + mu_b) <= mp.mpf(10) ** (-(mp.mp.dps - 8)):
        mu_m2 = mu_b * mu_b
        # ν_other from the quadratic sum/product.
        # A4 (μ² - μ_m²)(μ² - ν_o) = A4 μ⁴ - A4(μ_m²+ν_o) μ² + A4 μ_m² ν_o
        # = A4 μ⁴ + A2 μ² + A0
        # so -A4 (μ_m²+ν_o) = A2, A4 μ_m² ν_o = A0
        if mu_m2 == 0:
            raise ReferenceError("symmetric band collapsed")
        nu_o = A0 / (A4 * mu_m2)
        return -A4 * (mu * mu - nu_o)
    # Vortical band, both endpoints same sign. The four roots are
    # ±|mu_a|, ±|mu_b| but the band is only one side, so
    # (μ-μ_a)(μ_b-μ) = -(μ-μ_a)(μ-μ_b)
    # U = A4 (μ²-μ_a²)(μ²-μ_b²) = A4 (μ-μ_a)(μ+μ_a)(μ-μ_b)(μ+μ_b)
    # W = U / ((μ-μ_a)(μ_b-μ)) = A4 (μ+μ_a)(μ-μ_b)(μ+μ_b) / (μ_b-μ)
    # (μ-μ_b)/(μ_b-μ) = -1, so W = -A4 (μ+μ_a)(μ+μ_b)
    return -A4 * (mu + mu_a) * (mu + mu_b)


def _integral_band(a, E, L, Q, mu_a, mu_b, mu_lo, mu_hi, moment: str):
    """∫_{mu_lo}^{mu_hi} f(μ)/sqrt(U) with turning roots factored when present."""
    if mu_hi < mu_lo:
        mu_lo, mu_hi = mu_hi, mu_lo
    touches_a = abs(mu_lo - mu_a) <= mp.mpf(10) ** (-(mp.mp.dps - 8))
    touches_b = abs(mu_hi - mu_b) <= mp.mpf(10) ** (-(mp.mp.dps - 8))
    pieces = []
    if touches_a and touches_b:
        mid = (mu_a + mu_b) / 2
        pieces.append((mu_a, mid, True, False))
        pieces.append((mid, mu_b, False, True))
    elif touches_a:
        pieces.append((mu_lo, mu_hi, True, False))
    elif touches_b:
        pieces.append((mu_lo, mu_hi, False, True))
    else:
        pieces.append((mu_lo, mu_hi, False, False))

    total = mp.mpf(0)
    for lo, hi, at_a, at_b in pieces:
        if hi == lo:
            continue
        if not at_a and not at_b:
            def integrand(mu, lo=lo, hi=hi):
                A4, A2, A0 = _U_coeffs(a, E, L, Q)
                rad = _U(A4, A2, A0, mu)
                rad = _require_real(rad, "polar radicand")
                if rad <= 0:
                    raise ReferenceError("polar radicand is not positive")
                base = 1 / mp.sqrt(rad)
                if moment == "s":
                    return base
                return base / (1 - mu * mu)

            total += mp.quad(integrand, [lo, hi])
            continue
        # Factor the endpoint that is a turning root. One s² substitution.
        if at_a:
            def integrand(s, lo=lo, hi=hi):
                mu = lo + s * s
                w = _W_oscillatory(a, E, L, Q, mu_a, mu_b, mu)
                gap = mu_b - mu
                rad = w * gap
                rad = _require_real(rad, "factored polar bracket")
                if rad <= 0:
                    raise ReferenceError("factored polar bracket is not positive")
                base = 2 / mp.sqrt(rad)
                if moment == "s":
                    return base
                return base / (1 - mu * mu)

            total += mp.quad(integrand, [mp.mpf(0), mp.sqrt(hi - lo)])
        else:
            def integrand(s, lo=lo, hi=hi):
                mu = hi - s * s
                w = _W_oscillatory(a, E, L, Q, mu_a, mu_b, mu)
                gap = mu - mu_a
                rad = w * gap
                rad = _require_real(rad, "factored polar bracket")
                if rad <= 0:
                    raise ReferenceError("factored polar bracket is not positive")
                base = 2 / mp.sqrt(rad)
                if moment == "s":
                    return base
                return base / (1 - mu * mu)

            total += mp.quad(integrand, [mp.mpf(0), mp.sqrt(hi - lo)])
    return total


def _is_pole(mu) -> bool:
    return abs(abs(mu) - 1) <= mp.mpf(10) ** (-(mp.mp.dps - 8))


def _advance_polar(a, E, L, Q, mu0, direction, s_total, sin0):
    """Propagate polar motion for a backward Mino time ``s_total``.

    ``direction`` has the sign of ``dμ/ds`` (the same sign as the future
    ``p_θ``). Returns ``(mu, theta, S, n_poles)``.
    """
    if s_total < 0:
        raise ReferenceError("negative Mino time")
    tiny = mp.mpf(10) ** (-(mp.mp.dps - 4))
    roundoff = mp.mpf(10) ** (-(mp.mp.dps - 8))
    A4, A2, A0 = _U_coeffs(a, E, L, Q)
    if direction == 0:
        # p_θ = 0 means μ0 is a root of U. A repeated root is an equilibrium
        # latitude (principal null, equatorial motion) and θ stays put. A
        # simple root is an ordinary turning point: the geodesic leaves into
        # the side where U > 0. Freezing every root was wrong for a
        # horizontal ray from an inclined observer.
        scale = max(mp.mpf(1), abs(A4), abs(A2), abs(A0))
        tol = mp.mpf(10) ** (-(mp.mp.dps - 6)) * scale
        if abs(_U(A4, A2, A0, mu0)) > tol:
            raise ReferenceError("p_θ = 0 but the polar potential is not a root")
        mu_a, mu_b, kind = _turning_band(A4, A2, A0, mu0)
        # U'(μ) = 4 A4 μ³ + 2 A2 μ. A repeated root is an equilibrium: both
        # U and U' vanish, and θ stays put. A simple root, however narrow the
        # band, is an ordinary turning point and the ray leaves into U > 0.
        # Band width is not that test. A horizontal launch 10⁻⁹ off the
        # equator has a band only 2×10⁻⁹ wide and a simple root.
        slope = (4 * A4 * mu0 * mu0 + 2 * A2) * mu0
        slope_scale = max(mp.mpf(1), abs(A4), abs(A2), abs(A0))
        repeated = abs(slope) <= mp.mpf(10) ** (-(mp.mp.dps - 6)) * slope_scale
        if kind in ("fixed", "equatorial") or (kind == "oscillatory" and repeated):
            if sin0 == 0:
                raise ReferenceError("constant-latitude trajectories on the axis are unsupported")
            return mu0, mp.acos(mu0), s_total / (sin0 * sin0), 0
        if kind == "separatrix":
            # Released at the outer root, the ray falls toward the equator.
            direction = -1 if mu0 > 0 else 1
        else:
            direction = 1 if slope > 0 else -1

    mu_a, mu_b, kind = _turning_band(A4, A2, A0, mu0)
    if kind == "equatorial":
        return mp.mpf(0), mp.pi / 2, s_total, 0
    if kind == "separatrix":
        return _advance_separatrix(a, E, L, Q, mu0, direction, s_total)
    if kind == "fixed":
        if sin0 == 0:
            raise ReferenceError("fixed polar motion on the axis")
        return mu0, mp.acos(mu0), s_total / (sin0 * sin0), 0

    if mu0 < mu_a and mu_a - mu0 <= roundoff:
        mu0 = mu_a
    if mu0 > mu_b and mu0 - mu_b <= roundoff:
        mu0 = mu_b
    if mu0 < mu_a or mu0 > mu_b:
        raise ReferenceError(f"launch μ={mu0} is outside [{mu_a}, {mu_b}]")

    pole_a = _is_pole(mu_a)
    pole_b = _is_pole(mu_b)
    reaches_pole = pole_a or pole_b
    mu = mu0
    direc = 1 if direction > 0 else -1
    remain = s_total
    S = mp.mpf(0)
    n_poles = 0
    for _ in range(100000):
        if remain <= tiny:
            break
        target = mu_b if direc > 0 else mu_a
        dt = _integral_band(a, E, L, Q, mu_a, mu_b, mu, target, "s")
        if dt > remain:
            mu_end = _invert_mu(a, E, L, Q, mu_a, mu_b, mu, direc, remain)
            if not reaches_pole:
                S += _integral_band(a, E, L, Q, mu_a, mu_b, mu, mu_end, "phi")
            mu = mu_end
            break
        if not reaches_pole:
            S += _integral_band(a, E, L, Q, mu_a, mu_b, mu, target, "phi")
        remain -= dt
        if (direc > 0 and pole_b) or (direc < 0 and pole_a):
            n_poles += 1
        mu = target
        direc = -direc
    else:
        raise ReferenceError("polar motion exceeded the cycle budget")
    mu = max(min(mu, mp.mpf(1)), mp.mpf(-1))
    return mu, mp.acos(mu), S, n_poles


def _invert_mu(a, E, L, Q, mu_a, mu_b, mu_start, direc, ds):
    """μ reached by travelling a backward Mino time ``ds`` toward a turning point."""
    if ds == 0:
        return mu_start
    target = mu_b if direc > 0 else mu_a

    def time_error(mu):
        return _integral_band(a, E, L, Q, mu_a, mu_b, mu_start, mu, "s") - ds

    # Illinois stays inside the bracket. A secant start walks outside the
    # polar well, where U changes sign and the radicand is not real.
    return mp.findroot(time_error, (mu_start, target), solver="illinois")


def _advance_separatrix(a, E, L, Q, mu0, direction, s_total):
    """Non-periodic η = 0 motion off the equator.

    The equator is a double polar root. An off-equatorial trajectory
    approaches it asymptotically and does not cross it in finite Mino time.
    """
    A4, A2, A0 = _U_coeffs(a, E, L, Q)
    if abs(A0) > mp.mpf(10) ** (-(mp.mp.dps - 8)):
        raise ReferenceError("separatrix handler called with η ≠ 0")
    sign_mu = 1 if mu0 > 0 else -1
    toward = direction * sign_mu < 0

    def time_between(abs1, abs2):
        lo, hi = (abs1, abs2) if abs2 >= abs1 else (abs2, abs1)
        if lo == hi:
            return mp.mpf(0)

        def integrand(mu_abs):
            V = A2 + A4 * mu_abs * mu_abs
            V = _require_real(V, "separatrix radicand")
            if V <= 0:
                raise ReferenceError("separatrix radicand is not positive")
            return 1 / (mu_abs * mp.sqrt(V))

        return mp.quad(integrand, [lo, hi])

    if toward:
        # Approach the equator. The time to reach it diverges, so a finite
        # s_total lands at a strictly positive |μ|.
        bracket_hi = abs(mu0)
        bracket_lo = abs(mu0) * mp.e ** (-s_total * mp.sqrt(max(A2, mp.mpf(1))) * 2)
        if bracket_lo <= 0:
            bracket_lo = mp.mpf(10) ** (-(mp.mp.dps // 2))
    else:
        nu = -A2 / A4 if A4 != 0 else None
        bracket_lo = abs(mu0)
        if nu is not None and nu > abs(mu0) ** 2:
            bracket_hi = mp.sqrt(nu)
        else:
            bracket_hi = abs(mu0) * 2

    def mismatch(abs_mu):
        return time_between(abs(mu0), abs_mu) - s_total

    abs_mu = mp.findroot(mismatch, (min(bracket_lo, bracket_hi), max(bracket_lo, bracket_hi)))
    mu = sign_mu * abs_mu

    def s_integrand(mu_abs):
        V = A2 + A4 * mu_abs * mu_abs
        return 1 / ((1 - mu_abs * mu_abs) * mu_abs * mp.sqrt(V))

    lo, hi = sorted((abs(mu0), abs(mu)))
    S = mp.mpf(0) if lo == hi else mp.quad(s_integrand, [lo, hi])
    return mu, mp.acos(mu), S, 0


def _spherical_root(M, a, E, L, K, horizon, charge):
    """Check the outer stationary point of R before solving the quartic.

    A repeated root defeats simple-root quadrature. Solve the depressed
    cubic R' = 0 independently of the renderer's factored potential.
    """
    c = 2 * (a*a - a*L/E) - K/E**2
    if c >= 0:
        return None
    h = mp.sqrt(-c / 6)
    z = -M*K / (4 * h**3 * E**2)
    if abs(z) > 1 + 8*mp.eps:
        return None
    r = 2*h * mp.cos(mp.acos(max(-1, min(1, z))) / 3)
    if r > horizon and abs(_R(M, a, E, L, K, r, charge)) <= 256*mp.eps * E**2 * r**4:
        return r
    return None


def _radial_mino(M, a, E, L, Q, K, r_o, p_r, tangential: bool, charge=0):
    if K == 0 and p_r > 0 and M > 0:
        return None, None, "captured", None
    if a == 0 and K == 0 and p_r < 0:
        # Outward radial ray in spherical symmetry. R = E² r⁴ has a
        # quadruple root at zero, so integrate directly without polyroots.
        return 1 / (E * r_o), mp.mpf(0), "escaped", None
    if tangential or p_r == 0:
        # The launch is already a known root. At a photon orbit the
        # derivative also vanishes and no finite leg reaches infinity.
        slope, _ = _R_derivs(M, a, E, L, K, r_o)
        scale = 4*E**2*r_o**3 + 4*abs(E*a*L*r_o) + 2*r_o*K
        if abs(slope) <= 64 * mp.eps * scale:
            return None, None, "critical", r_o
        if slope < 0:
            return None, None, "captured", r_o
        s = _leg(M, a, E, L, Q, K, r_o, None, "s", True, charge)
        phi_r = _leg(M, a, E, L, Q, K, r_o, None, "phi", True, charge)
        return s, phi_r, "escaped", r_o
    r_plus = _outer_horizon(M, a, charge)
    if M and r_plus == M and abs(M*M + a*a - a*L/E) <= 64*mp.eps*M*M:
        # Deflate the repeated horizon root. A simple outer root can
        # shield the horizon from the incident ray.
        turn = mp.sqrt(K)/E - M
        if turn <= M and p_r > 0:
            return None, None, "critical", M
        roots = [turn]
    else:
        orbit = _spherical_root(M, a, E, L, K, r_plus, charge)
        if orbit is None:
            roots, _ = _radial_roots(M, a, E, L, Q, charge)
        elif (r_o - orbit) * p_r > 0:
            return None, None, "critical", orbit
        else:
            roots = []  # Moving away from the repeated root.
    exterior = []
    for r in roots:
        if M == 0 or r > r_plus * (1 + mp.mpf(10) ** (-(mp.mp.dps - 6))):
            # Confirm it is actually a root of R, otherwise reject.
            if abs(_R(M, a, E, L, K, r, charge)) > mp.mpf(10) ** (-(mp.mp.dps - 8)) * max(1, abs(r)) ** 4:
                raise ReferenceError(f"radial root does not lie on R: {r}")
            exterior.append(r)
    exterior.sort()
    if p_r < 0:
        outer = [r for r in exterior if r > r_o]
        if outer:
            return None, None, "captured", min(outer)
        s = _leg(M, a, E, L, Q, K, r_o, None, "s", False, charge)
        phi_r = _leg(M, a, E, L, Q, K, r_o, None, "phi", False, charge)
        return s, phi_r, "escaped", None
    inner = [r for r in exterior if r < r_o]
    if not inner or any(r > r_o for r in exterior):
        return None, None, "captured", None
    r_turn = max(inner)
    s = _leg(M, a, E, L, Q, K, r_turn, r_o, "s", True, charge) + _leg(M, a, E, L, Q, K, r_turn, None, "s", True, charge)
    phi_r = _leg(M, a, E, L, Q, K, r_turn, r_o, "phi", True, charge) + _leg(M, a, E, L, Q, K, r_turn, None, "phi", True, charge)
    return s, phi_r, "escaped", r_turn


def _flat_central_sky(r_o, theta_o, phi_o, n_r, n_theta, n_phi, E, L, Q, K, p_r, p_theta):
    """Straight-line sky of a Minkowski ray with vanishing impact parameter.

    The Mino-time radial quadrature meets a quadruple root at the origin.
    The Cartesian line is analytic: the backward ray leaves along ``-n``,
    and the asymptotic angles are the spherical angles of that departure.
    """
    st, ct = _trig(theta_o)
    sp, cp = mp.sin(phi_o), mp.cos(phi_o)
    e_r = (st * cp, st * sp, ct)
    e_th = (ct * cp, ct * sp, -st)
    e_ph = (-sp, cp, mp.mpf(0))
    source = tuple(
        -n_r * e_r[i] - n_theta * e_th[i] - n_phi * e_ph[i]
        for i in range(3)
    )
    theta = mp.acos(max(mp.mpf(-1), min(mp.mpf(1), source[2])))
    phi = mp.atan2(source[1], source[0])
    return {
        "class": "escaped",
        "theta": theta,
        "phi": phi,
        "turn": None,
        "Mino": None,
        "Phi_r": mp.mpf(0),
        "S": mp.mpf(0),
        "n_poles": 0,
        "E": E,
        "L": L,
        "Q": Q,
        "K": K,
        "p_r": p_r,
        "p_theta": p_theta,
        "r_o": r_o,
    }


def sky(M, a, r_o, theta_o, phi_o, n_r, n_theta, n_phi, dps: int = 40, tangential: bool = False, charge=0):
    """Asymptotic ``(θ, φ_unwrapped, class)`` for one photon direction.

    All of ``M, a, r_o, theta_o, phi_o, n_*`` are converted once here.
    """
    _dps(dps)
    M, a, charge = geometry_values(M, a, charge, dps)
    r_o = to_mpf(r_o, dps)
    theta_o = to_mpf(theta_o, dps)
    phi_o = to_mpf(phi_o, dps)
    n_r = to_mpf(n_r, dps)
    n_theta = to_mpf(n_theta, dps)
    n_phi = to_mpf(n_phi, dps)
    launch = _launch(M, a, r_o, theta_o, n_r, n_theta, n_phi, tangential, charge)
    E, L, Q, K = launch["E"], launch["L"], launch["Q"], launch["K"]
    p_r, p_theta = launch["p_r"], launch["p_theta"]
    st, ct = launch["st"], launch["ct"]
    if M == 0 and a == 0 and charge == 0 and K == 0:
        return _flat_central_sky(r_o, theta_o, phi_o, n_r, n_theta, n_phi, E, L, Q, K, p_r, p_theta)
    mu0 = ct
    # dμ/ds = sinθ * p_θ  (backward).
    direction = p_theta
    s, phi_r, kind, r_turn = _radial_mino(M, a, E, L, Q, K, r_o, p_r, tangential, charge)
    if kind != "escaped":
        return {"class": kind, "turn": r_turn, "E": E, "L": L, "Q": Q, "K": K}
    _mu, theta, S, n_poles = _advance_polar(a, E, L, Q, mu0, direction, s, st)
    phi = phi_o - phi_r - L * S + n_poles * mp.pi
    return {
        "class": "escaped",
        "theta": theta,
        "phi": phi,
        "turn": r_turn,
        "Mino": s,
        "Phi_r": phi_r,
        "S": S,
        "n_poles": n_poles,
        "E": E,
        "L": L,
        "Q": Q,
        "K": K,
        "p_r": p_r,
        "p_theta": p_theta,
    }


def sky_pinhole(M, a, r_o, theta_o, phi_o, x, y, dps: int = 40, tangential: bool = False, charge=0):
    _dps(dps)
    x = to_mpf(x, dps)
    y = to_mpf(y, dps)
    if tangential:
        raise ReferenceError("a pinhole coordinate cannot represent a tangential launch")
    n_r, n_theta, n_phi = _direction_from_pinhole(x, y)
    return sky(M, a, r_o, theta_o, phi_o, n_r, n_theta, n_phi, dps=dps, tangential=False, charge=charge)


def _axial_static_launch(M, a, r_o, n_r, n_theta, n_phi, charge):
    """Static Killing constants of a photon launched on the spin axis.

    ``n_*`` is the photon direction in the pinned axial tetrad. Every such
    launch has ``L = 0``. The polar momentum is the non-negative magnitude
    fixed by the transverse direction; the signed departure is recovered
    later from the pole that the ray leaves.
    """
    if r_o <= _outer_horizon(M, a, charge):
        raise ReferenceError("axial observer is not outside the outer horizon")
    sigma = r_o * r_o + a * a
    delta = r_o * r_o - 2 * M * r_o + a * a + charge * charge
    if delta <= 0:
        raise ReferenceError("axial observer is not outside the outer horizon")
    energy = mp.sqrt(delta / sigma)
    p_r = n_r * mp.sqrt(sigma / delta)
    n_perp = mp.sqrt(n_theta * n_theta + n_phi * n_phi)
    p_theta = n_perp * mp.sqrt(sigma)
    carter_k = p_theta * p_theta
    carter_q = carter_k - a * a * energy * energy
    return energy, p_r, carter_q, carter_k, n_perp


def sky_axial(M, a, r_o, n_r, n_theta, n_phi, dps: int = 40, south: bool = False, charge=0):
    """Asymptotic sky of one static axial photon.

    The Boyer–Lindquist tetrad is singular at ``sin θ = 0``, so this launch
    does not call :func:`sky`. The camera basis is the pinned
    ``θ_o → 0⁺`` limit on the north pole, or the ``θ_o → π⁻`` limit on the
    south pole. ``n_*`` is the photon direction, matching :func:`sky`.
    """
    _dps(dps)
    M, a, charge = geometry_values(M, a, charge, dps)
    r_o = to_mpf(r_o, dps)
    n_r = to_mpf(n_r, dps)
    n_theta = to_mpf(n_theta, dps)
    n_phi = to_mpf(n_phi, dps)
    energy, p_r, carter_q, carter_k, n_perp = _axial_static_launch(
        M, a, r_o, n_r, n_theta, n_phi, charge
    )
    if M == 0 and a == 0 and charge == 0 and n_perp == 0:
        theta_o = mp.pi if south else mp.mpf(0)
        return _flat_central_sky(
            r_o, theta_o, mp.mpf(0), n_r, n_theta, n_phi,
            energy, mp.mpf(0), carter_q, carter_k, p_r, mp.mpf(0),
        )
    s, phi_r, kind, r_turn = _radial_mino(
        M, a, energy, mp.mpf(0), carter_q, carter_k, r_o, p_r, False, charge
    )
    if kind != "escaped":
        return {
            "class": kind,
            "turn": r_turn,
            "E": energy,
            "L": mp.mpf(0),
            "Q": carter_q,
            "K": carter_k,
        }
    if n_perp == 0:
        theta = mp.pi if south else mp.mpf(0)
        return {
            "class": "escaped",
            "theta": theta,
            "phi": mp.mpf(0),
            "turn": r_turn,
            "Mino": s,
            "Phi_r": phi_r,
            "S": mp.mpf(0),
            "n_poles": 0,
            "E": energy,
            "L": mp.mpf(0),
            "Q": carter_q,
            "K": carter_k,
            "p_r": p_r,
            "p_theta": mp.mpf(0),
        }
    # Backward tracing leaves the pole. North: μ decreases. South: μ increases.
    mu0 = mp.mpf(-1) if south else mp.mpf(1)
    direction = 1 if south else -1
    _mu, theta, S, n_poles = _advance_polar(
        a, energy, mp.mpf(0), carter_q, mu0, direction, s, mp.mpf(0)
    )
    # The viewing direction is opposite the photon. On the north pole the
    # departure azimuth is atan2(n_φ, n_θ) of that viewing direction. On the
    # south pole the pinned e_θ reverses, so the meridional argument changes sign.
    if south:
        phi0 = mp.atan2(-n_phi, n_theta)
    else:
        phi0 = mp.atan2(-n_phi, -n_theta)
    phi = phi0 - phi_r + n_poles * mp.pi
    return {
        "class": "escaped",
        "theta": theta,
        "phi": phi,
        "turn": r_turn,
        "Mino": s,
        "Phi_r": phi_r,
        "S": S,
        "n_poles": n_poles,
        "E": energy,
        "L": mp.mpf(0),
        "Q": carter_q,
        "K": carter_k,
        "p_r": p_r,
        "p_theta": n_perp * mp.sqrt(r_o * r_o + a * a),
    }


def sky_axial_pinhole(M, a, r_o, x, y, dps: int = 40, south: bool = False, charge=0):
    """Axial sky of the inward pinhole pixel ``(x, y)``."""
    _dps(dps)
    x = to_mpf(x, dps)
    y = to_mpf(y, dps)
    n_r, n_theta, n_phi = _direction_from_pinhole(x, y)
    return sky_axial(
        M, a, r_o, n_r, n_theta, n_phi, dps=dps, south=south, charge=charge
    )


def sky_converged(M, a, r_o, theta_o, phi_o, x, y, dps: int = 30, dps_hi: int | None = None, **kwargs):
    """Evaluate at two precisions and only then allow a binary64 conversion."""
    if dps_hi is None:
        dps_hi = dps + 10
    low = sky_pinhole(M, a, r_o, theta_o, phi_o, x, y, dps=dps, **kwargs)
    high = sky_pinhole(M, a, r_o, theta_o, phi_o, x, y, dps=dps_hi, **kwargs)
    if low["class"] != high["class"]:
        raise ReferenceError("precision change flipped the ray class")
    if low["class"] == "escaped":
        dth = abs(low["theta"] - high["theta"])
        dph = abs(low["phi"] - high["phi"])
        tol = mp.mpf(10) ** (-(dps - 6))
        if dth > tol or dph > tol:
            raise ReferenceError(f"reference did not converge: dθ={dth}, dφ={dph}")
    return high
