"""Schwarzschild deflection as an elliptic orbit integral.

Independent of the Kerr quadrature. Turning points are factored with the
square-root substitution before ``mpmath.quad`` sees the integrand. Inputs
are converted once at entry.
"""

from __future__ import annotations

import mpmath as mp

from simularity.reference.entry import to_mpf


def _set(dps: int) -> None:
    mp.mp.dps = dps


def impact_parameter(r_o, M, alpha, dps: int) -> mp.mpf:
    """``b = r_o sin α / sqrt(1 - 2M/r_o)`` with ``α`` in radians."""
    _set(dps)
    r_o, M, alpha = to_mpf(r_o), to_mpf(M), to_mpf(alpha)
    return r_o * mp.sin(alpha) / mp.sqrt(1 - 2 * M / r_o)


def _F_coeffs(M, b):
    """``F(u) = 2 M u³ - u² + b⁻²`` as a polynomial in ``u``."""
    return (2 * M, -1, mp.mpf(0), 1 / (b * b))


def _turning_u(M, b, u_o, dps: int) -> mp.mpf | None:
    """Smallest positive root of ``F``, or ``None`` when the ray is captured.

    A cubic may have one real root and two genuinely complex ones. Those
    complex roots are discarded. A root that is real up to working-precision
    roundoff is kept. ``u_o`` is not used to choose the root; the caller
    compares it with the observer.
    """
    _set(dps)
    # Near the critical impact parameter the positive roots nearly coincide,
    # and the default 50 Durand–Kerner steps are not enough.
    roots = mp.polyroots([2 * M, -1, mp.mpf(0), 1 / (b * b)], maxsteps=200)
    real = []
    tol = mp.mpf(10) ** (-(mp.mp.dps - 8))
    for z in roots:
        imag = mp.im(z)
        scale = max(mp.mpf(1), abs(mp.re(z)))
        if abs(imag) > tol * scale:
            continue
        real.append(mp.re(z))
    positive = sorted(u for u in real if u > 0)
    if not positive:
        return None
    return positive[0]


def _orbit_leg(M, b, u_a, u_b, dps: int, singular_at_b: bool) -> mp.mpf:
    """∫_{u_a}^{u_b} du / sqrt(F), with an optional simple root at ``u_b``."""
    _set(dps)
    if u_b < u_a:
        raise ValueError("orbit leg is oriented toward increasing u")
    if not singular_at_b:
        def integrand(u):
            F = 1 / (b * b) - u * u + 2 * M * u ** 3
            if F <= 0:
                raise ValueError(f"Schwarzschild radicand is not positive at u={u}")
            return 1 / mp.sqrt(F)

        return mp.quad(integrand, [u_a, u_b])

    # u = u_b - s², F(u_b) = 0.
    # F(u) = 1/b² - u² + 2 M u³
    # F' = -2 u + 6 M u², F'' = -2 + 12 M u, F''' = 12 M
    u_t = u_b
    Fp = -2 * u_t + 6 * M * u_t ** 2
    Fpp = -2 + 12 * M * u_t
    if Fp >= 0:
        raise ValueError("expected F'(u_t) < 0 at the outer turning point")

    def bracket(z):
        # F(u_t - z) / z = -F' + F''/2 z - 2 M z²
        return -Fp + Fpp / 2 * z - 2 * M * z ** 2

    s_max = mp.sqrt(u_t - u_a)

    def integrand(s):
        z = s * s
        rad = bracket(z)
        if rad <= 0:
            raise ValueError("factored Schwarzschild bracket is not positive")
        return 2 / mp.sqrt(rad)

    return mp.quad(integrand, [mp.mpf(0), s_max])


def azimuth_sweep(alpha, r_o=50, M=1, dps: int = 40) -> mp.mpf:
    """Azimuth swept by the backward ray from the observer to infinity.

    ``alpha`` is the angle from the inward radial direction, in radians.
    Captured rays (no exterior turning point, traced inward) raise ``ValueError``.
    """
    _set(dps)
    alpha = to_mpf(alpha, dps)
    r_o = to_mpf(r_o, dps)
    M = to_mpf(M, dps)
    b = impact_parameter(r_o, M, alpha, dps)
    u_o = 1 / r_o
    half = mp.pi / 2
    if alpha > half + mp.mpf("1e-30"):
        # Tracing outward. The leg runs from the observer straight to
        # infinity, so it has no turning point. Solving the cubic first is
        # wrong for a subcritical impact parameter: the other two roots are
        # genuinely complex, and this ray does not use them.
        return _orbit_leg(M, b, mp.mpf(0), u_o, dps, singular_at_b=False)
    if alpha < half - mp.mpf("1e-30"):
        u_t = _turning_u(M, b, u_o, dps)
        if u_t is None or u_t <= u_o:
            raise ValueError("ray is captured or has no exterior turning point")
        inward = _orbit_leg(M, b, u_o, u_t, dps, singular_at_b=True)
        outward = _orbit_leg(M, b, mp.mpf(0), u_t, dps, singular_at_b=True)
        return inward + outward
    # Exactly tangential: the observer is the turning point.
    return _orbit_leg(M, b, mp.mpf(0), u_o, dps, singular_at_b=True)


def sky_from_plane(
    r_hat,
    transverse,
    delta_psi,
) -> tuple[mp.mpf, mp.mpf]:
    """Asymptotic ``(θ, φ)`` from an orbital-plane sweep.

    ``n = cos(Δψ) r̂ + sin(Δψ) t̂`` with ``t̂`` the unit transverse direction of
    the backward ray. ``φ`` is returned unwrapped in ``(-π, π]`` via ``atan2``.
    """
    c = mp.cos(delta_psi)
    s = mp.sin(delta_psi)
    n = tuple(c * r_hat[i] + s * transverse[i] for i in range(3))
    norm = mp.sqrt(sum(v * v for v in n))
    theta = mp.acos(n[2] / norm)
    phi = mp.atan2(n[1], n[0])
    return theta, phi


def static_tetrad_cartesian(theta, phi):
    """Flat embedding of the coordinate basis, used to read the initial plane.

    Schwarzschild rays are planar. The initial backward direction is built in
    the coordinate spherical basis and embedded in R³; the asymptotic direction
    is the same embedding of the deflected plane vector. This is geometry of
    the orbit plane, not an integration of the Kerr Hamiltonian.
    """
    st, ct = mp.sin(theta), mp.cos(theta)
    sp, cp = mp.sin(phi), mp.cos(phi)
    e_r = (st * cp, st * sp, ct)
    e_th = (ct * cp, ct * sp, -st)
    e_ph = (-sp, cp, mp.mpf(0))
    return e_r, e_th, e_ph


def sky_direction(alpha, beta, r_o=50, theta_o=None, phi_o=0, M=1, dps: int = 40):
    """Sky direction for a static Schwarzschild observer.

    ``alpha`` is the angle from the inward axis and ``beta`` is the azimuth of
    the transverse direction in the camera: ``beta = 0`` points along ``+e_(φ)``
    (image +x, a rightward look) and ``beta = π/2`` points along ``-e_(θ)``
    (image +y, an upward look). Equivalently the pinhole ``(x, y)`` satisfy
    ``tan(alpha) = hypot(x, y)`` and ``beta = atan2(y, x)``.
    """
    _set(dps)
    alpha = to_mpf(alpha, dps)
    beta = to_mpf(beta, dps)
    r_o = to_mpf(r_o, dps)
    M = to_mpf(M, dps)
    phi_o = to_mpf(phi_o, dps)
    if theta_o is None:
        theta_o = mp.pi / 2
    else:
        theta_o = to_mpf(theta_o, dps)
    sweep = azimuth_sweep(alpha, r_o=r_o, M=M, dps=dps)
    e_r, e_th, e_ph = static_tetrad_cartesian(theta_o, phi_o)
    # Backward direction d̂ = -cos(α) e_r + sin(α) (cos β e_φ - sin β? )
    # Image: x = tanα cosβ, y = tanα sinβ with β = atan2(y, x).
    # Viewing direction ∝ -e_r + x e_φ - y e_θ.
    # Unit viewing (backward) direction:
    #   d̂ = -cosα e_r + sinα cosβ e_φ - sinα sinβ e_θ.
    # Transverse unit t̂ in the plane, orthogonal to e_r, along the transverse
    # part of d̂: t̂ = cosβ e_φ - sinβ e_θ.
    c_a, s_a = mp.cos(alpha), mp.sin(alpha)
    c_b, s_b = mp.cos(beta), mp.sin(beta)
    t_hat = tuple(-s_b * e_th[i] + c_b * e_ph[i] for i in range(3))
    return sky_from_plane(e_r, t_hat, sweep)


def strong_deflection(b, M=1, dps: int = 40) -> mp.mpf:
    """Bozza's strong-deflection angle, eqs. 47–50.

    ``α(b) = -ln(b/b_c - 1) + ln[216 (7 - 4 sqrt(3))] - π``,
    with ``b_c = 3 sqrt(3) M``. This is the excess over ``π`` of the
    infinity-to-infinity azimuth.
    """
    _set(dps)
    b = to_mpf(b, dps)
    M = to_mpf(M, dps)
    b_c = 3 * mp.sqrt(3) * M
    return -mp.log(b / b_c - 1) + mp.log(216 * (7 - 4 * mp.sqrt(3))) - mp.pi


def exact_deflection_from_infinity(b, M=1, dps: int = 40) -> mp.mpf:
    """``Δφ(∞→∞) - π`` for a scattering ray of impact parameter ``b``."""
    _set(dps)
    b = to_mpf(b, dps)
    M = to_mpf(M, dps)
    u_t = _turning_u(M, b, mp.mpf(0), dps)
    if u_t is None:
        raise ValueError("no turning point")
    half = _orbit_leg(M, b, mp.mpf(0), u_t, dps, singular_at_b=True)
    return 2 * half - mp.pi
