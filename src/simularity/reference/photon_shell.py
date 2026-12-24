"""Spherical photon orbits at working precision.

The uncharged closed form is Gralla & Lupsasca eqs. 107–108 and the equatorial
root eq. 113. Residuals of ``R`` and ``∂_r R`` are computed by differentiating
the radial potential at fixed ``ξ, η`` and only then substituting the shell.
Nothing here is imported from the renderer's float implementation.
"""

from __future__ import annotations

import mpmath as mp

from simularity.reference.entry import geometry_values, to_mpf
from simularity.reference.kerr import ReferenceError, _R, _R_derivs, _outer_horizon


def equatorial_radius(M, a, prograde: bool, dps: int = 40, charge=0):
    """Outer equatorial photon radius. Prograde means a L > 0."""
    mp.mp.dps = dps
    M, a, charge = geometry_values(M, a, charge, dps)
    horizon = _outer_horizon(M, a, charge)
    if not M:
        raise ReferenceError("flat spacetime has no photon orbit")
    if not a:
        return (3*M + mp.sqrt(9*M*M - 8*charge**2)) / 2
    spin = abs(a) if prograde else -abs(a)
    if horizon == M:
        return max(M, 2*(M - spin))
    if charge:
        def ring(r):
            return r*r - 3*M*r + 2*charge**2 + 2*spin*mp.sqrt(M*r - charge**2)

        return mp.findroot(ring, (horizon, 5*M), solver="bisect", maxsteps=4*dps + 20)
    a_star = a / M
    smaller = 2 * M * (1 + mp.cos((2 * mp.mpf(1) / 3) * mp.acos(-a_star)))
    larger = 2 * M * (1 + mp.cos((2 * mp.mpf(1) / 3) * mp.acos(a_star)))
    if a >= 0:
        return smaller if prograde else larger
    return larger if prograde else smaller


def shell_constants(M, a, r, dps: int = 40, charge=0):
    """``(ξ, η)`` on the spherical photon orbit at radius ``r``."""
    mp.mp.dps = dps
    M, a, charge = geometry_values(M, a, charge, dps)
    r = to_mpf(r, dps)
    if not a:
        raise ReferenceError("a spherical spacetime has no unique xi at the photon sphere")
    if _outer_horizon(M, a, charge) == M:
        return (M*M + a*a - (r - M)**2) / a, r*r * (4 - ((2*M - r)/a)**2)
    z = charge**2
    xi = -(r*r*(r - 3*M) + a*a*(r + M) + 2*z*r) / (a*(r - M))
    eta = r*r * (4*a*a*(M*r - z) - (r*(r - 3*M) + 2*z)**2) / (a*a*(r - M)**2)
    return xi, eta


def radial_residuals(M, a, r, dps: int = 40, charge=0):
    """``(R, ∂_r R)`` on the shell, with ``E = 1``.

    ``∂_r R`` is the derivative at fixed ``ξ, η``.
    """
    mp.mp.dps = dps
    M, a, charge = geometry_values(M, a, charge, dps)
    r = to_mpf(r, dps)
    xi, eta = shell_constants(M, a, r, dps, charge)
    E = mp.mpf(1)
    L = xi  # E = 1
    K = eta + (xi - a) ** 2
    # _R uses K = Q + (L - a E)^2 and Q = η E^2, so K = η + (ξ - a)^2 when E=1.
    value = _R(M, a, E, L, K, r, charge)
    derivative, _second = _R_derivs(M, a, E, L, K, r)
    return value, derivative, xi, eta


def solve_equatorial_orbit(M, a, prograde: bool, dps: int = 40, charge=0):
    """Solve ``R = ∂_r R = 0`` with ``η = 0`` by a multidimensional root find.

    The initial guess is the closed form, but the equations are the radial
    potential, so agreement is not an identity of the trig expression with
    itself.
    """
    mp.mp.dps = dps
    M, a, charge = geometry_values(M, a, charge, dps)
    guess_r = equatorial_radius(M, a, prograde, dps, charge)
    if guess_r == M:
        # Horizon segment at extremality. The two-equation Jacobian is singular.
        return M, (M*M + a*a) / a
    # On the equator η = 0 by construction. Computing it by subtracting
    # nearly equal terms and dividing by a²(r−M)² loses precision both
    # near zero spin and close to the extremal horizon.
    sign = (1 if a >= 0 else -1) * (1 if prograde else -1)
    guess_xi = a + sign * guess_r**2 / mp.sqrt(M*guess_r - charge**2)

    def system(r, xi):
        # η = 0, E = 1, K = (ξ - a)^2. mp.findroot passes one argument per unknown.
        E = mp.mpf(1)
        K = (xi - a) ** 2
        value = _R(M, a, E, xi, K, r, charge)
        derivative, _second = _R_derivs(M, a, E, xi, K, r)
        return [value, derivative]

    root = mp.findroot(system, (guess_r, guess_xi))
    return root[0], root[1]


def outer_horizon(M, a, dps: int = 40, charge=0):
    mp.mp.dps = dps
    return _outer_horizon(*geometry_values(M, a, charge, dps))
