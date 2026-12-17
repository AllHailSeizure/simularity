"""Spherical photon orbits at working precision.

The closed form is Gralla & Lupsasca eqs. 107–108 and the equatorial root
eq. 113. Residuals of ``R`` and ``∂_r R`` are computed by differentiating
the radial potential at fixed ``ξ, η`` and only then substituting the shell.
Nothing here is imported from the renderer's float implementation.
"""

from __future__ import annotations

import mpmath as mp

from reference.entry import to_mpf
from reference.kerr import ReferenceError, _R, _R_derivs


def equatorial_radius(M, a, prograde: bool, dps: int = 40):
    """``r = 2M [1 + cos((2/3) arccos(∓ a/M))]``.

    For ``a > 0`` the upper sign (``arccos(-a/M)``) is the smaller, prograde
    root. ``prograde`` means ``a L > 0``.
    """
    mp.mp.dps = dps
    M = to_mpf(M, dps)
    a = to_mpf(a, dps)
    a_star = a / M
    smaller = 2 * M * (1 + mp.cos((2 * mp.mpf(1) / 3) * mp.acos(-a_star)))
    larger = 2 * M * (1 + mp.cos((2 * mp.mpf(1) / 3) * mp.acos(a_star)))
    if a >= 0:
        return smaller if prograde else larger
    return larger if prograde else smaller


def shell_constants(M, a, r, dps: int = 40):
    """``(ξ, η)`` on the spherical photon orbit at radius ``r``."""
    mp.mp.dps = dps
    M = to_mpf(M, dps)
    a = to_mpf(a, dps)
    r = to_mpf(r, dps)
    xi = -(r * r * (r - 3 * M) + a * a * (r + M)) / (a * (r - M))
    eta = r ** 3 * (4 * a * a * M - r * (r - 3 * M) ** 2) / (a * a * (r - M) ** 2)
    return xi, eta


def radial_residuals(M, a, r, dps: int = 40):
    """``(R, ∂_r R)`` on the shell, with ``E = 1``.

    ``∂_r R`` is the derivative at fixed ``ξ, η``.
    """
    mp.mp.dps = dps
    M = to_mpf(M, dps)
    a = to_mpf(a, dps)
    r = to_mpf(r, dps)
    xi, eta = shell_constants(M, a, r, dps)
    E = mp.mpf(1)
    L = xi  # E = 1
    K = eta + (xi - a) ** 2
    # _R uses K = Q + (L - a E)^2 and Q = η E^2, so K = η + (ξ - a)^2 when E=1.
    value = _R(M, a, E, L, K, r)
    derivative, _second = _R_derivs(M, a, E, L, K, r)
    return value, derivative, xi, eta


def solve_equatorial_orbit(M, a, prograde: bool, dps: int = 40):
    """Solve ``R = ∂_r R = 0`` with ``η = 0`` by a multidimensional root find.

    The initial guess is the closed form, but the equations are the radial
    potential, so agreement is not an identity of the trig expression with
    itself.
    """
    mp.mp.dps = dps
    M = to_mpf(M, dps)
    a = to_mpf(a, dps)
    guess_r = equatorial_radius(M, a, prograde, dps)
    guess_xi, guess_eta = shell_constants(M, a, guess_r, dps)
    if abs(guess_eta) > mp.mpf(10) ** (-(dps - 8)):
        raise ReferenceError(f"equatorial shell η is not zero: {guess_eta}")

    def system(r, xi):
        # η = 0, E = 1, K = (ξ - a)^2. mp.findroot passes one argument per unknown.
        E = mp.mpf(1)
        K = (xi - a) ** 2
        value = _R(M, a, E, xi, K, r)
        derivative, _second = _R_derivs(M, a, E, xi, K, r)
        return [value, derivative]

    root = mp.findroot(system, (guess_r, guess_xi))
    return root[0], root[1]


def outer_horizon(M, a, dps: int = 40):
    mp.mp.dps = dps
    M = to_mpf(M, dps)
    a = to_mpf(a, dps)
    return M + mp.sqrt(M * M - a * a)
