"""Carter radial potential and ray classification.

Classification uses the roots of ``R(r)`` and the sign of the radial momentum
in the backward tracing direction. It does not look at where an integration
stopped.

For every milestone-1 pinhole pixel the backward ray moves inward. An inward
ray with an exterior turning point scatters there and escapes; an inward ray
with no turning point between the observer and the outer horizon is captured.
``η < 0`` has no exterior root, so those inward pixels are captured.
"""

from __future__ import annotations

import math
from enum import Enum

import numpy as np

from m1.metric import outer_horizon


class RayClass(Enum):
    CAPTURED = "captured"
    ESCAPED = "escaped"
    CRITICAL = "critical"
    UNRESOLVED = "unresolved"


def radial_coefficients(M: float, a: float, E: float, L: float, Q: float) -> np.ndarray:
    """Monic coefficients of ``R(r)/E²`` when ``E != 0``, else of ``R(r)``.

    ``R(r) = [E(r²+a²) - a L]² - Δ [Q + (L - a E)²]``
    ``= E² r⁴ + 0 r³ + c2 r² + c1 r + c0``.
    """
    K = Q + (L - a * E) ** 2
    a2 = a * a
    # Divide by E² when possible so the root scale stays O(1).
    if E != 0.0:
        xi = L / E
        eta = Q / (E * E)
        kappa = eta + (xi - a) ** 2
        c2 = a2 - xi * xi - eta
        c1 = 2.0 * M * kappa
        c0 = -a2 * eta
        return np.array([1.0, 0.0, c2, c1, c0], dtype=float)
    # Zero Killing energy is possible inside the ergosphere.
    return np.array([0.0, 0.0, -K, 2.0 * M * K, (a * L) ** 2 - a2 * K], dtype=float)


def radial_value(M: float, a: float, E: float, L: float, Q: float, r: float) -> float:
    """Dimensionful Carter potential ``R(r)``."""
    P = E * (r * r + a * a) - a * L
    K = Q + (L - a * E) ** 2
    delta = r * r - 2.0 * M * r + a * a
    return P * P - delta * K


def _real_roots(coeffs: np.ndarray) -> list[float]:
    # np.roots wants highest degree first and a non-zero leading coefficient.
    leading = 0
    while leading < len(coeffs) - 1 and coeffs[leading] == 0.0:
        leading += 1
    trimmed = coeffs[leading:]
    if trimmed.size < 2:
        return []
    roots = np.roots(trimmed)
    out = []
    scale = max(1.0, float(np.max(np.abs(roots))) if roots.size else 1.0)
    for z in roots:
        if abs(z.imag) <= 1e-8 * scale:
            out.append(float(z.real))
    return out


def exterior_roots(M: float, a: float, E: float, L: float, Q: float, r_plus: float | None) -> list[float]:
    """Simple real roots of ``R`` strictly outside the outer horizon, ascending."""
    coeffs = radial_coefficients(M, a, E, L, Q)
    roots = _real_roots(coeffs)
    if r_plus is None:
        kept = [r for r in roots if r > 0.0]
    else:
        # A hair above the horizon so a root sitting on r_+ is not an exterior turn.
        kept = [r for r in roots if r > r_plus * (1.0 + 1e-12) + 1e-12]
    kept.sort()
    # Drop duplicates left by a near-double root that np.roots split by < 1e-9.
    dedup: list[float] = []
    for r in kept:
        if not dedup or abs(r - dedup[-1]) > 1e-8 * max(1.0, abs(r)):
            dedup.append(r)
    return dedup


CRITICAL_REL = 16 * np.finfo(float).eps


def _double_root(M, a, E, L, Q, horizon):
    """Test the outer minimum of the depressed quartic for a double root.

    Refine only plausible degeneracies. Input constants carry binary64
    uncertainty even when the stationary point is solved at high precision.
    """
    _, _, c, d, f = radial_coefficients(M, a, E, L, Q)
    if c >= 0:
        return None
    h = math.sqrt(-c / 6)
    z = -d / (8 * h**3)
    if abs(z) > 1 + 1e-12:
        return None
    r = 2*h*math.cos(math.acos(max(-1., min(1., z))) / 3)
    if r <= horizon or abs(r**4 + c*r*r + d*r + f) > 1e-9 * r**4:
        return None
    import mpmath as mp
    with mp.workdps(50):
        m, a, E, L, Q = map(mp.mpf, (M, a, E, L, Q))
        x, q = L/E, Q/E**2
        c, d = a*a - x*x - q, 2*m*(q + (x-a)**2)
        r = mp.mpf(r)
        for _ in range(12):
            slope = 12*r*r + 2*c
            if not slope:
                return None
            r -= (4*r**3 + 2*c*r + d) / slope
        terms = (r**4, c*r*r, d*r, -a*a*q)
        if (r > horizon and abs(sum(terms)) <= CRITICAL_REL * sum(map(abs, terms))
                and abs(4*r**3 + 2*c*r + d) < mp.mpf("1e-30") * r**3):
            return float(r)
    return None


def _extremal_roots(M, a, E, L, Q):
    """Return the accessible double root and simple exterior turning radii.

    For |a| = M, write x = r - M. R/E² factors into two quadratics
    x² + (2M ± sqrt(K)/E)x + a(2a - L/E). Solving in x avoids
    spurious splitting of the horizon root in the expanded quartic.
    """
    xi, eta = L / E, Q / E**2
    if math.isclose(xi, 2*a, rel_tol=CRITICAL_REL):
        # R/E² = x² [(x + 2M)² - M² - eta]. The endpoint is a
        # triple root. Above it an exterior turn blocks the horizon.
        if eta <= 3*M*M*(1 + CRITICAL_REL):
            return M, []
        return None, [math.sqrt(M*M + eta) - M]

    k = math.sqrt(max(0., eta + (xi - a)**2))
    c = a * (2*a - xi)
    roots = []
    for b in (2*M - k, 2*M + k):
        disc = b*b - 4*c
        # Scale by the inputs before cancellation in b and c, especially
        # where the exterior spherical branch joins the horizon segment.
        scale = abs(b)*(2*M + k) + 4*M*(2*M + abs(xi))
        if b < 0 and c > 0 and abs(disc) <= CRITICAL_REL * scale:
            return M - b/2, []
        if disc > 0:
            # Recover the smaller root by the product to avoid cancellation.
            q = -0.5 * (b + math.copysign(math.sqrt(disc), b))
            roots.extend(M + x for x in (q, c/q) if x > 0)
    return None, sorted(roots)


def classify_radial(
    M: float,
    a: float,
    r_o: float,
    p_r: float,
    E: float,
    L: float,
    Q: float,
) -> tuple[RayClass, float | None]:
    """Classify from ``R`` and the sign of the future radial momentum.

    ``p_r > 0`` means the physical photon is moving outward, so the backward
    trace moves inward. ``p_r < 0`` traces outward. ``p_r == 0`` is a radial
    turning point and is treated as the start of the outward escape leg when
    the root is simple and exterior.

    Returns the class and the accessible turning radius (or ``None``).
    """
    if M == 0.0 and a == 0.0:
        # Minkowski: every ray escapes. There is no horizon.
        return RayClass.ESCAPED, None
    if E <= 0:
        return RayClass.CAPTURED, None
    r_plus = outer_horizon(M, a)
    if abs(a) == M:
        shell, roots = _extremal_roots(M, a, E, L, Q)
    else:
        shell = _double_root(M, a, E, L, Q, r_plus)
        roots = [] if shell is not None else exterior_roots(M, a, E, L, Q, r_plus)
    if shell is not None:
        if (r_o - shell)*p_r > 0 or (math.isclose(r_o, shell, rel_tol=1e-13)
                                     and abs(p_r) <= 1e-13 * E):
            return RayClass.CRITICAL, shell
        # Moving away from the double root, ignore numerical root splitting.
        return (RayClass.ESCAPED if p_r < 0 else RayClass.CAPTURED), None
    tracing_inward = p_r > 0.0
    at_turning = p_r == 0.0 or abs(p_r) <= 1e-14 * max(1.0, abs(E))
    if at_turning:
        # Tangential launch. Escape if r_o is connected to infinity, i.e. R has
        # no root outside r_o. A simple root at r_o itself is this periapsis.
        outer = [r for r in roots if r > r_o * (1.0 + 1e-10)]
        if outer:
            return RayClass.CAPTURED, min(outer)
        return RayClass.ESCAPED, r_o
    if not tracing_inward:
        outer = [r for r in roots if r > r_o]
        if not outer:
            return RayClass.ESCAPED, None
        return RayClass.CAPTURED, min(outer)
    inner = [r for r in roots if r < r_o]
    if not inner or any(r > r_o for r in roots):
        return RayClass.CAPTURED, None
    # Inward ray scatters at the accessible outer simple root and escapes.
    return RayClass.ESCAPED, max(inner)


def shadow_b_critical_schwarzschild(M: float) -> float:
    """``b_c = 3 sqrt(3) M``."""
    return 3.0 * math.sqrt(3.0) * M
