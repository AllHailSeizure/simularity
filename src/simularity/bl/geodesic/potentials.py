"""Carter radial potential and ray classification.

Classification uses the roots of ``R(r)`` and the sign of the radial momentum
in the backward tracing direction. It does not look at where an integration
stopped.

For every Boyer–Lindquist pinhole pixel the backward ray moves inward. An inward
ray with an exterior turning point scatters there and escapes; an inward ray
with no turning point between the observer and the outer horizon is captured.
``η < 0`` has no exterior root, so those inward pixels are captured.
"""

from __future__ import annotations

import math
from enum import Enum
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq

from simularity.bl.geodesic.metric import delta_at, horizon_discriminant, outer_horizon


class RayClass(Enum):
    CAPTURED = "captured"
    ESCAPED = "escaped"
    CRITICAL = "critical"
    UNRESOLVED = "unresolved"


def radial_coefficients(M: float, a: float, E: float, L: float, Q: float, charge: float = 0.0) -> np.ndarray:
    """Monic coefficients of ``R(r)/E²`` when ``E != 0``, else of ``R(r)``.

    ``R(r) = [E(r²+a²) - a L]² - Δ [Q + (L - a E)²]``
    ``= E² r⁴ + 0 r³ + c2 r² + c1 r + c0``.
    Electric charge enters only the constant term through Δ.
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
        c0 = -a2 * eta - charge * charge * kappa
        return np.array([1.0, 0.0, c2, c1, c0], dtype=float)
    # Zero Killing energy is possible inside the ergosphere.
    return np.array([0.0, 0.0, -K, 2.0 * M * K, (a * L) ** 2 - (a2 + charge * charge) * K], dtype=float)


def radial_offset(M, a, E, L):
    """Constant part of P = E (r−M)(r+M) + P(M), computed once per ray."""
    first = E * (M*M + a*a)
    offset = first - a*L
    if abs(offset) < 1e-5 * abs(first):
        # The small difference controls the turning point of a ray that
        # almost co-rotates with an extremal horizon.
        m, s, energy, angular = (Fraction(float(x)) for x in (M, a, E, L))
        return float(energy * (m*m + s*s) - s*angular)
    return offset


def radial_value(M: float, a: float, E: float, L: float, Q: float, r: float, charge: float = 0.0) -> float:
    """Dimensionful Carter potential ``R(r)``."""
    P = E * (r - M) * (r + M) + radial_offset(M, a, E, L)
    K = Q + (L - a * E) ** 2
    delta = delta_at(M, a, r, charge)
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


def exterior_roots(
    M: float, a: float, E: float, L: float, Q: float, r_plus: float | None, charge: float = 0.0,
) -> list[float]:
    """Simple real roots of ``R`` strictly outside the outer horizon, ascending."""
    if r_plus is not None and E > 0:
        _, roots = _black_hole_roots(M, a, E, L, Q, charge)
        return [r for r in roots if r > r_plus]
    coeffs = radial_coefficients(M, a, E, L, Q, charge)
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


def _black_hole_roots(M, a, E, L, Q, charge):
    """Return an exterior double root or the distinct simple turning points.

    With y = r − M and h² = M² − a² − charge², factor R/E² as
    (P − k sqrt(Δ))(P + k sqrt(Δ)). Outside the horizon the first factor
    is strictly convex and the second strictly increasing. Testing the
    minimum of the first factor preserves narrow forbidden intervals that
    get lost in the expanded quartic close to extremality.
    """
    disc = horizon_discriminant(M, a, charge)
    if disc == 0:
        return _extremal_roots(M, a, E, L, Q)
    h = math.sqrt(disc)
    xi = L / E
    k = math.sqrt(max(0.0, Q / E**2 + (xi - a)**2))
    c = radial_offset(M, a, E, L) / E

    def sqrt_delta(y):
        return math.sqrt((y - h) * (y + h))

    def factor(y, sign=-1):
        return math.fsum((y * (y + 2*M), c, sign * k * sqrt_delta(y)))

    def slope(y):
        # F'(y) multiplied by sqrt(Δ)/y, regular even at the horizon.
        return 2 * (M + y) * (sqrt_delta(y) / y) - k

    if k == 0:
        return None, []  # Principal null ray.
    # sqrt(Δ) >= y-h, so the derivative is positive at h+k.
    xtol = math.ulp(h)
    if h + k == h:
        return None, []
    minimum = brentq(slope, h, h + k, xtol=xtol)
    value = factor(minimum)
    # Scale by the uncertainty in P and k sqrt(Δ), before squaring.
    scale = (M + minimum)**2 + a*a + abs(a*xi) + k * sqrt_delta(minimum)
    if abs(value) <= CRITICAL_REL * scale:
        return M + minimum, []
    if value > 0:
        return None, []

    # A negative minimum proves there is an outer turn. The sign of P
    # at the horizon selects the factor for the other, inner turn.
    hi = minimum + k + math.sqrt(abs(c))
    outer = brentq(factor, minimum, hi, xtol=xtol)
    roots = [M + outer]
    at_horizon = factor(h)
    if at_horizon != 0:
        sign = -1 if at_horizon > 0 else 1
        # When P starts negative, P + k sqrt(Δ) can still be negative at
        # the minimum of the other factor. It is positive at the outer turn.
        end = minimum if sign < 0 else outer
        inner = brentq(factor, h, end, args=(sign,), xtol=xtol)
        if M + inner > M + h:
            roots.insert(0, M + inner)
    return None, roots


def _extremal_roots(M, a, E, L, Q):
    """Return the accessible double root and simple exterior turning radii.

    For a² + charge² = M², write x = r - M. R/E² factors into two quadratics
    x² + (2M ± sqrt(K)/E)x + M² + a² - a L/E. Solving in x avoids
    spurious splitting of the horizon root in the expanded quartic.
    """
    xi, eta = L / E, Q / E**2
    kappa = eta + (xi - a)**2
    if math.isclose(a*xi, M*M + a*a, rel_tol=CRITICAL_REL):
        # R/E² = x² [(x + 2M)² - kappa]. The endpoint is a
        # triple root. Above it an exterior turn blocks the horizon.
        if kappa <= 4*M*M*(1 + CRITICAL_REL):
            return M, []
        return None, [math.sqrt(kappa) - M]

    k = math.sqrt(max(0., kappa))
    c = M*M + a*a - a*xi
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
    charge: float = 0.0,
) -> tuple[RayClass, float | None]:
    """Classify from ``R`` and the sign of the future radial momentum.

    ``p_r > 0`` means the physical photon is moving outward, so the backward
    trace moves inward. ``p_r < 0`` traces outward. ``p_r == 0`` is a radial
    turning point and is treated as the start of the outward escape leg when
    the root is simple and exterior.

    Returns the class and the accessible turning radius (or ``None``).
    """
    if M == a == charge == 0.0:
        # Minkowski: every ray escapes. There is no horizon.
        return RayClass.ESCAPED, None
    outer_horizon(M, a, charge)  # Validate the black-hole parameters.
    if E <= 0:
        return RayClass.CAPTURED, None
    shell, roots = _black_hole_roots(M, a, E, L, Q, charge)
    if shell is not None:
        if (r_o - shell)*p_r > 0 or (math.isclose(r_o, shell, rel_tol=1e-13)
                                     and abs(p_r) <= 1e-13 * E):
            return RayClass.CRITICAL, shell
        # Moving away from the double root, ignore numerical root splitting.
        return (RayClass.ESCAPED if p_r < 0 else RayClass.CAPTURED), None
    tracing_inward = p_r > 0.0
    at_turning = p_r == 0.0 or abs(p_r) <= 1e-14 * max(1.0, abs(E))
    near = [r for r in roots if _root_indistinguishable(M, a, E, L, Q, r, r_o, charge)]
    outer = [r for r in roots if r > r_o and r not in near]
    inner = [r for r in roots if r < r_o and r not in near]
    if at_turning or near:
        # Tangential launch, or a simple root that floating-point rounding
        # cannot separate from r_o. Escape when that periapsis is connected
        # to infinity; a remaining outer root still captures the ray.
        if outer:
            return RayClass.CAPTURED, min(outer)
        return RayClass.ESCAPED, r_o
    if not tracing_inward:
        if not outer:
            return RayClass.ESCAPED, None
        return RayClass.CAPTURED, min(outer)
    if not inner or outer:
        return RayClass.CAPTURED, None
    # Inward ray scatters at the accessible outer simple root and escapes.
    return RayClass.ESCAPED, max(inner)


def _root_indistinguishable(
    M: float,
    a: float,
    E: float,
    L: float,
    Q: float,
    root: float,
    r_o: float,
    charge: float,
) -> bool:
    """True when a simple root cannot be separated from the launch radius.

    At a simple turning point the radial gap is quadratic in ``p_r``, so a
    root can round onto the far side of ``r_o`` while the momentum is still
    well above the tangential cutoff. The bound is a few dozen ulps of the
    local radius, widened by the residual of ``R`` at the launch.
    """
    scale = max(1.0, abs(r_o), abs(root))
    ulp = math.ulp(scale)
    gap = abs(root - r_o)
    if gap <= 64.0 * ulp:
        return True
    residual = abs(radial_value(M, a, E, L, Q, r_o, charge))
    slope = abs(radial_value(M, a, E, L, Q, r_o + 64.0 * ulp, charge) - radial_value(M, a, E, L, Q, r_o - 64.0 * ulp, charge))
    if slope > 0.0 and residual / slope <= 64.0 * ulp and gap <= 1.0e3 * ulp:
        return True
    return False


def shadow_b_critical_schwarzschild(M: float) -> float:
    """``b_c = 3 sqrt(3) M``."""
    return 3.0 * math.sqrt(3.0) * M
