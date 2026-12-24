"""Kerr–Newman photon shell and its image on the static observer's sky.

At zero charge the spherical-orbit constants reduce to Gralla & Lupsasca
eqs. 107–108. At zero spin the critical curve is a circle.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from simularity.bl.geodesic.camera import alpha_of, build_tetrad, launch_from_pinhole
from simularity.bl.geodesic.metric import horizon_discriminant, outer_horizon, sigma_delta
from simularity.bl.geodesic.potentials import RayClass, classify_radial, shadow_b_critical_schwarzschild


def _scaled_shell(M, a):
    """Use a radius offset measured in spin lengths for narrow shells."""
    return 0 < abs(a) < M / 16


def spherical_photon_orbit(M: float, charge: float = 0.0) -> tuple[float, float]:
    """Outer photon sphere radius and critical impact parameter at zero spin."""
    outer_horizon(M, 0, charge)
    if not charge:
        return 3.0 * M, shadow_b_critical_schwarzschild(M)
    r = (3 * M + math.sqrt(9 * M * M - 8 * charge * charge)) / 2
    return r, r / math.sqrt(1 - 2 * M / r + (charge / r)**2)


def equatorial_photon_radius(M: float, a: float, prograde: bool, charge: float = 0.0) -> float:
    """Radius of the outer equatorial light orbit. Prograde means a L > 0."""
    horizon = outer_horizon(M, a, charge)
    if not a:
        return spherical_photon_orbit(M, charge)[0]
    spin = abs(a) if prograde else -abs(a)
    if horizon_discriminant(M, a, charge) == 0:
        return max(M, 2 * (M - spin))
    if charge:
        # Δ - (sqrt(M r - charge²) - spin)² vanishes at the light orbit.
        # Bracket outside the horizon, excluding the inner roots.
        def radial(r):
            delta = (r - horizon) * (r + horizon - 2 * M)
            return delta - (math.sqrt(M * r - charge**2) - spin)**2

        return brentq(radial, horizon, 5 * M, xtol=1e-15 * M)
    a_star = a / M
    # Upper sign ∓ → arccos(-a_*): smaller r for a_*>0.
    smaller = 2.0 * M * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_star)))
    larger = 2.0 * M * (1.0 + math.cos((2.0 / 3.0) * math.acos(a_star)))
    if a >= 0.0:
        return smaller if prograde else larger
    return larger if prograde else smaller


def shell_constants(M: float, a: float, r_tilde: float, charge: float = 0.0) -> tuple[float, float]:
    """``(ξ, η)`` on the spherical photon orbit of radius ``r_tilde``."""
    if a == 0.0:
        raise ValueError("use the spherical photon orbit when a = 0")
    r = r_tilde
    disc = horizon_discriminant(M, a, charge)
    if disc == 0:
        # Cancel the common (r-M) factors before taking the horizon limit.
        return (M*M + a*a - (r - M)**2) / a, r**2 * (4 - ((2*M - r) / a)**2)
    if charge:
        # Solve R = R' = 0, with K/E² = 4 r² Δ / (r - M)².
        delta = (r - M)**2 - disc
        xi = (r*r + a*a - 2*r*delta / (r - M)) / a
        return xi, 4*r*r * delta / (r - M)**2 - (xi - a)**2
    xi = -(r * r * (r - 3.0 * M) + a * a * (r + M)) / (a * (r - M))
    eta = r**3 * (4.0 * a * a * M - r * (r - 3.0 * M) ** 2) / (a * a * (r - M) ** 2)
    return xi, eta


def theta_potential(a: float, theta: float, xi: float, eta: float) -> float:
    """``Θ_o / E² = η + a² cos²θ - ξ² cot²θ``."""
    sin_th = math.sin(theta)
    cos_th = math.cos(theta)
    if abs(sin_th) < 1e-14:
        # On the axis only ξ = 0 is admissible; the cot term is a limit.
        if abs(xi) > 1e-12:
            return -math.inf
        return eta + a * a * cos_th * cos_th
    cot = cos_th / sin_th
    return eta + a * a * cos_th * cos_th - xi * xi * cot * cot


def direction_cosines(
    M: float,
    a: float,
    r_o: float,
    theta_o: float,
    xi: float,
    eta: float,
    charge: float = 0.0,
) -> tuple[float, float, float]:
    """Return ``(n_r, n_θ², n_φ)`` for a critical ray through the observer.

    ``n_θ²`` may be negative when the constants are not visible at ``θ_o``.
    ``n_r`` is the positive square root when the photon is in the forward
    image (the milestone-1 field of view).
    """
    sin_th = math.sin(theta_o)
    cos_th = math.cos(theta_o)
    sigma, delta = sigma_delta(M, a, r_o, cos_th, charge)
    sigma_m = delta - (a * sin_th)**2
    n_phi = (xi * sigma_m + (2.0 * a * M * r_o - a * charge**2) * sin_th * sin_th) / (
        sigma * sin_th * math.sqrt(delta)
    )
    n_theta_sq = sigma_m * (eta + a * a * cos_th * cos_th - xi * xi * (cos_th / sin_th) ** 2) / (
        sigma * sigma
    )
    n_r_sq = 1.0 - n_theta_sq - n_phi * n_phi
    return n_r_sq, n_theta_sq, n_phi


def shell_point(M, a, parameter, charge):
    """Return (r, ξ, η) for a scalar or array of shell parameters.

    At low spin, use t = (r−r₀)/|a|, where r₀ is the outer RN photon
    radius. Factor r²−3Mr+2q² before cancelling |a| in ξ. This retains
    the full range of angles even when all radii round to the same float.
    """
    if not _scaled_shell(M, a):
        return parameter, *shell_constants(M, a, parameter, charge)
    width = math.sqrt(9*M*M - 8*charge*charge)
    shift = abs(a) * parameter
    r = (3*M + width)/2 + shift
    xi = -(math.copysign(1, a) * r * parameter * (width + shift) + a*(r + M)) / (r - M)
    delta = (r - M)**2 - horizon_discriminant(M, a, charge)
    eta = 4*r*r * delta / (r - M)**2 - (xi - a)**2
    return r, xi, eta


def shell_interval(M: float, a: float, theta: float, charge: float = 0.0) -> tuple[float, float]:
    """Bracket polar turning points around the zero-Lz spherical orbit.

    This also works near the axis where a uniform radial scan can miss the
    entire interval. The exact pole remains outside this coordinate chart.
    Use the returned parameters with shell_point to recover the radii.
    """
    if _scaled_shell(M, a):
        # For |a| < M/16 both equatorial light rings lie within 3|a|
        # of the RN photon sphere, strictly outside the horizon.
        lo, hi, tol = -3.0, 3.0, 1e-15
    else:
        lo, hi = (equatorial_photon_radius(M, a, pro, charge) for pro in (True, False))
        if not a:
            return lo, hi
        tol = 1e-15 * M

    def xi(t):
        return shell_point(M, a, t, charge)[1]

    def polar(t):
        _, x, q = shell_point(M, a, t, charge)
        return theta_potential(a, theta, x, q)

    middle = brentq(xi, lo, hi, xtol=tol)
    return tuple(
        brentq(polar, edge, middle, xtol=tol) if polar(edge) < 0 else edge
        for edge in (lo, hi)
    )


def _forward_interval(M, a, r_o, theta_o, charge):
    """A forward pinhole can only project orbits inside the camera radius."""
    build_tetrad(M, a, r_o, theta_o, charge)
    lo, hi = shell_interval(M, a, theta_o, charge)
    if r_o <= shell_point(M, a, hi, charge)[0]:
        raise ValueError("the forward pinhole cannot contain the entire shadow here")
    return lo, hi


@dataclass(frozen=True)
class CriticalCurve:
    """Star-shaped critical curve in pinhole ``(x, y)`` and observer angle."""

    psi: np.ndarray  # image polar angle, ascending in (-pi, pi]
    alpha: np.ndarray  # angle from the optical axis
    x: np.ndarray
    y: np.ndarray
    xi: np.ndarray
    eta: np.ndarray
    radius: np.ndarray
    # Rotating shell used for a continuous evaluation. None for a spherical
    # circle, whose angular radius does not depend on azimuth.
    shell: tuple | None = None

    def alpha_at(self, psi: float) -> float:
        """Observer-frame angular radius of the curve at image azimuth ``psi``.

        Kerr evaluations bisect the photon-shell radius. A uniform table in
        azimuth is too coarse near the prograde tip, where ``ψ`` swings by
        several hundredths of a radian across a tiny radial interval, and a
        linear interpolate there misses the ``10⁻⁷`` rad edge test.
        """
        angle = math.atan2(math.sin(psi), math.cos(psi))  # (-pi, pi]
        if self.shell is None:
            return float(np.interp(angle, self.psi, self.alpha, period=2.0 * math.pi))
        mass, spin, r_o, theta_o, r_min, r_max, charge = self.shell
        return _alpha_continuous(mass, spin, r_o, theta_o, r_min, r_max, angle, charge)

    def contains_pinhole(self, x: float, y: float) -> bool:
        """True when ``(x, y)`` lies inside the shadow."""
        alpha = alpha_of(x, y)
        psi = math.atan2(y, x)
        return alpha < self.alpha_at(psi)


def schwarzschild_curve(M: float, r_o: float, n: int = 720, charge: float = 0.0) -> CriticalCurve:
    """Static, spherical shadow for an observer outside the photon sphere."""
    radius, b = spherical_photon_orbit(M, charge)
    if r_o <= radius:
        raise ValueError("the forward pinhole cannot contain the entire shadow here")
    sin_alpha = b / r_o * math.sqrt(1.0 - 2.0 * M / r_o + (charge / r_o)**2)
    if sin_alpha >= 1.0:
        raise RuntimeError("shadow does not fit in the observer's sky")
    alpha = math.asin(sin_alpha)
    rho = math.tan(alpha)
    psi = np.linspace(-math.pi, math.pi, n, endpoint=False)
    x = rho * np.cos(psi)
    y = rho * np.sin(psi)
    # Equatorial impact parameters: ξ = ∓ b at the horizontal endpoints.
    # The full curve is ξ² + η = b_c². Store the circle's b via xi, eta at samples.
    # Photon-direction n_φ = -x/N, and for the horizontal right image edge x>0, ξ < 0.
    xi = -b * np.cos(psi)
    eta = b * b - xi * xi
    return CriticalCurve(
        psi=psi.copy(),
        alpha=np.full(n, alpha),
        x=x,
        y=y,
        xi=xi,
        eta=eta,
        radius=np.full(n, radius),
    )


def _project_shell(M: float, a: float, r_o: float, theta_o: float, t: float, sign: float, charge: float):
    """Image of one spherical photon orbit. ``sign`` selects ``±n_θ``."""
    r, xi, eta = shell_point(M, a, t, charge)
    n_r_sq, n_th_sq, n_phi = direction_cosines(M, a, r_o, theta_o, xi, eta, charge)
    if n_r_sq <= 0.0:
        raise RuntimeError("critical ray is not in the forward image")
    n_th = sign * math.sqrt(max(n_th_sq, 0.0))
    n_r = math.sqrt(n_r_sq)
    x = -n_phi / n_r
    y = n_th / n_r
    psi = math.atan2(y, x)
    alpha = math.atan2(math.hypot(x, y), 1.0)
    return psi, alpha, r, xi, eta


def _solve_shell(M, a, r_o, theta_o, r_min, r_max, angle, charge):
    """Return ``(alpha, radius, xi, eta)`` at image azimuth ``angle``.

    On each ``n_θ`` sign the image azimuth is monotonic between the two
    equatorial endpoints. Negative spin reverses which endpoint sits on the
    prograde side, so the search uses the measured slope rather than a
    fixed ordering.
    """
    sign = 1.0 if angle >= 0.0 else -1.0
    psi_lo = _project_shell(M, a, r_o, theta_o, r_min, sign, charge)[0]
    psi_hi = _project_shell(M, a, r_o, theta_o, r_max, sign, charge)[0]
    # At extremality the photon shell can end in a segment on the horizon
    # at fixed xi, hence fixed n_phi. Vary the polar momentum along it.
    if r_min == M and abs(angle - psi_hi) > abs(psi_lo - psi_hi):
        xi, eta = shell_constants(M, a, M, charge)
        _, _, az = direction_cosines(M, a, r_o, theta_o, xi, eta, charge)
        alpha = math.asin(min(1.0, abs(az / math.cos(angle))))
        g = build_tetrad(M, a, r_o, theta_o, charge)
        polar = math.sin(alpha) * math.sin(angle)
        eta = g.sigma * polar**2 / (-g.g_tt) - theta_potential(a, theta_o, xi, 0)
        return alpha, M, xi, eta
    increasing = psi_hi >= psi_lo
    lo, hi = r_min, r_max
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        psi_m = _project_shell(M, a, r_o, theta_o, mid, sign, charge)[0]
        go_right = psi_m < angle if increasing else psi_m > angle
        if go_right:
            lo = mid
        else:
            hi = mid
    _psi, alpha, radius, xi, eta = _project_shell(M, a, r_o, theta_o, (lo+hi)/2, sign, charge)
    return alpha, radius, xi, eta


def _alpha_continuous(M, a, r_o, theta_o, r_min, r_max, angle, charge) -> float:
    return _solve_shell(M, a, r_o, theta_o, r_min, r_max, angle, charge)[0]


@functools.lru_cache(maxsize=16)
def kerr_curve(M: float, a: float, r_o: float, theta_o: float, n_psi: int = 8192, charge: float = 0.0) -> CriticalCurve:
    """Critical curve tabulated uniformly in image azimuth.

    ``alpha_at`` does not use this table. The table is for the pixel mask,
    where a spacing of ``2π/8192`` keeps the linear-interpolation error near
    the prograde tip under ``10⁻⁸`` rad, well inside the closest pixel.
    """
    if not a:
        return schwarzschild_curve(M, r_o, n=n_psi, charge=charge)
    r_min, r_max = _forward_interval(M, a, r_o, theta_o, charge)
    psi = np.linspace(-math.pi, math.pi, n_psi, endpoint=False)
    alpha = np.empty(n_psi)
    x = np.empty(n_psi)
    y = np.empty(n_psi)
    xi = np.empty(n_psi)
    eta = np.empty(n_psi)
    radius = np.empty(n_psi)
    shell = (M, a, r_o, theta_o, r_min, r_max, charge)
    for i, angle in enumerate(psi):
        alpha[i], radius[i], xi[i], eta[i] = _solve_shell(
            M, a, r_o, theta_o, r_min, r_max, float(angle), charge,
        )
        rho = math.tan(float(alpha[i]))
        x[i] = rho * math.cos(float(angle))
        y[i] = rho * math.sin(float(angle))
    return CriticalCurve(
        psi=psi,
        alpha=alpha,
        x=x,
        y=y,
        xi=xi,
        eta=eta,
        radius=radius,
        shell=shell,
    )


def build_curve(M: float, a: float, r_o: float, theta_o: float, charge: float = 0.0) -> CriticalCurve | None:
    if M == a == charge == 0.0:
        return None
    if a == 0.0:
        return schwarzschild_curve(M, r_o, charge=charge)
    return kerr_curve(M, a, r_o, theta_o, charge=charge)


def horizontal_image_extents_deg(M: float, a: float, r_o: float, theta_o: float, charge: float = 0.0) -> tuple[float, float]:
    """``(image −x, image +x)`` in degrees, from the continuous shell bisection.

    Image azimuth ``π`` is the −x axis and azimuth ``0`` is the +x axis.
    A uniform table in azimuth is not used: near the prograde tip it moves
    the quoted edge by far more than the last stored digit.
    """
    if not a:
        alpha = schwarzschild_curve(M, r_o, charge=charge).alpha[0]
        return -math.degrees(alpha), math.degrees(alpha)
    r_min, r_max = _forward_interval(M, a, r_o, theta_o, charge)
    right = _alpha_continuous(M, a, r_o, theta_o, r_min, r_max, 0.0, charge)
    left = _alpha_continuous(M, a, r_o, theta_o, r_min, r_max, math.pi, charge)
    return -math.degrees(left), math.degrees(right)


def horizontal_extents_deg(curve: CriticalCurve) -> tuple[float, float]:
    """Image-axis horizontal angles in degrees, ``(min x side, max x side)``."""
    # Horizontal samples are those with y closest to 0 on each side.
    y = curve.y
    x = curve.x
    right = np.nonzero(x >= 0.0)[0]
    left = np.nonzero(x < 0.0)[0]
    i_right = right[np.argmin(np.abs(y[right]))]
    i_left = left[np.argmin(np.abs(y[left]))]
    # Signed image angle: atan2(x, 1) because y≈0 and α = atan(ρ), sign of x.
    ang_right = math.degrees(math.atan2(x[i_right], 1.0))
    ang_left = math.degrees(math.atan2(x[i_left], 1.0))
    return ang_left, ang_right


def photon_direction_extents_deg(curve: CriticalCurve) -> tuple[float, float]:
    """Photon-direction ``n_φ`` angles. Image ``+x`` runs the other way."""
    left, right = horizontal_extents_deg(curve)
    return -right, -left


def capture_mask_curve(curve: CriticalCurve, width: int, height: int, fov: float) -> np.ndarray:
    """Boolean mask, True where the pixel centre is inside the critical curve."""
    from simularity.bl.geodesic.camera import pinhole_xy

    mask = np.zeros((height, width), dtype=bool)
    half = math.tan(0.5 * fov)
    # Vectorised pinhole grid. Row j, column i.
    cols = np.arange(width)
    rows = np.arange(height)
    x = half * (2 * cols + 1 - width) / width
    y = half * (height - 2 * rows - 1) / width
    xx, yy = np.meshgrid(x, y, indexing="xy")
    alpha = np.arctan2(np.hypot(xx, yy), 1.0)
    psi = np.arctan2(yy, xx)
    edge = np.interp(psi, curve.psi, curve.alpha, period=2.0 * math.pi)
    mask = alpha < edge
    _ = pinhole_xy
    return mask


def capture_mask_potential(
    M: float,
    a: float,
    r_o: float,
    theta_o: float,
    fov: float,
    width: int,
    height: int,
    charge: float = 0.0,
) -> np.ndarray:
    """Boolean captured-mask from the radial potential at each pixel centre."""
    from simularity.bl.geodesic.camera import pinhole_xy

    mask = np.zeros((height, width), dtype=bool)
    for j in range(height):
        for i in range(width):
            x, y = pinhole_xy(i, j, width, height, fov)
            photon = launch_from_pinhole(M, a, r_o, theta_o, x, y, charge)
            kind, _turn = classify_radial(M, a, r_o, photon.p_r, photon.E, photon.L, photon.Q, charge)
            mask[j, i] = kind is RayClass.CAPTURED
    return mask
