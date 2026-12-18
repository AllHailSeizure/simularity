"""Photon shell and its image on the static observer's sky.

The spherical-orbit constants are Gralla & Lupsasca eqs. 107–108. They are
mapped into the static tetrad at finite ``r_o`` by the plan's direction
cosines. Schwarzschild is the separate circle ``b = 3 sqrt(3) M``.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from m1.camera import alpha_of, build_tetrad, launch_from_pinhole
from m1.metric import sigma_delta
from m1.potentials import RayClass, classify_radial, shadow_b_critical_schwarzschild


def equatorial_photon_radius(M: float, a: float, prograde: bool) -> float:
    """``r = 2M [1 + cos(2/3 arccos(∓ a/M))]``.

    The upper sign of ``∓`` (that is, ``arccos(-a/M)``) is the prograde root
    when ``a > 0``. ``prograde`` selects the orbit with ``a L > 0`` after the
    shell formula is evaluated; for ``a < 0`` that is the larger coordinate
    radius. This helper returns the smaller radius when ``prograde`` has the
    same sign as ``a``, matching the closed form's upper sign for ``a > 0``.
    """
    if M == 0.0:
        raise ValueError("no photon orbit in flat spacetime")
    a_star = a / M
    # Upper sign ∓ → arccos(-a_*): smaller r for a_*>0.
    smaller = 2.0 * M * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_star)))
    larger = 2.0 * M * (1.0 + math.cos((2.0 / 3.0) * math.acos(a_star)))
    if a >= 0.0:
        return smaller if prograde else larger
    return larger if prograde else smaller


def shell_constants(M: float, a: float, r_tilde: float) -> tuple[float, float]:
    """``(ξ, η)`` on the spherical photon orbit of radius ``r_tilde``."""
    if a == 0.0:
        raise ValueError("use the Schwarzschild circle when a = 0")
    r = r_tilde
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
) -> tuple[float, float, float]:
    """Return ``(n_r, n_θ², n_φ)`` for a critical ray through the observer.

    ``n_θ²`` may be negative when the constants are not visible at ``θ_o``.
    ``n_r`` is the positive square root when the photon is in the forward
    image (the milestone-1 field of view).
    """
    sin_th = math.sin(theta_o)
    cos_th = math.cos(theta_o)
    sigma, delta = sigma_delta(M, a, r_o, cos_th)
    sigma_m = sigma - 2.0 * M * r_o
    n_phi = (xi * sigma_m + 2.0 * a * M * r_o * sin_th * sin_th) / (
        sigma * sin_th * math.sqrt(delta)
    )
    n_theta_sq = sigma_m * (eta + a * a * cos_th * cos_th - xi * xi * (cos_th / sin_th) ** 2) / (
        sigma * sigma
    )
    n_r_sq = 1.0 - n_theta_sq - n_phi * n_phi
    return n_r_sq, n_theta_sq, n_phi


def _admissible_radius_range(M: float, a: float, theta_o: float) -> tuple[float, float]:
    """Root-solve ``Θ_o(r̃) = 0`` inside the equatorial photon-orbit interval."""
    r_lo = min(
        equatorial_photon_radius(M, a, prograde=True),
        equatorial_photon_radius(M, a, prograde=False),
    )
    r_hi = max(
        equatorial_photon_radius(M, a, prograde=True),
        equatorial_photon_radius(M, a, prograde=False),
    )
    # Sample and find sign changes of Θ_o. Endpoints of the equatorial
    # interval have η = 0; off the equator Θ_o is negative there when cot ≠ 0.
    n = 4000
    radii = np.linspace(r_lo, r_hi, n)
    values = np.empty(n)
    for i, r in enumerate(radii):
        xi, eta = shell_constants(M, a, float(r))
        values[i] = theta_potential(a, theta_o, xi, eta)
    positive = np.nonzero(values >= 0.0)[0]
    if positive.size == 0:
        raise RuntimeError("no admissible photon shell for this observer")
    i0 = int(positive[0])
    i1 = int(positive[-1])

    def refine(i_left: int, i_right: int) -> float:
        lo, hi = float(radii[i_left]), float(radii[i_right])
        flo = float(values[i_left])
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            xi, eta = shell_constants(M, a, mid)
            fm = theta_potential(a, theta_o, xi, eta)
            if flo * fm <= 0.0:
                hi = mid
            else:
                lo = mid
                flo = fm
        return 0.5 * (lo + hi)

    r_min = float(radii[i0]) if i0 == 0 or values[i0] == 0.0 else refine(i0 - 1, i0)
    r_max = float(radii[i1]) if i1 == n - 1 or values[i1] == 0.0 else refine(i1, i1 + 1)
    return r_min, r_max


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
    # Kerr shell used for a continuous evaluation. None for the Schwarzschild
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
        mass, spin, r_o, theta_o, r_min, r_max = self.shell
        return _alpha_continuous(mass, spin, r_o, theta_o, r_min, r_max, angle)

    def contains_pinhole(self, x: float, y: float) -> bool:
        """True when ``(x, y)`` lies inside the shadow."""
        alpha = alpha_of(x, y)
        psi = math.atan2(y, x)
        return alpha < self.alpha_at(psi)


def schwarzschild_curve(M: float, r_o: float, n: int = 720) -> CriticalCurve:
    sin_alpha = shadow_b_critical_schwarzschild(M) / r_o * math.sqrt(1.0 - 2.0 * M / r_o)
    if sin_alpha >= 1.0:
        raise RuntimeError("shadow does not fit in the observer's sky")
    alpha = math.asin(sin_alpha)
    rho = math.tan(alpha)
    psi = np.linspace(-math.pi, math.pi, n, endpoint=False)
    x = rho * np.cos(psi)
    y = rho * np.sin(psi)
    # Equatorial impact parameters: ξ = ∓ b at the horizontal endpoints.
    # The full curve is ξ² + η = b_c². Store the circle's b via xi, eta at samples.
    b = shadow_b_critical_schwarzschild(M)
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
        radius=np.full(n, 3.0 * M),
    )


def _project_shell(M: float, a: float, r_o: float, theta_o: float, r: float, sign: float):
    """Image of one spherical photon orbit. ``sign`` selects ``±n_θ``."""
    xi, eta = shell_constants(M, a, r)
    n_r_sq, n_th_sq, n_phi = direction_cosines(M, a, r_o, theta_o, xi, eta)
    if n_r_sq <= 0.0:
        raise RuntimeError("critical ray is not in the forward image")
    n_th = sign * math.sqrt(max(n_th_sq, 0.0))
    n_r = math.sqrt(n_r_sq)
    x = -n_phi / n_r
    y = n_th / n_r
    psi = math.atan2(y, x)
    alpha = math.atan2(math.hypot(x, y), 1.0)
    return psi, alpha, x, y, xi, eta


def _solve_shell(M, a, r_o, theta_o, r_min, r_max, angle):
    """Return ``(alpha, radius, xi, eta)`` at image azimuth ``angle``.

    On each ``n_θ`` sign the image azimuth is monotonic between the two
    equatorial endpoints. Negative spin reverses which endpoint sits on the
    prograde side, so the search uses the measured slope rather than a
    fixed ordering.
    """
    sign = 1.0 if angle >= 0.0 else -1.0
    psi_lo = _project_shell(M, a, r_o, theta_o, r_min, sign)[0]
    psi_hi = _project_shell(M, a, r_o, theta_o, r_max, sign)[0]
    increasing = psi_hi >= psi_lo
    lo, hi = r_min, r_max
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        psi_m = _project_shell(M, a, r_o, theta_o, mid, sign)[0]
        go_right = psi_m < angle if increasing else psi_m > angle
        if go_right:
            lo = mid
        else:
            hi = mid
    radius = 0.5 * (lo + hi)
    _psi, alpha, _x, _y, xi, eta = _project_shell(M, a, r_o, theta_o, radius, sign)
    return alpha, radius, xi, eta


def _alpha_continuous(M, a, r_o, theta_o, r_min, r_max, angle) -> float:
    return _solve_shell(M, a, r_o, theta_o, r_min, r_max, angle)[0]


@functools.lru_cache(maxsize=16)
def kerr_curve(M: float, a: float, r_o: float, theta_o: float, n_psi: int = 8192) -> CriticalCurve:
    """Critical curve tabulated uniformly in image azimuth.

    ``alpha_at`` does not use this table. The table is for the pixel mask,
    where a spacing of ``2π/8192`` keeps the linear-interpolation error near
    the prograde tip under ``10⁻⁸`` rad, well inside the closest pixel.
    """
    r_min, r_max = _admissible_radius_range(M, a, theta_o)
    psi = np.linspace(-math.pi, math.pi, n_psi, endpoint=False)
    alpha = np.empty(n_psi)
    x = np.empty(n_psi)
    y = np.empty(n_psi)
    xi = np.empty(n_psi)
    eta = np.empty(n_psi)
    radius = np.empty(n_psi)
    shell = (M, a, r_o, theta_o, r_min, r_max)
    for i, angle in enumerate(psi):
        alpha[i], radius[i], xi[i], eta[i] = _solve_shell(
            M, a, r_o, theta_o, r_min, r_max, float(angle),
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


def build_curve(M: float, a: float, r_o: float, theta_o: float) -> CriticalCurve | None:
    if M == 0.0 and a == 0.0:
        return None
    if a == 0.0:
        return schwarzschild_curve(M, r_o)
    return kerr_curve(M, a, r_o, theta_o)


def horizontal_image_extents_deg(M: float, a: float, r_o: float, theta_o: float) -> tuple[float, float]:
    """``(image −x, image +x)`` in degrees, from the continuous shell bisection.

    Image azimuth ``π`` is the −x axis and azimuth ``0`` is the +x axis.
    A uniform table in azimuth is not used: near the prograde tip it moves
    the quoted edge by far more than the last stored digit.
    """
    if a == 0.0:
        sin_alpha = shadow_b_critical_schwarzschild(M) / r_o * math.sqrt(1.0 - 2.0 * M / r_o)
        alpha = math.asin(sin_alpha)
        return -math.degrees(alpha), math.degrees(alpha)
    r_min, r_max = _admissible_radius_range(M, a, theta_o)
    right = _alpha_continuous(M, a, r_o, theta_o, r_min, r_max, 0.0)
    left = _alpha_continuous(M, a, r_o, theta_o, r_min, r_max, math.pi)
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
    from m1.camera import pinhole_xy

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
) -> np.ndarray:
    """Boolean captured-mask from the radial potential at each pixel centre."""
    from m1.camera import pinhole_xy

    mask = np.zeros((height, width), dtype=bool)
    frame = build_tetrad(M, a, r_o, theta_o)
    for j in range(height):
        for i in range(width):
            x, y = pinhole_xy(i, j, width, height, fov)
            photon = launch_from_pinhole(M, a, r_o, theta_o, x, y)
            # Reuse the tetrad indirectly: launch_from_pinhole rebuilds it.
            # Acceptable for tests; the render path caches the frame.
            kind, _turn = classify_radial(M, a, r_o, photon.p_r, photon.E, photon.L, photon.Q)
            mask[j, i] = kind is RayClass.CAPTURED
    _ = frame
    return mask
