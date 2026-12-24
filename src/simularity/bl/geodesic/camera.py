"""Static-observer tetrad and rectilinear camera.

Photon normalisation is ``-p · u_o = 1``. The integrated momentum is the
future-directed momentum of the physical photon; the renderer traces it
backwards in the affine parameter.

Image ``+x`` lies along ``+e_(φ)`` and image ``+y`` along ``-e_(θ)``. The
optical axis points along ``-e_(r)`` (toward the hole). With that convention
the future-directed spatial direction of the photon that arrives from pixel
``(x, y)`` is

    (e_(r) - x e_(φ) + y e_(θ)) / sqrt(1 + x^2 + y^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simularity.bl.geodesic.metric import check_exterior, metric_at, static_four_velocity_factor


@dataclass(frozen=True)
class Tetrad:
    """Contravariant coordinate components of the static orthonormal frame.

    Only the non-zero entries are stored. Orientation is ``e_(r)^r > 0``,
    ``e_(θ)^θ > 0``, ``e_(φ)^φ > 0``.
    """

    e_t_t: float
    e_r_r: float
    e_th_th: float
    e_ph_t: float
    e_ph_ph: float
    g_tt: float
    g_tphi: float
    g_rr: float
    g_thth: float
    g_phph: float
    sigma: float
    delta: float


@dataclass(frozen=True)
class PhotonLaunch:
    """Future-directed covariant momentum at the observer, with ``-p·u = 1``."""

    p_t: float
    p_r: float
    p_theta: float
    p_phi: float
    E: float
    L: float
    Q: float
    K: float
    xi: float
    eta: float

    @property
    def b_total(self) -> float:
        """``sqrt(ξ² + η)``. Negative ``η`` yields a complex value only if ``|η| > ξ²``;
        the caller uses the signed radicand and checks it explicitly.
        """
        return math.sqrt(self.xi * self.xi + self.eta)


def trig_from_theta(theta: float) -> tuple[float, float]:
    """Sine and cosine, measuring the colatitude from the nearer pole.

    In the south, ``χ = π - θ`` is the small angle, so ``sin θ = sin χ`` and
    ``cos θ = -cos χ`` keep full precision when ``θ`` is close to ``π``.
    """
    if theta <= math.pi / 2.0:
        chi = theta
        return math.sin(chi), math.cos(chi)
    chi = math.pi - theta
    return math.sin(chi), -math.cos(chi)


def build_tetrad(M: float, a: float, r: float, theta: float, charge: float = 0.0) -> Tetrad:
    check_exterior(M, a, r, charge)
    sin_th, cos_th = trig_from_theta(theta)
    g = metric_at(M, a, r, sin_th, cos_th, charge)
    ut = static_four_velocity_factor(g.g_tt)
    e_r_r = math.sqrt(g.delta / g.sigma)
    e_th_th = 1.0 / math.sqrt(g.sigma)
    e_ph_ph = math.sqrt(-g.g_tt) / (sin_th * math.sqrt(g.delta))
    # g(e_φ, ∂_t) = 0 ⇒ e^t = -g_tφ / g_tt * e^φ.
    e_ph_t = -g.g_tphi / g.g_tt * e_ph_ph
    if not (e_r_r > 0.0 and e_th_th > 0.0 and e_ph_ph > 0.0):
        raise RuntimeError("tetrad orientation is not positive")
    return Tetrad(
        e_t_t=ut,
        e_r_r=e_r_r,
        e_th_th=e_th_th,
        e_ph_t=e_ph_t,
        e_ph_ph=e_ph_ph,
        g_tt=g.g_tt,
        g_tphi=g.g_tphi,
        g_rr=g.g_rr,
        g_thth=g.g_thth,
        g_phph=g.g_phph,
        sigma=g.sigma,
        delta=g.delta,
    )


def pinhole_xy(i: int, j: int, width: int, height: int, fov: float) -> tuple[float, float]:
    """Pinhole coordinates of the centre of pixel ``(i, j)``.

    ``i`` is the column, ``j`` is the row from the top. ``fov`` is the full
    horizontal field of view in radians.
    """
    half = math.tan(0.5 * fov)
    x = half * (2 * i + 1 - width) / width
    y = half * (height - 2 * j - 1) / width
    return x, y


def direction_scale(x: float, y: float) -> tuple[float, float, float]:
    """Return ``(ρ, sin α, N)`` with the stable hypot/atan2 evaluation.

    ``α`` is the angle from the inward radial viewing axis,
    ``ρ = hypot(x, y)``, ``sin α = ρ / hypot(1, ρ)``, ``N = hypot(1, ρ)``.
    """
    rho = math.hypot(x, y)
    norm = math.hypot(1.0, rho)
    sin_alpha = rho / norm
    return rho, sin_alpha, norm


def alpha_of(x: float, y: float) -> float:
    """Angle from the optical axis, ``atan2(ρ, 1)``."""
    return math.atan2(math.hypot(x, y), 1.0)


def launch_from_pinhole(
    M: float, a: float, r: float, theta: float, x: float, y: float, charge: float = 0.0,
) -> PhotonLaunch:
    """Future-directed covariant momentum for a pinhole pixel."""
    frame = build_tetrad(M, a, r, theta, charge)
    return launch_from_direction(M, a, r, theta, frame, n_r=None, x=x, y=y)


def launch_from_local(
    M: float,
    a: float,
    r: float,
    theta: float,
    n_r: float,
    n_theta: float,
    n_phi: float,
    charge: float = 0.0,
) -> PhotonLaunch:
    """Future-directed momentum from signed spatial tetrad components.

    ``(n_r, n_θ, n_φ)`` is the unit spatial direction of the physical photon
    (not the viewing direction). A tangential launch uses ``n_r = 0``. The
    components must already be normalised to unit length.
    """
    frame = build_tetrad(M, a, r, theta, charge)
    return _covariant_launch(M, a, theta, frame, n_r, n_theta, n_phi)


def launch_from_direction(
    M: float,
    a: float,
    r: float,
    theta: float,
    frame: Tetrad,
    n_r: float | None,
    x: float = 0.0,
    y: float = 0.0,
) -> PhotonLaunch:
    _ = r
    if n_r is None:
        _, _, norm = direction_scale(x, y)
        n_r = 1.0 / norm
        n_theta = y / norm
        n_phi = -x / norm
    else:
        raise RuntimeError("use launch_from_local for explicit directions")
    return _covariant_launch(M, a, theta, frame, n_r, n_theta, n_phi)


def _covariant_launch(
    M: float,
    a: float,
    theta: float,
    frame: Tetrad,
    n_r: float,
    n_theta: float,
    n_phi: float,
) -> PhotonLaunch:
    # p = e_(t) + n_r e_(r) + n_θ e_(θ) + n_φ e_(φ), local energy 1.
    p_t_up = frame.e_t_t + n_phi * frame.e_ph_t
    p_r_up = n_r * frame.e_r_r
    p_th_up = n_theta * frame.e_th_th
    p_ph_up = n_phi * frame.e_ph_ph
    p_t = frame.g_tt * p_t_up + frame.g_tphi * p_ph_up
    p_r = frame.g_rr * p_r_up
    p_theta = frame.g_thth * p_th_up
    p_phi = frame.g_tphi * p_t_up + frame.g_phph * p_ph_up
    energy = -p_t
    if energy == 0.0:
        raise RuntimeError("photon energy vanished")
    sin_th, cos_th = trig_from_theta(theta)
    cot = cos_th / sin_th
    Q = p_theta * p_theta - (a * a) * energy * energy * cos_th * cos_th + (p_phi * p_phi) * cot * cot
    K = Q + (p_phi - a * energy) ** 2
    xi = p_phi / energy
    eta = Q / (energy * energy)
    _ = M
    return PhotonLaunch(
        p_t=p_t,
        p_r=p_r,
        p_theta=p_theta,
        p_phi=p_phi,
        E=energy,
        L=p_phi,
        Q=Q,
        K=K,
        xi=xi,
        eta=eta,
    )


def carter_from_state(
    a: float,
    E: float,
    L: float,
    p_theta: float,
    sin_theta: float,
    cos_theta: float,
) -> tuple[float, float]:
    """Return ``(Q, K)`` from the angular sum of squares.

    ``K = p_θ² + (L / sinθ - a E sinθ)²``, which stays finite for a physical
    state. ``Q = K - (L - a E)²``.
    """
    if sin_theta == 0.0:
        if L != 0.0:
            raise ValueError("nonzero L at the pole")
        sin_theta = 1e-300
    term = L / sin_theta - a * E * sin_theta
    K = p_theta * p_theta + term * term
    Q = K - (L - a * E) ** 2
    _ = cos_theta
    return Q, K


def null_contraction(frame_metric_up: tuple[float, float, float, float, float], p_t, p_r, p_theta, p_phi) -> float:
    """``g^{μν} p_μ p_ν`` from contravariant metric components ``(tt, tφ, rr, θθ, φφ)``."""
    gtt, gtphi, grr, gthth, gphph = frame_metric_up
    return (
        gtt * p_t * p_t
        + 2.0 * gtphi * p_t * p_phi
        + grr * p_r * p_r
        + gthth * p_theta * p_theta
        + gphph * p_phi * p_phi
    )


def schwarzschild_b(r_o: float, M: float, sin_alpha: float) -> float:
    """Total impact parameter of a static Schwarzschild observer."""
    if M == 0.0:
        return r_o * sin_alpha
    return r_o * sin_alpha / math.sqrt(1.0 - 2.0 * M / r_o)
