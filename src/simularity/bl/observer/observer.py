"""Frames have contravariant basis vectors as rows. Directions point to sources."""

from dataclasses import dataclass
from math import cos, pi, sin, sqrt

import numpy as np

from simularity.bl.geodesic.camera import PhotonLaunch, carter_from_state
from simularity.bl.geodesic.critical import equatorial_photon_radius
from simularity.bl.geodesic.metric import check_exterior, metric_at


def boost(beta, *, _gamma=None):
    """Map local photon components from the moving frame into the ZAMO frame."""
    b = np.asarray(beta, dtype=float)
    # A known infall gamma can resolve 1 - beta² even if beta rounds to 1.
    if b.shape != (3,) or not (b @ b < 1 or (_gamma is not None and b @ b == 1)):
        raise ValueError("expected three subluminal velocity components")
    gamma = 1 / sqrt(1 - b @ b) if _gamma is None else _gamma
    matrix = np.eye(4)
    matrix[0, 0] = gamma
    matrix[0, 1:] = matrix[1:, 0] = gamma * b
    matrix[1:, 1:] += gamma**2 / (1 + gamma) * np.outer(b, b)
    return matrix


@dataclass(frozen=True)
class Event:
    """Observer position and black-hole parameters in geometrized units."""

    M: float
    a: float
    r: float
    theta: float = pi / 2
    phi: float = 0.0
    charge: float = 0.0


class Observer:
    def __init__(self, event, model="zamo", beta=None):
        self.event, self.model = event, model
        M, a, r, t = event.M, event.a, event.r, event.theta
        check_exterior(M, a, r, event.charge)
        if not 0 < t < pi:
            raise ValueError("observer must be off the axis")
        q2 = event.charge**2
        g = metric_at(M, a, r, sin(t), cos(t), event.charge)
        self.metric = np.diag([g.g_tt, g.g_rr, g.g_thth, g.g_phph])
        self.metric[0, 3] = self.metric[3, 0] = g.g_tphi
        self.lapse = lapse = sqrt(-1 / g.gtt)
        self.omega = omega = -g.g_tphi / g.g_phph
        self.scale = scale = np.sqrt([g.g_rr, g.g_thth, g.g_phph])
        zamo = np.diag([1 / lapse, *(1 / scale)])
        zamo[0, 3] = omega / lapse
        self.stable = None
        if model != "boost" and beta is not None:
            raise ValueError("explicit beta requires model='boost'")
        if model == "zamo":
            beta = (0, 0, 0)
        elif model == "static":
            if g.g_tt >= 0:
                raise ValueError("static observer requires timelike time coordinate")
            beta = (0, 0, -omega * scale[2] / lapse)
        elif model == "infall":
            # E=1, L=0 implies gamma=1/lapse. Avoid cancellation at large r.
            speed2 = (2 * M * r - q2) * (r * r + a * a) / (g.sigma * g.delta) * lapse**2
            beta = (-sqrt(1 - lapse**2 if lapse < 0.5 else speed2), 0, 0)
        elif model in ("prograde", "retrograde"):
            if not M or t != pi / 2:
                raise ValueError("circular orbit requires equatorial black hole event")
            sign = (1 if a >= 0 else -1) * (1 if model == "prograde" else -1)
            spin = sign * a / M
            photon = equatorial_photon_radius(M, a, model == "prograde", event.charge)
            if r <= photon:
                raise ValueError("orbit must be outside the photon orbit")
            # Radial epicyclic frequency squared, including marginal stability.
            x = r / M
            if q2:
                # Neutral circular geodesic in Kerr–Newman. The sign of the
                # squared radial epicyclic frequency determines stability.
                z = q2 / M**2
                self.stable = (
                    x**3 - 6*x*x + (9*z - 3*spin**2)*x
                    + 4*z*(spin**2 - z) + 8*spin*(x - z)**1.5
                ) >= 0
                rate = sign * sqrt(M * r - q2)
                angular = rate / (r*r + a * rate)
            else:
                self.stable = x * x - 6 * x + 8 * spin * sqrt(x) - 3 * spin**2 >= 0
                angular = sign / (M * x**1.5 + sign * a)
            beta = (0, 0, (angular - omega) * scale[2] / lapse)
        elif model != "boost":
            raise ValueError("unknown observer model")
        # For infall, gamma is known exactly from the conserved energy.
        # Recovering it from 1-beta² loses precision close to the horizon.
        self.transform = boost(beta, _gamma=1 / lapse if model == "infall" else None)
        self.beta = np.array(beta, dtype=float)
        self.frame = self.transform @ zamo
        self.u = self.frame[0]

    def launch(self, direction):
        """Normalize the future photon to unit observed energy."""
        n = np.asarray(direction, dtype=float)
        if n.shape != (3,) or not abs(n @ n - 1) < 1e-12:
            raise ValueError("expected unit viewing direction")
        local = self.transform @ np.r_[1.0, -n]
        if self.model == "infall" and n[0] < 0:
            # 1 - speed = lapse²/(1 + speed) remains resolvable when the
            # time and radial terms of the boost cancel for inward views.
            gap = self.lapse**2 / (1 - self.beta[0])
            local[0] = ((1 + n[0]) - n[0] * gap) / self.lapse
            local[1] = (gap - (1 + n[0])) / self.lapse
        pr, pt, L = self.scale * local[1:]
        E = self.lapse * local[0] + self.omega * L
        e = self.event
        Q, K = carter_from_state(e.a, E, L, pt, sin(e.theta), cos(e.theta))
        return PhotonLaunch(
            -E, pr, pt, L, E, L, Q, K, L / E if E else np.nan, Q / E**2 if E else np.nan
        )
