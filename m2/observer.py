"""Frames have contravariant basis vectors as rows. Directions point to sources."""

from dataclasses import dataclass
from math import acos, cos, pi, sin, sqrt

import numpy as np

from m1.camera import PhotonLaunch, carter_from_state
from m1.metric import metric_at, outer_horizon


def boost(beta, *, _gamma=None):
    """Map local photon components from the moving frame into the ZAMO frame."""
    b = np.asarray(beta, dtype=float)
    if b.shape != (3,) or not b @ b < 1:
        raise ValueError("expected three subluminal velocity components")
    gamma = 1 / sqrt(1 - b @ b) if _gamma is None else _gamma
    matrix = np.eye(4)
    matrix[0, 0] = gamma
    matrix[0, 1:] = matrix[1:, 0] = gamma * b
    matrix[1:, 1:] += gamma**2 / (1 + gamma) * np.outer(b, b)
    return matrix


@dataclass(frozen=True)
class Event:
    M: float
    a: float
    r: float
    theta: float = pi / 2
    phi: float = 0.0


class Observer:
    def __init__(self, event, model="zamo", beta=None):
        self.event, self.model = event, model
        M, a, r, t = event.M, event.a, event.r, event.theta
        horizon = 0 if M == a == 0 else outer_horizon(M, a)
        if not r > horizon or not 0 < t < pi:
            raise ValueError("observer must be exterior and off the axis")
        g = metric_at(M, a, r, sin(t), cos(t))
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
            beta = (
                -sqrt(2 * M * r * (r * r + a * a) / (g.sigma * g.delta) * lapse**2),
                0,
                0,
            )
        elif model in ("prograde", "retrograde"):
            if not M or t != pi / 2:
                raise ValueError("circular orbit requires equatorial black hole event")
            sign = (1 if a >= 0 else -1) * (1 if model == "prograde" else -1)
            spin = sign * a / M
            photon = 2 * M * (1 + cos(2 / 3 * acos(-spin)))
            if r <= photon:
                raise ValueError("orbit must be outside the photon orbit")
            # Radial epicyclic frequency squared, including marginal stability.
            x = r / M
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
        pr, pt, L = self.scale * local[1:]
        E = self.lapse * local[0] + self.omega * L
        e = self.event
        Q, K = carter_from_state(e.a, E, L, pt, sin(e.theta), cos(e.theta))
        return PhotonLaunch(
            -E, pr, pt, L, E, L, Q, K, L / E if E else np.nan, Q / E**2 if E else np.nan
        )
