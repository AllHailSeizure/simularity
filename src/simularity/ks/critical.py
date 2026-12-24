"""On-axis Kerr critical curve from the ``L = 0`` double root.

Every ray launched from an observer on the spin axis has ``L = 0``. The
shadow boundary is therefore the spherical photon orbit whose radial
potential satisfies ``R(r) = R'(r) = 0`` at that angular momentum. The
orbit fixes ``Q_crit``, and the static axial tetrad turns that constant
into one angular radius on the observer's screen. Infall and a nonzero
boost aberrate that circle, so the observer helper accepts only a static
or ZAMO camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq

from simularity.bl.geodesic.critical import spherical_photon_orbit
from simularity.bl.geodesic.metric import delta_at, outer_horizon


@dataclass(frozen=True)
class AxialCriticalCurve:
    """Circular shadow of an on-axis static observer."""

    M: float
    a: float
    charge: float
    r_o: float
    r_photon: float
    Q_crit: float
    K_crit: float
    eta: float
    alpha: float
    rho: float

    @property
    def alpha_deg(self) -> float:
        return math.degrees(self.alpha)


def _require_axial_observer(M: float, a: float, r_o: float, charge: float) -> None:
    if M == 0.0:
        raise ValueError("flat space has no critical curve")
    horizon = outer_horizon(M, a, charge)
    if r_o <= horizon:
        raise ValueError("observer must be exterior to the outer horizon")


def axial_photon_orbit(M: float, a: float, charge: float = 0.0) -> tuple[float, float, float]:
    """Return ``(r_photon, Q_crit/E², K_crit/E²)`` for the ``L = 0`` orbit.

    ``E`` here is the conserved Killing energy. At zero spin the orbit is
    the Schwarzschild or Reissner–Nordström photon sphere and ``Q = b_c²``.
    """
    if M == 0.0:
        raise ValueError("flat space has no photon orbit")
    if a == 0.0:
        radius, b_crit = spherical_photon_orbit(M, charge)
        return radius, b_crit * b_crit, b_crit * b_crit

    horizon = outer_horizon(M, a, charge)

    def residual(radius: float) -> float:
        # R = 0 and R' = 0 at L = 0 fix two expressions for K/E².
        delta = delta_at(M, a, radius, charge)
        sigma = radius * radius + a * a
        from_value = sigma * sigma / delta
        from_slope = 2.0 * radius * sigma / (radius - M)
        return from_slope - from_value

    # Solve in u = r / M so the bracket offsets stay proportional to the mass.
    def residual_u(u: float) -> float:
        return residual(u * M)

    lo = (horizon / M) * (1.0 + 1e-12)
    hi = 8.0
    if residual_u(lo) == 0.0:
        root_u = lo
    else:
        # The L = 0 orbit lies outside the horizon and inside a few M.
        if residual_u(lo) * residual_u(hi) > 0.0:
            raise RuntimeError("failed to bracket the L = 0 photon orbit")
        root_u = brentq(residual_u, lo, hi, xtol=1e-15)
    root = root_u * M
    delta = delta_at(M, a, root, charge)
    sigma = root * root + a * a
    kappa = sigma * sigma / delta
    eta = kappa - a * a
    return root, eta, kappa


def axial_shadow_angle(
    M: float, a: float, r_o: float, charge: float = 0.0
) -> AxialCriticalCurve:
    """Angular shadow radius of a static observer on the spin axis."""
    _require_axial_observer(M, a, r_o, charge)
    r_photon, eta, kappa = axial_photon_orbit(M, a, charge)
    if r_o <= r_photon:
        raise ValueError("the forward pinhole cannot contain the entire shadow here")
    sigma = r_o * r_o + a * a
    delta = delta_at(M, a, r_o, charge)
    # n_⊥² = (K/E²) Δ / Σ² for a static axial observer with local energy 1.
    sin_alpha_sq = kappa * delta / (sigma * sigma)
    if not 0.0 < sin_alpha_sq < 1.0:
        raise RuntimeError("axial shadow does not fit in the observer's sky")
    sin_alpha = math.sqrt(sin_alpha_sq)
    alpha = math.asin(sin_alpha)
    # Static axial observer: local energy 1, Killing energy sqrt(Δ/Σ).
    energy = math.sqrt(delta / sigma)
    return AxialCriticalCurve(
        M=M,
        a=a,
        charge=charge,
        r_o=r_o,
        r_photon=r_photon,
        Q_crit=eta * energy * energy,
        K_crit=kappa * energy * energy,
        eta=eta,
        alpha=alpha,
        rho=math.tan(alpha),
    )


def _require_static_axial_observer(observer) -> None:
    """The circular ``L = 0`` screen curve is the static or ZAMO result.

    Infall and a nonzero boost aberrate that circle: the shadow radius
    changes, and a transverse boost also moves its centre. Those cameras
    are rejected here rather than scored against the static boundary.
    A zero boost is the ZAMO frame and is accepted.
    """
    if not getattr(observer, "on_axis", False):
        raise ValueError("axial critical curve requires an observer on the spin axis")
    model = getattr(observer, "model", None)
    beta = getattr(observer, "beta", (0.0, 0.0, 0.0))
    speed2 = float(sum(float(component) ** 2 for component in beta))
    if model in ("static", "zamo") and speed2 == 0.0:
        return
    if model == "boost" and speed2 == 0.0:
        return
    raise ValueError(
        "axial critical curve requires a static or ZAMO observer; "
        "infall and nonzero boost aberrate the shadow"
    )


def axial_curve_for_observer(observer) -> AxialCriticalCurve:
    """Critical curve of a static or ZAMO observer seated on the spin axis."""
    _require_static_axial_observer(observer)
    geometry = observer.geometry
    return axial_shadow_angle(geometry.M, geometry.a, observer.r, geometry.charge)
