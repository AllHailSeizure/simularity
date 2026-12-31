"""Equatorial disc hits from Cartesian Kerr–Schild camera rays.

Every launch is integrated, including rays that vacuum classification would
mark captured or critical. Vacuum-captured rays that cross ``z = 0`` on the
disc before ``r₊`` are the brightest inner-disc pixels.

``z = 0`` crossings are SciPy events. The first opaque hit with
``r ∈ [r_ISCO, r_out]`` terminates the ray. A miss increments ``order`` and
the integration continues, so lensed underside and photon-ring hits remain
available. The observer's own equatorial plane is not a hit: a ``λ = 0``
root is ignored, and exact-equatorial rays are resolved by a radial hit.

The inner stop sits just outside ``r₊`` and strictly below the innermost
photon orbit, hence below every escaping ray's radial turning point. A ray
that falls through the central gap therefore never reaches the past-horizon
``1/Δ`` singularity of the ingoing Kerr–Schild chart, while a scattered ray
that turns inside the plunging gap can still return to the disc. The outer
stop sits past ``max(r_handoff, r_out)`` on the final outward leg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from simularity.bl.geodesic.critical import equatorial_photon_radius
from simularity.bl.geodesic.potentials import exterior_roots
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.observer.observer import Observer
from simularity.ks.camera import CartesianObserver
from simularity.ks.charts import KSEvent, ks_to_bl
from simularity.ks.geometry import Geometry, inverse_metric, kerr_radius
from simularity.ks.integrator import hamiltonian_rhs, kerr_radius_of, pack_state
from simularity.ks.trace import constants_from_ks, crosses_future_horizon, invariants_from_ks
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON, native_module, native_observer, require_backend
from simularity.disc.disc import ThinDisc, ks_disc_four_velocity, require_uncharged_kerr

_Z_ATOL = 1e-12
_LAM_ATOL = 1e-12
_PZ_ATOL = 1e-12
_EDGE_ATOL = 1e-9
_DENSE_SAMPLES = 12
_MAX_CROSSINGS = 64
_STEP_OFF = 1e-8


@dataclass(frozen=True)
class DiscHit:
    """Per-pixel physical disc record with no display or colour fields.

    ``order`` counts equatorial crossings before the hit: ``0`` is the
    direct image, ``1`` the first lensed underside, and ``2+`` higher-order
    photon-ring images. A miss leaves ``r``, ``phi``, ``g`` and ``mu_em``
    unset.

    ``g_inf`` is the exact asymptotic Killing redshift ``E / (-k·u_em)``
    from the photon's conserved Killing energy ``E = -p_T``. Unlike ``g``
    it carries no finite-``r_o`` observer factor. It defaults to ``None``
    only so pre-M6 positional constructions keep working; both backends
    always set it on a hit.

    ``status`` distinguishes a confirmed physical miss from an unresolved
    integration. ``hit`` stays the boolean physical-hit flag: unresolved
    rays keep ``hit=False`` and a status other than ``miss``.
    """

    hit: bool
    r: float | None
    phi: float | None
    g: float | None
    mu_em: float | None
    order: int
    g_inf: float | None = None
    status: str = "miss"

    def __post_init__(self) -> None:
        if self.hit and self.status == "miss":
            object.__setattr__(self, "status", "hit")


DISC_STATUS_HIT = "hit"
DISC_STATUS_MISS = "miss"
DISC_STATUS_SOLVER_FAILURE = "solver_failure"
DISC_STATUS_AFFINE_LIMIT = "affine_limit"
DISC_STATUS_STALL = "stall"
DISC_STATUS_CROSSING_LIMIT = "crossing_limit"
UNRESOLVED_DISC_STATUSES = frozenset(
    {
        DISC_STATUS_SOLVER_FAILURE,
        DISC_STATUS_AFFINE_LIMIT,
        DISC_STATUS_STALL,
        DISC_STATUS_CROSSING_LIMIT,
    }
)


def as_cartesian_observer(observer) -> CartesianObserver:
    """Accept a Cartesian camera or an off-axis Boyer–Lindquist observer."""
    if isinstance(observer, CartesianObserver):
        return observer
    if isinstance(observer, Observer):
        beta = observer.beta if observer.model == "boost" else None
        return CartesianObserver.from_bl(observer.event, observer.model, beta)
    raise TypeError("observer must be a CartesianObserver or simularity.bl.observer.observer.Observer")


def inner_stop_radius(disc: ThinDisc) -> float:
    """Pre-horizon stop below every escaping turning point and outside ``r₊``.

    Escaping rays turn outside the photon shell. The stop therefore lies
    strictly below the innermost equatorial photon orbit and strictly outside
    the outer horizon, so a plunging miss cannot reach the past-horizon
    singularity and a scattered ray can still return from inside the gap.
    """
    geometry = disc.geometry()
    r_plus = geometry.outer_horizon()
    r_photon = min(
        equatorial_photon_radius(disc.M, disc.a, True),
        equatorial_photon_radius(disc.M, disc.a, False),
    )
    photon_gap = r_photon - r_plus
    if photon_gap <= 0.0 or disc.r_isco <= r_plus:
        raise ValueError("photon orbit and ISCO must lie outside the outer horizon")
    horizon_gap = min(0.05 * disc.M, 0.25 * photon_gap)
    stop = r_plus + horizon_gap
    if not r_plus < stop < r_photon:
        raise RuntimeError("inner stop must lie between the horizon and the photon orbit")
    return stop


def outer_stop_radius(disc: ThinDisc, r_o: float, handoff_r: float | None = None) -> float:
    """Radius past ``max(r_handoff, r_out)`` on the final outward leg."""
    if handoff_r is None:
        handoff_r = max(4.0 * r_o, 200.0)
    return max(float(handoff_r), disc.r_out) + disc.M


def _require_disc_observer(observer: CartesianObserver, disc: ThinDisc) -> Geometry:
    geometry = observer.geometry
    require_uncharged_kerr(geometry.charge)
    require_uncharged_kerr(disc.charge)
    if geometry.flat:
        raise ValueError("thin disc requires a black hole")
    if geometry.M != disc.M or geometry.a != disc.a:
        raise ValueError("observer and disc must share mass and spin")
    return geometry


def trace_disc_hit(
    observer,
    direction=None,
    disc: ThinDisc | None = None,
    *,
    p_cov=None,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    handoff_r: float | None = None,
    lam_max: float = 1.0e6,
    backend: str = BACKEND_CPP,
    nfev_max: int = 250000,
) -> DiscHit:
    """Trace one camera ray backward and return the first opaque disc hit.

    ``direction`` is a unit source direction in the camera triad. Alternatively
    a future-directed covariant momentum ``p_cov`` may be supplied. Captured
    and critical vacuum rays are integrated; they are not classified away.
    ``backend="cpp"`` uses the bundled GRITE C++20 dense-output engine.
    Independent SciPy reference verification lives in GRITE.
    """
    backend = require_backend(backend)
    if disc is None:
        raise ValueError("disc is required")
    camera = as_cartesian_observer(observer)
    _require_disc_observer(camera, disc)
    return _trace_disc_hit_cpp(
        camera,
        disc,
        direction=direction,
        p_cov=p_cov,
        rtol=rtol,
        atol=atol,
        handoff_r=handoff_r,
        lam_max=lam_max,
        nfev_max=nfev_max,
    )


def _disc_hit_from_payload(payload: dict) -> DiscHit:
    hit = bool(payload["hit"])
    status = str(payload.get("status") or (DISC_STATUS_HIT if hit else DISC_STATUS_MISS))
    if not hit:
        return DiscHit(False, None, None, None, None, int(payload["order"]), None, status)
    g_inf = payload.get("g_inf")
    return DiscHit(
        True,
        float(payload["r"]),
        float(payload["phi"]),
        float(payload["g"]),
        float(payload["mu_em"]),
        int(payload["order"]),
        None if g_inf is None else float(g_inf),
        status,
    )


def _trace_disc_hit_cpp(
    camera: CartesianObserver,
    disc: ThinDisc,
    *,
    direction=None,
    p_cov=None,
    rtol: float,
    atol: float,
    handoff_r: float | None,
    lam_max: float,
    nfev_max: int = 250000,
) -> DiscHit:
    native = native_module()
    observer = native_observer(camera)
    if p_cov is None:
        if direction is None:
            raise ValueError("direction or p_cov is required")
        payload = native.trace_disc_observer(
            observer,
            direction,
            disc.M,
            disc.a_star,
            disc.r_out,
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            lam_max=lam_max,
            nfev_max=nfev_max,
        )
    else:
        payload = native.trace_disc_hit(
            observer,
            np.asarray(p_cov, dtype=float),
            disc.M,
            disc.a_star,
            disc.r_out,
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            lam_max=lam_max,
            nfev_max=nfev_max,
        )
    return _disc_hit_from_payload(payload)


def trace_observer_hit(observer, direction, disc: ThinDisc, **kwargs) -> DiscHit:
    """Trace one local camera direction onto the thin disc."""
    return trace_disc_hit(observer, direction, disc, **kwargs)
