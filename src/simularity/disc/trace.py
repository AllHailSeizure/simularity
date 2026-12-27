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
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from simularity.bl.geodesic.critical import equatorial_photon_radius
from simularity.bl.geodesic.potentials import exterior_roots
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.geodesic.trace import default_handoff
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


def _miss(order: int, status: str = DISC_STATUS_MISS) -> DiscHit:
    return DiscHit(False, None, None, None, None, order, None, status)


def _unresolved_from_segment(sol, lam_max: float, order: int) -> DiscHit:
    if getattr(sol, "status", 0) < 0:
        return _miss(order, DISC_STATUS_SOLVER_FAILURE)
    lam_end = float(sol.t[-1]) if getattr(sol, "t", None) is not None and len(sol.t) else 0.0
    if lam_end >= float(lam_max) - 1e-12:
        return _miss(order, DISC_STATUS_AFFINE_LIMIT)
    return _miss(order, DISC_STATUS_STALL)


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
        handoff_r = default_handoff(r_o)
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


def _max_step(geometry: Geometry, state: np.ndarray) -> float:
    """Cap the DOP853 step near the photon shell and the outer horizon."""
    radius = kerr_radius_of(geometry, state)
    mass = geometry.M
    gap = abs(radius - geometry.outer_horizon())
    if gap < 0.2 * mass:
        return max(1.0e-4 * mass, 0.2 * gap)
    if radius < 6.0 * mass:
        return 0.04 * mass
    if radius < 20.0 * mass:
        return 0.1 * mass
    return min(0.4 * mass, 0.02 * radius)


def _chunk_span(geometry: Geometry, state: np.ndarray) -> float:
    """Affine window that lets ``max_step`` refresh as the radius changes."""
    radius = kerr_radius_of(geometry, state)
    mass = geometry.M
    gap = abs(radius - geometry.outer_horizon())
    if gap < 0.2 * mass:
        return max(0.02 * mass, 2.0 * gap)
    if radius < 8.0 * mass:
        return 1.0 * mass
    return 4.0 * mass


def _rhs_backward(geometry: Geometry):
    def rhs(_lam, state):
        dT, dx, dy, dz, dpT, dpx, dpy, dpz = hamiltonian_rhs(
            geometry,
            float(state[1]),
            float(state[2]),
            float(state[3]),
            float(state[4]),
            float(state[5]),
            float(state[6]),
            float(state[7]),
        )
        return -np.array([dT, dx, dy, dz, dpT, dpx, dpy, dpz])

    return rhs


def _z_event(_lam, state):
    return float(state[3])


_z_event.terminal = True
_z_event.direction = 0.0
_z_event.name = "equator"


def _radius_event(geometry: Geometry, radius: float, *, direction: float, name: str):
    def event(_lam, state):
        return kerr_radius_of(geometry, state) - radius

    event.direction = float(direction)
    event.terminal = True
    event.name = name
    return event


def _integrate_segment(
    geometry: Geometry,
    state: np.ndarray,
    lam: float,
    lam_max: float,
    events: list,
    rtol: float,
    atol: float,
):
    """Integrate until an event, refreshing the step cap as ``r`` changes."""
    current = np.array(state, dtype=float)
    time = float(lam)
    solution = solve_ivp(
        _rhs_backward(geometry),
        (time, time),
        current,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    while time < lam_max - 1e-15:
        chunk_end = min(float(lam_max), time + _chunk_span(geometry, current))
        solution = solve_ivp(
            _rhs_backward(geometry),
            (time, chunk_end),
            current,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            events=events,
            dense_output=True,
            max_step=_max_step(geometry, current),
        )
        if solution.status < 0:
            return solution
        if solution.t_events and any(len(times) for times in solution.t_events):
            return solution
        if solution.y.size == 0:
            return solution
        next_time = float(solution.t[-1])
        if next_time <= time + 1e-15:
            return solution
        current = np.array(solution.y[:, -1], dtype=float)
        time = next_time
    return solution


def _dense_equator_crossings(sol, lam0: float, lam1: float) -> list[tuple[float, np.ndarray]]:
    """Return extra ``z = 0`` roots that a single DOP853 step may have skipped."""
    if sol.sol is None or lam1 <= lam0:
        return []
    samples = np.linspace(lam0, lam1, _DENSE_SAMPLES)
    values = [sol.sol(float(t)) for t in samples]
    found: list[tuple[float, np.ndarray]] = []
    for left, right, z_left, z_right in zip(
        samples[:-1], samples[1:], (v[3] for v in values[:-1]), (v[3] for v in values[1:])
    ):
        if z_left == 0.0:
            found.append((float(left), np.array(sol.sol(float(left)), dtype=float)))
            continue
        if z_left * z_right < 0.0:
            def z_of(t, interpolant=sol.sol):
                return float(interpolant(t)[3])

            root = brentq(z_of, float(left), float(right))
            found.append((root, np.array(sol.sol(root), dtype=float)))
    return found


def _step_off_equator(geometry: Geometry, state: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Leave ``z = 0`` so the next equatorial event is a genuine later crossing."""
    future = hamiltonian_rhs(
        geometry,
        float(state[1]),
        float(state[2]),
        float(state[3]),
        float(state[4]),
        float(state[5]),
        float(state[6]),
        float(state[7]),
    )
    dz_backward = -future[3]
    step = _STEP_OFF * max(geometry.M, 1.0)
    if abs(dz_backward) < 1e-16:
        step = 1e-6 * max(geometry.M, 1.0)
    advanced = solve_ivp(
        _rhs_backward(geometry),
        (lam, lam + step),
        state,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=False,
        max_step=step,
    )
    if advanced.status < 0 or advanced.y.size == 0:
        nudged = np.array(state, dtype=float, copy=True)
        nudged[3] = math.copysign(_Z_ATOL * 10.0, dz_backward if dz_backward != 0.0 else 1.0)
        return nudged, lam + step
    return np.array(advanced.y[:, -1], dtype=float), float(advanced.t[-1])


def _on_disc(disc: ThinDisc, radius: float) -> bool:
    return disc.r_isco <= radius <= disc.r_out


def _edge_hit_radius(disc: ThinDisc, fired: str | None, radius: float) -> float | None:
    """Return the disc-edge radius when a terminal edge event is within roundoff."""
    if fired == "outer_edge" and math.isclose(radius, disc.r_out, rel_tol=0.0, abs_tol=_EDGE_ATOL):
        return disc.r_out
    if fired == "inner_edge" and math.isclose(radius, disc.r_isco, rel_tol=0.0, abs_tol=_EDGE_ATOL):
        return disc.r_isco
    return None


def _hit_from_state(
    observer: CartesianObserver,
    disc: ThinDisc,
    state: np.ndarray,
    order: int,
    p_obs: np.ndarray,
) -> DiscHit:
    geometry = observer.geometry
    x, y, z = float(state[1]), float(state[2]), float(state[3])
    p_cov = np.array(state[4:], dtype=float)
    radius = kerr_radius(x, y, z, geometry.a)
    bl = ks_to_bl(geometry, KSEvent(float(state[0]), x, y, z))
    u_disc = ks_disc_four_velocity(geometry, x, y)
    # k·u_obs is measured at the camera. The hit momentum cannot be contracted
    # with the observer 4-velocity, which lives at the camera event.
    k_u_obs = float(np.asarray(p_obs, dtype=float) @ observer.u)
    k_u_disc = float(p_cov @ u_disc)
    if k_u_disc == 0.0:
        raise RuntimeError("disc emission energy vanished")
    g = k_u_obs / k_u_disc
    e_em = -k_u_disc
    # Asymptotic Killing redshift g_inf = E / e_em with E = -p_T conserved
    # along the full Kerr geodesic; no finite-r_o observer factor is removed.
    g_inf = -float(p_cov[0]) / e_em
    mu_em = abs(float(p_cov[3])) / e_em
    mu_em = min(1.0, max(0.0, mu_em))
    return DiscHit(True, radius, bl.phi, g, mu_em, order, g_inf)


def _future_radial_velocity(geometry: Geometry, state: np.ndarray) -> float:
    ginv = inverse_metric(geometry, float(state[1]), float(state[2]), float(state[3]))
    velocity = ginv @ state[4:]
    x, y, z = float(state[1]), float(state[2]), float(state[3])
    radius = kerr_radius(x, y, z, geometry.a)
    if geometry.a == 0.0:
        dr = (x * velocity[1] + y * velocity[2] + z * velocity[3]) / radius
    else:
        tmp = x * x + y * y + z * z - geometry.a * geometry.a
        scale = math.hypot(tmp, 2.0 * geometry.a * z)
        drx = x * radius / scale
        dry = y * radius / scale
        drz = z * (scale + x * x + y * y + z * z + geometry.a * geometry.a) / (2.0 * radius * scale)
        dr = drx * velocity[1] + dry * velocity[2] + drz * velocity[3]
    return float(dr)


def _equatorial_radial_hit(
    observer: CartesianObserver,
    disc: ThinDisc,
    state0: np.ndarray,
    *,
    rtol: float,
    atol: float,
    lam_max: float,
    handoff_r: float | None,
) -> DiscHit:
    """Resolve an exact-equatorial ray by the first radial disc encounter."""
    geometry = observer.geometry
    radius0 = kerr_radius_of(geometry, state0)
    if _on_disc(disc, radius0):
        return _hit_from_state(observer, disc, state0, 0, state0[4:])

    r_inner = inner_stop_radius(disc)
    r_outer = outer_stop_radius(disc, radius0, handoff_r)
    # Backward radial motion: future dr/dλ > 0 means the camera photon is
    # outgoing, so the past ray moves inward.
    dr_future = _future_radial_velocity(geometry, state0)
    events = [
        _radius_event(geometry, r_inner, direction=-1.0, name="inner"),
        _radius_event(geometry, r_outer, direction=1.0, name="outer"),
    ]
    if radius0 <= geometry.outer_horizon():
        events.append(_radius_event(geometry, observer.interior_stop, direction=-1.0, name="interior"))
    if radius0 > disc.r_out:
        events.append(_radius_event(geometry, disc.r_out, direction=-1.0, name="outer_edge"))
    elif radius0 < disc.r_isco:
        events.append(_radius_event(geometry, disc.r_isco, direction=1.0, name="inner_edge"))

    sol = _integrate_segment(geometry, state0, 0.0, lam_max, events, rtol, atol)
    fired = bool(sol.t_events) and any(len(times) for times in sol.t_events)
    if sol.status < 0 or not fired:
        return _unresolved_from_segment(sol, lam_max, 0)

    fired = None
    state = np.array(sol.y[:, -1], dtype=float)
    for index, times in enumerate(sol.t_events):
        if len(times):
            fired = getattr(events[index], "name", None)
            state = np.array(sol.y_events[index][-1], dtype=float)
            break
    radius = kerr_radius_of(geometry, state)
    edge = _edge_hit_radius(disc, fired, radius)
    if edge is not None:
        # The terminal edge event is the hit. Root-finding roundoff can place
        # the reconstructed radius a few ulps outside the closed annulus.
        state = state.copy()
        state[3] = 0.0
        hit = _hit_from_state(observer, disc, state, 0, state0[4:])
        return DiscHit(True, edge, hit.phi, hit.g, hit.mu_em, hit.order, hit.g_inf)
    # A turning equatorial ray can reverse before the disc. Count that as a
    # miss; the opaque annulus was never entered.
    _ = dr_future
    return _miss(0)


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
    backend: str = BACKEND_PYTHON,
    nfev_max: int = 250000,
) -> DiscHit:
    """Trace one camera ray backward and return the first opaque disc hit.

    ``direction`` is a unit source direction in the camera triad. Alternatively
    a future-directed covariant momentum ``p_cov`` may be supplied. Captured
    and critical vacuum rays are integrated; they are not classified away.
    ``backend="python"`` is the SciPy reference. ``backend="cpp"`` uses the
    C++20 dense-output engine.
    """
    backend = require_backend(backend)
    if disc is None:
        raise ValueError("disc is required")
    camera = as_cartesian_observer(observer)
    _require_disc_observer(camera, disc)
    if backend == BACKEND_CPP:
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
    geometry = _require_disc_observer(camera, disc)
    if p_cov is None:
        if direction is None:
            raise ValueError("direction or p_cov is required")
        p_cov = camera.launch(direction).p_cov
    p_cov = np.asarray(p_cov, dtype=float)
    if p_cov.shape != (4,):
        raise ValueError("covariant momentum must have four components")

    state = pack_state(camera.event.T, camera.event.x, camera.event.y, camera.event.z, p_cov)
    interior = camera.r <= geometry.outer_horizon()
    if interior:
        inv = invariants_from_ks(geometry, camera.event.x, camera.event.y, camera.event.z, p_cov)
        if not crosses_future_horizon(geometry, inv):
            return _miss(0)
        # A near-horizon radial turn below the luminous annulus can never
        # meet the disc. Classify that miss before the ray swings back into
        # the past-horizon coordinate singularity. This is also valid for
        # negative Killing energy inside the ergosphere.
        turns = exterior_roots(geometry.M, geometry.a, inv.E, inv.L, inv.Q,
                               geometry.outer_horizon(), geometry.charge)
        if turns and turns[0] < disc.r_isco:
            return _miss(0)
    z0 = float(state[3])
    pz0 = float(state[7])
    if abs(z0) <= _Z_ATOL and abs(pz0) <= _PZ_ATOL:
        return _equatorial_radial_hit(
            camera,
            disc,
            state,
            rtol=rtol,
            atol=atol,
            lam_max=lam_max,
            handoff_r=handoff_r,
        )

    r_o = camera.r
    r_inner = inner_stop_radius(disc)
    r_outer = outer_stop_radius(disc, r_o, handoff_r)
    order = 0
    lam = 0.0
    ignore_launch_plane = abs(z0) <= _Z_ATOL

    if ignore_launch_plane:
        state, lam = _step_off_equator(geometry, state, lam)

    # An already-outward ray past the outer stop cannot meet the disc again.
    try:
        constants = constants_from_ks(
            geometry, float(state[1]), float(state[2]), float(state[3]), state[4:]
        )
        if constants.r >= r_outer and constants.p_r < 0.0:
            return _miss(order)
    except (ValueError, RuntimeError):
        pass

    for _ in range(_MAX_CROSSINGS):
        events = [
            _z_event,
            _radius_event(geometry, r_inner, direction=-1.0, name="inner"),
            _radius_event(geometry, r_outer, direction=1.0, name="outer"),
        ]
        if interior:
            events.append(_radius_event(geometry, camera.interior_stop, direction=-1.0, name="interior"))
        sol = _integrate_segment(geometry, state, lam, lam_max, events, rtol, atol)
        if sol.status < 0:
            return _miss(order, DISC_STATUS_SOLVER_FAILURE)

        lam_end = float(sol.t[-1]) if len(sol.t) else lam
        extra = _dense_equator_crossings(sol, float(sol.t[0]), lam_end)
        event_name = None
        event_state = np.array(sol.y[:, -1], dtype=float) if sol.y.size else state
        event_lam = lam_end
        if sol.t_events:
            for index, times in enumerate(sol.t_events):
                if len(times):
                    event_name = getattr(events[index], "name", f"event_{index}")
                    event_state = np.array(sol.y_events[index][-1], dtype=float)
                    event_lam = float(times[-1])
                    break

        # Prefer the earliest dense-output root if the terminal event skipped it.
        chosen_state = None
        chosen_lam = None
        if extra:
            first_lam, first_state = extra[0]
            if event_name != "equator" or first_lam < event_lam - 1e-14:
                chosen_state = first_state
                chosen_lam = first_lam
        if chosen_state is None and event_name == "equator":
            chosen_state = event_state
            chosen_lam = event_lam

        if chosen_state is not None:
            if chosen_lam <= _LAM_ATOL and ignore_launch_plane:
                state, lam = _step_off_equator(geometry, chosen_state, chosen_lam)
                ignore_launch_plane = False
                continue
            radius = kerr_radius_of(geometry, chosen_state)
            if _on_disc(disc, radius):
                hit_state = np.array(chosen_state, dtype=float, copy=True)
                hit_state[3] = 0.0
                return _hit_from_state(camera, disc, hit_state, order, p_cov)
            order += 1
            state, lam = _step_off_equator(geometry, chosen_state, chosen_lam)
            ignore_launch_plane = False
            continue

        if event_name in ("inner", "outer", "interior"):
            return _miss(order)
        if lam_end >= lam_max - 1e-12:
            return _miss(order, DISC_STATUS_AFFINE_LIMIT)
        # No event fired: the segment stalled. Stop rather than looping.
        if lam_end <= lam + 1e-15:
            return _miss(order, DISC_STATUS_STALL)
        state = event_state
        lam = lam_end

    return _miss(order, DISC_STATUS_CROSSING_LIMIT)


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
