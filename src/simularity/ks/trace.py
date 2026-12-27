"""Trace Cartesian camera rays and classify them from the radial potential.

Classification uses the coordinate-invariant constants ``(E, L, Q)`` and
the Boyer–Lindquist radial momentum of the future-directed photon, matching
:func:`simularity.bl.geodesic.potentials.classify_radial`. Capture is decided before any
integration. Ingoing Kerr–Schild is regular across the future horizon
``H⁺`` and singular on the past horizon ``H⁻``, where a backward-traced
captured ray has ``p_r ~ 1/Δ`` and ``T → -∞``. Exterior captured camera rays are therefore not integrated across ``r₊``.
They are integrated only when a pre-horizon constraint sample is requested,
and then stop safely outside ``r₊``. For pure-KS cameras inside H⁺, the
regular inward future branch can instead trace backward out through H⁺.
Its invariants use no BL horizon denominator, and nonconnecting rays are
masked rather than pushed through the coordinate-singular past endpoint.

Escaped rays are integrated backward to ``handoff_r`` on the final outward
leg and continued with the regular ``u = 1/r`` tail of :mod:`simularity.bl.geodesic.tail`.
The handoff applies the chart twist ``Δφ(r)`` from :mod:`simularity.ks.charts`, so
the returned sky direction is the Boyer–Lindquist / asymptotic frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.camera import carter_from_state
from simularity.bl.geodesic.potentials import RayClass, classify_radial, radial_offset
from simularity.bl.geodesic.settings import H_TOL, K_ABS_TOL, K_REL_TOL, K_SWITCH, VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.geodesic.tail import extend_to_infinity
from simularity.bl.geodesic.trace import default_handoff
from simularity.bl.observer.observer import Observer
from simularity.ks.camera import CartesianObserver, direction_in_unrolled_frame
from simularity.ks.geometry import (
    Geometry,
    axial_angular_momentum,
    delta_phi,
    inverse_metric,
    kerr_radius,
    killing_energy,
)
from simularity.ks.integrator import (
    CartesianDiagnostics,
    integrate_hamiltonian,
    kerr_radius_of,
    pack_state,
    radius_event,
)

CHART_KERR_SCHILD = "kerr-schild"
CHART_BOYER_LINDQUIST = "boyer-lindquist"
CHARTS = (CHART_KERR_SCHILD, CHART_BOYER_LINDQUIST)
POLE_SIN_HANDOFF = 1e-4
AXIS_LEAVE = 1e-8
HANDOFF_RADIUS_ATOL = 1e-9


@dataclass
class CartesianConstants:
    """Invariant photon constants and Boyer–Lindquist momenta at one KS event."""

    r: float
    theta: float
    phi: float | None
    E: float
    L: float
    Q: float
    K: float
    p_r: float
    p_theta: float
    on_axis: bool


@dataclass(frozen=True)
class KSInvariants:
    """Regular local invariants in ingoing KS, including at either horizon."""

    r: float
    theta: float
    psi: float | None
    E: float
    L: float
    Q: float
    K: float
    dr_future: float
    dr_scale: float
    p_theta: float
    on_axis: bool


@dataclass
class CartesianTraceResult:
    """Sky result of one Cartesian ray, with the Boyer–Lindquist outcome names."""

    ray_class: str
    theta: float | None = None
    phi: float | None = None
    turn: float | None = None
    handoff_r: float | None = None
    handoff_theta: float | None = None
    handoff_phi: float | None = None
    handoff_p_theta: float | None = None
    failure: str | None = None
    diagnostics: CartesianDiagnostics | None = None
    E: float = 0.0
    L: float = 0.0
    Q: float = 0.0
    K: float = 0.0
    chart: str = CHART_KERR_SCHILD
    sample_r: float | None = None
    sample_state: np.ndarray | None = None
    r_min: float | None = None


def _exact_axis(x: float, y: float) -> bool:
    return x == 0.0 and y == 0.0


def bl_colatitude(geometry: Geometry, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Return ``(r, θ, sin θ)``. ``sin(π)`` is not used; the south pole is exact."""
    r = kerr_radius(x, y, z, geometry.a)
    if r == 0.0:
        raise ValueError("colatitude is undefined at the Kerr ring r = 0")
    if _exact_axis(x, y):
        theta = 0.0 if z >= 0.0 else math.pi
        return r, theta, 0.0
    sin_th = math.sqrt((x * x + y * y) / (r * r + geometry.a * geometry.a))
    cos_th = max(-1.0, min(1.0, z / r))
    theta = math.atan2(sin_th, cos_th)
    return r, theta, sin_th


def _radius_gradient(geometry: Geometry, x: float, y: float, z: float, r: float) -> tuple[float, float, float]:
    if geometry.a == 0.0:
        return x / r, y / r, z / r
    tmp = x * x + y * y + z * z - geometry.a * geometry.a
    scale = math.hypot(tmp, 2.0 * geometry.a * z)
    return (
        x * r / scale,
        y * r / scale,
        z * (scale + x * x + y * y + z * z + geometry.a * geometry.a) / (2.0 * r * scale),
    )


def invariants_from_ks(
    geometry: Geometry, x: float, y: float, z: float, p_cov
) -> KSInvariants:
    """Compute E, Lz, Q, K and dr/dλ without a BL horizon denominator."""
    p = np.asarray(p_cov, dtype=float)
    if p.shape != (4,) or not np.isfinite(p).all():
        raise ValueError("covariant momentum must have four finite components")
    r, theta, sin_th = bl_colatitude(geometry, x, y, z)
    E = killing_energy(p)
    L = axial_angular_momentum(p, x, y)
    ginv = inverse_metric(geometry, x, y, z)
    velocity = ginv @ p
    drx, dry, drz = _radius_gradient(geometry, x, y, z, r)
    dr_dlam = drx * velocity[1] + dry * velocity[2] + drz * velocity[3]
    cos_th = math.cos(theta) if not _exact_axis(x, y) else (1.0 if z >= 0.0 else -1.0)
    sigma = r * r + geometry.a * geometry.a * cos_th * cos_th
    on_axis = _exact_axis(x, y)
    if on_axis:
        transverse = math.hypot(float(velocity[1]), float(velocity[2]))
        dtheta = transverse / math.sqrt(r * r + geometry.a * geometry.a)
        p_theta = sigma * dtheta
        psi = None
        if L != 0.0 and abs(L) > 1e-12 * max(1.0, abs(E)):
            raise ValueError("nonzero axial momentum on the spin axis")
        L = 0.0
    else:
        psi = math.atan2(r * y - geometry.a * x, r * x + geometry.a * y)
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        dx_dth = (r * cos_psi - geometry.a * sin_psi) * cos_th
        dy_dth = (r * sin_psi + geometry.a * cos_psi) * cos_th
        dz_dth = -r * sin_th
        p_theta = float(p[1] * dx_dth + p[2] * dy_dth + p[3] * dz_dth)
    sine = 1e-300 if on_axis or sin_th == 0.0 else sin_th
    Q, K = carter_from_state(geometry.a, E, L, p_theta, sine, cos_th)
    dr_scale = abs(drx * velocity[1]) + abs(dry * velocity[2]) + abs(drz * velocity[3])
    return KSInvariants(r, theta, psi, E, L, Q, K, dr_dlam, dr_scale, p_theta, on_axis)


def constants_from_ks(
    geometry: Geometry, x: float, y: float, z: float, p_cov
) -> CartesianConstants:
    """Exterior BL momenta plus invariant photon constants at one KS event."""
    inv = invariants_from_ks(geometry, x, y, z, p_cov)
    if not geometry.flat and inv.r <= geometry.outer_horizon():
        raise ValueError("BL radial momentum and azimuth require exterior radii")
    if geometry.flat:
        p_r = inv.dr_future
    else:
        cos_th = math.cos(inv.theta) if not inv.on_axis else (1.0 if z >= 0.0 else -1.0)
        sigma = inv.r * inv.r + geometry.a * geometry.a * cos_th * cos_th
        p_r = sigma * inv.dr_future / geometry.delta(inv.r)
    phi = None if inv.psi is None else inv.psi + (0.0 if geometry.flat else delta_phi(geometry, inv.r))
    return CartesianConstants(inv.r, inv.theta, phi, inv.E, inv.L, inv.Q, inv.K, p_r, inv.p_theta, inv.on_axis)


def crosses_future_horizon(geometry: Geometry, inv: KSInvariants) -> bool:
    """Can a past-directed interior photon enter this exterior via H+?

    At H+ the conserved contraction with the future horizon generator is
    proportional to P_+ = E(r_+²+a²) − a Lz. A strictly positive P_+ is
    required for crossing from the interior in the past direction. The
    other branch approaches the coordinate-singular past endpoint; it
    does not see this exterior and must not be numerically forced across.
    """
    r_plus = geometry.outer_horizon()
    # A horizon generator itself has P+ = dr/dλ = 0. When a camera
    # lies on H+ to roundoff, cancellation in the radial contraction
    # must not create a fake crossing of that generator.
    if abs(inv.r - r_plus) <= 8 * math.ulp(r_plus) and abs(inv.dr_future) <= 32 * np.finfo(float).eps * inv.dr_scale:
        return False
    P_plus = math.fsum((inv.E * (r_plus - geometry.M) * (r_plus + geometry.M),
                       radial_offset(geometry.M, geometry.a, inv.E, inv.L)))
    return bool(P_plus > 0.0 and inv.dr_future < 0.0)


def _interior_radial_class(geometry: Geometry, inv: KSInvariants):
    """Classify sky access from the exterior side of the future horizon."""
    if not crosses_future_horizon(geometry, inv) or inv.E <= 0.0:
        return RayClass.CAPTURED, None
    # P_+ > 0 and the future ray is infalling. Only its radial sign is
    # needed here; never compute the divergent BL momentum at r_+.
    return classify_radial(geometry.M, geometry.a, geometry.outer_horizon(),
                           -abs(inv.E), inv.E, inv.L, inv.Q, geometry.charge)


def _q_of_state(geometry: Geometry):
    def q_now(state: np.ndarray) -> float:
        return invariants_from_ks(
            geometry, float(state[1]), float(state[2]), float(state[3]), state[4:]
        ).Q

    return q_now


def _as_cartesian_observer(observer) -> CartesianObserver:
    if isinstance(observer, CartesianObserver):
        return observer
    if isinstance(observer, Observer):
        beta = observer.beta if observer.model == "boost" else None
        return CartesianObserver.from_bl(observer.event, observer.model, beta)
    raise TypeError("observer must be a CartesianObserver or simularity.bl.observer.observer.Observer")


def capture_stop_radius(geometry: Geometry, r_o: float) -> float:
    """Stay a finite gap outside ``r₊``, matching the Boyer–Lindquist sampler."""
    r_plus = geometry.outer_horizon()
    return r_plus + min(0.2, 0.5 * (r_o - r_plus))


# Backward Kerr–Schild captured rays approach the past-horizon singularity.
# Default DOP853 steps can then leave |g p p|/E² above the advertised limit.
_CAPTURED_MAX_STEPS = (np.inf, 0.01, 0.002, 0.001)
_CAPTURED_CONSERVED_ABS = 1e-10
_BUDGET_EXHAUSTED = "field-evaluation budget exhausted"


def _captured_conservation_ok(geometry: Geometry, constants, diagnostics: CartesianDiagnostics | None) -> bool:
    """True when a captured constraint sample meets the Cartesian conservation limits."""
    if diagnostics is None or diagnostics.n_eval <= 0 or diagnostics.n_steps <= 0:
        return False
    energy = constants.E if constants.E else 1.0
    if diagnostics.null_max / (energy * energy) > H_TOL:
        return False
    if max(diagnostics.e_max_abs, diagnostics.l_max_abs) > _CAPTURED_CONSERVED_ABS * max(
        1.0, abs(constants.E), abs(constants.L)
    ):
        return False
    scale = max(geometry.M, 1.0) ** 2 * (constants.E or 1.0) ** 2
    kappa = abs(constants.K) / max(scale, 1e-30)
    q_abs = diagnostics.q_max_abs / max(scale, 1e-30)
    q_rel = diagnostics.q_max_abs / max(abs(constants.Q), 1e-30)
    small = kappa < K_SWITCH or abs(constants.Q) / max(scale, 1e-30) < K_SWITCH
    return q_abs <= K_ABS_TOL if small else q_rel <= K_REL_TOL


def _axis_preserving(state: np.ndarray) -> bool:
    """True when the ray stays on the spin axis as ``r → ∞``.

    On the axis, ``ℓ^x = ℓ^y = 0``, so ``dx/dλ = p_x`` and ``dy/dλ = p_y``.
    Zero transverse displacement and momentum keep the ray on that axis.
    An on-axis camera looking off the radial direction is not in this class.
    """
    return (
        float(state[1]) == 0.0
        and float(state[2]) == 0.0
        and float(state[5]) == 0.0
        and float(state[6]) == 0.0
    )


def _radius_reached(r: float, target: float) -> bool:
    """True when a radius event has arrived, including a roundoff undershoot."""
    return r >= target or math.isclose(r, target, rel_tol=1e-12, abs_tol=HANDOFF_RADIUS_ATOL)


def _handoff_ready(geometry: Geometry, state: np.ndarray, handoff_r: float) -> bool:
    r, _theta, sin_th = bl_colatitude(
        geometry, float(state[1]), float(state[2]), float(state[3])
    )
    if not _radius_reached(r, handoff_r):
        return False
    if _exact_axis(float(state[1]), float(state[2])) and not _axis_preserving(state):
        # On-axis position is not enough: transverse momentum leaves the axis.
        return False
    if sin_th < POLE_SIN_HANDOFF and not _radius_reached(r, 2.0 * handoff_r):
        return False
    return True


def _next_handoff_radius(geometry: Geometry, state: np.ndarray, handoff_r: float) -> float:
    """Return a radius the current ray can still reach before the tail.

    A polar-cap ray already past ``handoff_r`` must continue to
    ``2 * handoff_r``; otherwise the event ``r - handoff_r`` stays positive
    and never fires.
    """
    r, _theta, sin_th = bl_colatitude(
        geometry, float(state[1]), float(state[2]), float(state[3])
    )
    if sin_th < POLE_SIN_HANDOFF and _radius_reached(r, handoff_r) and not _radius_reached(
        r, 2.0 * handoff_r
    ):
        return 2.0 * float(handoff_r)
    return float(handoff_r)


def _radial_momentum(geometry: Geometry, state: np.ndarray) -> float:
    return constants_from_ks(
        geometry, float(state[1]), float(state[2]), float(state[3]), state[4:]
    ).p_r


def _future_outward(geometry: Geometry, state: np.ndarray) -> bool:
    """True when the future-directed photon is safely past its turning point."""
    try:
        return _radial_momentum(geometry, state) < -1e-8
    except (ValueError, RuntimeError):
        return False


def _handoff_event(geometry: Geometry, state: np.ndarray, handoff_r: float):
    """Terminal event that fires when an outward ray is ready for the tail."""
    try:
        p_r = _radial_momentum(geometry, state)
    except (ValueError, RuntimeError):
        p_r = 1.0
    if p_r >= 0.0:
        # Inward rays, including those that start outside ``handoff_r``, must
        # reach the turning point before an outward handoff is meaningful.
        def after_turn(_lam, current):
            try:
                return _radial_momentum(geometry, current) + 1e-12
            except (ValueError, RuntimeError):
                return 1.0

        after_turn.direction = -1.0
        after_turn.terminal = True
        after_turn.name = "handoff"
        return after_turn

    r = kerr_radius_of(geometry, state)
    target = _next_handoff_radius(geometry, state, handoff_r)
    if p_r >= -1e-8:
        # The tail needs a strictly outward radial momentum. Step off the
        # turning point before handing off.
        target = max(target, r + 1e-6 * max(1.0, abs(r)))
        return radius_event(geometry, target, direction=1.0, name="handoff")
    if r < target:
        return radius_event(geometry, target, direction=1.0, name="handoff")
    if _exact_axis(float(state[1]), float(state[2])) and not _axis_preserving(state):
        def leave_axis(_lam, current):
            return math.hypot(float(current[1]), float(current[2])) - AXIS_LEAVE

        leave_axis.direction = 1.0
        leave_axis.terminal = True
        leave_axis.name = "handoff"
        return leave_axis
    raise RuntimeError("handoff event requested for a ray that is already ready")


def _sky_from_handoff(
    geometry: Geometry,
    state: np.ndarray,
    constants: CartesianConstants,
    rtol: float,
    atol: float,
    invariants: tuple[float, float, float, float] | None = None,
) -> dict:
    if _axis_preserving(state):
        energy = constants.E if invariants is None else invariants[0]
        theta = 0.0 if constants.theta <= math.pi / 2.0 else math.pi
        return {
            "theta": theta,
            "phi": 0.0,
            "w": -energy,
            "w_target": -energy,
            "n_steps": 0,
            "n_eval": 0,
            "pole_crossings": 0,
        }
    if constants.phi is None or constants.theta <= 0.0 or constants.theta >= math.pi:
        raise ValueError("angular tail handoff requires a ray that has left the spin axis")
    # Cartesian integration can leave |p_θ| a few 10⁻¹⁴ off an equatorial
    # launch. The M1 tail freezes only at 10⁻¹⁴, so snap a roundoff-level
    # equatorial handoff before the tail divides L by sin²θ.
    theta = constants.theta
    p_theta = constants.p_theta
    if abs(theta - 0.5 * math.pi) <= 1e-12 and abs(p_theta) <= 1e-12:
        theta = 0.5 * math.pi
        p_theta = 0.0
    # The tail divides L by sin²θ. Launch invariants stay exact; a drifted
    # Cartesian L of 10⁻¹⁴ becomes an O(1) azimuth error near a pole.
    if invariants is None:
        energy, angular, carter_q, carter_k = (
            constants.E,
            constants.L,
            constants.Q,
            constants.K,
        )
    else:
        energy, angular, carter_q, carter_k = invariants
    return extend_to_infinity(
        geometry.M,
        geometry.a,
        energy,
        angular,
        carter_q,
        carter_k,
        constants.r,
        theta,
        constants.phi,
        p_theta,
        rtol,
        atol,
        geometry.charge,
    )


def trace_launch(
    observer: CartesianObserver,
    p_cov,
    *,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    handoff_r: float | None = None,
    sample_captured: bool = False,
    lam_max: float = 1.0e6,
    nfev_max: int = 250_000,
) -> CartesianTraceResult:
    """Trace one future-directed Cartesian launch backward to the sky."""
    geometry = observer.geometry
    x, y, z = observer.event.x, observer.event.y, observer.event.z
    p_cov = np.asarray(p_cov, dtype=float)
    interior = not geometry.flat and observer.r <= geometry.outer_horizon()
    try:
        constants = (invariants_from_ks if interior else constants_from_ks)(geometry, x, y, z, p_cov)
    except (ValueError, RuntimeError) as err:
        return CartesianTraceResult("unresolved", failure=str(err), chart=CHART_KERR_SCHILD)

    result = CartesianTraceResult(
        ray_class="unresolved",
        E=constants.E,
        L=constants.L,
        Q=constants.Q,
        K=constants.K,
        chart=CHART_KERR_SCHILD,
    )
    if geometry.flat:
        kind, turn = RayClass.ESCAPED, None
    elif interior:
        kind, turn = _interior_radial_class(geometry, constants)
    else:
        kind, turn = classify_radial(
            geometry.M,
            geometry.a,
            constants.r,
            constants.p_r,
            constants.E,
            constants.L,
            constants.Q,
            geometry.charge,
        )
    result.ray_class = kind.value
    result.turn = turn
    if interior:
        result.r_min = constants.r
    if kind is RayClass.CRITICAL:
        return result
    if handoff_r is None:
        handoff_r = default_handoff(constants.r)
    if interior:
        if not math.isfinite(handoff_r) or handoff_r <= geometry.outer_horizon():
            raise ValueError("interior sky handoff must be outside the outer horizon")
        # A non-crossing ray has no regular extension to the requested sky.
        # Don't integrate it toward the past-horizon singularity even when
        # an optional constraint sample is requested.
        if kind is RayClass.CAPTURED and (turn is None or not sample_captured):
            return result

    if kind is RayClass.CAPTURED and not sample_captured:
        return result

    state0 = pack_state(observer.event.T, x, y, z, p_cov)
    q_of_state = _q_of_state(geometry)

    if kind is RayClass.CAPTURED:
        if interior:
            r_plus = geometry.outer_horizon()
            stop_r = r_plus + min(0.05 * geometry.M, 0.5 * (turn - r_plus))
            if not r_plus < stop_r < turn:
                return result
        else:
            stop_r = capture_stop_radius(geometry, constants.r)
        event = radius_event(geometry, stop_r, direction=-1.0, name="capture_sample")
        events = [event]
        if interior:
            events.append(radius_event(geometry, observer.interior_stop, direction=-1.0, name="interior_stop"))
        integrated = None
        for max_step in _CAPTURED_MAX_STEPS:
            candidate = integrate_hamiltonian(
                geometry,
                state0,
                orientation="backward",
                rtol=rtol,
                atol=atol,
                lam_max=lam_max,
                nfev_max=nfev_max,
                events=events,
                q_of_state=q_of_state,
                max_step=max_step,
            )
            if integrated is None or candidate.success or not integrated.success:
                integrated = candidate
            if candidate.failure == _BUDGET_EXHAUSTED:
                # The caller set this cap. Do not start another integration.
                break
            if candidate.success and _captured_conservation_ok(geometry, constants, candidate.diagnostics):
                integrated = candidate
                break
        result.diagnostics = integrated.diagnostics
        result.r_min = integrated.diagnostics.r_min
        if not integrated.success:
            result.ray_class = "unresolved"
            result.failure = integrated.failure
            return result
        result.sample_r = integrated.r
        result.sample_state = integrated.state
        if result.sample_r is None or result.sample_r <= geometry.outer_horizon():
            result.ray_class = "unresolved"
            result.failure = "captured sample crossed the outer horizon"
        return result

    # Escaped. An already-outward exterior ray past the handoff goes straight to the tail.
    future_outward = not interior and constants.p_r < 0.0
    if future_outward and _handoff_ready(geometry, state0, handoff_r):
        result.handoff_r = constants.r
        result.handoff_theta = constants.theta
        result.handoff_phi = 0.0 if constants.phi is None else constants.phi
        result.handoff_p_theta = constants.p_theta
        result.r_min = constants.r
        try:
            tail = _sky_from_handoff(
                geometry,
                state0,
                constants,
                rtol,
                atol,
                (result.E, result.L, result.Q, result.K),
            )
        except (RuntimeError, ValueError) as err:
            result.ray_class = "unresolved"
            result.failure = str(err)
            return result
        result.theta = tail["theta"]
        result.phi = tail["phi"]
        return result

    r_plus = 0.0 if geometry.flat else geometry.outer_horizon()
    if interior:
        # Past-directed photons that see the exterior move out through H+.
        # Use only the regular Cartesian field and radius events until the
        # ray is well outside the horizon, where the BL angular tail is safe.
        events = [radius_event(geometry, handoff_r, direction=1.0, name="handoff"),
                  radius_event(geometry, observer.interior_stop, direction=-1.0, name="interior_stop")]
    else:
        events = [_handoff_event(geometry, state0, handoff_r)]
    if not geometry.flat and not interior:
        def plunge(_lam, state):
            r = kerr_radius_of(geometry, state)
            floor = r_plus + 1e-8 * max(geometry.M, 1.0)
            return r - floor

        plunge.direction = -1.0
        plunge.terminal = True
        plunge.name = "plunge"
        events.append(plunge)

    integrated = integrate_hamiltonian(
        geometry,
        state0,
        orientation="backward",
        rtol=rtol,
        atol=atol,
        lam_max=lam_max,
        nfev_max=nfev_max,
        events=events,
        q_of_state=q_of_state,
    )
    result.diagnostics = integrated.diagnostics
    result.r_min = integrated.diagnostics.r_min
    if integrated.event in ("plunge", "interior_stop") or (
        integrated.r is not None and not geometry.flat and integrated.r <= r_plus
    ):
        result.ray_class = "unresolved"
        result.failure = "escaped ray entered the classified capture region"
        return result
    if not integrated.success or integrated.event != "handoff":
        # The handoff event can miss if the ray is still inside the polar cap
        # at handoff_r. Continue until an angular handoff is valid.
        if (
            integrated.success
            and integrated.r is not None
            and _radius_reached(integrated.r, handoff_r)
        ):
            pass
        else:
            result.ray_class = "unresolved"
            result.failure = integrated.failure or "escaped ray did not reach the handoff"
            return result

    state = integrated.state
    # If the first handoff fired while still near a pole, or still on the
    # inward leg, keep going until the final outward handoff is valid.
    guard = 0
    while (
        not (_future_outward(geometry, state) and _handoff_ready(geometry, state, handoff_r))
        and guard < 8
    ):
        guard += 1
        event = _handoff_event(geometry, state, handoff_r)
        continued = integrate_hamiltonian(
            geometry,
            state,
            orientation="backward",
            rtol=rtol,
            atol=atol,
            lam_max=lam_max,
            nfev_max=nfev_max,
            events=[event],
            q_of_state=q_of_state,
        )
        if result.diagnostics is not None:
            result.diagnostics.n_steps += continued.diagnostics.n_steps
            result.diagnostics.n_eval += continued.diagnostics.n_eval
            result.diagnostics.null_max = max(result.diagnostics.null_max, continued.diagnostics.null_max)
            result.diagnostics.e_max_abs = max(result.diagnostics.e_max_abs, continued.diagnostics.e_max_abs)
            result.diagnostics.l_max_abs = max(result.diagnostics.l_max_abs, continued.diagnostics.l_max_abs)
            result.diagnostics.q_max_abs = max(result.diagnostics.q_max_abs, continued.diagnostics.q_max_abs)
            result.diagnostics.r_min = min(result.diagnostics.r_min, continued.diagnostics.r_min)
            result.r_min = result.diagnostics.r_min
        if not continued.success:
            result.ray_class = "unresolved"
            result.failure = continued.failure
            return result
        state = continued.state

    if not (_future_outward(geometry, state) and _handoff_ready(geometry, state, handoff_r)):
        result.ray_class = "unresolved"
        result.failure = "escaped ray did not reach an angular handoff"
        return result

    try:
        handoff = constants_from_ks(
            geometry, float(state[1]), float(state[2]), float(state[3]), state[4:]
        )
        tail = _sky_from_handoff(
            geometry,
            state,
            handoff,
            rtol,
            atol,
            (result.E, result.L, result.Q, result.K),
        )
    except (RuntimeError, ValueError) as err:
        result.ray_class = "unresolved"
        result.failure = str(err)
        return result
    result.handoff_r = handoff.r
    result.handoff_theta = handoff.theta
    result.handoff_phi = 0.0 if handoff.phi is None else handoff.phi
    result.handoff_p_theta = handoff.p_theta
    result.theta = tail["theta"]
    result.phi = tail["phi"]
    if result.diagnostics is not None:
        result.diagnostics.n_steps += tail["n_steps"]
        result.diagnostics.n_eval += tail["n_eval"]
    if result.theta is None or result.phi is None or not math.isfinite(result.theta) or not math.isfinite(result.phi):
        result.ray_class = "unresolved"
        result.failure = "tail did not return a finite sky direction"
    return result


def trace_observer(
    observer,
    direction,
    *,
    chart: str = CHART_KERR_SCHILD,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    handoff_r: float | None = None,
    sample_captured: bool = False,
    lam_max: float = 1.0e6,
    nfev_max: int = 250_000,
) -> CartesianTraceResult:
    """Trace one camera direction with a selectable chart.

    ``chart='kerr-schild'`` uses the Cartesian Hamiltonian. ``chart='boyer-lindquist'``
    delegates to the existing Boyer–Lindquist tracer for the same physical camera.
    """
    if chart not in CHARTS:
        raise ValueError("chart must be 'kerr-schild' or 'boyer-lindquist'")
    if chart == CHART_BOYER_LINDQUIST:
        from simularity.bl.observer.render import trace as bl_trace

        if isinstance(observer, CartesianObserver):
            if observer.on_axis or observer.bl_event is None:
                raise ValueError("Boyer-Lindquist tracing requires an off-axis camera")
            source = Observer(observer.bl_event, observer.model, observer.beta if observer.model == "boost" else None)
            # The M2 camera is unrolled. Map the rolled local direction back
            # so both charts launch the same physical photon.
            direction = direction_in_unrolled_frame(direction, observer.roll)
        else:
            source = observer
        if nfev_max != 250_000:
            raise ValueError("nfev_max is a Cartesian integrator setting")
        ray, _g = bl_trace(
            source,
            direction,
            rtol,
            atol,
            handoff_r=handoff_r,
            sample_captured=sample_captured,
            lam_max=lam_max,
        )
        return CartesianTraceResult(
            ray_class=ray.ray_class,
            theta=ray.theta,
            phi=ray.phi,
            turn=ray.turn,
            handoff_r=ray.handoff_r,
            handoff_theta=ray.handoff_theta,
            handoff_phi=ray.handoff_phi,
            handoff_p_theta=ray.handoff_p_theta,
            failure=ray.failure,
            diagnostics=ray.diagnostics,
            E=ray.E,
            L=ray.L,
            Q=ray.Q,
            K=ray.K,
            chart=CHART_BOYER_LINDQUIST,
        )
    camera = _as_cartesian_observer(observer)
    launch = camera.launch(direction)
    return trace_launch(
        camera,
        launch.p_cov,
        rtol=rtol,
        atol=atol,
        handoff_r=handoff_r,
        sample_captured=sample_captured,
        lam_max=lam_max,
        nfev_max=nfev_max,
    )


def sky_error(result: CartesianTraceResult, theta: float, phi: float) -> float:
    from simularity.bl.geodesic.angles import great_circle

    if result.theta is None or result.phi is None:
        return math.inf
    return great_circle(result.theta, result.phi, theta, phi)
