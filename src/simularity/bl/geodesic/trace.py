"""Trace one physical photon backwards and read the sky direction at infinity.

Classification comes from the Carter radial potential. Escaped rays are
integrated with DOP853 through the strong field and then continued with the
regular ``u = 1/r`` tail. Captured rays are not integrated unless a constraint
sample before the horizon is requested.
"""

from __future__ import annotations

import math

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.camera import launch_from_pinhole
from simularity.bl.geodesic.configs import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.geodesic.flatsky import flat_sky
from simularity.bl.geodesic.integrator import SCIPY_VERSION, TraceDiagnostics, TraceResult, effective_rtol, integrate_backward
from simularity.bl.geodesic.potentials import RayClass, classify_radial
from simularity.bl.geodesic.tail import extend_to_infinity


def default_handoff(r_o: float) -> float:
    """Handoff on the final outward leg, past any exterior turning point."""
    return max(4.0 * r_o, 200.0)


def trace_pinhole(
    M: float,
    a: float,
    r_o: float,
    theta_o: float,
    phi_o: float,
    x: float,
    y: float,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    handoff_r: float | None = None,
    sample_captured: bool = False,
    charge: float = 0.0,
) -> TraceResult:
    launch = launch_from_pinhole(M, a, r_o, theta_o, x, y, charge)
    if M == 0.0 and a == 0.0 and launch.p_theta == 0.0 and launch.L == 0.0:
        # A radial Minkowski ray runs through the coordinate origin. The
        # spherical chart stops there; the straight line comes out on the
        # opposite ray, which is what the flat-sky map already returns.
        theta, phi = flat_sky(x, y, theta_o, phi_o)
        diag = TraceDiagnostics(
            rtol_requested=float(rtol),
            rtol_effective=effective_rtol(rtol),
            atol=[float(atol)] * 5,
            scipy_version=SCIPY_VERSION,
        )
        return TraceResult(
            ray_class="escaped",
            theta=theta,
            phi=phi,
            turn=None,
            w_final=-launch.E,
            w_error=0.0,
            diagnostics=diag,
            E=launch.E,
            L=launch.L,
            Q=launch.Q,
            K=launch.K,
        )
    return trace_launch(M, a, r_o, theta_o, phi_o, launch, rtol, atol,
                        handoff_r, sample_captured, charge)


def trace_launch(M, a, r_o, theta_o, phi_o, launch, rtol=VALIDATION_RTOL,
                 atol=VALIDATION_ATOL, handoff_r=None, sample_captured=False, charge=0.0,
                 *, lam_max=1.0e6):
    """Trace an already normalized covariant launch from any observer."""
    kind, turn = classify_radial(M, a, r_o, launch.p_r, launch.E, launch.L, launch.Q, charge)
    if kind is RayClass.CRITICAL:
        return TraceResult(kind.value, turn=turn, E=launch.E, L=launch.L,
                           Q=launch.Q, K=launch.K)
    if handoff_r is None:
        handoff_r = default_handoff(r_o)
    if a == 0 and launch.K == 0 and launch.p_r < 0 and kind is RayClass.ESCAPED:
        # Exact outward radial solution in spherical symmetry. With
        # dr/dλ = E the affine time can diverge as the camera approaches
        # the horizon, but both sky angles stay fixed.
        return TraceResult(
            "escaped", theta_o, phi_o, handoff_r=max(r_o, handoff_r),
            handoff_theta=theta_o, handoff_phi=phi_o, handoff_p_theta=0.0,
            E=launch.E, L=0.0, Q=0.0, K=0.0, w_final=-launch.E, w_error=0.0,
            diagnostics=TraceDiagnostics(rtol, effective_rtol(rtol), [atol] * 5, SCIPY_VERSION),
        )
    # An already-outward ray outside the handoff goes straight to the tail.
    if kind is RayClass.ESCAPED and launch.p_r < 0.0 and r_o >= handoff_r:
        result = TraceResult(
            ray_class="escaped",
            turn=turn,
            handoff_r=r_o,
            handoff_theta=theta_o,
            handoff_phi=phi_o,
            handoff_p_theta=launch.p_theta,
            E=launch.E,
            L=launch.L,
            Q=launch.Q,
            K=launch.K,
        )
    else:
        result = integrate_backward(
            M, a, r_o, theta_o, phi_o,
            launch.p_r, launch.p_theta,
            launch.E, launch.L, launch.Q, launch.K,
            kind.value, turn,
            rtol, atol, handoff_r,
            lam_max=lam_max,
            sample_captured=sample_captured,
            charge=charge,
        )
    if result.ray_class != "escaped" or result.failure:
        return result
    tail = extend_to_infinity(
        M, a, result.E, result.L, result.Q, result.K,
        result.handoff_r, result.handoff_theta, result.handoff_phi, result.handoff_p_theta,
        rtol, atol, charge,
    )
    result.theta = tail["theta"]
    result.phi = tail["phi"]
    result.w_final = tail["w"]
    result.w_error = abs(tail["w"] - tail["w_target"])
    if result.diagnostics is not None:
        result.diagnostics.n_steps += tail["n_steps"]
        result.diagnostics.n_eval += tail["n_eval"]
        result.diagnostics.pole_crossings += tail["pole_crossings"]
    return result


def sky_error(result: TraceResult, theta: float, phi: float) -> float:
    if result.theta is None or result.phi is None:
        return math.inf
    return great_circle(result.theta, result.phi, theta, phi)
