"""Cross-chart validation of the same physical rays.

``python3 -m simularity.ks.validate`` runs the frozen comparison and writes a
pass/fail report. Fast fixtures call :func:`validate` with ``fast=True``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.camera import PhotonLaunch
from simularity.bl.geodesic.metric import outer_horizon, sigma_delta
from simularity.bl.geodesic.potentials import classify_radial, radial_value
from simularity.bl.geodesic.settings import K_SWITCH, VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.geodesic.tail import extend_to_infinity
from simularity.bl.geodesic.trace import trace_launch as bl_trace_launch
from simularity.bl.observer.critical import aberrate, clear, shell
from simularity.bl.observer.observer import Event, Observer
from simularity.ks.axial import classify_direction, inclination_sequence, run_axial_checks
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON, require_backend
from simularity.ks.backend import trace_launch as backend_trace_launch
from simularity.ks.camera import CartesianObserver
from simularity.ks.charts import BLEvent, bl_to_ks, jacobian_bl_to_ks, transform_covector_bl_to_ks
from simularity.ks.configs import C7_AXIAL
from simularity.ks.geometry import Geometry
from simularity.ks.integrator import hamiltonian_rhs, pack_state, radius_event
from simularity.ks.render import trace
from simularity.ks.sample import (
    ABERRATION_EVENTS,
    ABERRATION_SEEDS,
    CARTER_ABS,
    CARTER_REL,
    CHART_FREQUENCY,
    CONSERVED_ABS,
    FAST_ABERRATION_EVENTS,
    FAST_CAMERAS,
    FAST_DIRECTION_INDEX,
    FROZEN_DIRECTIONS,
    FULL_CAMERAS,
    FULL_DIRECTION_INDEX,
    NEAR_EDGE_EXCLUSION_DEG,
    NEAR_EXTREMAL_HORIZON_GAP,
    NEAR_EXTREMAL_NOTE,
    NEAR_EXTREMAL_SKY,
    NEAR_EXTREMAL_SKY_GAP,
    NULL_LIMIT,
    ORDINARY_SKY,
    R_MIN_ABS,
    SAME_EVENT_FREQUENCY,
    SAME_EVENT_SKY,
    SHADOW_EDGE,
    CameraSpec,
    handoff_pair,
    sample_manifest,
)
from simularity.ks.trace import (
    CHART_BOYER_LINDQUIST,
    CHART_KERR_SCHILD,
    capture_stop_radius,
    constants_from_ks,
)
from simularity.reference.kerr import sky, sky_axial

ROOT = Path.cwd()


def _unit(direction) -> np.ndarray:
    vector = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(vector))
    if vector.shape != (3,) or not math.isfinite(norm) or norm == 0.0:
        raise ValueError("expected a nonzero three-direction")
    return vector / norm


def _event(camera: CameraSpec) -> Event:
    return Event(camera.M, camera.a, camera.r, camera.theta, camera.phi, camera.charge)


def _observers(camera: CameraSpec) -> tuple[CartesianObserver, Observer | None]:
    event = _event(camera)
    ks = CartesianObserver.from_bl(event, camera.model, camera.beta)
    if camera.axial:
        return ks, None
    return ks, Observer(event, camera.model, camera.beta)


def _zamo_curve(camera: CameraSpec, samples: int):
    if camera.flat:
        return None
    zamo = Observer(_event(camera), "zamo")
    return shell(zamo, samples=samples)


def _observer_curve(camera: CameraSpec, samples: int):
    """Signed full-sky boundary on this camera, including inside the photon shell."""
    curve = _zamo_curve(camera, samples)
    if curve is None:
        return None
    if camera.model == "zamo":
        return curve
    if camera.model == "static" and camera.a == 0.0:
        # Zero-spin static and ZAMO share the same local sky.
        return curve
    observer = Observer(_event(camera), camera.model, camera.beta)
    mapped, _ = aberrate(curve, observer.beta)
    return mapped


def _separated(direction: np.ndarray, curve, degrees: float = NEAR_EDGE_EXCLUSION_DEG) -> bool:
    if curve is None:
        return True
    return bool(clear(direction, curve, degrees=degrees))


def _sky_angle(first, second) -> float:
    if first.theta is None or second.theta is None or first.phi is None or second.phi is None:
        return math.inf
    return great_circle(first.theta, first.phi, second.theta, second.phi)


def _rel_gap(first: float, second: float) -> float:
    scale = max(abs(first), abs(second), 1e-30)
    return abs(first - second) / scale


def _classify_ks(observer: CartesianObserver, direction, *, backend: str = BACKEND_PYTHON) -> str:
    if backend == BACKEND_CPP:
        return classify_direction(observer, direction, backend=backend)
    launch = observer.launch(direction)
    constants = constants_from_ks(
        observer.geometry,
        observer.event.x,
        observer.event.y,
        observer.event.z,
        launch.p_cov,
    )
    if observer.geometry.flat:
        return "escaped"
    kind, _turn = classify_radial(
        observer.geometry.M,
        observer.geometry.a,
        constants.r,
        constants.p_r,
        constants.E,
        constants.L,
        constants.Q,
        observer.geometry.charge,
    )
    return kind.value


def _classify_bl(observer: Observer, direction) -> str:
    launch = observer.launch(direction)
    event = observer.event
    if event.M == 0.0:
        return "escaped"
    kind, _turn = classify_radial(
        event.M,
        event.a,
        event.r,
        launch.p_r,
        launch.E,
        launch.L,
        launch.Q,
        event.charge,
    )
    return kind.value


def _r_min_gap(first, second) -> float | None:
    if first.turn is None and second.turn is None:
        return None
    if first.turn is None or second.turn is None:
        return math.inf
    return abs(float(first.turn) - float(second.turn))


def _conditioning_limited(camera: CameraSpec, turn: float | None) -> bool:
    if camera.family not in ("near-extremal", "extremal") or turn is None or camera.flat:
        return False
    horizon = outer_horizon(camera.M, camera.a, camera.charge)
    return (turn - horizon) <= NEAR_EXTREMAL_HORIZON_GAP * max(camera.M, 1.0)


def _integration_failed(ray) -> bool:
    """True when a chart returned an unresolved or invalid integration."""
    return ray.ray_class in {"unresolved", "invalid"} or bool(ray.failure)


def _unresolved_allowed(camera: CameraSpec, ks_ray, bl_ray) -> bool:
    """Documented near-extremal exception: KS unresolved, BL escaped, close to r₊."""
    if bl_ray is None:
        return False
    if ks_ray.ray_class != "unresolved" or bl_ray.ray_class != "escaped":
        return False
    turn = bl_ray.turn if bl_ray.turn is not None else ks_ray.turn
    return _conditioning_limited(camera, turn)


# Captured Kerr–Schild samples may need a smaller DOP853 step near the
# past-horizon singularity. Validation opts into this larger budget;
# ordinary tracing keeps the caller-facing default of 250_000.
CAPTURED_SAMPLE_NFEV = 1_000_000


def _trace_pair(
    ks_observer,
    direction,
    *,
    rtol,
    atol,
    handoff_r,
    sample_captured=False,
    nfev_max=250_000,
    backend=BACKEND_PYTHON,
):
    ks_ray, ks_g = trace(
        ks_observer,
        direction,
        rtol,
        atol,
        chart=CHART_KERR_SCHILD,
        handoff_r=handoff_r,
        sample_captured=sample_captured,
        nfev_max=nfev_max,
        backend=backend,
    )
    if ks_observer.on_axis:
        return ks_ray, ks_g, None, None
    bl_ray, bl_g = trace(
        ks_observer,
        direction,
        rtol,
        atol,
        chart=CHART_BOYER_LINDQUIST,
        handoff_r=handoff_r,
        sample_captured=sample_captured,
        backend=backend,
    )
    return ks_ray, ks_g, bl_ray, bl_g


def _drift(ray) -> dict:
    diag = ray.diagnostics
    if diag is None:
        return {"null": 0.0, "E": 0.0, "L": 0.0, "Q": 0.0, "n_eval": 0}
    energy = ray.E if ray.E else 1.0
    return {
        "null": float(diag.null_max) / (energy * energy),
        "E": float(getattr(diag, "e_max_abs", 0.0)),
        "L": float(getattr(diag, "l_max_abs", 0.0)),
        "Q": float(getattr(diag, "q_max_abs", 0.0)),
        "n_eval": int(getattr(diag, "n_eval", 0)),
    }


def _score_ks_drift(report: Report, camera: CameraSpec, direction, ray, handoff_r: float) -> None:
    """Score null, E, L_z and Carter drift for one integrated Kerr–Schild sample."""
    if ray is None:
        return
    drift = _drift(ray)
    for key in ("null", "E", "L", "Q"):
        report.worst[f"drift_{key}"] = max(report.worst.get(f"drift_{key}", 0.0), drift[key])
    if ray.diagnostics is None or ray.diagnostics.n_eval <= 0:
        return
    if drift["null"] > NULL_LIMIT:
        report.fail(
            Failure(
                "null-drift",
                camera.name,
                f"|g p p|/E² {drift['null']:.3e}",
                direction.tolist(),
                "kerr-schild",
                handoff_r,
                NULL_LIMIT,
                _camera_record(camera),
            )
        )
    if max(drift["E"], drift["L"]) > CONSERVED_ABS * max(1.0, abs(ray.E), abs(ray.L)):
        report.fail(
            Failure(
                "EL-drift",
                camera.name,
                f"E {drift['E']:.3e} L {drift['L']:.3e}",
                direction.tolist(),
                "kerr-schild",
                handoff_r,
                CONSERVED_ABS,
                _camera_record(camera),
            )
        )
    scale = (camera.r if camera.flat else max(camera.M, 1.0)) ** 2 * (ray.E or 1.0) ** 2
    kappa = abs(ray.K) / max(scale, 1e-30)
    q_abs = drift["Q"] / max(scale, 1e-30)
    q_rel = drift["Q"] / max(abs(ray.Q), 1e-30)
    report.worst["drift_Q_abs"] = max(report.worst.get("drift_Q_abs", 0.0), q_abs)
    # M1 Carter rule: absolute when K is small, otherwise relative.
    small = kappa < K_SWITCH or abs(ray.Q) / max(scale, 1e-30) < K_SWITCH
    q_ok = q_abs <= CARTER_ABS if small else q_rel <= CARTER_REL
    if not q_ok:
        report.fail(
            Failure(
                "Q-drift",
                camera.name,
                f"Q abs {q_abs:.3e} rel {q_rel:.3e}",
                direction.tolist(),
                "kerr-schild",
                handoff_r,
                CARTER_ABS if small else CARTER_REL,
                _camera_record(camera),
            )
        )


@dataclass
class Failure:
    """One reproducible failed comparison."""

    check: str
    camera: str
    detail: str
    direction: list[float] | None = None
    chart: str | None = None
    handoff_r: float | None = None
    tolerance: float | None = None
    observer: dict | None = None


@dataclass
class Report:
    passed: bool = True
    sample: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    population: dict = field(default_factory=dict)
    worst: dict = field(default_factory=dict)
    exclusions: list[dict] = field(default_factory=list)
    class_disagreements: list[dict] = field(default_factory=list)
    conditioning: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    axial: dict = field(default_factory=dict)
    c7_sequence: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def fail(self, failure: Failure) -> None:
        self.passed = False
        self.failures.append(asdict(failure))


def _camera_record(camera: CameraSpec) -> dict:
    return {
        "name": camera.name,
        "family": camera.family,
        "M": camera.M,
        "a": camera.a,
        "r": camera.r,
        "theta": camera.theta,
        "phi": camera.phi,
        "charge": camera.charge,
        "model": camera.model,
        "beta": None if camera.beta is None else list(camera.beta),
    }


def _reference_sky(camera: CameraSpec, direction: np.ndarray, dps: int):
    photon = -np.asarray(direction, dtype=float)
    last_error = None
    for precision in (dps, dps + 10):
        try:
            if camera.axial:
                return sky_axial(
                    camera.M,
                    camera.a,
                    camera.r,
                    float(photon[0]),
                    float(photon[1]),
                    float(photon[2]),
                    dps=precision,
                    south=camera.theta == math.pi,
                    charge=camera.charge,
                )
            if camera.model != "static" or camera.flat:
                return None
            return sky(
                camera.M,
                camera.a,
                camera.r,
                camera.theta,
                camera.phi,
                float(photon[0]),
                float(photon[1]),
                float(photon[2]),
                dps=precision,
                charge=camera.charge,
            )
        except Exception as err:
            last_error = err
    raise last_error


def _radau_handoff_state(observer: CartesianObserver, direction, handoff_r: float, rtol: float, atol: float):
    """Independent Radau integration of one escaped Cartesian ray to ``handoff_r``."""
    launch = observer.launch(direction)
    state0 = pack_state(
        observer.event.T, observer.event.x, observer.event.y, observer.event.z, launch.p_cov
    )
    geometry = observer.geometry

    def rhs(_lam, state):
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
        return -np.asarray(future, dtype=float)

    event = radius_event(geometry, handoff_r, direction=1.0, name="handoff")
    solution = solve_ivp(
        rhs,
        (0.0, 1.0e4),
        state0,
        method="Radau",
        rtol=max(rtol, 1e-12),
        atol=max(atol, 1e-13),
        events=event,
    )
    if not solution.success or not solution.t_events or not len(solution.t_events[0]):
        return None
    return solution.y_events[0][-1]


def _radau_extended_sky(
    observer: CartesianObserver,
    direction,
    handoff_r: float,
    rtol: float,
    atol: float,
    camera: CameraSpec,
):
    """Radau Cartesian handoff, then the Boyer–Lindquist tail to an asymptotic sky direction."""
    radau = _radau_handoff_state(observer, direction, handoff_r, rtol, atol)
    if radau is None:
        return None, None
    constants = constants_from_ks(
        observer.geometry, float(radau[1]), float(radau[2]), float(radau[3]), radau[4:]
    )
    tail = extend_to_infinity(
        camera.M,
        camera.a,
        constants.E,
        constants.L,
        constants.Q,
        constants.K,
        constants.r,
        constants.theta,
        0.0 if constants.phi is None else constants.phi,
        constants.p_theta,
        rtol,
        atol,
        camera.charge,
    )
    return constants, tail


def _compare_camera(
    report: Report,
    camera: CameraSpec,
    directions: tuple[np.ndarray, ...],
    *,
    rtol: float,
    atol: float,
    curve_samples: int,
    check_reference: bool,
    check_radau: bool,
    dps: int,
    backend: str = BACKEND_PYTHON,
) -> None:
    ks, bl = _observers(camera)
    curve = None if camera.axial or camera.flat else _observer_curve(camera, curve_samples)
    handoffs = handoff_pair(camera.r)
    compared = 0
    excluded = 0
    ordinary = 0
    captured = 0
    critical = 0
    unresolved = 0
    for index, direction in enumerate(directions):
        separated = _separated(direction, curve)
        ks_a, g_ks_a, bl_a, g_bl_a = _trace_pair(
            ks, direction, rtol=rtol, atol=atol, handoff_r=handoffs[0], backend=backend
        )
        _score_ks_drift(report, camera, direction, ks_a, handoffs[0])
        record = {
            "camera": camera.name,
            "family": camera.family,
            "direction": direction.tolist(),
            "index": index,
            "handoff_r": list(handoffs),
            "separated": separated,
        }
        if ks_a.ray_class == "critical":
            critical += 1
        if ks_a.ray_class == "unresolved":
            unresolved += 1
        if ks_a.ray_class == "captured":
            captured += 1

        if bl_a is not None and ks_a.ray_class != bl_a.ray_class:
            limited = _conditioning_limited(camera, bl_a.turn if bl_a.turn is not None else ks_a.turn)
            disagreement = {
                **record,
                "ks": ks_a.ray_class,
                "bl": bl_a.ray_class,
                "ks_failure": ks_a.failure,
                "bl_failure": bl_a.failure,
                "conditioning_limited": limited,
            }
            report.class_disagreements.append(disagreement)
            if _unresolved_allowed(camera, ks_a, bl_a):
                report.conditioning.append(disagreement)
            else:
                report.fail(
                    Failure(
                        "class",
                        camera.name,
                        f"KS {ks_a.ray_class} vs BL {bl_a.ray_class}",
                        direction.tolist(),
                        "kerr-schild/boyer-lindquist",
                        handoffs[0],
                        0.0,
                        _camera_record(camera),
                    )
                )
            continue

        if _integration_failed(ks_a) or (bl_a is not None and _integration_failed(bl_a)):
            if not _unresolved_allowed(camera, ks_a, bl_a):
                chart = "kerr-schild" if bl_a is None else "kerr-schild/boyer-lindquist"
                bl_class = "none" if bl_a is None else bl_a.ray_class
                report.fail(
                    Failure(
                        "unresolved",
                        camera.name,
                        f"KS {ks_a.ray_class} BL {bl_class}",
                        direction.tolist(),
                        chart,
                        handoffs[0],
                        0.0,
                        _camera_record(camera),
                    )
                )
            continue

        if not separated:
            excluded += 1
            report.exclusions.append({**record, "reason": "near-edge", "class": ks_a.ray_class})
            if ks_a.ray_class == "escaped" and bl_a is not None and bl_a.ray_class == "escaped":
                angle = _sky_angle(ks_a, bl_a)
                report.worst["shadow_edge_sky"] = max(report.worst.get("shadow_edge_sky", 0.0), angle)
                if angle > SHADOW_EDGE:
                    report.fail(
                        Failure(
                            "shadow-edge-sky",
                            camera.name,
                            f"near-edge sky {angle:.3e} rad",
                            direction.tolist(),
                            "kerr-schild",
                            handoffs[0],
                            SHADOW_EDGE,
                            _camera_record(camera),
                        )
                    )
            continue

        compared += 1
        if ks_a.ray_class != "escaped":
            if ks_a.ray_class == "captured" and not camera.flat:
                sampled, _g, sampled_bl, _ = _trace_pair(
                    ks,
                    direction,
                    rtol=rtol,
                    atol=atol,
                    handoff_r=handoffs[0],
                    sample_captured=True,
                    nfev_max=CAPTURED_SAMPLE_NFEV,
                    backend=backend,
                )
                stop = capture_stop_radius(ks.geometry, camera.r)
                if sampled.sample_r is None or sampled.sample_r <= ks.geometry.outer_horizon():
                    report.fail(
                        Failure(
                            "capture-stop",
                            camera.name,
                            f"captured sample r={sampled.sample_r} crossed r+",
                            direction.tolist(),
                            "kerr-schild",
                            handoffs[0],
                            stop,
                            _camera_record(camera),
                        )
                    )
                if sampled_bl is not None and sampled_bl.ray_class != "captured":
                    report.fail(
                        Failure(
                            "capture-class",
                            camera.name,
                            f"sampled BL class {sampled_bl.ray_class}",
                            direction.tolist(),
                            "boyer-lindquist",
                            handoffs[0],
                            0.0,
                            _camera_record(camera),
                        )
                    )
                _score_ks_drift(report, camera, direction, sampled, handoffs[0])
            continue

        ordinary += 1
        ks_b, g_ks_b, bl_b, g_bl_b = _trace_pair(
            ks, direction, rtol=rtol, atol=atol, handoff_r=handoffs[1], backend=backend
        )
        _score_ks_drift(report, camera, direction, ks_b, handoffs[1])
        if bl_a is None:
            # Axial cameras have no Boyer–Lindquist chart. The farther
            # handoff still has to escape and agree with the first sky.
            if _integration_failed(ks_b) or ks_b.ray_class != "escaped":
                report.fail(
                    Failure(
                        "handoff-class",
                        camera.name,
                        f"second handoff KS {ks_b.ray_class}",
                        direction.tolist(),
                        "kerr-schild",
                        handoffs[1],
                        0.0,
                        _camera_record(camera),
                    )
                )
                continue
            angle = _sky_angle(ks_a, ks_b)
            report.worst["direction"] = max(report.worst.get("direction", 0.0), angle)
            if angle > ORDINARY_SKY:
                report.fail(
                    Failure(
                        "handoff-ks",
                        camera.name,
                        f"sky {angle:.3e} rad",
                        direction.tolist(),
                        "kerr-schild",
                        handoffs[1],
                        ORDINARY_SKY,
                        _camera_record(camera),
                    )
                )
            gap = _rel_gap(float(g_ks_a), float(g_ks_b))
            report.worst["frequency"] = max(report.worst.get("frequency", 0.0), gap)
            if gap > CHART_FREQUENCY:
                report.fail(
                    Failure(
                        "frequency",
                        camera.name,
                        f"g relative {gap:.3e}",
                        direction.tolist(),
                        "kerr-schild",
                        handoffs[1],
                        CHART_FREQUENCY,
                        _camera_record(camera),
                    )
                )
            r_gap = _r_min_gap(ks_a, ks_b)
            if r_gap is not None:
                report.worst["r_min"] = max(report.worst.get("r_min", 0.0), r_gap)
                if r_gap > R_MIN_ABS * max(camera.M, 1.0):
                    report.fail(
                        Failure(
                            "r_min",
                            camera.name,
                            f"r_min gap {r_gap:.3e}",
                            direction.tolist(),
                            "kerr-schild",
                            handoffs[1],
                            R_MIN_ABS,
                            _camera_record(camera),
                        )
                    )
        else:
            if ks_b.ray_class != "escaped" or bl_b.ray_class != "escaped":
                report.fail(
                    Failure(
                        "handoff-class",
                        camera.name,
                        f"second handoff KS {ks_b.ray_class} BL {bl_b.ray_class}",
                        direction.tolist(),
                        "kerr-schild",
                        handoffs[1],
                        0.0,
                        _camera_record(camera),
                    )
                )
                continue
            for label, first, second, handoff in (
                ("chart", ks_a, bl_a, handoffs[0]),
                ("chart", ks_b, bl_b, handoffs[1]),
                ("handoff-ks", ks_a, ks_b, handoffs[0]),
                ("handoff-bl", bl_a, bl_b, handoffs[0]),
            ):
                angle = _sky_angle(first, second)
                report.worst["direction"] = max(report.worst.get("direction", 0.0), angle)
                if angle > ORDINARY_SKY:
                    report.fail(
                        Failure(
                            label,
                            camera.name,
                            f"sky {angle:.3e} rad",
                            direction.tolist(),
                            first.chart,
                            handoff,
                            ORDINARY_SKY,
                            _camera_record(camera),
                        )
                    )
            for g_ks, g_bl in ((g_ks_a, g_bl_a), (g_ks_b, g_bl_b)):
                gap = _rel_gap(float(g_ks), float(g_bl))
                report.worst["frequency"] = max(report.worst.get("frequency", 0.0), gap)
                if gap > CHART_FREQUENCY:
                    report.fail(
                        Failure(
                            "frequency",
                            camera.name,
                            f"g relative {gap:.3e}",
                            direction.tolist(),
                            "kerr-schild",
                            handoffs[0],
                            CHART_FREQUENCY,
                            _camera_record(camera),
                        )
                    )
            for first, second in ((ks_a, bl_a), (ks_b, bl_b)):
                gap = _r_min_gap(first, second)
                if gap is None:
                    continue
                report.worst["r_min"] = max(report.worst.get("r_min", 0.0), gap)
                if gap > R_MIN_ABS * max(camera.M, 1.0):
                    report.fail(
                        Failure(
                            "r_min",
                            camera.name,
                            f"r_min gap {gap:.3e}",
                            direction.tolist(),
                            "kerr-schild",
                            handoffs[0],
                            R_MIN_ABS,
                            _camera_record(camera),
                        )
                    )

        if check_reference and (camera.model == "static" or camera.axial) and not camera.flat:
            try:
                reference = _reference_sky(camera, direction, dps)
            except Exception:
                # Quadrature can reject a near-axis or purely azimuthal
                # launch. The independent Radau Cartesian integration is
                # the fallback high-precision check for that ray.
                try:
                    _constants, tail = _radau_extended_sky(
                        ks, direction, handoffs[0], rtol, atol, camera
                    )
                except Exception:
                    tail = None
                if tail is None or ks_a.theta is None:
                    report.fail(
                        Failure(
                            "reference-error",
                            camera.name,
                            "quadrature and Radau fallback both failed",
                            direction.tolist(),
                            "reference",
                            handoffs[0],
                            ORDINARY_SKY,
                            _camera_record(camera),
                        )
                    )
                    continue
                scored = [(ks_a, handoffs[0])]
                if camera.axial:
                    scored.append((ks_b, handoffs[1]))
                for ray, handoff in scored:
                    if ray.theta is None:
                        report.fail(
                            Failure(
                                "reference-error",
                                camera.name,
                                "escaped ray has no sky direction",
                                direction.tolist(),
                                "reference",
                                handoff,
                                ORDINARY_SKY,
                                _camera_record(camera),
                            )
                        )
                        continue
                    angle = great_circle(ray.theta, ray.phi, tail["theta"], tail["phi"])
                    report.worst["reference"] = max(report.worst.get("reference", 0.0), angle)
                    if angle > ORDINARY_SKY:
                        report.fail(
                            Failure(
                                "reference-radau",
                                camera.name,
                                f"Radau sky {angle:.3e} rad",
                                direction.tolist(),
                                "radau",
                                handoff,
                                ORDINARY_SKY,
                                _camera_record(camera),
                            )
                        )
                continue
            if reference is None or reference["class"] != "escaped":
                report.fail(
                    Failure(
                        "reference-class",
                        camera.name,
                        f"reference class {None if reference is None else reference['class']}",
                        direction.tolist(),
                        "reference",
                        handoffs[0],
                        0.0,
                        _camera_record(camera),
                    )
                )
            else:
                scored = [(ks_a, handoffs[0])]
                if camera.axial:
                    scored.append((ks_b, handoffs[1]))
                for ray, handoff in scored:
                    if ray.theta is None:
                        report.fail(
                            Failure(
                                "reference-error",
                                camera.name,
                                "escaped ray has no sky direction",
                                direction.tolist(),
                                "reference",
                                handoff,
                                ORDINARY_SKY,
                                _camera_record(camera),
                            )
                        )
                        continue
                    angle = great_circle(
                        ray.theta, ray.phi, float(reference["theta"]), float(reference["phi"])
                    )
                    report.worst["reference"] = max(report.worst.get("reference", 0.0), angle)
                    if angle > ORDINARY_SKY:
                        report.fail(
                            Failure(
                                "reference",
                                camera.name,
                                f"reference sky {angle:.3e} rad",
                                direction.tolist(),
                                "reference",
                                handoff,
                                ORDINARY_SKY,
                                _camera_record(camera),
                            )
                        )

        if check_radau and ks_a.diagnostics is not None and ks_a.handoff_r is not None:
            try:
                constants, tail = _radau_extended_sky(
                    ks, direction, handoffs[0], rtol, atol, camera
                )
            except Exception:
                constants, tail = None, None
            if constants is None or tail is None or ks_a.theta is None:
                report.fail(
                    Failure(
                        "radau",
                        camera.name,
                        "Radau handoff or tail failed",
                        direction.tolist(),
                        "kerr-schild",
                        handoffs[0],
                        ORDINARY_SKY,
                        _camera_record(camera),
                    )
                )
            else:
                report.worst["radau_r"] = max(
                    report.worst.get("radau_r", 0.0), abs(constants.r - float(ks_a.handoff_r or 0.0))
                )
                angle = great_circle(ks_a.theta, ks_a.phi, tail["theta"], tail["phi"])
                report.worst["radau"] = max(report.worst.get("radau", 0.0), angle)
                if angle > ORDINARY_SKY:
                    report.fail(
                        Failure(
                            "radau-sky",
                            camera.name,
                            f"Radau sky {angle:.3e} rad",
                            direction.tolist(),
                            "radau",
                            handoffs[0],
                            ORDINARY_SKY,
                            _camera_record(camera),
                        )
                    )

    # Shadow locations: classified shell samples, including the signed
    # full-sky boundary when the camera sits inside the photon shell.
    shadow_mismatch = 0
    shadow_checked = 0
    if curve is not None and not camera.axial:
        step = max(1, len(curve) // (16 if curve_samples <= 128 else 32))
        for point in curve[::step]:
            shadow_checked += 1
            ks_class = _classify_ks(ks, point, backend=backend)
            bl_class = None if bl is None else _classify_bl(bl, point)
            if bl_class is not None and ks_class != bl_class:
                shadow_mismatch += 1
                report.class_disagreements.append(
                    {
                        "camera": camera.name,
                        "direction": np.asarray(point, dtype=float).tolist(),
                        "ks": ks_class,
                        "bl": bl_class,
                        "shadow": True,
                    }
                )
        if shadow_mismatch:
            report.fail(
                Failure(
                    "shadow",
                    camera.name,
                    f"{shadow_mismatch} shell mismatches in {shadow_checked} samples",
                    None,
                    "kerr-schild/boyer-lindquist",
                    handoffs[0],
                    SHADOW_EDGE,
                    _camera_record(camera),
                )
            )
        report.worst["shadow_mismatch"] = max(
            report.worst.get("shadow_mismatch", 0.0), float(shadow_mismatch)
        )

    pop = report.population.setdefault(
        camera.family,
        {
            "cameras": 0,
            "compared": 0,
            "ordinary_escaped": 0,
            "excluded": 0,
            "captured": 0,
            "critical": 0,
            "unresolved": 0,
        },
    )
    pop["cameras"] += 1
    pop["compared"] += compared
    pop["ordinary_escaped"] += ordinary
    pop["excluded"] += excluded
    pop["captured"] += captured
    pop["critical"] += critical
    pop["unresolved"] += unresolved


def _compare_aberration(
    report: Report, cameras: tuple[CameraSpec, ...], *, rtol, atol, samples: int, backend: str = BACKEND_PYTHON
) -> None:
    seeds = tuple(_unit(seed) for seed in ABERRATION_SEEDS)
    compared = 0
    excluded = 0
    for camera in cameras:
        event = _event(camera)
        zamo_ks = CartesianObserver.from_bl(event, "zamo")
        moving_ks = CartesianObserver.from_bl(event, camera.model, camera.beta)
        zamo_bl = Observer(event, "zamo")
        moving_bl = Observer(event, camera.model, camera.beta)
        curve = shell(zamo_bl, samples=samples)
        moving_curve, _ = aberrate(curve, moving_bl.beta)
        handoff = handoff_pair(camera.r)[0]
        local_compared = 0
        for seed in seeds:
            other, factor = aberrate(seed, moving_bl.beta)
            if not (_separated(seed, curve) and _separated(other, moving_curve)):
                excluded += 1
                report.exclusions.append(
                    {
                        "camera": camera.name,
                        "reason": "aberration-near-edge",
                        "direction": seed.tolist(),
                    }
                )
                continue
            for chart in (CHART_KERR_SCHILD, CHART_BOYER_LINDQUIST):
                first, g = trace(zamo_ks, seed, rtol, atol, chart=chart, handoff_r=handoff, backend=backend)
                second, h = trace(moving_ks, other, rtol, atol, chart=chart, handoff_r=handoff, backend=backend)
                if first.ray_class != second.ray_class:
                    report.class_disagreements.append(
                        {
                            "camera": camera.name,
                            "chart": chart,
                            "zamo": first.ray_class,
                            "moving": second.ray_class,
                            "direction": seed.tolist(),
                        }
                    )
                    report.fail(
                        Failure(
                            "aberration-class",
                            camera.name,
                            f"{chart} {first.ray_class} vs {second.ray_class}",
                            seed.tolist(),
                            chart,
                            handoff,
                            0.0,
                            _camera_record(camera),
                        )
                    )
                    continue
                if _integration_failed(first) or _integration_failed(second):
                    report.fail(
                        Failure(
                            "aberration-unresolved",
                            camera.name,
                            f"{chart} {first.ray_class} vs {second.ray_class}",
                            seed.tolist(),
                            chart,
                            handoff,
                            0.0,
                            _camera_record(camera),
                        )
                    )
                    continue
                if first.ray_class != "escaped":
                    continue
                angle = _sky_angle(first, second)
                freq = _rel_gap(float(h), float(factor) * float(g))
                report.worst["same_event_sky"] = max(report.worst.get("same_event_sky", 0.0), angle)
                report.worst["same_event_frequency"] = max(
                    report.worst.get("same_event_frequency", 0.0), freq
                )
                if angle > SAME_EVENT_SKY or freq > SAME_EVENT_FREQUENCY:
                    report.fail(
                        Failure(
                            "aberration",
                            camera.name,
                            f"{chart} sky {angle:.3e} freq {freq:.3e}",
                            seed.tolist(),
                            chart,
                            handoff,
                            SAME_EVENT_SKY,
                            _camera_record(camera),
                        )
                    )
                local_compared += 1
                compared += 1
        if local_compared == 0:
            report.fail(
                Failure(
                    "aberration-empty",
                    camera.name,
                    "no escaped same-event pairs",
                    None,
                    None,
                    handoff,
                    0.0,
                    _camera_record(camera),
                )
            )
    report.population["aberration"] = {"compared": compared, "excluded": excluded}


def _charge_symmetry(report: Report, *, rtol, atol, fast: bool, backend: str = BACKEND_PYTHON) -> None:
    pairs = (("RN_plus", "RN_minus"), ("KN_plus", "KN_minus"))
    cameras = {camera.name: camera for camera in (FAST_CAMERAS if fast else FULL_CAMERAS)}
    direction = _unit(FROZEN_DIRECTIONS[2])
    worst = 0.0
    for left, right in pairs:
        if left not in cameras or right not in cameras:
            continue
        skies = []
        for name in (left, right):
            ks, _ = _observers(cameras[name])
            ray, _g = trace(
                ks,
                direction,
                rtol,
                atol,
                chart=CHART_KERR_SCHILD,
                handoff_r=handoff_pair(cameras[name].r)[0],
                backend=backend,
            )
            skies.append(ray)
        if skies[0].ray_class != skies[1].ray_class:
            report.fail(
                Failure("charge-sign", left, f"{skies[0].ray_class} vs {skies[1].ray_class}")
            )
            continue
        if _integration_failed(skies[0]) or _integration_failed(skies[1]):
            report.fail(
                Failure(
                    "charge-sign",
                    left,
                    f"unresolved {skies[0].ray_class} vs {skies[1].ray_class}",
                    direction.tolist(),
                )
            )
            continue
        if skies[0].ray_class == "escaped":
            angle = _sky_angle(skies[0], skies[1])
            worst = max(worst, angle)
            if angle > ORDINARY_SKY:
                report.fail(Failure("charge-sign", left, f"sky {angle:.3e} rad", direction.tolist()))
    report.worst["charge_sign"] = worst


def _series_changes(report: Report, *, rtol, atol, fast: bool, backend: str = BACKEND_PYTHON) -> None:
    cameras = {camera.name: camera for camera in (FAST_CAMERAS if fast else FULL_CAMERAS)}
    direction = _unit((0.4, 0.2, 0.8944271909999159))
    groups = (
        ("spin-series", ("spin_0", "spin_0.5", "spin_0.9") if not fast else ("spin_0.5",)),
        ("charge-series", ("charge_0", "charge_0.4", "charge_0.8") if not fast else ("charge_0.8",)),
    )
    for family, names in groups:
        skies = []
        for name in names:
            camera = cameras.get(name)
            if camera is None:
                continue
            ks, _ = _observers(camera)
            ray, _g = trace(
                ks, direction, rtol, atol, handoff_r=handoff_pair(camera.r)[0], backend=backend
            )
            if _integration_failed(ray):
                report.fail(
                    Failure(
                        family,
                        name,
                        f"unresolved series ray {ray.ray_class}",
                        direction.tolist(),
                        "kerr-schild",
                        handoff_pair(camera.r)[0],
                        0.0,
                        _camera_record(camera),
                    )
                )
                continue
            if ray.ray_class == "escaped":
                skies.append((name, ray.theta, ray.phi))
        if family == "spin-series" and not fast and len(skies) >= 2:
            gap = great_circle(skies[0][1], skies[0][2], skies[-1][1], skies[-1][2])
            report.worst["spin_series_gap"] = gap
            if gap < 1e-4:
                report.fail(Failure("spin-series", family, f"spin change left sky unmoved {gap:.3e}"))
        if family == "charge-series" and not fast and len(skies) >= 2:
            gap = great_circle(skies[0][1], skies[0][2], skies[-1][1], skies[-1][2])
            report.worst["charge_series_gap"] = gap
            if gap < 1e-4:
                report.fail(Failure("charge-series", family, f"charge change left sky unmoved {gap:.3e}"))


def _near_extremal_regressions(
    report: Report, *, rtol: float, atol: float, fast: bool, backend: str = BACKEND_PYTHON
) -> None:
    """Score the #31 two-turn rays, with the documented Cartesian winding limit."""
    a, charge = 0.8, 0.599999999999999
    values = (2.2,) if fast else (2.2, 2.06, 2.0500002, 2.0500001)
    geometry = Geometry(1.0, a, charge)
    ks_event = bl_to_ks(geometry, BLEvent(0.0, 10.0, math.pi / 2, 0.0))
    jac = jacobian_bl_to_ks(geometry, 10.0, math.pi / 2, 0.0)
    camera = CartesianObserver(geometry, ks_event.x, ks_event.y, ks_event.z, "zamo", T=ks_event.T)
    for angular in values:
        pr = math.sqrt(radial_value(1.0, a, 1.0, angular, 0.0, 10.0, charge)) / sigma_delta(
            1.0, a, 10.0, 0.0, charge
        )[1]
        p_ks = transform_covector_bl_to_ks(jac, np.array([-1.0, pr, 0.0, angular]))
        ks_ray = backend_trace_launch(camera, p_ks, rtol=rtol, atol=atol, backend=backend)
        launch = PhotonLaunch(-1.0, pr, 0.0, angular, 1.0, angular, 0.0, (angular - a) ** 2, angular, 0.0)
        bl_ray = bl_trace_launch(1.0, a, 10.0, math.pi / 2, 0.0, launch, rtol=rtol, atol=atol, charge=charge)
        limited = _conditioning_limited(
            CameraSpec("near_extremal", "near-extremal", 1.0, a, 10.0, math.pi / 2, charge=charge),
            bl_ray.turn,
        )
        record = {
            "camera": "near_extremal",
            "L": angular,
            "ks": ks_ray.ray_class,
            "bl": bl_ray.ray_class,
            "ks_failure": ks_ray.failure,
            "turn": bl_ray.turn,
            "conditioning_limited": limited,
        }
        if ks_ray.ray_class == bl_ray.ray_class == "escaped":
            angle = _sky_angle(ks_ray, bl_ray)
            report.worst["near_extremal_sky"] = max(report.worst.get("near_extremal_sky", 0.0), angle)
            limit = ORDINARY_SKY
            if bl_ray.turn is not None:
                horizon = outer_horizon(1.0, a, charge)
                if (bl_ray.turn - horizon) <= NEAR_EXTREMAL_SKY_GAP:
                    limit = NEAR_EXTREMAL_SKY
            if angle > limit:
                report.fail(Failure("near-extremal", "near_extremal", f"L={angular} sky {angle:.3e}"))
            continue
        if limited and ks_ray.ray_class == "unresolved" and bl_ray.ray_class == "escaped":
            report.conditioning.append(record)
            report.class_disagreements.append(record)
            continue
        report.class_disagreements.append(record)
        report.fail(
            Failure(
                "near-extremal",
                "near_extremal",
                f"L={angular} KS {ks_ray.ray_class} BL {bl_ray.ray_class}",
            )
        )


def validate(
    *,
    fast: bool = False,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    backend: str = BACKEND_PYTHON,
) -> Report:
    """Run the frozen cross-chart comparison."""
    backend = require_backend(backend)
    sample = sample_manifest(fast=fast)
    sample["backend"] = backend
    report = Report(
        sample=sample,
        limits={
            "ordinary_sky_rad": ORDINARY_SKY,
            "shadow_edge_rad": SHADOW_EDGE,
            "near_edge_exclusion_deg": NEAR_EDGE_EXCLUSION_DEG,
            "same_event_sky_rad": SAME_EVENT_SKY,
            "same_event_frequency": SAME_EVENT_FREQUENCY,
            "chart_frequency": CHART_FREQUENCY,
            "r_min": R_MIN_ABS,
            "null": NULL_LIMIT,
            "near_extremal_horizon_gap": NEAR_EXTREMAL_HORIZON_GAP,
            "near_extremal_sky_gap": NEAR_EXTREMAL_SKY_GAP,
            "near_extremal_sky_rad": NEAR_EXTREMAL_SKY,
        },
        notes=[
            NEAR_EXTREMAL_NOTE,
            "Near-edge rays within 0.1° of the critical curve are excluded from the ordinary 1e-8 sky comparison and scored separately at the 1e-7 rad shadow-edge limit.",
            "Cameras inside the photon shell use the signed full-sky ZAMO boundary, aberrated into the observer frame when needed.",
            "Captured Kerr–Schild samples stop at a proven no-return radius outside r₊.",
        ],
    )
    cameras = FAST_CAMERAS if fast else FULL_CAMERAS
    indices = FAST_DIRECTION_INDEX if fast else FULL_DIRECTION_INDEX
    directions = tuple(_unit(FROZEN_DIRECTIONS[i]) for i in indices)
    curve_samples = 64 if fast else 256
    dps = 20 if fast else 30
    for camera in cameras:
        _compare_camera(
            report,
            camera,
            directions,
            rtol=rtol,
            atol=atol,
            curve_samples=curve_samples,
            check_reference=True,
            check_radau=not fast and camera.family in ("preset", "charge", "inner-shell"),
            dps=dps,
            backend=backend,
        )
    _compare_aberration(
        report,
        FAST_ABERRATION_EVENTS if fast else ABERRATION_EVENTS,
        rtol=rtol,
        atol=atol,
        samples=curve_samples,
        backend=backend,
    )
    _charge_symmetry(report, rtol=rtol, atol=atol, fast=fast, backend=backend)
    _series_changes(report, rtol=rtol, atol=atol, fast=fast, backend=backend)
    _near_extremal_regressions(report, rtol=rtol, atol=atol, fast=fast, backend=backend)

    if fast:
        from simularity.ks.axial import axial_observer, check_circular_shadow, check_v3, check_v5

        observer = axial_observer(C7_AXIAL)
        axial_results = [
            check_circular_shadow(observer, n_psi=8, backend=backend),
            check_v3(observer, south=False, dps=20, backend=backend),
            check_v5(observer, backend=backend),
        ]
        sequence = inclination_sequence(n_psi=4, backend=backend)
    else:
        axial_results = run_axial_checks(C7_AXIAL, backend=backend)
        sequence = inclination_sequence(backend=backend)
    report.axial = {
        "checks": [
            {"name": item.name, "passed": item.passed, "detail": item.detail}
            for item in axial_results
        ]
    }
    if not all(item.passed for item in axial_results):
        report.fail(Failure("axial", "C7_axial", "exact-axis checks failed"))
    report.c7_sequence = sequence
    sky_gaps = [row["sky_gap"] for row in sequence]
    if not (sky_gaps[0] > sky_gaps[1] > sky_gaps[2] > sky_gaps[3] and sky_gaps[3] == 0.0):
        report.fail(Failure("c7-sequence", "C7", f"inclination gaps {sky_gaps}"))
    report.passed = report.passed and not report.failures
    return report


def _human(report: Report) -> str:
    lines = [
        "# Cartesian cross-chart validation",
        "",
        f"Sample: `{report.sample.get('name')}`",
        f"Backend: `{report.sample.get('backend', 'python')}`",
        f"Result: {'PASS' if report.passed else 'FAIL'}",
        "",
        "## Limits",
        "",
    ]
    for key, value in report.limits.items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Conditioning", "", NEAR_EXTREMAL_NOTE, ""])
    lines.extend(["## Population", ""])
    for family, counts in report.population.items():
        packed = ", ".join(f"{key}={value}" for key, value in counts.items())
        lines.append(f"- {family}: {packed}")
    lines.extend(["", "## Worst errors", ""])
    if report.worst:
        for key, value in report.worst.items():
            lines.append(f"- {key}: {value:.6g}")
    else:
        lines.append("- none recorded")
    lines.extend(
        [
            "",
            f"Edge exclusions: {len(report.exclusions)}",
            f"Class disagreements: {len(report.class_disagreements)}",
            f"Conditioning-limited disagreements: {len(report.conditioning)}",
            f"Failures: {len(report.failures)}",
            "",
            "## Exact-axis checks",
            "",
        ]
    )
    for item in report.axial.get("checks", []):
        flag = "PASS" if item["passed"] else "FAIL"
        lines.append(f"- {flag} {item['name']}: {item['detail']}")
    lines.extend(["", "## C7 convergence sequence", ""])
    lines.append("theta_deg  radius_gap  sky_gap")
    for row in report.c7_sequence:
        lines.append(
            f"{row['theta_deg']:.3f}  {row['radius_gap']:.3e}  {row['sky_gap']:.3e}"
        )
    if report.class_disagreements:
        lines.extend(["", "## Class disagreements", ""])
        for item in report.class_disagreements:
            lines.append(f"- {json.dumps(item, sort_keys=True)}")
    if report.failures:
        lines.extend(["", "## Failures", ""])
        for item in report.failures:
            lines.append(f"- {json.dumps(item, sort_keys=True)}")
    return "\n".join(lines) + "\n"


def write_report(report: Report, markdown: Path, payload: Path) -> None:
    markdown.parent.mkdir(parents=True, exist_ok=True)
    payload.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(_human(report))
    payload.write_text(json.dumps(asdict(report), indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="run the CI-sized frozen sample")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "cross_chart.md")
    parser.add_argument("--json", type=Path, default=ROOT / "reports" / "cross_chart.json")
    parser.add_argument("--rtol", type=float, default=VALIDATION_RTOL)
    parser.add_argument("--atol", type=float, default=VALIDATION_ATOL)
    parser.add_argument("--backend", choices=("python", "cpp"), default="python")
    args = parser.parse_args(argv)
    report = validate(fast=args.fast, rtol=args.rtol, atol=args.atol, backend=args.backend)
    write_report(report, args.output, args.json)
    print(_human(report), end="")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
