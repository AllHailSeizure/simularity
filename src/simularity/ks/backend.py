"""Backend selection for the Cartesian tracer.

``backend="python"`` is the NumPy/SciPy reference. ``backend="cpp"`` uses the
C++20 engine in ``simularity.ks._native``. Unknown names raise ``ValueError``.
"""

from __future__ import annotations

import math
import os

import numpy as np

from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.ks.camera import CartesianObserver
from simularity.ks.integrator import CartesianDiagnostics
from simularity.ks.trace import (
    CHART_BOYER_LINDQUIST,
    CHART_KERR_SCHILD,
    CHARTS,
    CartesianTraceResult,
    _as_cartesian_observer,
    trace_launch as python_trace_launch,
    trace_observer as python_trace_observer,
)

BACKEND_PYTHON = "python"
BACKEND_CPP = "cpp"
BACKENDS = (BACKEND_PYTHON, BACKEND_CPP)


def require_backend(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError("backend must be 'python' or 'cpp'")
    return backend


def default_workers(requested: int | None = None) -> int:
    if requested is not None:
        if requested < 1:
            raise ValueError("workers must be at least 1")
        return int(requested)
    return os.cpu_count() or 1


def native_module():
    try:
        import simularity.ks._native as native
    except ImportError as err:
        raise ImportError("backend='cpp' requires the compiled simularity.ks._native extension") from err
    return native


def native_engine_provenance() -> dict[str, str]:
    """Identify and verify the actual loaded, bundled GRITE binary."""
    import json
    import re
    from pathlib import Path

    native = native_module()
    version = getattr(native, "grite_version", None)
    revision = getattr(native, "grite_revision", None)
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise RuntimeError("loaded GRITE extension has no valid engine version")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError("loaded GRITE extension has no pinned source revision")
    pin_path = Path(native.__file__).resolve().parents[1] / "grite" / "PIN.json"
    try:
        pin = json.loads(pin_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("installed GRITE source pin is missing or invalid") from exc
    if (not isinstance(pin, dict) or pin.get("schema_version") != 1
            or pin.get("upstream") != "https://github.com/AllHailSeizure/grite"
            or pin.get("commit") != revision):
        raise RuntimeError("loaded GRITE binary does not match installed source pin")
    return {"name": "GRITE", "version": version, "revision": revision}


def native_observer(observer):
    """Convert a Python camera into the matching ``simularity.ks._native.CartesianObserver``."""
    native = native_module()
    if isinstance(observer, native.CartesianObserver):
        return observer
    camera = _as_cartesian_observer(observer)
    geometry = native.Geometry(camera.geometry.M, camera.geometry.a, camera.geometry.charge)
    if getattr(camera, "stored_ks", False):
        restore = getattr(native.CartesianObserver, "from_ks", None)
        if restore is None:
            raise ValueError("this native engine does not support stored KS tetrads; use backend='python'")
        margin = None
        if camera.interior_stop is not None and not camera.geometry.extremal():
            margin = camera.interior_stop - camera.geometry.horizons()[1]
        return restore(geometry, camera.event.T, camera.event.x, camera.event.y,
                       camera.event.z, np.asarray(camera.frame, dtype=float), margin)
    beta = None
    if camera.model == "boost":
        beta = np.asarray(camera.beta, dtype=float)
    # Use the Cartesian event directly. Round-tripping through a recovered
    # Boyer–Lindquist φ can shift the Kerr–Schild coordinates and change a
    # near-extremal handoff.
    return native.CartesianObserver(
        geometry,
        camera.event.x,
        camera.event.y,
        camera.event.z,
        camera.model,
        beta,
        camera.event.T,
        float(getattr(camera, "roll", 0.0)),
    )


def _optional_float(value):
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def result_from_native(payload: dict, *, chart: str = CHART_KERR_SCHILD) -> CartesianTraceResult:
    diagnostics = None
    raw = payload.get("diagnostics")
    if raw is not None:
        diagnostics = CartesianDiagnostics(
            rtol_requested=float(raw["rtol_requested"]),
            rtol_effective=float(raw["rtol_effective"]),
            atol=[float(raw["atol"])],
            scipy_version="C++20",
            orientation=str(raw["orientation"]),
            n_steps=int(raw["n_steps"]),
            n_eval=int(raw["n_eval"]),
            samples=int(raw["samples"]),
            null_max=float(raw["null_max"]),
            e_max_abs=float(raw["e_max_abs"]),
            l_max_abs=float(raw["l_max_abs"]),
            q_max_abs=float(raw["q_max_abs"]),
            e0=float(raw["e0"]),
            l0=float(raw["l0"]),
            q0=float(raw["q0"]),
            r_min=float(raw["r_min"]) if "r_min" in raw else math.inf,
        )
    turn = _optional_float(payload.get("turn"))
    return CartesianTraceResult(
        ray_class=str(payload["ray_class"]),
        theta=_optional_float(payload.get("theta")),
        phi=_optional_float(payload.get("phi")),
        turn=turn,
        handoff_r=_optional_float(payload.get("handoff_r")),
        handoff_theta=_optional_float(payload.get("handoff_theta")),
        handoff_phi=_optional_float(payload.get("handoff_phi")),
        handoff_p_theta=_optional_float(payload.get("handoff_p_theta")),
        failure=payload.get("failure"),
        diagnostics=diagnostics,
        E=float(payload.get("E") or 0.0),
        L=float(payload.get("L") or 0.0),
        Q=float(payload.get("Q") or 0.0),
        K=float(payload.get("K") or 0.0),
        chart=chart,
        sample_r=_optional_float(payload.get("sample_r")),
        sample_state=None
        if payload.get("sample_state") is None
        else np.asarray(payload["sample_state"], dtype=float),
        r_min=_optional_float(payload.get("r_min")),
    )


def _batch_value(batch: dict, key: str, index: int, default):
    values = batch.get(key)
    if values is None:
        return default
    return values[index]


def _result_from_batch_row(batch: dict, index: int) -> CartesianTraceResult:
    diagnostics = None
    if "n_eval" in batch or "n_steps" in batch:
        n_eval = int(_batch_value(batch, "n_eval", index, 0))
        n_steps = int(_batch_value(batch, "n_steps", index, 0))
        if n_eval > 0:
            diagnostics = CartesianDiagnostics(
                rtol_requested=0.0,
                rtol_effective=0.0,
                atol=[0.0],
                scipy_version="SciPy" if batch.get("backend") == BACKEND_PYTHON else "C++20",
                orientation="backward",
                n_steps=n_steps,
                n_eval=n_eval,
                null_max=float(_batch_value(batch, "null_max", index, 0.0)),
                e_max_abs=float(_batch_value(batch, "e_max_abs", index, 0.0)),
                l_max_abs=float(_batch_value(batch, "l_max_abs", index, 0.0)),
                q_max_abs=float(_batch_value(batch, "q_max_abs", index, 0.0)),
                r_min=float(_batch_value(batch, "r_min", index, math.inf)),
            )
            if not math.isfinite(diagnostics.r_min):
                diagnostics.r_min = math.inf
    failure = _batch_value(batch, "failure", index, None)
    if failure is not None:
        failure = str(failure)
    turn = _optional_float(_batch_value(batch, "turn", index, None))
    return CartesianTraceResult(
        ray_class=str(batch["ray_class"][index]),
        theta=_optional_float(_batch_value(batch, "theta", index, None)),
        phi=_optional_float(_batch_value(batch, "phi", index, None)),
        turn=turn,
        failure=failure,
        diagnostics=diagnostics,
        E=float(_batch_value(batch, "E", index, 0.0)),
        L=float(_batch_value(batch, "L", index, 0.0)),
        Q=float(_batch_value(batch, "Q", index, 0.0)),
        K=float(_batch_value(batch, "K", index, 0.0)),
        chart=CHART_KERR_SCHILD,
        r_min=_optional_float(_batch_value(batch, "r_min", index, None)),
    )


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
    backend: str = BACKEND_CPP,
) -> CartesianTraceResult:
    backend = require_backend(backend)
    if chart not in CHARTS:
        raise ValueError("chart must be 'kerr-schild' or 'boyer-lindquist'")
    if chart == CHART_BOYER_LINDQUIST and backend == BACKEND_CPP:
        raise ValueError("GRITE traces the Kerr-Schild chart; Boyer-Lindquist reference verification belongs in GRITE development tooling")
    if backend == BACKEND_PYTHON:
        return python_trace_observer(
            observer,
            direction,
            chart=chart,
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            sample_captured=sample_captured,
            lam_max=lam_max,
            nfev_max=nfev_max,
        )
    native = native_module()
    camera = native_observer(observer)
    payload = native.trace_observer(
        camera,
        np.asarray(direction, dtype=float),
        rtol=rtol,
        atol=atol,
        handoff_r=handoff_r,
        sample_captured=sample_captured,
        lam_max=lam_max,
        nfev_max=nfev_max,
    )
    return result_from_native(payload)


def trace_launch(
    observer,
    p_cov,
    *,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    handoff_r: float | None = None,
    sample_captured: bool = False,
    lam_max: float = 1.0e6,
    nfev_max: int = 250_000,
    backend: str = BACKEND_CPP,
) -> CartesianTraceResult:
    backend = require_backend(backend)
    if backend == BACKEND_PYTHON:
        camera = observer if isinstance(observer, CartesianObserver) else _as_cartesian_observer(observer)
        return python_trace_launch(
            camera,
            p_cov,
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            sample_captured=sample_captured,
            lam_max=lam_max,
            nfev_max=nfev_max,
        )
    native = native_module()
    payload = native.trace_launch(
        native_observer(observer),
        np.asarray(p_cov, dtype=float),
        rtol=rtol,
        atol=atol,
        handoff_r=handoff_r,
        sample_captured=sample_captured,
        lam_max=lam_max,
        nfev_max=nfev_max,
    )
    return result_from_native(payload)


def trace_batch(
    observer,
    directions,
    *,
    workers: int | None = None,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    handoff_r: float | None = None,
    sample_captured: bool = False,
    lam_max: float = 1.0e6,
    nfev_max: int = 250_000,
    backend: str = BACKEND_CPP,
) -> dict:
    """Trace many local directions. ``backend='python'`` stays serial and independent."""
    backend = require_backend(backend)
    packed = np.asarray(directions, dtype=float)
    if packed.ndim == 1:
        packed = packed.reshape(1, 3)
    if packed.ndim != 2 or packed.shape[1] != 3:
        raise ValueError("directions must have shape (N, 3)")
    if backend == BACKEND_PYTHON:
        rays = [
            python_trace_observer(
                observer,
                packed[i],
                rtol=rtol,
                atol=atol,
                handoff_r=handoff_r,
                sample_captured=sample_captured,
                lam_max=lam_max,
                nfev_max=nfev_max,
            )
            for i in range(packed.shape[0])
        ]
        n = len(rays)
        nan = float("nan")

        def _diag(ray, name, default=0.0):
            if ray.diagnostics is None:
                return default
            return getattr(ray.diagnostics, name, default)

        return {
            "ray_class": np.array([ray.ray_class for ray in rays], dtype="U10"),
            "theta": np.array([nan if ray.theta is None else ray.theta for ray in rays], dtype=float),
            "phi": np.array([nan if ray.phi is None else ray.phi for ray in rays], dtype=float),
            "frequency": np.array(
                [
                    (1.0 / ray.E) if ray.ray_class == "escaped" and ray.E else nan
                    for ray in rays
                ],
                dtype=float,
            ),
            "r_min": np.array(
                [nan if ray.r_min is None else ray.r_min for ray in rays],
                dtype=float,
            ),
            "turn": np.array([nan if ray.turn is None else ray.turn for ray in rays], dtype=float),
            "E": np.array([ray.E for ray in rays], dtype=float),
            "L": np.array([ray.L for ray in rays], dtype=float),
            "Q": np.array([ray.Q for ray in rays], dtype=float),
            "K": np.array([ray.K for ray in rays], dtype=float),
            "n_steps": np.array([int(_diag(ray, "n_steps", 0)) for ray in rays], dtype=int),
            "n_eval": np.array([int(_diag(ray, "n_eval", 0)) for ray in rays], dtype=int),
            "null_max": np.array([float(_diag(ray, "null_max", 0.0)) for ray in rays], dtype=float),
            "e_max_abs": np.array([float(_diag(ray, "e_max_abs", 0.0)) for ray in rays], dtype=float),
            "l_max_abs": np.array([float(_diag(ray, "l_max_abs", 0.0)) for ray in rays], dtype=float),
            "q_max_abs": np.array([float(_diag(ray, "q_max_abs", 0.0)) for ray in rays], dtype=float),
            "failure": [ray.failure for ray in rays],
            "workers": 1,
            "backend": backend,
            "n": n,
        }
    native = native_module()
    workers = default_workers(workers)
    batch = native.trace_batch(
        native_observer(observer),
        packed,
        workers=workers,
        rtol=rtol,
        atol=atol,
        handoff_r=handoff_r,
        sample_captured=sample_captured,
        lam_max=lam_max,
        nfev_max=nfev_max,
    )
    batch["backend"] = backend
    batch["n"] = int(packed.shape[0])
    return batch


def results_from_batch(batch: dict) -> list[CartesianTraceResult]:
    return [_result_from_batch_row(batch, i) for i in range(len(batch["ray_class"]))]
