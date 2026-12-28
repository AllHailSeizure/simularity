"""Cartesian camera traces, masked frequency fields and chart-aware caches.

The frequency convention matches the Boyer–Lindquist solver: escaped rays record
``g = ν_obs / ν_∞ = 1 / E`` when the launch is normalised to
``-p · u_obs = 1``. Captured, critical and unresolved rays are masked
with NaN. Cached archives record the chart, charge, camera and
integration settings; changing chart or charge invalidates reuse.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from math import pi
from pathlib import Path

import numpy as np
from PIL import Image

from simularity.bl.geodesic.board import sky_colour
from simularity.bl.geodesic.camera import pinhole_xy
from simularity.bl.geodesic.potentials import RayClass
from simularity.bl.geodesic.render_identity import cache_provenance, code_identity
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.observer.observer import Observer
from simularity.ks.backend import (
    BACKEND_CPP,
    BACKEND_PYTHON,
    default_workers,
    native_module,
    native_engine_provenance,
    require_backend,
    results_from_batch,
    trace_batch,
)
from simularity.ks.backend import trace_observer as backend_trace_observer
from simularity.ks.camera import CartesianObserver, pinhole_view
from simularity.ks.integrator import SCIPY_VERSION
from simularity.ks.trace import (
    CHART_BOYER_LINDQUIST,
    CHART_KERR_SCHILD,
    CHARTS,
    CartesianTraceResult,
    _as_cartesian_observer,
)

FIELDS = ("theta", "phi", "g", "g4", "temperature_ratio")


def _cartesian_code_identity() -> str:
    """Hash both solver domains so edits invalidate cached frames."""
    return code_identity(domains=("bl", "ks"))


def _native_engine_identity() -> str:
    """Hash the loaded native extension so a rebuilt C++ engine invalidates caches."""
    import hashlib

    native = native_module()
    path = getattr(native, "__file__", None)
    if not path:
        raise RuntimeError("backend='cpp' requires a loadable simularity.ks._native extension")
    digest = hashlib.sha256()
    digest.update(Path(path).name.encode())
    digest.update(b"\0")
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trace(
    observer,
    direction,
    rtol=VALIDATION_RTOL,
    atol=VALIDATION_ATOL,
    *,
    chart: str = CHART_KERR_SCHILD,
    handoff_r: float | None = None,
    sample_captured: bool = False,
    nfev_max: int = 250_000,
    backend: str = BACKEND_CPP,
):
    """Trace one camera ray. Returns ``(result, g)`` with ``g`` masked unless escaped."""
    if chart not in CHARTS:
        raise ValueError("chart must be 'kerr-schild' or 'boyer-lindquist'")
    backend = require_backend(backend)
    if backend == BACKEND_CPP and chart == CHART_BOYER_LINDQUIST:
        raise ValueError("GRITE traces the Kerr-Schild chart, not the Boyer-Lindquist reference")
    try:
        result = backend_trace_observer(
            observer,
            direction,
            chart=chart,
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            sample_captured=sample_captured,
            nfev_max=nfev_max,
            backend=backend,
        )
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as err:
        result = CartesianTraceResult("unresolved", failure=str(err), chart=chart)
    energy = result.E
    if result.failure or (
        result.ray_class == "escaped"
        and (
            result.theta is None
            or result.phi is None
            or energy <= 0.0
            or not np.isfinite([result.theta, result.phi, energy]).all()
        )
    ):
        result.ray_class = "unresolved"
    g = 1.0 / energy if result.ray_class == "escaped" else np.nan
    return result, g


def _camera_identity(observer) -> dict:
    if isinstance(observer, CartesianObserver):
        event = {
            "M": observer.geometry.M,
            "a": observer.geometry.a,
            "charge": observer.geometry.charge,
            "T": observer.event.T,
            "x": observer.event.x,
            "y": observer.event.y,
            "z": observer.event.z,
            "r": observer.r,
        }
        if observer.bl_event is not None:
            event["bl"] = asdict(observer.bl_event)
        identity = {
            "event": event,
            "model": observer.model,
            "beta": np.asarray(observer.beta, dtype=float).tolist(),
            "roll": float(getattr(observer, "roll", 0.0)),
        }
        if getattr(observer, "stored_ks", False):
            identity["frame"] = observer.frame.tolist()
            identity["interior_stop"] = observer.interior_stop
        return identity
    if isinstance(observer, Observer):
        return {
            "event": asdict(observer.event),
            "model": observer.model,
            "beta": observer.beta.tolist(),
        }
    raise TypeError("observer must be a CartesianObserver or simularity.bl.observer.observer.Observer")


def render_identity(
    observer,
    size: int,
    fov: float,
    *,
    chart: str,
    outward: bool,
    rtol: float,
    atol: float,
    handoff_r: float | None,
    backend: str = BACKEND_CPP,
) -> dict:
    if backend == BACKEND_CPP and chart == CHART_BOYER_LINDQUIST:
        raise ValueError("GRITE traces the Kerr-Schild chart, not the Boyer-Lindquist reference")
    provenance = cache_provenance()
    identity = {
        "schema": 2,
        "commit": provenance["commit"],
        "version": provenance["version"],
        "code": _cartesian_code_identity(),
        "scipy": SCIPY_VERSION,
        "chart": chart,
        "backend": backend,
        "camera": _camera_identity(observer),
        "size": size,
        "fov": fov,
        "outward": outward,
        "rtol": rtol,
        "atol": atol,
        "handoff_r": handoff_r,
        "emission": "uniform static infinity",
        "intensity_inf": 1.0,
        "temperature_inf": 1.0,
    }
    if backend == BACKEND_CPP and chart == CHART_KERR_SCHILD:
        identity["native"] = _native_engine_identity()
        identity["grite"] = native_engine_provenance()
    return identity


def render(
    observer,
    size,
    fov,
    *,
    chart: str = CHART_KERR_SCHILD,
    outward=False,
    yaw: float = 0.0,
    rtol=VALIDATION_RTOL,
    atol=VALIDATION_ATOL,
    handoff_r: float | None = None,
    backend: str = BACKEND_CPP,
    workers: int | None = None,
):
    if not 0 < fov < pi or size < 1:
        raise ValueError("expected a positive size and 0 < fov < pi")
    if chart not in CHARTS:
        raise ValueError("chart must be 'kerr-schild' or 'boyer-lindquist'")
    backend = require_backend(backend)
    if backend == BACKEND_CPP and chart == CHART_BOYER_LINDQUIST:
        raise ValueError("GRITE traces the Kerr-Schild chart, not the Boyer-Lindquist reference")
    camera = observer if chart == CHART_BOYER_LINDQUIST else _as_cartesian_observer(observer)
    shape = (size, size)
    arrays = {k: np.full(shape, np.nan) for k in FIELDS}
    arrays["ray_class"] = np.empty(shape, dtype="U10")
    arrays["rgb"] = np.empty((*shape, 3), dtype=np.uint8)
    if backend == "cpp" and chart == CHART_KERR_SCHILD:
        directions = np.empty((size * size, 3), dtype=float)
        index = 0
        for j, i in np.ndindex(shape):
            x, y = pinhole_xy(i, j, size, size, fov)
            directions[index] = pinhole_view(x, y, outward=outward, yaw=yaw)
            index += 1
        batch = trace_batch(
            camera,
            directions,
            workers=default_workers(workers),
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            backend=backend,
        )
        rays = results_from_batch(batch)
        index = 0
        for j, i in np.ndindex(shape):
            ray = rays[index]
            g = 1.0 / ray.E if ray.ray_class == "escaped" and ray.E else np.nan
            if ray.failure or (
                ray.ray_class == "escaped"
                and (
                    ray.theta is None
                    or ray.phi is None
                    or ray.E <= 0.0
                    or not np.isfinite([ray.theta, ray.phi, ray.E]).all()
                )
            ):
                ray.ray_class = "unresolved"
                g = np.nan
            arrays["ray_class"][j, i] = ray.ray_class
            arrays["rgb"][j, i] = sky_colour(ray.theta, ray.phi, ray.ray_class)
            if ray.ray_class == "escaped":
                for key, value in zip(FIELDS, (ray.theta, ray.phi, g, g**4, g)):
                    arrays[key][j, i] = value
            index += 1
        # Keep the batch integration counts so callers can report measured work
        # without tracing the frame a second time.
        arrays["n_steps"] = np.asarray(batch["n_steps"], dtype=int)
        arrays["n_eval"] = np.asarray(batch["n_eval"], dtype=int)
        return arrays
    if workers is not None:
        default_workers(workers)
    for j, i in np.ndindex(shape):
        x, y = pinhole_xy(i, j, size, size, fov)
        ray, g = trace(
            camera,
            pinhole_view(x, y, outward=outward, yaw=yaw),
            rtol,
            atol,
            chart=chart,
            handoff_r=handoff_r,
            backend=backend,
        )
        arrays["ray_class"][j, i] = ray.ray_class
        arrays["rgb"][j, i] = sky_colour(ray.theta, ray.phi, ray.ray_class)
        if ray.ray_class == "escaped":
            for key, value in zip(FIELDS, (ray.theta, ray.phi, g, g**4, g)):
                arrays[key][j, i] = value
    return arrays


def export(
    directory,
    observer,
    size,
    fov,
    *,
    chart: str = CHART_KERR_SCHILD,
    outward=False,
    rtol=VALIDATION_RTOL,
    atol=VALIDATION_ATOL,
    handoff_r: float | None = None,
    resume=True,
    backend: str = BACKEND_CPP,
    workers: int | None = None,
):
    """Write a masked float64 archive whose identity includes chart and charge."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "fields.npz"
    identity = render_identity(
        observer,
        size,
        fov,
        chart=chart,
        outward=outward,
        rtol=rtol,
        atol=atol,
        handoff_r=handoff_r,
        backend=backend,
    )
    key = json.dumps(identity, sort_keys=True)
    data = None
    if resume and archive.exists():
        with np.load(archive, allow_pickle=False) as cached:
            if cached["identity"].item() == key and not np.any(cached["ray_class"] == "unresolved"):
                data = {k: cached[k] for k in (*FIELDS, "rgb", "ray_class")}
    if data is None:
        data = render(
            observer,
            size,
            fov,
            chart=chart,
            outward=outward,
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            backend=backend,
            workers=workers,
        )
        temp = folder / "pending.npz"
        np.savez_compressed(temp, identity=key, **data)
        temp.replace(archive)
    Image.fromarray(data["rgb"]).save(folder / "checkerboard.png")
    counts = {c.value: int(np.sum(data["ray_class"] == c.value)) for c in RayClass}
    metadata = {"identity": identity, "counts": counts, "ranges": {}}
    for field in FIELDS[2:]:
        values = data[field]
        mask = np.isfinite(values)
        rgb = np.zeros((*values.shape, 3), dtype=np.uint8)
        if mask.any():
            lo, hi = values[mask].min(), values[mask].max()
            metadata["ranges"][field] = [lo, hi]
            x = (values[mask] - lo) / (hi - lo) if hi > lo else np.full(mask.sum(), 0.5)
            rgb[mask] = 255 * np.column_stack((x, 1 - abs(2 * x - 1), 1 - x))
        Image.fromarray(rgb).save(folder / (field + ".png"))
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return data
