"""Moving cameras. Sky directions point opposite the physical photon momentum."""

import json
from dataclasses import asdict
from math import cos, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image

from simularity.bl.geodesic.angles import angles_from_cartesian
from simularity.bl.geodesic.board import sky_colour
from simularity.bl.geodesic.camera import pinhole_xy
from simularity.bl.geodesic.integrator import SCIPY_VERSION, TraceResult
from simularity.bl.geodesic.potentials import CRITICAL_REL, RayClass
from simularity.bl.geodesic.render_identity import cache_provenance
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.geodesic.trace import trace_launch

FIELDS = ("theta", "phi", "g", "g4", "temperature_ratio")


def trace(
    observer,
    direction,
    rtol=VALIDATION_RTOL,
    atol=VALIDATION_ATOL,
    *,
    handoff_r=None,
    sample_captured=False,
    lam_max=1.0e6,
):
    e = observer.event
    p = observer.launch(direction)
    if e.M == 0:
        # Straight Cartesian line, including rays through the chart origin.
        st, ct, sp, cp = sin(e.theta), cos(e.theta), sin(e.phi), cos(e.phi)
        basis = np.array(
            [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0]]
        )
        source = -np.array([p.p_r, p.p_theta, p.L]) / observer.scale
        t, f = angles_from_cartesian(*(source @ basis))
        result = TraceResult("escaped", t, f, E=p.E, L=p.L, Q=p.Q, K=p.K)
    else:
        try:
            extra = {}
            if handoff_r is not None:
                extra["handoff_r"] = handoff_r
            if sample_captured:
                extra["sample_captured"] = sample_captured
            if lam_max != 1.0e6:
                extra["lam_max"] = lam_max
            result = trace_launch(
                e.M, e.a, e.r, e.theta, e.phi, p, rtol, atol, charge=e.charge, **extra
            )
        except (
            ArithmeticError,
            RuntimeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as err:
            result = TraceResult("unresolved", failure=str(err))
    if result.failure or (
        result.ray_class == "escaped"
        and (
            result.theta is None
            or result.phi is None
            or p.E <= 0
            or not np.isfinite([result.theta, result.phi, p.E]).all()
        )
    ):
        result.ray_class = "unresolved"
    # The frame launch fixes -p.u_obs = 1. Never divide for a masked ray.
    return result, 1 / p.E if result.ray_class == "escaped" else np.nan


def render(
    observer, size, fov, *, outward=False, rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL
):
    if not 0 < fov < pi or size < 1:
        raise ValueError("expected a positive size and 0 < fov < pi")
    shape = (size, size)
    arrays = {k: np.full(shape, np.nan) for k in FIELDS}
    arrays["ray_class"] = np.empty(shape, dtype="U10")
    arrays["rgb"] = np.empty((*shape, 3), dtype=np.uint8)
    sign = 1 if outward else -1
    for j, i in np.ndindex(shape):
        x, y = pinhole_xy(i, j, size, size, fov)
        n = np.array([sign, -y, -sign * x])
        ray, g = trace(observer, n / np.linalg.norm(n), rtol, atol)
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
    outward=False,
    rtol=VALIDATION_RTOL,
    atol=VALIDATION_ATOL,
    resume=True,
):
    """One identity and atomic field archive for every resolution and tolerance."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "fields.npz"
    provenance = cache_provenance()
    identity = {
        "schema": 2,
        "commit": provenance["commit"],
        "version": provenance["version"],
        "code": provenance["code"],
        "scipy": SCIPY_VERSION,
        "event": asdict(observer.event),
        "model": observer.model,
        "beta": observer.beta.tolist(),
        "size": size,
        "fov": fov,
        "outward": outward,
        "rtol": rtol,
        "atol": atol,
        "critical_rel": CRITICAL_REL,
        "emission": "uniform static infinity",
        "intensity_inf": 1.0,
        "temperature_inf": 1.0,
    }
    key = json.dumps(identity, sort_keys=True)
    data = None
    if resume and archive.exists():
        with np.load(archive, allow_pickle=False) as cached:
            if cached["identity"].item() == key and not np.any(
                cached["ray_class"] == "unresolved"
            ):
                data = {k: cached[k] for k in (*FIELDS, "rgb", "ray_class")}
    if data is None:
        data = render(observer, size, fov, outward=outward, rtol=rtol, atol=atol)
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
