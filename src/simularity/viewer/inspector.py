"""On-demand single-ray pixel inspector for loaded ``.npz`` archives.

Given integer pixel coordinates ``(x, y)`` — column ``x`` and row ``y``
from the top — the inspector rebuilds the camera from embedded
``config_json``, re-traces that ray with step history, and reports
classification, closest approach, winding, coordinate travel time,
redshift, solver residuals and retrace verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simularity.engine_provenance import application_provenance
from simularity.disc.disc import ThinDisc
from simularity.disc.trace import trace_disc_hit
from simularity.ks.backend import native_module, native_observer
from simularity.ks.charts import KSEvent, ks_to_bl
from simularity.ks.geometry import (
    axial_angular_momentum,
    inverse_metric,
    kerr_radius,
    killing_energy,
    time_shift,
)
from simularity.ks.trace import constants_from_ks
from simularity.ks.render import trace
from simularity.manifest import LoadedArchive, ManifestError, retrace_verification
from simularity.sequence.runner import renderer_provenance
from simularity.sequence.schema import GRMHD_HEATING_KEYS
from simularity.viewer.archive import (
    as_archive,
    camera_from_config,
    image_shape,
    is_sequence_frame,
    pixel_direction,
    pixel_pinhole,
    resolve_pixel,
)

_PARITY_RTOL = 1e-8
_PARITY_ATOL = 1e-10


@dataclass(frozen=True)
class RayHistory:
    """Sampled trajectory of one re-traced camera ray."""

    lam: np.ndarray
    r: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    t: np.ndarray
    cartesian: np.ndarray
    momentum: np.ndarray


@dataclass(frozen=True)
class PixelInspection:
    """Structured single-ray report for one archive pixel."""

    column: int
    row: int
    pinhole_x: float
    pinhole_y: float
    ray_class: str
    r_min: float | None
    delta_phi: float | None
    winding_turns: float | None
    delta_t: float | None
    g: float | None
    theta: float | None
    phi: float | None
    hit: bool | None
    hit_r: float | None
    hit_phi: float | None
    order: int | None
    mu_em: float | None
    g_inf: float | None
    null_residual: float | None
    energy_drift: float | None
    angular_momentum_drift: float | None
    verification: str
    history: RayHistory
    archive_values: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def current_retrace_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Identity of the solver that would re-trace this archive now."""
    return {
        "backend": "cpp",
        "rtol": config.get("rtol"),
        "atol": config.get("atol"),
        "provenance": (
            renderer_provenance("cpp")
            if is_sequence_frame(config)
            else application_provenance("cpp")
        ),
    }


def _finite_or_none(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _close(left, right) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    left_nan = isinstance(left, float) and math.isnan(left)
    right_nan = isinstance(right, float) and math.isnan(right)
    if left_nan or right_nan:
        return left_nan and right_nan
    try:
        return bool(np.isclose(float(left), float(right), rtol=_PARITY_RTOL, atol=_PARITY_ATOL, equal_nan=True))
    except (TypeError, ValueError):
        return left == right


def _archive_pixel_values(archive: LoadedArchive, column: int, row: int) -> dict[str, Any]:
    values = {}
    for name, array in archive.arrays.items():
        if name in {"config_json", "manifest_json"}:
            continue
        data = np.asarray(array)
        if data.ndim >= 2 and data.shape[0] > row and data.shape[1] > column:
            item = data[row, column]
            if np.asarray(item).shape == ():
                values[name] = item.item() if hasattr(item, "item") else item
            else:
                values[name] = np.asarray(item)
    return values


def _sample_bl(geometry, state: np.ndarray) -> tuple[float, float, float, float]:
    event = KSEvent(float(state[0]), float(state[1]), float(state[2]), float(state[3]))
    try:
        bl = ks_to_bl(geometry, event)
        return bl.r, bl.theta, bl.phi, bl.t
    except ValueError:
        radius = kerr_radius(event.x, event.y, event.z, geometry.a)
        if event.x == 0.0 and event.y == 0.0:
            theta = 0.0 if event.z >= 0.0 else math.pi
        else:
            sin_th = math.sqrt((event.x * event.x + event.y * event.y) / (radius * radius + geometry.a * geometry.a))
            theta = math.atan2(sin_th, max(-1.0, min(1.0, event.z / radius)))
        time = event.T if geometry.flat else event.T - time_shift(geometry, radius)
        return radius, theta, math.nan, time


def _null_residual(geometry, state: np.ndarray) -> float:
    p = np.asarray(state[4:], dtype=float)
    ginv = inverse_metric(geometry, float(state[1]), float(state[2]), float(state[3]))
    return abs(float(p @ ginv @ p))


def _diagnostics_from_samples(
    geometry,
    state0: np.ndarray,
    samples: np.ndarray,
    lam: np.ndarray,
) -> tuple[RayHistory, dict[str, float | None]]:
    radii = []
    thetas = []
    phis = []
    times = []
    residuals = []
    energies = []
    momenta = []
    e0 = killing_energy(state0[4:])
    l0 = axial_angular_momentum(state0[4:], float(state0[1]), float(state0[2]))
    for state in samples:
        radius, theta, phi, time = _sample_bl(geometry, state)
        radii.append(radius)
        thetas.append(theta)
        phis.append(phi)
        times.append(time)
        residuals.append(_null_residual(geometry, state))
        energies.append(killing_energy(state[4:]))
        momenta.append(axial_angular_momentum(state[4:], float(state[1]), float(state[2])))

    phi_arr = np.asarray(phis, dtype=float)
    finite_phi = np.isfinite(phi_arr)
    if np.count_nonzero(finite_phi) >= 2:
        unwrapped = np.array(phi_arr, copy=True)
        unwrapped[finite_phi] = np.unwrap(phi_arr[finite_phi])
        delta_phi = float(unwrapped[finite_phi][-1] - unwrapped[finite_phi][0])
    else:
        delta_phi = None
    t_arr = np.asarray(times, dtype=float)
    delta_t = float(t_arr[-1] - t_arr[0]) if t_arr.size else None
    r_arr = np.asarray(radii, dtype=float)
    history = RayHistory(
        lam=np.asarray(lam, dtype=float),
        r=r_arr,
        theta=np.asarray(thetas, dtype=float),
        phi=phi_arr,
        t=t_arr,
        cartesian=np.asarray(samples[:, :4], dtype=float),
        momentum=np.asarray(samples[:, 4:], dtype=float),
    )
    diagnostics = {
        "r_min": float(np.nanmin(r_arr)) if r_arr.size else None,
        "delta_phi": delta_phi,
        "winding_turns": None if delta_phi is None else delta_phi / math.tau,
        "delta_t": delta_t,
        "null_residual": float(np.max(residuals)) if residuals else None,
        "energy_drift": float(np.max(np.abs(np.asarray(energies) - e0))) if energies else None,
        "angular_momentum_drift": float(np.max(np.abs(np.asarray(momenta) - l0))) if momenta else None,
    }
    return history, diagnostics


def _native_ray_history(camera, direction, disc, *, rtol, atol):
    """Use the actual retained native trajectory, never a SciPy re-solve."""
    native = native_module()
    observer = native_observer(camera)
    if disc is None:
        payload = native.trace_observer_history(
            observer, direction, rtol=rtol, atol=atol, sample_captured=True)
        detail = {
            "source": "GRITE",
            "asymptotic_tail_not_sampled": bool(payload["asymptotic_tail_not_sampled"]),
        }
    else:
        payload = native.trace_disc_observer_history(
            observer, direction, disc.M, disc.a_star, disc.r_out, rtol=rtol, atol=atol)
        detail = {
            "source": "GRITE",
            "contains_artificial_nudge": bool(payload["contains_artificial_nudge"]),
        }
    samples = np.asarray(payload["states"], dtype=float)
    affine = np.asarray(payload["affine"], dtype=float)
    if (affine.ndim != 1 or len(affine) == 0
            or samples.shape != (len(affine), 8)
            or not np.isfinite(samples).all() or not np.isfinite(affine).all()
            or affine[0] != 0.0 or np.any(np.diff(affine) <= 0.0)):
        raise RuntimeError("GRITE returned an invalid accepted ray history")
    detail["launch_only"] = len(affine) == 1
    history, diagnostics = _diagnostics_from_samples(camera.geometry, samples[0], samples, affine)
    return history, diagnostics, detail, payload["result"]


def _parity_ok(archive_values: dict[str, Any], inspection_values: dict[str, Any]) -> bool:
    if "ray_class" in archive_values:
        if str(archive_values["ray_class"]) != str(inspection_values.get("ray_class")):
            return False
        if str(archive_values["ray_class"]) == "escaped":
            for key in ("g", "theta", "phi"):
                if key in archive_values and not _close(archive_values[key], inspection_values.get(key)):
                    return False
        elif "g" in archive_values:
            archived_g = archive_values["g"]
            if archived_g is not None and not (
                isinstance(archived_g, float) and math.isnan(float(archived_g))
            ):
                if not _close(archived_g, inspection_values.get("g")):
                    return False
    if "hit" in archive_values:
        if bool(archive_values["hit"]) != bool(inspection_values.get("hit")):
            return False
        if "order" in archive_values and int(archive_values["order"]) != int(inspection_values.get("order") or 0):
            return False
        if bool(archive_values["hit"]):
            for key, other in (("g", "g"), ("r", "hit_r"), ("phi", "hit_phi"), ("mu_em", "mu_em"), ("g_inf", "g_inf")):
                if key in archive_values and not _close(archive_values[key], inspection_values.get(other)):
                    return False
    if "g_sky" in archive_values and "g" not in archive_values:
        if not _close(archive_values["g_sky"], inspection_values.get("g")):
            return False
    return True


def inspect_pixel(
    archive: LoadedArchive | str | Path,
    pixel: tuple[int, int] | None = None,
    *,
    col: int | None = None,
    row: int | None = None,
    x: int | None = None,
    y: int | None = None,
) -> PixelInspection:
    """Re-trace one archive pixel and report the ray diagnostics.

    ``pixel=(x, y)`` uses image coordinates: ``x`` is the integer column
    and ``y`` is the integer row from the top. Keyword ``col``/``row`` or
    ``x``/``y`` are equivalent. Arrays are indexed ``[row, column]``.
    """
    loaded = as_archive(archive)
    column, row_index = resolve_pixel(loaded, pixel, col=col, row=row, x=x, y=y)
    config = loaded.config
    camera = camera_from_config(config)
    direction = pixel_direction(loaded, column, row_index)
    pinhole_x, pinhole_y = pixel_pinhole(loaded, column, row_index)
    archive_backend = str(config.get("backend", "python"))
    backend = "cpp"
    legacy_retrace = archive_backend != backend
    rtol = float(config.get("rtol", 1e-8))
    atol = float(config.get("atol", 1e-10))
    archive_values = _archive_pixel_values(loaded, column, row_index)

    disc = None
    if is_sequence_frame(config):
        disc_settings = config["scene"].get("disc", {})
        disc_enabled = disc_settings.get("enabled", False)
        disc_outer_radius = float(disc_settings.get("r_out", 20.0))
    else:
        disc_enabled = bool(config.get("disc"))
        disc_outer_radius = float(config.get("disc_r_out", 20.0))
    if disc_enabled or "thin_disc" in loaded.capabilities:
        geometry = camera.geometry
        if geometry.charge != 0.0:
            raise ManifestError("thin-disc retrace requires charge == 0")
        if geometry.M <= 0.0:
            raise ManifestError("thin-disc retrace requires positive geometric mass")
        disc = ThinDisc(geometry.M, geometry.a / geometry.M, disc_outer_radius)

    result, g_trace = trace(
        camera,
        direction,
        rtol,
        atol,
        sample_captured=True,
        backend=backend,
    )
    ray_class = result.ray_class
    theta = result.theta
    phi = result.phi
    g = float(g_trace) if g_trace is not None else math.nan

    hit = None
    hit_r = None
    hit_phi = None
    order = None
    mu_em = None
    g_inf = None
    if disc is not None:
        record = trace_disc_hit(
            camera,
            direction,
            disc,
            rtol=rtol,
            atol=atol,
            backend=backend,
        )
        hit = bool(record.hit)
        order = int(record.order)
        if record.hit:
            hit_r = record.r
            hit_phi = record.phi
            g = record.g
            mu_em = record.mu_em
            g_inf = record.g_inf
        else:
            g = math.nan
    history, diagnostics, history_meta, recorded = _native_ray_history(
        camera, direction, disc, rtol=rtol, atol=atol)
    history_unverified = history_meta["launch_only"] or bool(history_meta.get("contains_artificial_nudge"))
    if disc is None:
        history_unverified |= recorded["ray_class"] != ray_class or bool(recorded.get("failure"))
    else:
        history_unverified |= bool(recorded["hit"]) != hit or int(recorded["order"]) != order
        if hit:
            history_unverified |= not _close(recorded["r"], hit_r) or not _close(recorded["g"], g)
        else:
            history_unverified |= recorded["status"] != "miss"
    history_meta["archive_backend"] = archive_backend
    if diagnostics["r_min"] is None and result.r_min is not None:
        diagnostics["r_min"] = result.r_min

    inspection_values = {
        "ray_class": ray_class,
        "g": g,
        "theta": theta,
        "phi": phi,
        "hit": hit,
        "hit_r": hit_r,
        "hit_phi": hit_phi,
        "order": order,
        "mu_em": mu_em,
        "g_inf": g_inf,
    }
    current_identity = current_retrace_identity(config)
    provenance = retrace_verification(config, current_identity)
    if is_sequence_frame(config) and config.get("provenance") != current_identity["provenance"]:
        provenance = "unverified"
    transfer = None
    if "volumetric_synchrotron" in loaded.capabilities:
        from simularity.viewer.volumetric import retrace_volume_pixel

        size = config.get("size")
        grmhd = config.get("scene", {}).get("grmhd", {})
        source = (loaded.manifest.get("physical_scale") or {}).get("grmhd_source", {})
        if type(size) is not int or image_shape(loaded) != (size, size):
            transfer = {"status": "unverified", "reason": "archive shape differs from the saved transfer grid"}
        elif all(key in grmhd for key in GRMHD_HEATING_KEYS) and any(
            key not in source or source[key] != grmhd[key] for key in GRMHD_HEATING_KEYS
        ):
            transfer = {"status": "unverified", "reason": "GRMHD heating provenance differs between archive config and manifest"}
        else:
            transfer = retrace_volume_pixel(config, camera, column, row_index)
        if transfer["status"] == "replayed":
            # Intensity and tau can be many orders of magnitude below one;
            # an absolute 1e-10 floor would falsely certify near-zero values.
            keys = ("specific_intensity_cgs", "optical_depth")
            transfer["status"] = "matched" if all(
                key in archive_values and math.isclose(
                    transfer[key], float(archive_values[key]), rel_tol=_PARITY_RTOL, abs_tol=0.0
                )
                for key in keys
            ) else "mismatch"
    if transfer is not None and transfer["status"] == "unverified":
        # A geometry-only retrace is still useful, but cannot provide a
        # parity verdict for an incompatible or unpinned transfer model.
        verification = "unverified"
    elif not _parity_ok(archive_values, inspection_values) or (
        transfer is not None and transfer["status"] == "mismatch"
    ):
        verification = "mismatch"
    elif legacy_retrace or history_unverified or (transfer is not None and transfer["status"] != "matched"):
        verification = "unverified"
    elif "physical_sky" in loaded.capabilities:
        # The pixel's integrated radiance depends on the finite footprint and
        # catalogue, not just the centre ray's frequency shift and direction.
        verification = "unverified"
    else:
        verification = provenance

    return PixelInspection(
        column=column,
        row=row_index,
        pinhole_x=pinhole_x,
        pinhole_y=pinhole_y,
        ray_class=ray_class,
        r_min=diagnostics["r_min"],
        delta_phi=diagnostics["delta_phi"],
        winding_turns=diagnostics["winding_turns"],
        delta_t=diagnostics["delta_t"],
        g=_finite_or_none(g) if g is not None and not (isinstance(g, float) and math.isnan(g)) else (math.nan if g is not None else None),
        theta=_finite_or_none(theta),
        phi=_finite_or_none(phi),
        hit=hit,
        hit_r=_finite_or_none(hit_r),
        hit_phi=_finite_or_none(hit_phi),
        order=order,
        mu_em=_finite_or_none(mu_em),
        g_inf=_finite_or_none(g_inf),
        null_residual=diagnostics["null_residual"],
        energy_drift=diagnostics["energy_drift"],
        angular_momentum_drift=diagnostics["angular_momentum_drift"],
        verification=verification,
        history=history,
        archive_values=archive_values,
        metadata={
            "backend": backend,
            "rtol": rtol,
            "atol": atol,
            "disc": disc is not None,
            "image_shape": image_shape(loaded),
            "ray_history": history_meta,
            **({"transfer_retrace": transfer} if transfer is not None else {}),
        },
    )
