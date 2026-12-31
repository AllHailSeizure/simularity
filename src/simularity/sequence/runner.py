"""Resumable per-frame sequence executor.

Each frame is restored from the stored ingoing Kerr-Schild camera and
written as an independent ``frame_XXXXX/fields.npz`` archive. Restarts
skip frames whose archives still match the resolved frame configuration
and re-render missing, partial or corrupt frames through a temporary
file and atomic rename.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from zipfile import BadZipFile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

import numpy as np

from simularity.bl.geodesic.render_identity import code_identity, package_version, source_commit
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.ks.backend import BACKENDS, BACKEND_CPP, native_engine_provenance
from simularity.ks.camera import CartesianObserver
from simularity.ks.integrator import SCIPY_VERSION
from simularity.ks.render import _native_engine_identity, render
from simularity.launcher import (
    _atomic_write_json, _read_text_with_retry, _replace_with_retry, notify_commit,
)
from simularity.manifest import (
    CONFIG_SIDECAR_NAME,
    FIELDS_ARCHIVE_NAME,
    ManifestError,
    build_manifest,
    dumps_manifest,
    load_archive,
    required_capability_fields,
)
from simularity.sequence.schema import (
    GRMHD_CALIBRATION_KEYS,
    GRMHD_HEATING_MODEL,
    GRMHD_SPECIES_KEYS,
    SequenceError,
    parse_sequence_json,
    resolve_scene_paths,
    validate_grmhd_heating,
    validate_sequence,
)
from simularity.sequence.state import check_tetrad_orthonormal, scene_geometry

SEQUENCE_STATUS_NAME = "sequence_status.json"
SEQUENCE_CONFIG_NAME = "sequence.json"
SEQUENCE_LOG_NAME = "sequence.log"
FRAME_DIR_PREFIX = "frame_"
STATUS_SCHEMA_VERSION = 1
STATUS_STATES = ("queued", "running", "completed", "failed")
FRAME_CONFIG_SCHEMA_VERSION = 1

RENDER_DEFAULTS = {
    "size": None,
    "fov": 60.0,
    "yaw": 0.0,
    "backend": "cpp",
    "rtol": VALIDATION_RTOL,
    "atol": VALIDATION_ATOL,
    "workers": 1,
}


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def frame_directory_name(index: int) -> str:
    """Return the canonical per-frame directory name."""
    if type(index) is not int or index < 0:
        raise SequenceError("frame index must be a non-negative integer")
    return f"{FRAME_DIR_PREFIX}{index:05d}"


def frame_directory(output_dir: str | Path, index: int) -> Path:
    """Return ``output_dir/frame_XXXXX`` for one sequence index."""
    return Path(output_dir) / frame_directory_name(index)


def resolve_render_settings(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate sequence-wide render settings."""
    settings = dict(RENDER_DEFAULTS)
    if overrides:
        unknown = set(overrides) - set(RENDER_DEFAULTS)
        if unknown:
            raise SequenceError(f"unknown render settings: {', '.join(sorted(unknown))}")
        settings.update({key: overrides[key] for key in overrides if overrides[key] is not None})
    size = settings["size"]
    workers = settings["workers"]
    if size is None:
        raise SequenceError("an explicit sequence render size is required (--size)")
    if type(size) is not int or size < 1:
        raise SequenceError("size must be a positive integer")
    if type(workers) is not int or workers < 1:
        raise SequenceError("workers must be a positive integer")
    for key in ("fov", "yaw", "rtol", "atol"):
        value = settings[key]
        if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value):
            raise SequenceError(f"{key} must be a finite number")
        settings[key] = float(value)
    if not 0.0 < settings["fov"] < 180.0:
        raise SequenceError("fov must be strictly between 0 and 180 degrees")
    if min(settings["rtol"], settings["atol"]) <= 0.0:
        raise SequenceError("rtol and atol must be positive")
    if settings["backend"] not in BACKENDS:
        raise SequenceError(f"backend must be one of {', '.join(BACKENDS)}")
    return settings


def load_sequence_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a sequence document from disk."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SequenceError(f"cannot read sequence config: {config_path}") from exc
    return resolve_sequence_paths(parse_sequence_json(text), base=config_path.resolve().parent)


def resolve_sequence_paths(document: dict[str, Any], *, base: Path) -> dict[str, Any]:
    """Make asset paths absolute before relocating a sequence to its output directory."""
    for frame in document["frames"]:
        frame["scene"] = resolve_scene_paths(frame["scene"], base=base)
    return document


def camera_from_frame(frame: Mapping[str, Any]) -> CartesianObserver:
    """Rebuild the stored ingoing Kerr-Schild camera for one frame."""
    check_tetrad_orthonormal(frame)
    geometry = scene_geometry(frame["scene"])
    tetrad = np.vstack(
        [np.asarray(frame[key], dtype=float) for key in ("u_ks", "e1_ks", "e2_ks", "e3_ks")]
    )
    return CartesianObserver.from_ks(
        geometry,
        frame["x"],
        frame["y"],
        frame["z"],
        tetrad,
        T=frame["T"],
    )


def renderer_provenance(backend: str) -> dict[str, Any]:
    """Identify the actual renderer, including dirty source and native builds."""
    provenance = {
        "package": "simularity",
        "version": package_version(),
        "commit": source_commit(),
        "code": code_identity(domains=("bl", "ks", "disc", "transfer", "reference", "sequence", "sky", "instruments")),
        "scipy": SCIPY_VERSION,
        "numpy": np.__version__,
    }
    if backend == BACKEND_CPP:
        provenance["native"] = _native_engine_identity()
        provenance["grite"] = native_engine_provenance()
    return provenance


def _resolved_grmhd_scene(scene: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve current heating defaults for a new render, never for replay."""
    resolved = dict(scene)
    if "grmhd" in scene:
        from simularity.transfer.grmhd.plasma import GAMMA_ELECTRON, GAMMA_PROTON

        grmhd = dict(scene["grmhd"])
        grmhd.setdefault("heating_model", GRMHD_HEATING_MODEL)
        grmhd.setdefault("gamma_proton", GAMMA_PROTON)
        grmhd.setdefault("gamma_electron", GAMMA_ELECTRON)
        grmhd.update(validate_grmhd_heating(grmhd, required=True))
        resolved["grmhd"] = grmhd
    return resolved


def frame_config(
    frame: Mapping[str, Any],
    *,
    index: int,
    settings: Mapping[str, Any],
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the embedded ``config_json`` for one sequence frame."""
    config = {
        "schema_version": FRAME_CONFIG_SCHEMA_VERSION,
        "frame_index": index,
        "T": frame["T"],
        "x": frame["x"],
        "y": frame["y"],
        "z": frame["z"],
        "u_ks": list(frame["u_ks"]),
        "e1_ks": list(frame["e1_ks"]),
        "e2_ks": list(frame["e2_ks"]),
        "e3_ks": list(frame["e3_ks"]),
        "scene": _resolved_grmhd_scene(frame["scene"]),
        "size": settings["size"],
        "fov": settings["fov"],
        "yaw": settings["yaw"],
        "backend": settings["backend"],
        "rtol": settings["rtol"],
        "atol": settings["atol"],
        "workers": settings["workers"],
        "provenance": (
            renderer_provenance(settings["backend"]) if provenance is None else dict(provenance)
        ),
    }
    if "grmhd" in frame["scene"]:
        config["grmhd_sha256"] = _dump_sha256(Path(frame["scene"]["grmhd"]["path"]))
    if frame["scene"].get("sky"):
        from simularity.sequence.sky import asset_identity, refinement_settings
        config["sky_sha256"] = asset_identity(frame["scene"]["sky"])
        config["sky_refinement"] = refinement_settings(frame["scene"]["sky"])
    return config


def read_sequence_status(directory: str | Path) -> dict[str, Any]:
    """Read ``sequence_status.json`` from a sequence output directory."""
    path = Path(directory) / SEQUENCE_STATUS_NAME
    try:
        payload = json.loads(_read_text_with_retry(path))
    except (OSError, json.JSONDecodeError) as exc:
        raise SequenceError("sequence_status.json must be a readable JSON object") from exc
    if not isinstance(payload, dict):
        raise SequenceError("sequence_status.json must be a JSON object")
    return payload


def write_sequence_status(directory: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically replace ``sequence_status.json``."""
    directory = Path(directory)
    state = payload.get("state")
    if state not in STATUS_STATES:
        raise SequenceError(f"sequence status state must be one of {', '.join(STATUS_STATES)}")
    record = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "state": state,
        "n_frames": int(payload["n_frames"]),
        "completed_frames": [int(index) for index in payload.get("completed_frames", [])],
        "failed_frames": [int(index) for index in payload.get("failed_frames", [])],
        "current_frame": payload.get("current_frame"),
        "output_dir": str(directory),
        "config_path": str(directory / SEQUENCE_CONFIG_NAME),
        "log_path": str(directory / SEQUENCE_LOG_NAME),
        "pid": payload.get("pid"),
        "error": payload.get("error"),
        "started_at": payload.get("started_at"),
        "updated_at": payload.get("updated_at") or utc_now(),
        "finished_at": payload.get("finished_at"),
    }
    _atomic_write_json(directory / SEQUENCE_STATUS_NAME, record)
    return record


def frame_archive_is_valid(directory: str | Path, expected_config: Mapping[str, Any]) -> bool:
    """True when a frame archive is complete and matches ``expected_config``."""
    directory = Path(directory)
    archive = directory / FIELDS_ARCHIVE_NAME
    sidecar = directory / CONFIG_SIDECAR_NAME
    if not archive.is_file() or not sidecar.is_file():
        return False
    try:
        loaded = load_archive(directory)
    except (ManifestError, OSError, ValueError, BadZipFile, EOFError):
        return False
    if loaded.legacy:
        return False
    if loaded.sidecar_config != loaded.config:
        return False
    if loaded.config != dict(expected_config):
        return False
    scene = expected_config["scene"]
    capabilities = _scene_capabilities(scene)
    if loaded.capabilities != capabilities:
        return False
    if loaded.manifest.get("physical_scale") != _physical_scale(expected_config):
        return False
    size = expected_config["size"]
    required = {name for capability in capabilities for name in required_capability_fields(capability)}
    scalar_fields = {"fov", "camera_radius"}
    xyz_fields = {"rgb", "sky_radiance_xyz"}
    index_fields = set()
    if "physical_sky" in capabilities:
        from simularity.sequence.sky import (
            SKY_GRID_FIELDS, SKY_XYZ_FIELDS, SKY_COUNT_FIELDS, SKY_INDEX_FIELDS,
        )
        required.update((*SKY_GRID_FIELDS, *SKY_XYZ_FIELDS, *SKY_COUNT_FIELDS, *SKY_INDEX_FIELDS))
        scalar_fields.update(SKY_COUNT_FIELDS)
        xyz_fields.update(SKY_XYZ_FIELDS)
        index_fields.update(SKY_INDEX_FIELDS)
    for name in required:
        if name not in loaded.arrays or name not in loaded.fields:
            return False
        shape = loaded.arrays[name].shape
        if name in index_fields:
            if len(shape) != 1:
                return False
            continue
        expected_shape = (() if name in scalar_fields else
                          (size, size, 3) if name in xyz_fields else (size, size))
        if shape != expected_shape:
            return False
    return True


def _disc_enabled(scene: Mapping[str, Any]) -> bool:
    disc = scene.get("disc")
    return isinstance(disc, Mapping) and disc.get("enabled") is True


def _scene_capabilities(scene: Mapping[str, Any]) -> tuple[str, ...]:
    if scene.get("sky"):
        from simularity.sequence.sky import CAPABILITIES
        return CAPABILITIES
    if "grmhd" in scene:
        return ("volumetric_synchrotron",)
    return ("thin_disc",) if _disc_enabled(scene) else ("geodesic",)


def _physical_scale(config: Mapping[str, Any]) -> dict[str, Any] | None:
    scene = config["scene"]
    if scene.get("sky"):
        from simularity.sequence.sky import physical_scale
        return physical_scale(scene["sky"], config["sky_sha256"])
    if "grmhd" not in scene:
        return None
    grmhd = scene["grmhd"]
    return {
        "M_solar": grmhd["mass_msun"],
        "distance_pc": grmhd["distance_pc"],
        "freq_hz": grmhd["freq_hz"],
        "grmhd_source": {
            "filename": Path(grmhd["path"]).name,
            "R_high": grmhd["r_high"],
            "R_low": grmhd["r_low"],
            "sigma_cut": grmhd["sigma_cut"],
            **validate_grmhd_heating(grmhd),
        },
    }


def _require_renderable_scene(scene: Mapping[str, Any]) -> None:
    if scene.get("sky"):
        if _disc_enabled(scene) or "grmhd" in scene:
            raise SequenceError("combined physical-sky and thin-disc/GRMHD transfer is not supported")
        from simularity.sequence.sky import asset_paths
        asset_paths(scene["sky"])
    grmhd = scene.get("grmhd")
    if not isinstance(grmhd, Mapping):
        return
    path = Path(str(grmhd["path"]))
    if not path.is_file():
        raise SequenceError(f"GRMHD dump is missing: {path}")
    missing = [key for key in GRMHD_CALIBRATION_KEYS if key not in grmhd]
    if missing:
        raise SequenceError("GRMHD transfer requires explicit calibration: " + ", ".join(missing))
    if _disc_enabled(scene):
        raise SequenceError("combined thin-disc and GRMHD transfer is not supported")


def _dump_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _render_grmhd(camera, grmhd, size, fov, options):
    from simularity.transfer.camera import render_medium_image
    from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
    from simularity.transfer.grmhd.manifest import volumetric_field_arrays
    from simularity.transfer.units import PARSEC_CM

    geometry = camera.geometry
    if geometry.M <= 0.0 or geometry.charge != 0.0:
        raise SequenceError("GRMHD transfer requires uncharged Kerr geometry with positive mass")
    if camera.r < 100.0 * geometry.M:
        raise SequenceError("GRMHD transfer requires a far-field camera at r >= 100 M")
    plasma = GrmhdPlasma.from_file(
        grmhd["path"],
        geometry=geometry,
        **{key: grmhd[key] for key in (
            "mass_msun", "m_unit_g", "r_high", "r_low", "sigma_cut", *GRMHD_SPECIES_KEYS
        )},
    )
    if camera.r <= plasma.dump.r_out * geometry.M:
        raise SequenceError("GRMHD camera must lie outside the dump's outer radius")
    if "time" in grmhd:
        if plasma.dump.time is None or not math.isclose(
            plasma.dump.time, grmhd["time"], rel_tol=1e-12, abs_tol=1e-12
        ):
            raise SequenceError("GRMHD dump header time does not match the sequence frame")
    # Rotate radial/azimuthal tetrad rows instead of dropping yaw: this is
    # exactly pinhole_view's rotation and preserves the archived camera.
    yaw = options.pop("yaw")
    if yaw:
        angle = math.remainder(yaw, math.tau)
        c, s = (-1.0, 0.0) if abs(angle) == math.pi else (math.cos(angle), math.sin(angle))
        tetrad = camera.frame.copy()
        tetrad[1] = c * camera.frame[1] - s * camera.frame[3]
        tetrad[3] = s * camera.frame[1] + c * camera.frame[3]
        camera = CartesianObserver.from_ks(
            geometry, camera.event.x, camera.event.y, camera.event.z,
            tetrad, T=camera.event.T,
        )
    # The transfer API uses a linear impact-parameter FOV. At finite
    # camera radius this conversion reproduces the angular pinhole grid.
    fov_m = 2.0 * camera.r * math.tan(fov / 2.0)
    image = render_medium_image(
        camera, GrmhdMedium(plasma), size=size, fov_m=fov_m,
        r_g_cm=plasma.units.r_g_cm,
        distance_cm=grmhd["distance_pc"] * PARSEC_CM,
        nu_obs_hz=grmhd["freq_hz"], **options,
    )
    return volumetric_field_arrays(image.intensity_nu, image.optical_depth)


def render_frame_fields(frame: Mapping[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Trace one stored Kerr-Schild frame and return arrays plus capabilities."""
    _require_renderable_scene(frame["scene"])
    camera = camera_from_frame(frame)
    size = int(settings["size"])
    fov = math.radians(float(settings["fov"]))
    options = {key: settings[key] for key in ("backend", "rtol", "atol", "workers")}
    options["yaw"] = math.radians(float(settings["yaw"]))
    scene = _resolved_grmhd_scene(frame["scene"])
    if scene.get("sky"):
        from simularity.sequence.sky import render_sky_fields
        return render_sky_fields(camera, scene["sky"], size, fov, options)
    if "grmhd" in scene:
        return _render_grmhd(camera, scene["grmhd"], size, fov, options), ["volumetric_synchrotron"]
    if _disc_enabled(scene):
        charge = float(scene.get("charge", 0.0))
        if charge != 0.0:
            raise SequenceError("thin disc requires charge == 0")
        mass = float(scene.get("M", 1.0))
        spin = float(scene.get("spin", 0.0))
        if mass <= 0.0:
            raise SequenceError("thin disc requires positive mass")
        r_out = float(scene.get("disc", {}).get("r_out", 20.0))
        from simularity.disc.disc import ThinDisc
        from simularity.disc.observables import trace_disc_image
        from dataclasses import asdict

        disc = ThinDisc(mass, spin / mass, r_out)
        fields = asdict(trace_disc_image(camera, disc, size, size, fov, **options))
        return fields, ["thin_disc"]
    fields = render(camera, size, fov, **options)
    return fields, ["geodesic"]


def write_frame_archive(
    directory: str | Path,
    fields: Mapping[str, Any],
    config: Mapping[str, Any],
    capabilities: list[str],
) -> None:
    """Write ``fields.npz`` and ``config.json`` through temp files and atomic rename."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(dict(config), indent=2, allow_nan=False) + "\n"
    manifest_json = dumps_manifest(build_manifest(
        fields, capabilities=capabilities, physical_scale=_physical_scale(config)
    ))
    with TemporaryDirectory(dir=directory) as staging:
        pending = Path(staging)
        np.savez_compressed(
            pending / FIELDS_ARCHIVE_NAME,
            config_json=config_json,
            manifest_json=manifest_json,
            **fields,
        )
        (pending / CONFIG_SIDECAR_NAME).write_text(config_json, encoding="utf-8", newline="\n")
        _replace_with_retry(pending / FIELDS_ARCHIVE_NAME, directory / FIELDS_ARCHIVE_NAME)
        notify_commit("after_fields")
        _replace_with_retry(pending / CONFIG_SIDECAR_NAME, directory / CONFIG_SIDECAR_NAME)
        notify_commit("after_config")


def _status_payload(
    directory: Path,
    *,
    state: str,
    n_frames: int,
    completed: list[int],
    failed: list[int],
    current: int | None,
    started_at: str,
    error: str | None = None,
    finished_at: str | None = None,
    pid: int | None = None,
) -> dict[str, Any]:
    return write_sequence_status(
        directory,
        {
            "state": state,
            "n_frames": n_frames,
            "completed_frames": completed,
            "failed_frames": failed,
            "current_frame": current,
            "pid": os.getpid() if pid is None else pid,
            "error": error,
            "started_at": started_at,
            "updated_at": utc_now(),
            "finished_at": finished_at,
        },
    )


def run_sequence(
    sequence: Mapping[str, Any] | str | Path,
    output_dir: str | Path,
    *,
    render_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a sequence into resumable per-frame archives."""
    if isinstance(sequence, (str, Path)):
        document = load_sequence_config(sequence)
        source_path = Path(sequence)
    else:
        document = resolve_sequence_paths(validate_sequence(sequence), base=Path.cwd())
        source_path = None
    settings = resolve_render_settings(render_settings)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    # Freeze the selected calibration in newly written sequence documents.
    # Loading one for inspection never injects defaults or modifies an archive.
    for frame in document["frames"]:
        frame["scene"] = _resolved_grmhd_scene(frame["scene"])
    destination = directory / SEQUENCE_CONFIG_NAME
    if source_path is None or source_path.resolve() != destination.resolve():
        _atomic_write_json(destination, document)

    frames = document["frames"]
    n_frames = len(frames)
    started_at = utc_now()
    existing_status = None
    status_path = directory / SEQUENCE_STATUS_NAME
    if status_path.is_file():
        try:
            existing_status = read_sequence_status(directory)
            if existing_status.get("started_at"):
                started_at = str(existing_status["started_at"])
        except SequenceError:
            existing_status = None

    completed: list[int] = []
    failed: list[int] = []
    _status_payload(
        directory,
        state="running",
        n_frames=n_frames,
        completed=completed,
        failed=failed,
        current=None,
        started_at=started_at,
    )

    try:
        # The common identity is computed once for this execution, rather
        # than hashing the installed native binary anew for each frame.
        provenance = renderer_provenance(settings["backend"])
        for index, frame in enumerate(frames):
            _require_renderable_scene(frame["scene"])
            expected = frame_config(frame, index=index, settings=settings, provenance=provenance)
            target = frame_directory(directory, index)
            _status_payload(
                directory,
                state="running",
                n_frames=n_frames,
                completed=completed,
                failed=failed,
                current=index,
                started_at=started_at,
            )
            if frame_archive_is_valid(target, expected):
                completed.append(index)
                _status_payload(
                    directory,
                    state="running",
                    n_frames=n_frames,
                    completed=completed,
                    failed=failed,
                    current=index,
                    started_at=started_at,
                )
                continue
            fields, capabilities = render_frame_fields(
                {**frame, "scene": expected["scene"]}, settings,
            )
            if "grmhd_sha256" in expected and _dump_sha256(
                Path(frame["scene"]["grmhd"]["path"])
            ) != expected["grmhd_sha256"]:
                raise SequenceError("GRMHD dump changed while rendering the frame")
            if "sky_sha256" in expected:
                from simularity.sequence.sky import asset_identity
                if asset_identity(frame["scene"]["sky"]) != expected["sky_sha256"]:
                    raise SequenceError("physical-sky assets changed while rendering the frame")
            write_frame_archive(target, fields, expected, capabilities)
            if not frame_archive_is_valid(target, expected):
                raise SequenceError(f"frame {index} archive failed verification after write")
            completed.append(index)
            _status_payload(
                directory,
                state="running",
                n_frames=n_frames,
                completed=completed,
                failed=failed,
                current=index,
                started_at=started_at,
            )
            notify_commit("after_frame")
    except Exception as exc:
        current = None if not frames else min(len(completed), n_frames - 1)
        if current is not None and current not in completed and current not in failed:
            failed.append(current)
        _status_payload(
            directory,
            state="failed",
            n_frames=n_frames,
            completed=completed,
            failed=failed,
            current=current,
            started_at=started_at,
            error=str(exc),
            finished_at=utc_now(),
        )
        raise

    return _status_payload(
        directory,
        state="completed",
        n_frames=n_frames,
        completed=completed,
        failed=[],
        current=None,
        started_at=started_at,
        finished_at=utc_now(),
    )
