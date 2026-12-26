"""Resumable per-frame sequence executor.

Each frame is restored from the stored ingoing Kerr-Schild camera and
written as an independent ``frame_XXXXX/fields.npz`` archive. Restarts
skip frames whose archives still match the resolved frame configuration
and re-render missing, partial or corrupt frames through a temporary
file and atomic rename.
"""

from __future__ import annotations

import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

import numpy as np

from simularity.bl.geodesic.render_identity import package_version, source_commit
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.ks.backend import BACKENDS
from simularity.ks.camera import CartesianObserver
from simularity.ks.render import render
from simularity.launcher import notify_commit
from simularity.manifest import (
    CONFIG_SIDECAR_NAME,
    FIELDS_ARCHIVE_NAME,
    ManifestError,
    build_manifest,
    dumps_manifest,
    load_archive,
)
from simularity.sequence.schema import SequenceError, parse_sequence_json, validate_sequence
from simularity.sequence.state import check_tetrad_orthonormal, scene_geometry

SEQUENCE_STATUS_NAME = "sequence_status.json"
SEQUENCE_CONFIG_NAME = "sequence.json"
SEQUENCE_LOG_NAME = "sequence.log"
FRAME_DIR_PREFIX = "frame_"
STATUS_SCHEMA_VERSION = 1
STATUS_STATES = ("queued", "running", "completed", "failed")
FRAME_CONFIG_SCHEMA_VERSION = 1

RENDER_DEFAULTS = {
    "size": 32,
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
    return parse_sequence_json(text)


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


def frame_config(
    frame: Mapping[str, Any],
    *,
    index: int,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the embedded ``config_json`` for one sequence frame."""
    return {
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
        "scene": dict(frame["scene"]),
        "size": settings["size"],
        "fov": settings["fov"],
        "yaw": settings["yaw"],
        "backend": settings["backend"],
        "rtol": settings["rtol"],
        "atol": settings["atol"],
        "workers": settings["workers"],
        "provenance": {
            "package": "simularity",
            "version": package_version(),
            "commit": source_commit(),
        },
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(dict(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_sequence_status(directory: str | Path) -> dict[str, Any]:
    """Read ``sequence_status.json`` from a sequence output directory."""
    path = Path(directory) / SEQUENCE_STATUS_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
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
    except (ManifestError, OSError, ValueError, json.JSONDecodeError):
        return False
    if loaded.legacy:
        return False
    if loaded.sidecar_config != loaded.config:
        return False
    return loaded.config == dict(expected_config)


def _disc_enabled(scene: Mapping[str, Any]) -> bool:
    disc = scene.get("disc")
    return isinstance(disc, Mapping) and disc.get("enabled") is True


def _require_grmhd_dump(scene: Mapping[str, Any]) -> None:
    grmhd = scene.get("grmhd")
    if not isinstance(grmhd, Mapping):
        return
    path = Path(str(grmhd["path"]))
    if not path.is_file():
        raise SequenceError(f"GRMHD dump is missing: {path}")


def render_frame_fields(frame: Mapping[str, Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Trace one stored Kerr-Schild frame and return arrays plus capabilities."""
    _require_grmhd_dump(frame["scene"])
    camera = camera_from_frame(frame)
    size = int(settings["size"])
    fov = math.radians(float(settings["fov"]))
    options = {key: settings[key] for key in ("backend", "rtol", "atol", "workers")}
    options["yaw"] = math.radians(float(settings["yaw"]))
    scene = frame["scene"]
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
    manifest_json = dumps_manifest(build_manifest(fields, capabilities=capabilities))
    with TemporaryDirectory(dir=directory) as staging:
        pending = Path(staging)
        np.savez_compressed(
            pending / FIELDS_ARCHIVE_NAME,
            config_json=config_json,
            manifest_json=manifest_json,
            **fields,
        )
        (pending / CONFIG_SIDECAR_NAME).write_text(config_json, encoding="utf-8", newline="\n")
        (pending / FIELDS_ARCHIVE_NAME).replace(directory / FIELDS_ARCHIVE_NAME)
        notify_commit("after_fields")
        (pending / CONFIG_SIDECAR_NAME).replace(directory / CONFIG_SIDECAR_NAME)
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
        document = validate_sequence(sequence)
        source_path = None
    settings = resolve_render_settings(render_settings)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if source_path is not None:
        destination = directory / SEQUENCE_CONFIG_NAME
        if source_path.resolve() != destination.resolve():
            destination.write_text(source_path.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        (directory / SEQUENCE_CONFIG_NAME).write_text(
            json.dumps(document, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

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
        for index, frame in enumerate(frames):
            expected = frame_config(frame, index=index, settings=settings)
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
            fields, capabilities = render_frame_fields(frame, settings)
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
