"""Detached ``simularity run`` launcher and atomic run-status contract.

A detached job owns a unique output directory that already contains
``config.json``. The child process writes ``fields.npz``, replaces the
sidecar from the resolved configuration, and marks ``run_status.json``
completed only after those artifacts are committed. Closing a UI
process does not send signals to the detached session.

``launch_detached_sequence`` reuses the same process-detach flags and
re-enters ``simularity sequence`` so a sequence directory can resume.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from simularity.manifest import (
    CONFIG_SIDECAR_NAME,
    FIELDS_ARCHIVE_NAME,
    STATUS_NAME,
    ManifestError,
    load_archive,
)

LOG_NAME = "run.log"
STATUS_SCHEMA_VERSION = 1
STATUS_STATES = ("queued", "running", "completed", "failed")
_WINDOWS_DETACHED_PROCESS = 0x00000008
_WINDOWS_CREATE_NEW_PROCESS_GROUP = 0x00000200
_COMMIT_HOOK = None


@dataclass(frozen=True)
class DetachedRun:
    """Paths and identity of one detached simulation job."""

    run_id: str
    directory: Path
    config_path: Path
    status_path: Path
    log_path: Path
    pid: int | None


@dataclass(frozen=True)
class DetachedSequence:
    """Paths and identity of one detached sequence job."""

    directory: Path
    config_path: Path
    status_path: Path
    log_path: Path
    pid: int | None


def set_commit_hook(hook) -> None:
    """Install a test hook invoked after each artifact replacement."""
    global _COMMIT_HOOK
    _COMMIT_HOOK = hook


def notify_commit(stage: str) -> None:
    """Invoke the optional commit hook used by interruption tests."""
    if _COMMIT_HOOK is not None:
        _COMMIT_HOOK(stage)


def detached_popen_kwargs(*, os_name: str | None = None) -> dict[str, Any]:
    """Return ``Popen`` flags that detach the child from the launching UI."""
    name = os.name if os_name is None else os_name
    if name == "nt":
        flags = getattr(subprocess, "DETACHED_PROCESS", _WINDOWS_DETACHED_PROCESS)
        flags |= getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", _WINDOWS_CREATE_NEW_PROCESS_GROUP
        )
        return {"creationflags": flags, "close_fds": True}
    return {"start_new_session": True, "close_fds": True}


def allocate_run_directory(parent: str | Path, *, run_id: str | None = None) -> tuple[str, Path]:
    """Create a unique immutable run directory. Existing paths are refused."""
    parent_path = Path(parent).resolve()
    parent_path.mkdir(parents=True, exist_ok=True)
    identity = run_id or uuid.uuid4().hex
    directory = (parent_path / identity).resolve()
    try:
        directory.mkdir(parents=False, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"run directory already exists: {directory}") from exc
    return identity, directory


def _replace_with_retry(source: Path, destination: Path) -> None:
    """Atomically replace an artifact, tolerating brief reader locks on Windows."""
    for attempt in range(20):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.025)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(dict(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _replace_with_retry(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_text_with_retry(path: Path) -> str:
    """Read an atomic status snapshot despite brief Windows replacement locks."""
    for attempt in range(20):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.025)
    raise AssertionError("unreachable")


def read_run_status(directory: str | Path) -> dict[str, Any]:
    """Read ``run_status.json`` from a run directory."""
    path = Path(directory) / STATUS_NAME
    payload = json.loads(_read_text_with_retry(path))
    if not isinstance(payload, dict):
        raise ManifestError("run_status.json must be a JSON object")
    return payload


def write_run_status(directory: str | Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically replace ``run_status.json``."""
    directory = Path(directory)
    state = payload.get("state")
    if state not in STATUS_STATES:
        raise ManifestError(f"run status state must be one of {', '.join(STATUS_STATES)}")
    record = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": payload["run_id"],
        "state": state,
        "output_dir": str(directory),
        "config_path": str(directory / CONFIG_SIDECAR_NAME),
        "fields_path": str(directory / FIELDS_ARCHIVE_NAME),
        "log_path": str(directory / LOG_NAME),
        "pid": payload.get("pid"),
        "error": payload.get("error"),
    }
    _atomic_write_json(directory / STATUS_NAME, record)
    return record


def mark_run_running(directory: str | Path) -> dict[str, Any] | None:
    """Record the child PID and mark a tracked run as running."""
    directory = Path(directory)
    status_path = directory / STATUS_NAME
    if not status_path.is_file():
        return None
    current = read_run_status(directory)
    if current.get("state") in {"completed", "failed"}:
        return current
    current["state"] = "running"
    current["pid"] = os.getpid()
    current["error"] = None
    return write_run_status(directory, current)


def mark_run_failed(directory: str | Path, error: str) -> dict[str, Any] | None:
    """Mark a tracked run failed without claiming completion."""
    directory = Path(directory)
    status_path = directory / STATUS_NAME
    if not status_path.is_file():
        return None
    current = read_run_status(directory)
    if current.get("state") == "completed":
        return current
    current["state"] = "failed"
    current["error"] = error
    if current.get("pid") is None:
        current["pid"] = os.getpid()
    return write_run_status(directory, current)


def artifacts_are_committed(directory: str | Path) -> bool:
    """True when the archive, matching sidecar and embedded config agree."""
    directory = Path(directory)
    archive = directory / FIELDS_ARCHIVE_NAME
    sidecar = directory / CONFIG_SIDECAR_NAME
    if not archive.is_file() or not sidecar.is_file():
        return False
    try:
        loaded = load_archive(directory)
    except (ManifestError, OSError, ValueError):
        return False
    return loaded.sidecar_config == loaded.config


def mark_run_completed(directory: str | Path) -> dict[str, Any]:
    """Mark ``run_status.json`` completed only after required artifacts exist."""
    directory = Path(directory)
    if not artifacts_are_committed(directory):
        raise ManifestError("cannot mark run completed before artifacts are committed")
    current = read_run_status(directory)
    current["state"] = "completed"
    current["error"] = None
    record = write_run_status(directory, current)
    notify_commit("after_status")
    return record


def finalize_tracked_run(directory: str | Path) -> dict[str, Any] | None:
    """Complete a tracked run after the CLI has committed its artifacts."""
    directory = Path(directory)
    if not (directory / STATUS_NAME).is_file():
        return None
    return mark_run_completed(directory)


def simularity_run_command(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    python: str | None = None,
) -> list[str]:
    """Command that re-enters ``simularity run`` for a detached child."""
    executable = python or sys.executable
    return [
        executable,
        "-m",
        "simularity.cli",
        "run",
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]


def launch_detached_run(
    config: Mapping[str, Any] | str | Path,
    *,
    parent_dir: str | Path,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    python: str | None = None,
    extra_args: Sequence[str] = (),
) -> DetachedRun:
    """Spawn ``simularity run`` in a unique directory as a detached process."""
    parent_dir = Path(parent_dir).resolve()
    if output_dir is None:
        identity, directory = allocate_run_directory(parent_dir, run_id=run_id)
    else:
        directory = Path(output_dir).resolve()
        if directory.exists():
            raise FileExistsError(f"run directory already exists: {directory}")
        directory.mkdir(parents=True, exist_ok=False)
        identity = run_id or directory.name

    if isinstance(config, (str, Path)) and Path(config).is_file():
        payload = json.loads(Path(config).read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        payload = dict(config)
    else:
        raise ManifestError("config must be a mapping or a JSON file path")
    if not isinstance(payload, dict):
        raise ManifestError("config must be a JSON object")

    config_path = (directory / CONFIG_SIDECAR_NAME).resolve()
    log_path = (directory / LOG_NAME).resolve()
    _atomic_write_json(config_path, payload)
    write_run_status(
        directory,
        {"run_id": identity, "state": "queued", "pid": None, "error": None},
    )

    command = simularity_run_command(config_path, directory, python=python)
    command.extend(extra_args)
    log_handle = log_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=str(directory),
            **detached_popen_kwargs(),
        )
    except Exception:
        log_handle.close()
        mark_run_failed(directory, "failed to spawn detached run")
        raise
    log_handle.close()
    return DetachedRun(
        run_id=identity,
        directory=directory,
        config_path=config_path,
        status_path=directory / STATUS_NAME,
        log_path=log_path,
        pid=process.pid,
    )


def simularity_sequence_command(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    python: str | None = None,
) -> list[str]:
    """Command that re-enters ``simularity sequence`` for a detached child."""
    executable = python or sys.executable
    return [
        executable,
        "-m",
        "simularity.cli",
        "sequence",
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]


def launch_detached_sequence(
    config: Mapping[str, Any] | str | Path,
    *,
    output_dir: str | Path,
    python: str | None = None,
    extra_args: Sequence[str] = (),
) -> DetachedSequence:
    """Spawn ``simularity sequence`` as a detached process.

    Unlike a single-frame run, the sequence output directory is reusable
    so a later launch can resume completed frames.
    """
    from simularity.sequence.runner import (
        SEQUENCE_CONFIG_NAME,
        SEQUENCE_LOG_NAME,
        SEQUENCE_STATUS_NAME,
        load_sequence_config,
        resolve_render_settings,
        resolve_sequence_paths,
        write_sequence_status,
    )
    from simularity.sequence.schema import SequenceError, validate_sequence
    from simularity.cli import _parser

    directory = Path(output_dir).resolve()
    config_path = (directory / SEQUENCE_CONFIG_NAME).resolve()
    command = simularity_sequence_command(config_path, directory, python=python)
    command.extend(extra_args)
    # Validate the actual child's arguments before creating a queued status
    # that would otherwise never be updated on CLI parsing errors.
    try:
        parsed = vars(_parser().parse_args(command[3:]))
    except SystemExit as exc:
        raise SequenceError("invalid detached sequence arguments; an explicit --size is required") from exc
    if parsed.pop("config").resolve() != config_path or parsed.pop("output_dir").resolve() != directory:
        raise SequenceError("detached sequence arguments cannot override config or output directory")
    parsed.pop("command")
    resolve_render_settings(parsed)
    if isinstance(config, (str, Path)) and Path(config).is_file():
        document = load_sequence_config(config)
    elif isinstance(config, Mapping):
        document = resolve_sequence_paths(validate_sequence(config), base=Path.cwd())
    else:
        raise ManifestError("sequence config must be a mapping or a JSON file path")
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(config_path, document)
    status_path = directory / SEQUENCE_STATUS_NAME
    write_sequence_status(
        directory,
        {
            "state": "queued",
            "n_frames": len(document["frames"]),
            "completed_frames": [],
            "failed_frames": [],
            "current_frame": None,
            "pid": None,
            "error": None,
            "started_at": None,
            "updated_at": None,
            "finished_at": None,
        },
    )
    log_path = (directory / SEQUENCE_LOG_NAME).resolve()
    log_handle = log_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=str(directory),
            **detached_popen_kwargs(),
        )
    except Exception:
        log_handle.close()
        write_sequence_status(
            directory,
            {
                "state": "failed",
                "n_frames": len(document["frames"]),
                "completed_frames": [],
                "failed_frames": [],
                "current_frame": None,
                "pid": None,
                "error": "failed to spawn detached sequence",
                "started_at": None,
                "finished_at": None,
            },
        )
        raise
    log_handle.close()
    return DetachedSequence(
        directory=directory,
        config_path=config_path,
        status_path=status_path,
        log_path=log_path,
        pid=process.pid,
    )
