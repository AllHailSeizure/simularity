"""Detached launcher flags, unique directories and artifact atomicity."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from simularity.cli import main
from simularity.launcher import (
    allocate_run_directory,
    detached_popen_kwargs,
    launch_detached_run,
    read_run_status,
    set_commit_hook,
)
from simularity.manifest import ManifestError, load_archive, retrace_verification


def _tiny_config(**overrides):
    payload = {
        "schema_version": 1,
        "spin": 0.0,
        "charge": 0.0,
        "r": 10.0,
        "theta": 90.0,
        "phi": 0.0,
        "observer": "zamo",
        "beta": None,
        "size": 1,
        "fov": 60.0,
        "yaw": 180.0,
        "disc": False,
        "disc_r_out": 20.0,
        "backend": "python",
        "rtol": 1e-8,
        "atol": 1e-10,
        "workers": 1,
    }
    payload.update(overrides)
    return payload


def test_posix_detached_flags_start_new_session():
    kwargs = detached_popen_kwargs(os_name="posix")
    assert kwargs["start_new_session"] is True
    assert "creationflags" not in kwargs


def test_windows_detached_flags_use_detached_process():
    kwargs = detached_popen_kwargs(os_name="nt")
    assert kwargs["creationflags"] & 0x00000008
    assert kwargs["creationflags"] & 0x00000200
    assert "start_new_session" not in kwargs


def test_unique_run_directory_refuses_overwrite(tmp_path):
    run_id, directory = allocate_run_directory(tmp_path, run_id="run-a")
    assert run_id == "run-a"
    assert directory.is_dir()
    with pytest.raises(FileExistsError, match="already exists"):
        allocate_run_directory(tmp_path, run_id="run-a")
    existing = tmp_path / "taken"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        launch_detached_run(_tiny_config(), parent_dir=tmp_path, output_dir=existing)


def test_interrupted_replace_never_mixes_generations_or_marks_complete(tmp_path):
    run_dir = tmp_path / "reused"
    assert main([
        "run", "--backend", "python", "--size", "1", "--yaw", "180",
        "--output-dir", str(run_dir),
    ]) == 0
    first = load_archive(run_dir)
    yaw_a = first.config["yaw"]
    pixels_a = np.array(first.arrays["rgb"])
    (run_dir / "run_status.json").write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": "run-b",
            "state": "running",
            "output_dir": str(run_dir),
            "config_path": str(run_dir / "config.json"),
            "fields_path": str(run_dir / "fields.npz"),
            "log_path": str(run_dir / "run.log"),
            "pid": None,
            "error": None,
        }),
        encoding="utf-8",
    )

    def _fail_after_fields(stage):
        if stage == "after_fields":
            raise RuntimeError("injected interruption after fields.npz replacement")

    set_commit_hook(_fail_after_fields)
    try:
        with pytest.raises(SystemExit):
            main([
                "run", "--backend", "python", "--size", "1", "--yaw", "0",
                "--output-dir", str(run_dir),
            ])
    finally:
        set_commit_hook(None)

    sidecar = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    with np.load(run_dir / "fields.npz", allow_pickle=False) as archive:
        embedded = json.loads(str(archive["config_json"]))
        pixels_b = np.array(archive["rgb"])
    assert sidecar["yaw"] == yaw_a
    assert embedded["yaw"] == 0.0
    assert not np.array_equal(pixels_a, pixels_b)

    with pytest.raises(ManifestError, match="sidecar config.json"):
        load_archive(run_dir)

    status = read_run_status(run_dir)
    assert status["state"] != "completed"
    mixed_display_config = sidecar
    mixed_display_pixels = pixels_b
    assert not (
        mixed_display_config["yaw"] == yaw_a and np.array_equal(mixed_display_pixels, pixels_a)
    )
    assert mixed_display_config["yaw"] != embedded["yaw"]


def test_detached_launch_completes_tiny_run(tmp_path):
    launched = launch_detached_run(
        _tiny_config(),
        parent_dir=tmp_path,
        extra_args=(),
    )
    deadline = time.time() + 30
    status = read_run_status(launched.directory)
    while status["state"] in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.05)
        status = read_run_status(launched.directory)
    log = launched.log_path.read_text(encoding="utf-8")
    assert status["state"] == "completed", log
    loaded = load_archive(launched.directory, require_complete=True)
    assert loaded.config["yaw"] == 180.0
    assert loaded.capabilities == ("geodesic",)
    current = {
        "backend": loaded.config["backend"],
        "rtol": loaded.config["rtol"],
        "atol": loaded.config["atol"],
        "provenance": loaded.config["provenance"],
    }
    assert retrace_verification(loaded.config, current) == "verified"
    assert retrace_verification(loaded.config, {**current, "backend": "cpp"}) == "unverified"
    assert launched.log_path.is_file()
    assert os.path.isdir(launched.directory)
    assert launched.directory.is_absolute()
    assert status["pid"] == launched.pid


def test_relative_parent_dir_resolves_before_child_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    launched = launch_detached_run(_tiny_config(), parent_dir="runs")
    assert launched.directory.is_absolute()
    assert launched.config_path.is_absolute()
    assert launched.status_path.is_absolute()
    assert launched.log_path.is_absolute()
    deadline = time.time() + 30
    status = read_run_status(launched.directory)
    while status["state"] in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.05)
        status = read_run_status(launched.directory)
    log = launched.log_path.read_text(encoding="utf-8")
    assert status["state"] == "completed", log
    loaded = load_archive(launched.directory, require_complete=True)
    assert loaded.config["yaw"] == 180.0
    assert status["pid"] == launched.pid


def test_cli_success_marks_tracked_run_complete_only_after_sidecars(tmp_path):
    run_dir = tmp_path / "tracked"
    run_dir.mkdir()
    (run_dir / "run_status.json").write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": "tracked",
            "state": "running",
            "pid": None,
            "error": None,
        }),
        encoding="utf-8",
    )
    assert main([
        "run", "--backend", "python", "--size", "1", "--output-dir", str(run_dir),
    ]) == 0
    status = read_run_status(run_dir)
    assert status["state"] == "completed"
    loaded = load_archive(run_dir, require_complete=True)
    assert loaded.sidecar_config == loaded.config


@pytest.mark.parametrize("sequence", [False, True])
def test_status_read_retries_only_transient_permission_error(tmp_path, monkeypatch, sequence):
    """A Windows atomically replaced status can briefly deny readers too."""
    from simularity.sequence import read_sequence_status
    from simularity.sequence.schema import SequenceError
    import simularity.launcher as launcher

    path = tmp_path / ("sequence_status.json" if sequence else "run_status.json")
    path.write_text('{"state": "completed"}', encoding="utf-8")
    read_status = read_sequence_status if sequence else read_run_status
    original = Path.read_text
    calls = []

    def flaky_read(self, *args, **kwargs):
        if self == path:
            calls.append(self)
            if len(calls) == 1:
                raise PermissionError("simulated replacement sharing lock")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read)
    monkeypatch.setattr(launcher.time, "sleep", lambda _: None)
    assert read_status(tmp_path)["state"] == "completed"
    assert len(calls) == 2

    def always_blocked(self, *args, **kwargs):
        calls.append(self)
        raise PermissionError("persistent denied read")

    calls.clear()
    monkeypatch.setattr(Path, "read_text", always_blocked)
    with pytest.raises(SequenceError if sequence else PermissionError):
        read_status(tmp_path)
    assert len(calls) == 20
