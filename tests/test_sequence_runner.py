"""Resumable per-frame sequence archives, status tracking and CLI launch."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from simularity.cli import main
from simularity.launcher import (
    launch_detached_sequence,
    simularity_sequence_command,
)
from simularity.manifest import load_archive
from simularity.sequence import (
    dumps_sequence,
    frame_from_bl,
    read_sequence_status,
    run_sequence,
    spin_sweep,
)
from simularity.sequence.runner import (
    SEQUENCE_STATUS_NAME,
    frame_archive_is_valid,
    frame_config,
    frame_directory,
    resolve_render_settings,
)
from simularity.sequence.schema import SequenceError


TINY = {
    "size": 1,
    "fov": 60.0,
    "yaw": 180.0,
    "backend": "python",
    "rtol": 1e-8,
    "atol": 1e-10,
    "workers": 1,
}


def _sequence(count=2):
    return spin_sweep([0.0, 0.4][:count] if count <= 2 else [0.0] * count, r=12.0)


def _write_config(path: Path, sequence=None) -> Path:
    path.write_text(dumps_sequence(sequence or _sequence()), encoding="utf-8")
    return path


def test_atomic_frame_write_and_status_tracking(tmp_path):
    sequence = _sequence()
    status = run_sequence(sequence, tmp_path, render_settings=TINY)
    assert status["state"] == "completed"
    assert status["completed_frames"] == [0, 1]
    assert status["failed_frames"] == []
    assert status["n_frames"] == 2
    assert status["started_at"]
    assert status["updated_at"]
    assert status["finished_at"]
    stored = read_sequence_status(tmp_path)
    assert stored["state"] == "completed"
    settings = resolve_render_settings(TINY)
    for index, frame in enumerate(sequence["frames"]):
        directory = frame_directory(tmp_path, index)
        expected = frame_config(frame, index=index, settings=settings)
        assert frame_archive_is_valid(directory, expected)
        loaded = load_archive(directory)
        assert loaded.legacy is False
        assert "manifest_json" in loaded.arrays
        assert loaded.config["frame_index"] == index
        assert loaded.config["x"] == pytest.approx(frame["x"])
        assert loaded.capabilities == ("geodesic",)
        assert loaded.sidecar_config == loaded.config
        assert (directory / "fields.npz").is_file()
        assert not list(directory.glob("*.tmp"))
        assert not list(directory.glob("pending.npz"))


def test_resume_skips_verified_frames_and_rerenders_corrupt_archives(tmp_path, monkeypatch):
    sequence = _sequence()
    run_sequence(sequence, tmp_path, render_settings=TINY)
    first = frame_directory(tmp_path, 0) / "fields.npz"
    second = frame_directory(tmp_path, 1) / "fields.npz"
    first_bytes = first.read_bytes()
    first_mtime = first.stat().st_mtime_ns

    rendered = []
    from simularity.sequence import runner as runner_mod

    original = runner_mod.render_frame_fields

    def _counting(frame, settings):
        rendered.append(frame["scene"]["spin"])
        return original(frame, settings)

    monkeypatch.setattr(runner_mod, "render_frame_fields", _counting)
    status = run_sequence(sequence, tmp_path, render_settings=TINY)
    assert rendered == []
    assert status["completed_frames"] == [0, 1]
    assert first.read_bytes() == first_bytes
    assert first.stat().st_mtime_ns == first_mtime

    second.write_bytes(b"not-an-npz")
    (frame_directory(tmp_path, 1) / "config.json").unlink()
    rendered.clear()
    status = run_sequence(sequence, tmp_path, render_settings=TINY)
    assert rendered == [0.4]
    assert status["state"] == "completed"
    loaded = load_archive(frame_directory(tmp_path, 1))
    assert loaded.config["frame_index"] == 1
    assert first.read_bytes() == first_bytes


def test_partial_frame_directory_is_rerendered(tmp_path):
    sequence = spin_sweep([0.2], r=11.0)
    frame_directory(tmp_path, 0).mkdir()
    (frame_directory(tmp_path, 0) / "fields.npz").write_bytes(b"partial")
    status = run_sequence(sequence, tmp_path, render_settings=TINY)
    assert status["state"] == "completed"
    loaded = load_archive(frame_directory(tmp_path, 0))
    assert loaded.capabilities == ("geodesic",)


def test_cli_sequence_parses_config_and_output_dir(tmp_path, capsys):
    config = _write_config(tmp_path / "sequence.json")
    output = tmp_path / "out"
    assert main([
        "sequence",
        "--config", str(config),
        "--output-dir", str(output),
        "--backend", "python",
        "--size", "1",
        "--yaw", "180",
    ]) == 0
    status = json.loads((output / SEQUENCE_STATUS_NAME).read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert (output / "frame_00000" / "fields.npz").is_file()
    assert (output / "frame_00001" / "fields.npz").is_file()

    with pytest.raises(SystemExit) as exc:
        main(["sequence", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--config" in help_text
    assert "--output-dir" in help_text


def test_cli_sequence_rejects_invalid_config(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema_version": 1, "frames": []}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["sequence", "--config", str(path), "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 2
    assert "non-empty" in capsys.readouterr().err


def test_sequence_command_and_detached_launch(tmp_path):
    config = _write_config(tmp_path / "sequence.json", spin_sweep([0.0], r=12.0))
    command = simularity_sequence_command(config, tmp_path / "detached")
    assert command[1:4] == ["-m", "simularity.cli", "sequence"]
    assert "--config" in command and "--output-dir" in command

    launched = launch_detached_sequence(
        config,
        output_dir=tmp_path / "detached",
        extra_args=("--backend", "python", "--size", "1", "--yaw", "180"),
    )
    deadline = time.time() + 30
    status = read_sequence_status(launched.directory)
    while status["state"] in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.05)
        status = read_sequence_status(launched.directory)
    log = launched.log_path.read_text(encoding="utf-8")
    assert status["state"] == "completed", log
    assert launched.pid is not None
    assert launched.directory.is_absolute()
    loaded = load_archive(frame_directory(launched.directory, 0))
    assert loaded.config["size"] == 1
    assert loaded.config["backend"] == "python"


def test_stored_ks_camera_matches_generated_tetrad():
    from simularity.sequence.runner import camera_from_frame

    frame = frame_from_bl(spin=0.5, r=12.0, observer="zamo")
    camera = camera_from_frame(frame)
    assert camera.stored_ks is True
    np.testing.assert_allclose(camera.frame[0], frame["u_ks"], atol=1e-12)
    np.testing.assert_allclose(camera.event.x, frame["x"])


def test_missing_grmhd_dump_fails_loud(tmp_path):
    frame = frame_from_bl(spin=0.3, r=12.0)
    frame["scene"]["grmhd"] = {"path": str(tmp_path / "missing.h5"), "time": 0.0}
    sequence = {"schema_version": 1, "frames": [frame]}
    with pytest.raises(SequenceError, match="GRMHD dump is missing"):
        run_sequence(sequence, tmp_path / "seq", render_settings=TINY)
    status = read_sequence_status(tmp_path / "seq")
    assert status["state"] == "failed"
    assert status["failed_frames"] == [0]
