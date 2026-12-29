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
    grmhd_fast_light_sequence,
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
    "backend": "cpp",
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
        "--backend", "cpp",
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
        main(["sequence", "--config", str(path), "--output-dir", str(tmp_path / "out"), "--size", "1"])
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
        extra_args=("--backend", "cpp", "--size", "1", "--yaw", "180"),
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
    assert loaded.config["backend"] == "cpp"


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


def test_size_required_for_library_cli_and_detached(tmp_path, capsys):
    sequence = _sequence(1)
    config = _write_config(tmp_path / "sequence.json", sequence)
    output = tmp_path / "out"
    with pytest.raises(SequenceError, match="explicit.*size"):
        run_sequence(sequence, output)
    with pytest.raises(SystemExit) as exc:
        main(["sequence", "--config", str(config), "--output-dir", str(output)])
    assert exc.value.code == 2
    assert "--size" in capsys.readouterr().err
    with pytest.raises(SequenceError, match="explicit --size"):
        launch_detached_sequence(config, output_dir=output)
    assert not output.exists()


def test_truncated_zip_with_sidecar_is_rerendered(tmp_path):
    sequence = _sequence(1)
    run_sequence(sequence, tmp_path, render_settings=TINY)
    directory = frame_directory(tmp_path, 0)
    archive = directory / "fields.npz"
    valid = archive.read_bytes()
    assert valid[:2] == b"PK"
    archive.write_bytes(valid[:len(valid)//2])
    assert (directory / "config.json").is_file()
    run_sequence(sequence, tmp_path, render_settings=TINY)
    assert load_archive(directory).config["frame_index"] == 0


CALIBRATION = {
    "mass_msun": 6.2e9,
    "distance_pc": 16.9e6,
    "freq_hz": 230e9,
    "m_unit_g": 1e24,
    "r_high": 3.0,
    "r_low": 3.0,
    "sigma_cut": 10.0,
}


def _dump(path, rho, time):
    pytest.importorskip("h5py")
    import h5py
    # Same small, offline MKS fixture as the transfer unit tests, with
    # deliberately different physical primitives and times between frames.
    from tests.grmhd_fixture import _write_dump, _mks_map, _constant_primitives
    _write_dump(path, _mks_map(), _constant_primitives(rho=rho, uu=0.1 * rho))
    with h5py.File(path, "r+") as handle:
        handle["t"][()] = time


def test_grmhd_requires_calibration_and_never_returns_vacuum(tmp_path):
    path = tmp_path / "snapshot.h5"
    path.touch()
    sequence = grmhd_fast_light_sequence([str(path)], spin=0.94, r=100.0)
    with pytest.raises(SequenceError, match="explicit calibration"):
        run_sequence(sequence, tmp_path / "out", render_settings=TINY)
    assert read_sequence_status(tmp_path / "out")["state"] == "failed"
    assert not (tmp_path / "out" / "frame_00000" / "fields.npz").exists()


def test_real_grmhd_sequence_uses_distinct_dumps_and_validates_resume(tmp_path):
    first_path, second_path = tmp_path / "first.h5", tmp_path / "second.h5"
    _dump(first_path, 1.0, 0.0)
    _dump(second_path, 2.0, 5.0)
    # Relative dump paths are resolved against the sequence rather than
    # the output directory (also required by detached execution).
    seq = grmhd_fast_light_sequence(
        ["first.h5", "second.h5"], times=[0, 5], calibration=CALIBRATION,
        spin=0.94, r=100.0, theta=np.pi/3,
    )
    source = _write_config(tmp_path / "source.json", seq)
    settings = {**TINY, "fov": 5, "yaw": 0}
    output = tmp_path / "frames"
    assert main([
        "sequence", "--config", str(source), "--output-dir", str(output),
        "--size", "1", "--fov", "5", "--backend", "cpp",
        "--rtol", str(settings["rtol"]), "--atol", str(settings["atol"]),
    ]) == 0
    assert read_sequence_status(output)["state"] == "completed"
    a = load_archive(frame_directory(output, 0))
    b = load_archive(frame_directory(output, 1))
    for archive in (a, b):
        assert archive.capabilities == ("volumetric_synchrotron",)
        assert archive.manifest["physical_scale"]["freq_hz"] == CALIBRATION["freq_hz"]
        assert archive.manifest["physical_scale"]["M_solar"] == CALIBRATION["mass_msun"]
        assert archive.arrays["specific_intensity_cgs"][0, 0] > 0
        assert archive.arrays["optical_depth"][0, 0] > 0
    assert b.arrays["specific_intensity_cgs"][0, 0] > 1.9 * a.arrays["specific_intensity_cgs"][0, 0]
    assert b.arrays["optical_depth"][0, 0] > 1.9 * a.arrays["optical_depth"][0, 0]
    assert a.config["grmhd_sha256"] != b.config["grmhd_sha256"]
    # Modify the second dump at the same path and preserve its header
    # time. Resume must not silently retain that frame's old fields.
    first_archive = frame_directory(output, 0) / "fields.npz"
    first_mtime = first_archive.stat().st_mtime_ns
    _dump(second_path, 3.0, 5.0)
    run_sequence(output / "sequence.json", output, render_settings=settings)
    changed = load_archive(frame_directory(output, 1))
    assert changed.config["grmhd_sha256"] != b.config["grmhd_sha256"]
    assert changed.arrays["specific_intensity_cgs"][0, 0] != b.arrays["specific_intensity_cgs"][0, 0]
    assert first_archive.stat().st_mtime_ns == first_mtime


def test_grmhd_time_mismatch_is_rejected(tmp_path):
    path = tmp_path / "snapshot.h5"
    _dump(path, 1.0, 5.0)
    sequence = grmhd_fast_light_sequence(
        [str(path)], times=[6], calibration=CALIBRATION, spin=0.94, r=100.0,
    )
    with pytest.raises(SequenceError, match="header time"):
        run_sequence(sequence, tmp_path / "out", render_settings={**TINY, "yaw": 0})


def test_incomplete_sky_override_fails_explicitly(tmp_path):
    sequence = spin_sweep([0.0], sky={"catalog": "example"})
    with pytest.raises(SequenceError, match="physical-sky overrides"):
        run_sequence(sequence, tmp_path, render_settings=TINY)


def test_thin_disc_cache_keeps_scalar_metadata(tmp_path):
    seq = spin_sweep([0.0], disc={"enabled": True, "r_out": 20.0})
    run_sequence(seq, tmp_path, render_settings=TINY)
    archive = frame_directory(tmp_path, 0) / "fields.npz"
    before = archive.stat().st_mtime_ns
    run_sequence(seq, tmp_path, render_settings=TINY)
    assert archive.stat().st_mtime_ns == before


def test_native_grmhd_sequence_is_worker_count_invariant(tmp_path):
    from simularity.transfer.backend import native_grmhd_available
    if not native_grmhd_available():
        pytest.skip("native GRMHD extension not available")
    path = tmp_path / "snapshot.h5"
    _dump(path, 1.0, 0.0)
    seq = grmhd_fast_light_sequence(
        [str(path)], times=[0], calibration=CALIBRATION, spin=0.94, r=100.0,
        theta=np.pi/3,
    )
    settings = {**TINY, "size": 2, "yaw": 0.1, "fov": 5}
    from simularity.sequence.runner import render_frame_fields
    serial_fields, serial_capabilities = render_frame_fields(seq["frames"][0], {**settings, "workers": 1})
    cpp_fields, cpp_capabilities = render_frame_fields(
        seq["frames"][0], {**settings, "backend": "cpp", "workers": 2}
    )
    assert cpp_capabilities == serial_capabilities == ["volumetric_synchrotron"]
    assert np.any(serial_fields["specific_intensity_cgs"] > 0)
    for key in serial_fields:
        np.testing.assert_array_equal(cpp_fields[key], serial_fields[key])


def test_sequence_status_atomic_replace_retries_transient_reader_lock(tmp_path, monkeypatch):
    import simularity.launcher as launcher_mod
    old = launcher_mod.os.replace
    failed = []

    def blocked_once(source, destination):
        if Path(destination).name == SEQUENCE_STATUS_NAME and not failed:
            failed.append(destination)
            raise PermissionError("simulated short-lived viewer read lock")
        return old(source, destination)

    monkeypatch.setattr(launcher_mod.os, "replace", blocked_once)
    status = run_sequence(_sequence(1), tmp_path, render_settings=TINY)
    assert failed and status["state"] == "completed"
    assert not list(tmp_path.glob("*.tmp"))


def test_stored_ks_tetrad_changes_export_cache_identity(tmp_path):
    from simularity.ks.camera import CartesianObserver
    from simularity.ks.render import export
    from simularity.sequence.runner import camera_from_frame
    frame = frame_from_bl(spin=0.4, r=12.0)
    inward = camera_from_frame(frame)
    opposite = inward.frame.copy()
    opposite[1] *= -1
    opposite[3] *= -1
    outward = CartesianObserver.from_ks(
        inward.geometry, inward.event.x, inward.event.y, inward.event.z,
        opposite, T=inward.event.T,
    )
    first = export(tmp_path, inward, 1, np.pi / 3, backend="cpp")
    with np.load(tmp_path / "fields.npz") as archive:
        first_identity = archive["identity"].item()
    second = export(tmp_path, outward, 1, np.pi / 3, backend="cpp")
    with np.load(tmp_path / "fields.npz") as archive:
        second_identity = archive["identity"].item()
    assert first_identity != second_identity
    assert first["ray_class"][0, 0] != second["ray_class"][0, 0]


def test_renderer_source_change_at_same_commit_invalidates_frame(tmp_path, monkeypatch):
    from simularity.sequence import runner as runner_mod
    sequence = _sequence(1)
    run_sequence(sequence, tmp_path, render_settings=TINY)
    first = load_archive(frame_directory(tmp_path, 0)).config["provenance"]
    assert first["code"] and first["scipy"]
    monkeypatch.setattr(runner_mod, "code_identity", lambda **_: "new-source-digest")
    rendered = []
    original = runner_mod.render_frame_fields

    def rerender(frame, settings):
        rendered.append(frame)
        return original(frame, settings)

    monkeypatch.setattr(runner_mod, "render_frame_fields", rerender)
    status = run_sequence(sequence, tmp_path, render_settings=TINY)
    assert status["state"] == "completed" and len(rendered) == 1
    second = load_archive(frame_directory(tmp_path, 0)).config["provenance"]
    assert first["commit"] == second["commit"]
    assert first["code"] != second["code"] == "new-source-digest"


def test_native_rebuild_changes_sequence_frame_identity(monkeypatch):
    from simularity.sequence import runner as runner_mod
    frame = _sequence(1)["frames"][0]
    settings = {**TINY, "backend": "cpp"}
    monkeypatch.setattr(runner_mod, "_native_engine_identity", lambda: "native-hash-a")
    monkeypatch.setattr(runner_mod, "native_engine_provenance", lambda: {"name": "GRITE", "version": "0.1.0", "revision": "a" * 40})
    first = frame_config(frame, index=0, settings=settings)["provenance"]
    monkeypatch.setattr(runner_mod, "_native_engine_identity", lambda: "native-hash-b")
    second = frame_config(frame, index=0, settings=settings)["provenance"]
    assert first["commit"] == second["commit"]
    assert first["native"] != second["native"]
