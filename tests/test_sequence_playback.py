"""Sequence-global display, saved PNGs and playback snapshots."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from simularity.cli import main
from simularity.instruments.eye.vision import retinal_saturation_luminance
from simularity.viewer.sequence import (
    SequenceDirectory, SequencePlayback, SequencePlaybackError, assemble_sequence,
)
from tests.sequence_fixture import write_sequence


def _volume(values):
    return (
        {"specific_intensity_cgs": np.asarray(values, dtype=float), "optical_depth": np.ones((2, 2))},
        ["volumetric_synchrotron"],
    )


def _sky(values):
    luminance = np.asarray(values) * retinal_saturation_luminance()
    neutral_xyz = luminance[..., None] * np.array([0.95047, 1.0, 1.08883])
    return {"g_sky": np.ones((2, 2)), "sky_radiance_xyz": neutral_xyz}, ["physical_sky"]


@pytest.fixture
def volume_sequence(tmp_path):
    return write_sequence(tmp_path / "sequence", [
        _volume([[1, 2], [0, np.nan]]),
        _volume([[1, 10], [0, 4]]),
    ])


def test_sequence_numeric_scale_is_global(volume_sequence):
    sequence = SequenceDirectory.open(volume_sequence)
    playback = SequencePlayback(sequence)
    plan = playback.plan("specific_intensity")
    assert plan.bounds == (0.0, 10.0)
    first = playback.render("specific_intensity")
    assert playback.seek(1).config["frame_index"] == 1
    second = playback.render("specific_intensity")
    np.testing.assert_array_equal(first[0, 0], second[0, 0])
    np.testing.assert_array_equal(first[0, 0], (26, 26, 26))
    np.testing.assert_array_equal(first[1, 1], (0, 0, 0))
    assert first[0, 1, 0] < second[0, 1, 0] == 255
    playback.seek(0)
    np.testing.assert_array_equal(playback.render("specific_intensity"), first)


def test_human_eye_uses_same_nd_and_exposure_on_every_frame(tmp_path):
    path = write_sequence(tmp_path / "sky", [
        _sky([[0.2, 0.3], [0.1, 0.1]]), _sky([[0.2, 0.8], [0.1, 0.1]]),
    ])
    playback = SequencePlayback(SequenceDirectory.open(path))
    assert playback.plan("human_eye").bounds is None
    for density in (0.0, 1.0):
        playback.seek(0)
        first = playback.render("human_eye", nd=density, exposure=0.8)
        playback.seek(1)
        second = playback.render("human_eye", nd=density, exposure=0.8)
        np.testing.assert_array_equal(first[0, 0], second[0, 0])
        assert np.any(second[0, 1] > first[0, 1])
        if density == 0:
            bare = second.copy()
        else:
            assert np.all(second[0, 0] < bare[0, 0])


def test_partial_sequence_ignores_stale_frame_directories_and_cannot_export(tmp_path):
    path = write_sequence(tmp_path / "partial", [_volume(np.ones((2, 2))) for _ in range(3)],
                          state="running", completed=[2, 0])
    sequence = SequenceDirectory.open(path)
    assert [frame.index for frame in sequence.frames] == [0, 2]
    playback = SequencePlayback(sequence)
    assert playback.seek(1).config["frame_index"] == 2
    with pytest.raises(SequencePlaybackError, match="out of range"):
        playback.seek(2)
    with pytest.raises(SequencePlaybackError, match="completed sequence"):
        assemble_sequence(path, tmp_path / "png", view_id="specific_intensity")
    assert not (tmp_path / "png").exists()


def test_changed_frame_invalidates_cached_global_range(volume_sequence):
    playback = SequencePlayback(SequenceDirectory.open(volume_sequence))
    playback.render("specific_intensity")
    file = volume_sequence / "frame_00001" / "fields.npz"
    stat = file.stat()
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    with pytest.raises(SequencePlaybackError, match="changed; reopen"):
        playback.render("specific_intensity")


def test_stale_config_does_not_load(volume_sequence):
    path = volume_sequence / "sequence.json"
    document = json.loads(path.read_text())
    document["frames"][1]["T"] += 1
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SequencePlaybackError, match="does not match"):
        SequenceDirectory.open(volume_sequence)


def test_sequence_diagnostic_rejects_mixed_physical_units(tmp_path):
    path = write_sequence(tmp_path / "mixed", [
        _volume(np.ones((2, 2))), _sky(np.ones((2, 2))),
    ])
    playback = SequencePlayback(SequenceDirectory.open(path))
    with pytest.raises(SequencePlaybackError, match="units"):
        playback.plan("flux")


def test_png_cli_export_preserves_shared_scale_and_does_not_mutate_source(volume_sequence, tmp_path):
    sources = {path: path.read_bytes() for path in volume_sequence.rglob("*") if path.is_file()}
    output = tmp_path / "png"
    assert main(["assemble", "--sequence-dir", str(volume_sequence), "--output-dir", str(output),
                 "--view", "specific_intensity"]) == 0
    assert sorted(path.name for path in output.iterdir()) == ["frame_00000.png", "frame_00001.png"]
    first = np.asarray(Image.open(output / "frame_00000.png"))
    second = np.asarray(Image.open(output / "frame_00001.png"))
    np.testing.assert_array_equal(first[0, 0], second[0, 0])
    assert first[0, 1, 0] < second[0, 1, 0]
    assert all(path.read_bytes() == data for path, data in sources.items())
    with pytest.raises(SequencePlaybackError, match="already exists"):
        assemble_sequence(volume_sequence, output, view_id="specific_intensity")


@pytest.mark.parametrize(("extension", "codec"), [(".mp4", "libx264"), (".webm", "libvpx-vp9")])
def test_video_uses_ffmpeg_without_shell(volume_sequence, tmp_path, monkeypatch, extension, codec):
    import simularity.viewer.sequence as module
    monkeypatch.setattr(module.shutil, "which", lambda name: "/fake/ffmpeg")
    calls = []
    monkeypatch.setattr(module.subprocess, "run", lambda cmd, **kwargs: calls.append((cmd, kwargs)))
    output = tmp_path / "png"
    video = tmp_path / ("movie" + extension)
    paths = assemble_sequence(volume_sequence, output, view_id="specific_intensity",
                              video=video, fps=12.0)
    assert len(paths) == 2
    cmd, kwargs = calls[0]
    assert cmd[0] == "/fake/ffmpeg"
    assert cmd[cmd.index("-framerate") + 1] == "12"
    assert cmd[cmd.index("-i") + 1] == str(output / "frame_%05d.png")
    assert cmd[cmd.index("-c:v") + 1] == codec
    assert cmd[-1] == str(video)
    assert "-n" in cmd
    assert kwargs["check"] and not kwargs.get("shell", False)


def test_missing_ffmpeg_errors_before_writing(volume_sequence, tmp_path, monkeypatch):
    import simularity.viewer.sequence as module
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    with pytest.raises(SequencePlaybackError, match="ffmpeg on PATH"):
        assemble_sequence(volume_sequence, tmp_path / "png", view_id="specific_intensity",
                          video=tmp_path / "movie.webm")
    assert not (tmp_path / "png").exists()


def test_sequence_metadata_survives_transient_atomic_replacement_lock(volume_sequence, monkeypatch):
    status = volume_sequence / "sequence_status.json"
    read_text = Path.read_text
    attempts = 0

    def flaky(path, *args, **kwargs):
        nonlocal attempts
        if path == status:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated Windows replacement lock")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky)
    assert len(SequenceDirectory.open(volume_sequence).frames) == 2
    assert attempts == 2


def test_real_sequence_cli_to_png_assembly(tmp_path):
    from simularity.sequence import dumps_sequence, frame_from_bl

    frames = [
        frame_from_bl(spin=spin, disc={"enabled": True, "r_out": 20.0})
        for spin in (0.0, 0.8)
    ]
    config = tmp_path / "sequence.json"
    config.write_text(dumps_sequence({"schema_version": 1, "frames": frames}), encoding="utf-8")
    directory = tmp_path / "run"
    assert main(["sequence", "--config", str(config), "--output-dir", str(directory),
                 "--size", "2", "--backend", "python"]) == 0
    output = tmp_path / "png"
    assert main(["assemble", "--sequence-dir", str(directory), "--output-dir", str(output),
                 "--view", "human_eye", "--nd", "2", "--exposure", "0.5"]) == 0
    playback = SequencePlayback(SequenceDirectory.open(directory))
    assert playback.sequence.complete and len(playback.sequence.frames) == 2
    for position in (0, 1):
        playback.seek(position)
        expected = playback.render("human_eye", nd=2.0, exposure=0.5)
        with Image.open(output / f"frame_{position:05d}.png") as png:
            np.testing.assert_array_equal(np.asarray(png), expected)
