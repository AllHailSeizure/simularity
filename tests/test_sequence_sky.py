"""Offline physical-sky sequence archive, camera and asset verification."""

from __future__ import annotations

import math

import numpy as np
import pytest

from simularity.cli import main
from simularity.ks.render import render
from simularity.manifest import load_archive
from simularity.sequence import dumps_sequence, frame_from_bl, read_sequence_status, run_sequence
from simularity.sequence.runner import camera_from_frame, frame_archive_is_valid, frame_directory
from simularity.sequence.schema import SequenceError, validate_scene
from simularity.sky.exr import write_uncompressed_exr_rgb
from simularity.sky.milkyway import load_milkyway_map
from simularity.sky.provenance import sha256_file
from simularity.sky.render import render_traced_sky
from simularity.sky.schema import StarCatalog, empty_stars, unit_vectors
from simularity.viewer.sequence import SequenceDirectory, SequencePlayback, assemble_sequence

SETTINGS = {"size": 2, "fov": 20., "yaw": 160., "backend": "python",
            "rtol": 1e-8, "atol": 1e-10, "workers": 1}


def _assets(directory):
    directory.mkdir(parents=True, exist_ok=True)
    stars = empty_stars(2)
    stars["ra_deg"] = [35., 18.]
    stars["dec_deg"] = [28., 9.]
    stars["flux"] = [1e-6, 2e-6]
    stars["t_eff_k"] = [3000., 10000.]
    cat = StarCatalog(stars).save(directory / "stars.skybin")
    rgb = np.linspace(.05, 1., 4*8*3).reshape(4, 8, 3)
    sky = write_uncompressed_exr_rgb(directory / "map.exr", rgb)
    return cat, sky


def _document(catalog, sky_map, **overrides):
    # Nontrivial frame state: two different observer tetrads plus nonzero
    # yaw at run time. Exact angle, ray and frame comparisons follow.
    scene_sky = {"catalog": str(catalog), "map": str(sky_map),
                 "map_star_subtracted": True, "max_refinement_depth": 1,
                 "refinement_ray_budget": 1000, **overrides}
    frames = [
        frame_from_bl(M=1., spin=.4, r=12., theta=1.2, phi=.1, roll=.17,
                      sky=scene_sky),
        frame_from_bl(M=1., spin=.4, r=12., theta=1.2, phi=.1, roll=-.31,
                      observer="boost", beta=(.05, -.03, .2), t=1.7, sky=scene_sky),
    ]
    # A genuine pitch of the stored tetrad is not expressible by the
    # exterior observer model's beta + roll alone.
    angle = .08
    e1, e2 = np.asarray(frames[1]["e1_ks"]), np.asarray(frames[1]["e2_ks"])
    frames[1]["e1_ks"] = (math.cos(angle)*e1 - math.sin(angle)*e2).tolist()
    frames[1]["e2_ks"] = (math.sin(angle)*e1 + math.cos(angle)*e2).tolist()
    return {"schema_version": 1, "frames": frames}


def test_actual_traced_sky_and_viewer_relative_assets(tmp_path):
    catalog, sky_map = _assets(tmp_path / "assets")
    sequence = _document("assets/stars.skybin", "assets/map.exr")
    config = tmp_path / "sequence.json"
    config.write_text(dumps_sequence(sequence), encoding="utf-8")
    args = ["sequence", "--config", str(config), "--output-dir", str(tmp_path)]
    for key, value in SETTINGS.items():
        args.extend(("--" + key, str(value)))
    assert main(args) == 0
    status = read_sequence_status(tmp_path)
    assert status["state"] == "completed" and status["completed_frames"] == [0, 1]
    original = StarCatalog.load(catalog)
    expected_map = load_milkyway_map(path=sky_map)
    options = {"backend": "python", "rtol": SETTINGS["rtol"], "atol": SETTINGS["atol"],
               "workers": 1, "yaw": math.radians(SETTINGS["yaw"])}
    radiances = []
    for i, frame in enumerate(sequence["frames"]):
        archive = load_archive(frame_directory(tmp_path, i))
        assert archive.capabilities == ("geodesic", "physical_sky")
        assert archive.config["sky_sha256"] == {"catalog": sha256_file(catalog),
                                                 "map": sha256_file(sky_map)}
        assert archive.config["sky_refinement"]["max_refinement_depth"] == 1
        scale = archive.manifest["physical_scale"]
        assert scale["sky_catalog"]["sha256"] == sha256_file(catalog)
        assert scale["sky_map"]["sha256"] == sha256_file(sky_map)
        assert scale["sky_map"]["star_subtracted_provenance"] == "caller declaration"
        assert "license" not in scale["sky_catalog"]
        assert archive.fields["sky_unresolved_star_omega"]["units"] == "sr"
        assert archive.fields["sky_background_xyz"]["color_space"] == "CIE_1931_XYZ"
        camera = camera_from_frame(frame)
        direct = render_traced_sky(camera, 2, math.radians(20), expected_map,
                                   unit_vectors(original.ra_deg, original.dec_deg), original.flux,
                                   star_temperatures_k=original.t_eff_k,
                                   max_refinement_depth=1, refinement_ray_budget=1000, **options)
        geometry = render(camera, 2, math.radians(20), **options)
        for name in ("ray_class", "theta", "phi", "g", "rgb"):
            if name == "ray_class":
                np.testing.assert_array_equal(archive.arrays[name], geometry[name])
            else:
                np.testing.assert_allclose(archive.arrays[name], geometry[name],
                                           rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(archive.arrays["sky_radiance_xyz"], direct["radiance_xyz"])
        np.testing.assert_allclose(archive.arrays["g_sky"], direct["g_sky"])
        np.testing.assert_allclose(archive.arrays["sky_radiance_xyz"],
                                   archive.arrays["sky_background_xyz"] + archive.arrays["sky_star_xyz"])
        np.testing.assert_allclose(archive.arrays["sky_observed_omega"],
                                   archive.arrays["sky_resolved_star_omega"]
                                   + archive.arrays["sky_captured_star_omega"]
                                   + archive.arrays["sky_unresolved_star_omega"], atol=1e-14)
        assert np.any(archive.arrays["sky_star_xyz"][..., 1] > 0)
        radiances.append(archive.arrays["sky_radiance_xyz"])
    assert not np.allclose(*radiances)
    assert config.read_text(encoding="utf-8") == dumps_sequence(sequence)
    # Playback never fetches/reopens the original sky assets.
    catalog.unlink()
    sky_map.unlink()
    playback = SequencePlayback(SequenceDirectory.open(tmp_path))
    playback.seek(1)
    assert playback.render("human_eye").shape == (2, 2, 3)
    paths = assemble_sequence(tmp_path, tmp_path / "png", view_id="human_eye")
    assert len(paths) == 2


def test_resume_invalidation_and_hash_pins(tmp_path):
    cat, sky_map = _assets(tmp_path / "assets")
    frame = _document(cat, sky_map)["frames"][0]
    sequence = {"schema_version": 1, "frames": [frame]}
    settings = {**SETTINGS, "size": 1}
    output = tmp_path / "run"
    run_sequence(sequence, output, render_settings=settings)
    directory = frame_directory(output, 0)
    archive = directory / "fields.npz"
    initial = load_archive(directory)
    before = archive.stat().st_mtime_ns
    run_sequence(sequence, output, render_settings=settings)
    assert archive.stat().st_mtime_ns == before
    # At the same path a modified map must invalidate the cache.
    write_uncompressed_exr_rgb(sky_map, np.ones((4, 8, 3)) * 4)
    run_sequence(sequence, output, render_settings=settings)
    changed = load_archive(directory)
    assert changed.config["sky_sha256"]["map"] != initial.config["sky_sha256"]["map"]
    assert not np.allclose(changed.arrays["sky_radiance_xyz"],
                           initial.arrays["sky_radiance_xyz"])
    assert not frame_archive_is_valid(directory, initial.config)
    stars = StarCatalog.load(cat)
    stars.stars["flux"] *= 2
    stars.save(cat)
    run_sequence(sequence, output, render_settings=settings)
    changed_catalog = load_archive(directory)
    assert changed_catalog.config["sky_sha256"]["catalog"] != changed.config["sky_sha256"]["catalog"]
    assert not frame_archive_is_valid(directory, changed.config)
    # An otherwise complete archive missing required coverage is not resumable.
    with np.load(archive, allow_pickle=False) as handle:
        payload = {name: handle[name] for name in handle.files if name != "sky_unresolved_star_omega"}
    np.savez_compressed(archive, **payload)
    assert not frame_archive_is_valid(directory, changed_catalog.config)
    run_sequence(sequence, output, render_settings=settings)
    assert frame_archive_is_valid(directory, changed_catalog.config)
    # Declared pins reject mismatches rather than silently rendering a new asset.
    frame["scene"]["sky"]["map_sha256"] = initial.config["sky_sha256"]["map"]
    with pytest.raises(SequenceError, match="map SHA-256"):
        run_sequence(sequence, output, render_settings=settings)


def test_asset_change_during_render_fails_before_archive_commit(tmp_path, monkeypatch):
    cat, sky_map = _assets(tmp_path / "assets")
    frame = _document(cat, sky_map)["frames"][0]
    from simularity.sequence import runner
    original = runner.render_frame_fields

    def changed(frame, settings):
        result = original(frame, settings)
        cat.write_bytes(cat.read_bytes() + b"changed")
        return result

    monkeypatch.setattr(runner, "render_frame_fields", changed)
    with pytest.raises(SequenceError, match="assets changed"):
        run_sequence({"schema_version": 1, "frames": [frame]}, tmp_path / "out",
                     render_settings={**SETTINGS, "size": 1})
    assert not (tmp_path / "out" / "frame_00000" / "fields.npz").exists()


@pytest.mark.parametrize("medium", ["disc", "grmhd"])
def test_combined_transfer_is_rejected(tmp_path, medium):
    cat, sky_map = _assets(tmp_path / "assets")
    frame = _document(cat, sky_map)["frames"][0]
    frame["scene"][medium] = {"enabled": True} if medium == "disc" else {"path": "unused.h5"}
    with pytest.raises(SequenceError, match="combined physical-sky"):
        run_sequence({"schema_version": 1, "frames": [frame]}, tmp_path / "out",
                     render_settings=SETTINGS)


def test_local_map_requires_explicit_star_subtraction(tmp_path):
    cat, sky_map = _assets(tmp_path / "assets")
    frame = _document(cat, sky_map)["frames"][0]
    del frame["scene"]["sky"]["map_star_subtracted"]
    with pytest.raises(SequenceError, match="map_star_subtracted"):
        run_sequence({"schema_version": 1, "frames": [frame]}, tmp_path / "out",
                     render_settings=SETTINGS)


@pytest.mark.parametrize("sky", [{"catalog_sha256": "bad"}, {"map_star_subtracted": 1},
                                  {"max_refinement_depth": True}, {"max_refinement_depth": 13},
                                  {"refinement_distortion": 1}, {"refinement_ray_budget": 0}])
def test_schema_rejects_malformed_pins_and_refinement(sky):
    with pytest.raises(SequenceError):
        validate_scene({"sky": sky})


def test_explicit_content_pins_are_checked(tmp_path):
    cat, sky_map = _assets(tmp_path / "assets")
    frame = _document(cat, sky_map, catalog_sha256=sha256_file(cat).upper(),
                      map_sha256=sha256_file(sky_map))["frames"][0]
    sequence = {"schema_version": 1, "frames": [frame]}
    run_sequence(sequence, tmp_path / "out", render_settings={**SETTINGS, "size": 1})
    frame["scene"]["sky"]["catalog_sha256"] = "0" * 64
    with pytest.raises(SequenceError, match="catalog SHA-256"):
        run_sequence(sequence, tmp_path / "out", render_settings={**SETTINGS, "size": 1})


def test_native_sky_sequence_matches_python(tmp_path):
    from simularity.sky.backend import native_available
    from simularity.sequence.runner import render_frame_fields

    if not native_available():
        pytest.skip("native extension not available")
    cat, sky_map = _assets(tmp_path / "assets")
    frame = _document(cat, sky_map)["frames"][1]
    py, py_caps = render_frame_fields(frame, SETTINGS)
    cpp, cpp_caps = render_frame_fields(frame, {**SETTINGS, "backend": "cpp"})
    assert py_caps == cpp_caps == ["geodesic", "physical_sky"]
    np.testing.assert_array_equal(py["ray_class"], cpp["ray_class"])
    for name in ("g", "theta", "phi", "sky_radiance_xyz", "sky_observed_omega",
                 "sky_resolved_star_omega", "sky_unresolved_star_omega"):
        np.testing.assert_allclose(py[name], cpp[name], rtol=1e-5, atol=1e-9)


def test_physical_sky_inspection_never_certifies_altered_radiance(tmp_path):
    from simularity.manifest import retrace_verification
    from simularity.viewer.inspector import current_retrace_identity, inspect_pixel

    cat, sky_map = _assets(tmp_path / "assets")
    frame = _document(cat, sky_map)["frames"][1]
    output = tmp_path / "run"
    run_sequence({"schema_version": 1, "frames": [frame]}, output,
                 render_settings=SETTINGS)
    directory = frame_directory(output, 0)
    before = load_archive(directory)
    # The archive has a genuinely matching installed solver and geometry;
    # without the inherited physical-sky guard it would be marked verified.
    identity = current_retrace_identity(before.config)
    assert retrace_verification(before.config, identity) == "verified"
    assert before.config["provenance"] == identity["provenance"]
    report = inspect_pixel(before, (0, 0))
    assert report.ray_class == before.arrays["ray_class"][0, 0] == "escaped"
    assert report.g == pytest.approx(before.arrays["g_sky"][0, 0])
    assert report.verification == "unverified"

    file = directory / "fields.npz"
    with np.load(file, allow_pickle=False) as handle:
        payload = {name: handle[name] for name in handle.files}
    payload["sky_radiance_xyz"] = payload["sky_radiance_xyz"].copy()
    payload["sky_radiance_xyz"][0, 0] *= 10
    np.savez_compressed(file, **payload)
    # The sky assets have also changed since rendering. Geometry still
    # matches; the inspector must not certify the altered archived radiance.
    write_uncompressed_exr_rgb(sky_map, np.ones((4, 8, 3)) * 4)
    after = load_archive(directory)
    assert not np.allclose(after.arrays["sky_radiance_xyz"][0, 0],
                           before.arrays["sky_radiance_xyz"][0, 0])
    assert after.config == before.config
    report = inspect_pixel(after, (0, 0))
    assert report.g == pytest.approx(before.arrays["g_sky"][0, 0])
    assert report.verification == "unverified"

    # A centre-ray discrepancy is still a real mismatch, not hidden by
    # the more conservative physical-sky verification status.
    payload["g"] = payload["g"].copy()
    payload["g"][0, 0] *= 2
    payload["g_sky"] = payload["g"].copy()
    np.savez_compressed(file, **payload)
    assert inspect_pixel(directory, (0, 0)).verification == "mismatch"
