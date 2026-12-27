"""Headless instrument-projection registry and single-ray pixel inspector."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from simularity.cli import main
from simularity.ks.geometry import time_shift
from simularity.manifest import load_archive, write_archive
from simularity.viewer import (
    inspect_pixel,
    is_compatible,
    list_views,
    render_view,
)
from simularity.viewer.archive import camera_from_config
from simularity.viewer.registry import VIEW_IDS


def _config(**overrides):
    payload = {
        "schema_version": 1,
        "spin": 0.0,
        "charge": 0.0,
        "r": 10.0,
        "theta": 90.0,
        "phi": 0.0,
        "observer": "zamo",
        "beta": None,
        "size": 4,
        "fov": 60.0,
        "yaw": 0.0,
        "disc": False,
        "disc_r_out": 20.0,
        "backend": "python",
        "rtol": 1e-8,
        "atol": 1e-10,
        "workers": 1,
        "provenance": {"package": "simularity", "version": "0.3.0", "commit": "abc"},
    }
    payload.update(overrides)
    return payload


def _write_legacy(path, arrays, config):
    np.savez_compressed(path, config_json=json.dumps(config), **arrays)


def _compatible_ids(archive):
    return {info.view_id for info in list_views(archive) if info.compatible}


@pytest.fixture(scope="module")
def geodesic_archive(tmp_path_factory):
    directory = tmp_path_factory.mktemp("geodesic")
    assert main([
        "run", "--backend", "python", "--size", "4", "--output-dir", str(directory),
    ]) == 0
    return load_archive(directory)


@pytest.fixture(scope="module")
def thin_disc_archive(tmp_path_factory):
    directory = tmp_path_factory.mktemp("disc")
    assert main([
        "run", "--backend", "python", "--size", "4", "--disc", "--theta", "60",
        "--output-dir", str(directory),
    ]) == 0
    return load_archive(directory)


def test_viewer_imports_without_pyside6():
    import subprocess

    import simularity.viewer as viewer

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import simularity, simularity.viewer, sys; "
            "assert 'PySide6' not in sys.modules; "
            "assert 'PyQt5' not in sys.modules; "
            "assert 'PyQt6' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr
    assert viewer.list_views
    viewer_root = Path(viewer.__file__).resolve().parent
    for path in viewer_root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import PySide6" not in text
        assert "from PySide6" not in text
        assert "import PyQt" not in text


def test_geodesic_gating(geodesic_archive):
    compatible = _compatible_ids(geodesic_archive)
    assert compatible == {
        "redshift_g",
        "flux",
        "specific_intensity",
        "ray_class",
        "escape_angles",
    }
    for view_id in ("human_eye", "xmm_epic_pn", "eht_230ghz", "crossing_order",
                    "brightness_temperature", "optical_depth"):
        assert not is_compatible(view_id, geodesic_archive)
        result = render_view(view_id, geodesic_archive)
        assert result.compatible is False
        assert result.image is None
        assert result.reason
    g_view = render_view("redshift_g", geodesic_archive)
    assert g_view.compatible is True
    np.testing.assert_array_equal(g_view.image, geodesic_archive.arrays["g"])
    class_view = render_view("ray_class", geodesic_archive)
    np.testing.assert_array_equal(class_view.image, geodesic_archive.arrays["ray_class"])
    angles = render_view("escape_angles", geodesic_archive)
    np.testing.assert_array_equal(angles.image[..., 0], geodesic_archive.arrays["theta"])
    np.testing.assert_array_equal(angles.image[..., 1], geodesic_archive.arrays["phi"])


def test_thin_disc_gating_and_live_eye_scales(thin_disc_archive, tmp_path):
    compatible = _compatible_ids(thin_disc_archive)
    assert "human_eye" in compatible
    assert "xmm_epic_pn" in compatible
    assert "redshift_g" in compatible
    assert "flux" in compatible
    assert "crossing_order" in compatible
    assert "eht_230ghz" not in compatible
    assert "ray_class" not in compatible
    assert "brightness_temperature" not in compatible
    assert "optical_depth" not in compatible

    before_config = json.dumps(thin_disc_archive.config, sort_keys=True)
    before_manifest = json.dumps(thin_disc_archive.manifest, sort_keys=True)
    eye = render_view(
        "human_eye",
        thin_disc_archive,
        M_solar=10.0,
        mdot_eddington=0.1,
        nd=5,
        glare=False,
        exposure=1.0,
    )
    assert eye.compatible is True
    assert eye.image.shape == thin_disc_archive.arrays["g"].shape
    assert eye.units == "cd m^-2"
    assert eye.rgb is not None
    assert eye.metadata["nd"] == 5
    reloaded = load_archive(thin_disc_archive.path)
    assert json.dumps(reloaded.config, sort_keys=True) == before_config
    assert json.dumps(reloaded.manifest, sort_keys=True) == before_manifest
    assert "nd" not in reloaded.config
    assert "M_solar" not in reloaded.manifest.get("physical_scale", {})
    assert "mdot_eddington" not in reloaded.manifest.get("physical_scale", {})

    xmm = render_view("xmm_epic_pn", thin_disc_archive)
    assert xmm.compatible is True
    assert xmm.units == "keV"
    xmm_phys = render_view(
        "xmm_epic_pn",
        thin_disc_archive,
        M_solar=1.0e6,
        distance_l_mpc=10.0,
        redshift=0.0,
    )
    assert xmm_phys.compatible is True
    assert xmm_phys.units == "photons s^-1 cm^-2"
    order = render_view("crossing_order", thin_disc_archive)
    np.testing.assert_array_equal(order.image, thin_disc_archive.arrays["order"])

    blocked = render_view("eht_230ghz", thin_disc_archive)
    assert blocked.compatible is False
    assert "volumetric_synchrotron" in blocked.reason


def test_volumetric_and_physical_sky_gating(tmp_path):
    volume = tmp_path / "volume.npz"
    intensity = np.linspace(0.0, 1.0e-4, 16).reshape(4, 4)
    write_archive(
        volume,
        {
            "specific_intensity_cgs": intensity,
            "optical_depth": np.full((4, 4), 0.2),
        },
        _config(r=1000.0, size=4, fov=0.01),
        capabilities=["volumetric_synchrotron"],
        physical_scale={
            "M_solar": 6.5e9,
            "mdot_eddington": 1.0e-4,
            "distance_pc": 16.8e6,
            "freq_hz": 2.3e11,
        },
    )
    loaded = load_archive(volume)
    compatible = _compatible_ids(loaded)
    assert "eht_230ghz" in compatible
    assert "specific_intensity" in compatible
    assert "brightness_temperature" in compatible
    assert "optical_depth" in compatible
    assert "flux" in compatible
    assert "human_eye" not in compatible
    assert "xmm_epic_pn" not in compatible
    assert "ray_class" not in compatible
    eht = render_view("eht_230ghz", loaded, beam_fwhm_uas=20.0)
    assert eht.compatible is True
    assert eht.units == "K"
    assert eht.image.shape == (4, 4)
    assert np.all(np.isfinite(eht.image))
    assert eht.metadata["flux_density_jy"] is not None
    assert eht.metadata["pixel_uas"] > 0.0
    tb = render_view("brightness_temperature", loaded)
    tau = render_view("optical_depth", loaded)
    np.testing.assert_array_equal(tau.image, loaded.arrays["optical_depth"])
    assert tb.image.shape == (4, 4)

    sky = tmp_path / "sky.npz"
    radiance = np.zeros((4, 4, 3), dtype=float)
    radiance[..., 1] = 12.0
    write_archive(
        sky,
        {"g_sky": np.ones((4, 4)), "sky_radiance_xyz": radiance},
        _config(disc=False),
        capabilities=["physical_sky"],
        physical_scale={"sky_catalog": {"name": "fixture"}, "sky_map": {"name": "uniform"}},
    )
    sky_loaded = load_archive(sky)
    sky_ids = _compatible_ids(sky_loaded)
    assert "human_eye" in sky_ids
    assert "redshift_g" in sky_ids
    assert "specific_intensity" in sky_ids
    assert "xmm_epic_pn" not in sky_ids
    assert "eht_230ghz" not in sky_ids
    eye = render_view("human_eye", sky_loaded, nd=0)
    assert eye.compatible is True
    assert eye.image == pytest.approx(12.0)
    g_sky = render_view("redshift_g", sky_loaded)
    np.testing.assert_array_equal(g_sky.image, sky_loaded.arrays["g_sky"])


def test_legacy_config_json_only_gating(tmp_path):
    geodesic = tmp_path / "legacy_geo.npz"
    arrays = {
        "ray_class": np.array([["escaped", "captured"], ["captured", "escaped"]]),
        "theta": np.array([[0.1, np.nan], [np.nan, 0.2]]),
        "phi": np.array([[0.3, np.nan], [np.nan, 0.4]]),
        "g": np.array([[1.0, np.nan], [np.nan, 1.1]]),
        "g4": np.array([[1.0, np.nan], [np.nan, 1.4]]),
        "temperature_ratio": np.array([[1.0, np.nan], [np.nan, 1.1]]),
        "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
    }
    _write_legacy(geodesic, arrays, _config(size=2))
    loaded = load_archive(geodesic)
    assert loaded.legacy is True
    ids = _compatible_ids(loaded)
    assert "ray_class" in ids
    assert "escape_angles" in ids
    assert "redshift_g" in ids
    assert "human_eye" not in ids
    assert "eht_230ghz" not in ids
    assert render_view("ray_class", loaded).compatible is True

    disc = tmp_path / "legacy_disc.npz"
    shape = (2, 2)
    disc_arrays = {
        "hit": np.ones(shape, dtype=bool),
        "r": np.full(shape, 10.0),
        "phi": np.zeros(shape),
        "g": np.ones(shape),
        "mu_em": np.full(shape, 0.8),
        "order": np.zeros(shape, dtype=int),
        "x": np.zeros(shape),
        "y": np.zeros(shape),
        "delta_omega": np.full(shape, 1.0e-3),
        "fov": np.full(shape, math.radians(60.0)),
        "g_inf": np.ones(shape),
        "camera_radius": np.full(shape, 10.0),
    }
    _write_legacy(disc, disc_arrays, _config(disc=True, size=2))
    disc_loaded = load_archive(disc)
    assert disc_loaded.legacy is True
    disc_ids = _compatible_ids(disc_loaded)
    assert "human_eye" in disc_ids
    assert "xmm_epic_pn" in disc_ids
    assert "crossing_order" in disc_ids
    assert "eht_230ghz" not in disc_ids
    eye = render_view("human_eye", disc_loaded, M_solar=10.0, mdot_eddington=0.1)
    assert eye.compatible is True


def test_unknown_view_and_manifest_mutation_are_rejected(geodesic_archive):
    with pytest.raises(ValueError, match="unknown view"):
        is_compatible("not_a_view", geodesic_archive)
    with pytest.raises(ValueError, match="manifest_json"):
        render_view("redshift_g", geodesic_archive, manifest_json={})


def _pick_pixels(mask_true, mask_false):
    true_idx = np.argwhere(mask_true)
    false_idx = np.argwhere(mask_false)
    assert len(true_idx) and len(false_idx)
    return (int(true_idx[0][1]), int(true_idx[0][0])), (int(false_idx[0][1]), int(false_idx[0][0]))


def test_inspector_parity_on_geodesic_pixels(geodesic_archive):
    classes = geodesic_archive.arrays["ray_class"]
    escaped = classes == "escaped"
    captured = classes == "captured"
    escaped_px, captured_px = _pick_pixels(escaped, captured)
    for column, row in (escaped_px, captured_px, (0, 0), (3, 3)):
        inspection = inspect_pixel(geodesic_archive, (column, row))
        assert inspection.column == column
        assert inspection.row == row
        assert inspection.ray_class == str(classes[row, column])
        archived_g = geodesic_archive.arrays["g"][row, column]
        if inspection.ray_class == "escaped":
            assert inspection.g == pytest.approx(archived_g)
            assert inspection.theta == pytest.approx(geodesic_archive.arrays["theta"][row, column])
            assert inspection.phi == pytest.approx(geodesic_archive.arrays["phi"][row, column])
        else:
            assert math.isnan(archived_g)
            assert inspection.g is None or math.isnan(inspection.g)
        assert inspection.verification == "verified"
        _assert_history(inspection)


def test_inspector_parity_on_thin_disc_pixels(thin_disc_archive):
    hit = thin_disc_archive.arrays["hit"]
    hit_px, miss_px = _pick_pixels(hit, ~hit)
    for column, row in (hit_px, miss_px):
        inspection = inspect_pixel(thin_disc_archive, col=column, row=row)
        assert inspection.hit is bool(hit[row, column])
        assert inspection.order == int(thin_disc_archive.arrays["order"][row, column])
        if inspection.hit:
            assert inspection.g == pytest.approx(thin_disc_archive.arrays["g"][row, column])
            assert inspection.hit_r == pytest.approx(thin_disc_archive.arrays["r"][row, column])
            assert inspection.hit_phi == pytest.approx(thin_disc_archive.arrays["phi"][row, column])
            assert inspection.g_inf == pytest.approx(thin_disc_archive.arrays["g_inf"][row, column])
        assert inspection.verification == "verified"
        _assert_history(inspection)
        keyed = inspect_pixel(thin_disc_archive, x=column, y=row)
        assert keyed.g == inspection.g or (
            keyed.g is not None and inspection.g is not None
            and math.isnan(keyed.g) and math.isnan(inspection.g)
        )


def _assert_history(inspection):
    history = inspection.history
    assert history.r.size >= 1
    assert history.theta.shape == history.r.shape
    assert history.phi.shape == history.r.shape
    assert history.t.shape == history.r.shape
    assert history.cartesian.shape == (history.r.size, 4)
    assert inspection.r_min is not None and math.isfinite(inspection.r_min)
    assert inspection.r_min == pytest.approx(float(np.nanmin(history.r)))
    assert inspection.delta_phi is not None and math.isfinite(inspection.delta_phi)
    assert inspection.winding_turns == pytest.approx(inspection.delta_phi / math.tau)
    assert inspection.delta_t is not None and math.isfinite(inspection.delta_t)
    assert inspection.null_residual is not None and math.isfinite(inspection.null_residual)
    assert inspection.null_residual >= 0.0
    assert inspection.energy_drift is not None and math.isfinite(inspection.energy_drift)
    assert inspection.angular_momentum_drift is not None
    assert math.isfinite(inspection.angular_momentum_drift)


def test_inspector_reports_mismatch_and_unverified(geodesic_archive, tmp_path):
    arrays = {
        name: np.array(value, copy=True)
        for name, value in geodesic_archive.arrays.items()
        if name not in {"config_json", "manifest_json"}
    }
    arrays["g"] = np.array(arrays["g"], copy=True)
    escaped = np.argwhere(geodesic_archive.arrays["ray_class"] == "escaped")[0]
    row, column = int(escaped[0]), int(escaped[1])
    arrays["g"][row, column] = float(arrays["g"][row, column]) + 0.25
    path = tmp_path / "mismatch.npz"
    write_archive(path, arrays, geodesic_archive.config, capabilities=["geodesic"])
    mismatched = inspect_pixel(path, (column, row))
    assert mismatched.verification == "mismatch"

    unverified_config = dict(geodesic_archive.config)
    unverified_config["provenance"] = {
        **unverified_config["provenance"],
        "commit": None,
    }
    unverified_path = tmp_path / "unverified.npz"
    original = {
        name: geodesic_archive.arrays[name]
        for name in geodesic_archive.arrays
        if name not in {"config_json", "manifest_json"}
    }
    write_archive(unverified_path, original, unverified_config, capabilities=["geodesic"])
    unverified = inspect_pixel(unverified_path, (column, row))
    assert unverified.verification == "unverified"


def _write_m87_volume(path, *, physical_scale=True, intensity=None):
    if intensity is None:
        intensity = np.zeros((8, 8), dtype=float)
        intensity[3:5, 3:5] = 1.0e-4
        intensity[0, 0] = 4.0e-4
    payload = {
        "specific_intensity_cgs": np.asarray(intensity, dtype=float),
        "optical_depth": np.full(np.asarray(intensity).shape, 0.2),
    }
    scale = None
    if physical_scale:
        scale = {
            "M_solar": 6.5e9,
            "mdot_eddington": 1.0e-4,
            "distance_pc": 16.8e6,
            "freq_hz": 2.3e11,
        }
    write_archive(
        path,
        payload,
        _config(r=1000.0, size=int(np.asarray(intensity).shape[1]), fov=0.01),
        capabilities=["volumetric_synchrotron"],
        physical_scale=scale,
    )
    return load_archive(path)


def test_eht_beam_smooths_m87_scale_and_tracks_physical_scale(tmp_path):
    loaded = _write_m87_volume(tmp_path / "m87.npz")
    raw = render_view("brightness_temperature", loaded)
    eht = render_view("eht_230ghz", loaded, beam_fwhm_uas=20.0)
    assert eht.compatible is True
    assert eht.metadata["pixel_uas"] == pytest.approx(
        _expected_eht_pixel_uas(loaded, mass_msun=6.5e9, distance_pc=16.8e6)
    )
    assert eht.metadata["pixel_uas"] < 1.0
    peak_drop = float(np.max(raw.image) - np.max(eht.image))
    assert peak_drop > 0.05 * float(np.max(raw.image))
    assert float(np.max(np.abs(eht.image - raw.image))) > 0.05 * float(np.max(raw.image))

    heavier = render_view("eht_230ghz", loaded, beam_fwhm_uas=20.0, M_solar=1.3e10)
    farther = render_view("eht_230ghz", loaded, beam_fwhm_uas=20.0, distance_pc=3.36e7)
    assert heavier.metadata["pixel_uas"] == pytest.approx(2.0 * eht.metadata["pixel_uas"])
    assert farther.metadata["pixel_uas"] == pytest.approx(0.5 * eht.metadata["pixel_uas"])
    assert float(np.max(np.abs(heavier.image - eht.image))) > 0.01 * float(np.max(eht.image))
    assert float(np.max(np.abs(farther.image - eht.image))) > 0.01 * float(np.max(eht.image))


def test_eht_beam_smooths_rectangular_volumetric_archive(tmp_path):
    intensity = np.zeros((6, 8), dtype=float)
    intensity[2:4, 3:5] = 1.0e-4
    intensity[0, 0] = 4.0e-4
    loaded = _write_m87_volume(tmp_path / "m87_rect.npz", intensity=intensity)
    raw = render_view("brightness_temperature", loaded)
    eht = render_view("eht_230ghz", loaded, beam_fwhm_uas=20.0)
    assert eht.compatible is True
    assert eht.image.shape == (6, 8)
    assert raw.image.shape == (6, 8)
    assert eht.metadata["pixel_uas"] == pytest.approx(
        _expected_eht_pixel_uas(loaded, mass_msun=6.5e9, distance_pc=16.8e6)
    )
    peak_drop = float(np.max(raw.image) - np.max(eht.image))
    assert peak_drop > 0.05 * float(np.max(raw.image))
    assert float(np.max(np.abs(eht.image - raw.image))) > 0.05 * float(np.max(raw.image))
    np.testing.assert_allclose(
        eht.metadata["beam_convolved_brightness_temperature_k"],
        eht.image,
    )


def test_eht_angular_beam_requires_calibrated_physical_scale(tmp_path):
    loaded = _write_m87_volume(tmp_path / "uncalibrated.npz", physical_scale=False)
    with pytest.raises(ValueError, match="calibrated M_solar and distance_pc"):
        render_view("eht_230ghz", loaded, beam_fwhm_uas=20.0)
    live = render_view(
        "eht_230ghz",
        loaded,
        beam_fwhm_uas=20.0,
        M_solar=6.5e9,
        distance_pc=16.8e6,
    )
    assert live.compatible is True
    assert live.metadata["pixel_uas"] > 0.0


def _expected_eht_pixel_uas(archive, *, mass_msun, distance_pc):
    from simularity.transfer.units import PARSEC_CM, gravitational_radius_cm_from_msun

    width = int(archive.arrays["specific_intensity_cgs"].shape[1])
    fov = math.radians(float(archive.config["fov"]))
    spacing = 2.0 * math.tan(0.5 * fov) / float(width)
    pixel_m = float(archive.config["r"]) * spacing
    pixel_rad = pixel_m * gravitational_radius_cm_from_msun(mass_msun) / (distance_pc * PARSEC_CM)
    return pixel_rad * 206264806247.09636


def test_inspector_disc_history_terminates_at_first_opaque_hit(thin_disc_archive):
    hit = thin_disc_archive.arrays["hit"]
    hit_px, miss_px = _pick_pixels(hit, ~hit)
    inspection = inspect_pixel(thin_disc_archive, hit_px)
    assert inspection.hit is True
    history = inspection.history
    assert history.r.size >= 2
    assert history.r[-1] == pytest.approx(inspection.hit_r)
    assert history.phi[-1] == pytest.approx(inspection.hit_phi)
    assert history.theta[-1] == pytest.approx(0.5 * math.pi, abs=1e-6)
    assert abs(float(history.cartesian[-1, 3])) <= 1e-8
    assert inspection.r_min == pytest.approx(float(np.nanmin(history.r)))
    assert np.all(np.diff(history.lam) >= -1e-15)
    # Later samples would leave the opaque hit; the stored path ends there.
    assert history.lam[-1] == pytest.approx(float(np.max(history.lam)))
    miss = inspect_pixel(thin_disc_archive, miss_px)
    assert miss.hit is False
    _assert_history(miss)


def test_inspector_disc_history_keeps_every_integration_window(thin_disc_archive):
    hit = thin_disc_archive.arrays["hit"]
    hit_px, miss_px = _pick_pixels(hit, ~hit)
    for pixel in (hit_px, miss_px):
        inspection = inspect_pixel(thin_disc_archive, pixel)
        history = inspection.history
        assert history.lam.size >= 8
        gaps = np.diff(history.lam)
        assert gaps.size
        # A dropped affine window would jump by the disc tracer chunk span.
        assert float(np.max(gaps)) < 1.0
        _assert_history(inspection)


def test_inspector_polar_delta_t_uses_boyer_lindquist_time(tmp_path):
    directory = tmp_path / "polar"
    assert main([
        "run", "--backend", "python", "--size", "4", "--theta", "0",
        "--output-dir", str(directory),
    ]) == 0
    archive = load_archive(directory)
    inspection = inspect_pixel(archive, (1, 1))
    camera = camera_from_config(archive.config)
    launch_radius = float(camera.r)
    expected_launch_t = float(camera.event.T) - time_shift(camera.geometry, launch_radius)
    assert inspection.history.t[0] == pytest.approx(expected_launch_t)
    assert inspection.history.t[0] != pytest.approx(float(camera.event.T))
    assert inspection.delta_t == pytest.approx(
        float(inspection.history.t[-1] - inspection.history.t[0])
    )
    _assert_history(inspection)


def test_list_views_covers_every_registered_id(geodesic_archive):
    listed = {info.view_id for info in list_views(geodesic_archive)}
    assert listed == set(VIEW_IDS)


def test_sequence_geodesic_pixel_inspection_uses_stored_ks_tetrad(tmp_path, monkeypatch):
    from simularity.sequence import frame_from_bl, run_sequence
    from simularity.sequence.runner import frame_directory
    frame = frame_from_bl(M=2, spin=0.8, r=24, theta=np.pi/3, roll=0.4)
    run_sequence(
        {"schema_version": 1, "frames": [frame]}, tmp_path,
        render_settings={"size": 1, "backend": "python", "yaw": 180},
    )
    archive = load_archive(frame_directory(tmp_path, 0))
    camera = camera_from_config(archive.config)
    assert camera.stored_ks
    assert camera.geometry.M == 2
    np.testing.assert_allclose(camera.frame, [frame[k] for k in ("u_ks", "e1_ks", "e2_ks", "e3_ks")])
    inspection = inspect_pixel(archive, (0, 0))
    assert inspection.ray_class == archive.arrays["ray_class"][0, 0] == "escaped"
    assert inspection.g == pytest.approx(archive.arrays["g"][0, 0])
    from simularity.sequence import runner as runner_mod
    monkeypatch.setattr(runner_mod, "code_identity", lambda **_: "changed-renderer")
    assert inspect_pixel(archive, (0, 0)).verification == "unverified"


def test_sequence_thin_disc_inspection_and_live_eye(tmp_path):
    from simularity.sequence import frame_from_bl, run_sequence
    from simularity.sequence.runner import frame_directory
    from simularity.instruments.eye import effective_temperature_k
    frame = frame_from_bl(
        M=2, spin=1.2, r=20, theta=np.pi/3,
        disc={"enabled": True, "r_out": 40},
    )
    run_sequence(
        {"schema_version": 1, "frames": [frame]}, tmp_path,
        render_settings={"size": 3, "backend": "python"},
    )
    archive = load_archive(frame_directory(tmp_path, 0))
    row, col = np.argwhere(archive.arrays["hit"])[0]
    inspection = inspect_pixel(archive, (int(col), int(row)))
    assert inspection.hit is True
    assert inspection.hit_r == pytest.approx(archive.arrays["r"][row, col])
    temperature = effective_temperature_k(
        archive.arrays["r"], spin=0.6, geometric_mass=2, M_solar=10, mdot_eddington=0.1,
    )
    eye = render_view("human_eye", archive, M_solar=10, mdot_eddington=0.1)
    reference = render_view("human_eye", archive, T_eff=temperature)
    assert eye.compatible
    assert np.any(eye.image > 0)
    np.testing.assert_allclose(eye.image, reference.image, rtol=1e-13)


def test_sequence_eht_geometry_uses_ks_radius_over_geometric_mass(tmp_path):
    from simularity.sequence import frame_from_bl
    from simularity.sequence.runner import frame_config, resolve_render_settings
    arrays = {
        "specific_intensity_cgs": np.full((2, 2), 1e-5),
        "optical_depth": np.full((2, 2), 0.2),
    }
    physical = {"M_solar": 6.5e9, "distance_pc": 16.8e6, "freq_hz": 230e9}
    frame = frame_from_bl(M=2, spin=0.8, r=2000, theta=np.pi/3)
    settings = resolve_render_settings({"size": 2, "fov": 0.01, "backend": "python"})
    config = frame_config(frame, index=0, settings=settings)
    seq_path, bl_path = tmp_path/"sequence.npz", tmp_path/"bl.npz"
    write_archive(seq_path, arrays, config, capabilities=["volumetric_synchrotron"], physical_scale=physical)
    write_archive(bl_path, arrays, _config(r=1000, size=2, fov=0.01), capabilities=["volumetric_synchrotron"], physical_scale=physical)
    eht = render_view("eht_230ghz", seq_path)
    legacy = render_view("eht_230ghz", bl_path)
    assert eht.compatible
    assert eht.metadata["pixel_uas"] == pytest.approx(legacy.metadata["pixel_uas"])
    assert eht.metadata["flux_density_jy"] == pytest.approx(legacy.metadata["flux_density_jy"])
