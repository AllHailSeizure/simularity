"""Portable native experiments are data, never process launch requests."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from simularity.experiments.grite import (
    defaults,
    export_experiment,
    read_json_bytes,
    validate_run_file,
    validate_parameters,
    make_run_file,
    json_bytes,
)
from simularity.experiments.observables import (
    IncidentSpectrum,
    PHOTON_DENSITY,
    PHOTON_BIN,
    import_grite_result,
    INTENSITY_UNIT,
    PIXEL_ORDER,
)
from simularity.experiments.playback import (
    ImportedFrame,
    ImportedPlayback,
    assemble_imported,
)
from simularity.xmm.ogip import Arf
from simularity.instruments.eht.visibility import sample_visibility_glambda

REV = "a" * 40


def gold(**changes):
    return dict(defaults("gold"), size=2, **changes)


SNAPSHOT = (
    "GRITE-SNAPSHOT-1\nmks 0.5 0.3 0 0.82 14 0.5\n6200000000 1.672e26\n2 2 2\n"
    "0.4054651081081644 0 0\n1.295133582722913 0.5 3.141592653589793\n1.5 20 1.3333333333333333\n"
    + "1 10 0.01 0 0.02 0.05 0 0.01\n"
    * 8
)


def native_fixture(run, *, value=1.0, fov=30.0, revision=REV):
    p = read_json_bytes(run.read_bytes())["parameters"]
    return {
        "schema_version": 1,
        "engine": "GRITE",
        "engine_version": "0.1.0",
        "engine_revision": revision,
        "command": "gold",
        "run_file": {
            "schema_version": 1,
            "sha256": hashlib.sha256(run.read_bytes()).hexdigest(),
            "assets": {},
        },
        "input": {
            "test": 1,
            "size": 2,
            "mass_geom": 1,
            "a_geom": 0.9,
            "charge_geom": 0,
            "camera_radius_m": 1000,
            "inclination_deg": 60,
            "phi_deg": 0,
            "observer": "static",
            "fov_m": fov,
            "nu_obs_hz": 2.3e11,
            "r_g_cm": 6e11,
            "r_stop": 1.4359898943540672,
            "r_emit": 80,
            "r_escape": 1000,
            "lam_max": 20000,
            "tau_cut": p["tau-cut"],
            "rtol": p["rtol"],
            "atol": p["atol"],
            "n_sub": p["n-sub"],
            "workers": p["workers"],
        },
        "shape": [2, 2],
        "pixel_order": PIXEL_ORDER,
        "intensity_unit": INTENSITY_UNIT,
        "intensity_nu": [0.0, value, 2 * value, 3 * value],
        "optical_depth": [0.0] * 4,
        "stop": ["escape"] * 4,
    }


def test_native_export_relocatable(tmp_path):
    run = export_experiment(
        "gold", gold(), tmp_path / "portable", revision=REV, distance_cm=2.4e22
    )
    doc = read_json_bytes(run.read_bytes())
    assert validate_run_file(doc)["parameters"] == gold()
    assert doc["assets"] == {}
    d = json.loads((run.parent / "experiment.json").read_text())
    assert d["run_sha256"] == hashlib.sha256(run.read_bytes()).hexdigest()
    moved = tmp_path / "another-machine"
    shutil.copytree(run.parent, moved)
    assert (moved / "run.json").read_bytes() == run.read_bytes()
    assert str(tmp_path) not in run.read_text()
    with pytest.raises(ValueError):
        export_experiment("gold", gold(), run.parent)


@pytest.mark.parametrize(
    "changes",
    [
        {"size": 0},
        {"size": True},
        {"size": 2.2},
        {"camera-radius-m": 99},
        {"rtol": float("nan")},
        {"random": 5},
        {"workers": 257},
    ],
)
def test_export_validation(changes):
    p = gold()
    p.update(changes)
    with pytest.raises(ValueError):
        validate_parameters("gold", p)


def test_compatible_riaf_and_grmhd_asset(tmp_path):
    p = dict(defaults("riaf"), size=2, **{"r-g-cm": 1e14, "nu-hz": 2.3e11})
    assert validate_parameters("riaf", p) == p
    with pytest.raises(ValueError):
        validate_parameters("riaf", dict(p, **{"r-max": 1800}))
    source = tmp_path / "source.txt"
    source.write_text(SNAPSHOT)
    gp = dict(defaults("grmhd"), size=2, **{"nu-hz": 2.3e11})
    run = export_experiment("grmhd", gp, tmp_path / "bundle", snapshot=source)
    doc = read_json_bytes(run.read_bytes())
    assert doc["assets"]["snapshot"]["path"] == "assets/snapshot.txt"
    assert validate_run_file(doc, run.parent)
    (run.parent / "assets/snapshot.txt").write_text("changed")
    with pytest.raises(ValueError):
        validate_run_file(doc, run.parent)
    doc["assets"]["snapshot"]["path"] = "../source.txt"
    with pytest.raises(ValueError):
        validate_run_file(doc)


def test_bad_schema_revision_duplicate():
    doc = make_run_file("gold", gold())
    for field, val in (
        ("schema_version", True),
        ("schema_version", 2),
        ("engine_version", "99"),
        ("engine_revision", "short"),
        ("command", "sh"),
    ):
        with pytest.raises(ValueError):
            validate_run_file(dict(doc, **{field: val}))
    with pytest.raises(ValueError):
        read_json_bytes(b'{"a":1,"a":2}')


def test_detector_equivalence_independent_producers():
    e = np.array([3.0, 4.0, 6.0])
    a = Arf(e[:-1], e[1:], np.array([10.0, 20.0]))
    m = np.array([[0.75, 0.20], [0.25, 0.80]])
    d = IncidentSpectrum(
        e,
        np.array([2.0, 3.0]),
        PHOTON_DENSITY,
        "producer-a",
        "a" * 64,
        sampling="bin_average_density",
    )
    b = IncidentSpectrum(e, np.array([2.0, 6.0]), PHOTON_BIN, "producer-b", "b" * 64)
    np.testing.assert_allclose(d.fold(a, m, 10), [390, 1010])
    np.testing.assert_array_equal(d.fold(a, m, 10), b.fold(a, m, 10))
    incorrect = IncidentSpectrum(
        e, np.array([2.0, 3.0]), PHOTON_BIN, "producer-b", "b" * 64
    )
    np.testing.assert_allclose(incorrect.fold(a, m, 10), [270, 530])
    with pytest.raises(ValueError):
        d.fold(a, m.T, 10, response_axes=("energy", "channel"))
    assert not np.array_equal(
        d.fold(a, m.T, 10), [390, 1010]
    )  # orientation known answer
    with pytest.raises(ValueError):
        IncidentSpectrum(e, np.ones(2), PHOTON_DENSITY, "x", "b" * 64)


def test_import_strict_metadata_and_unchanged_eht(tmp_path):
    run = export_experiment("gold", gold(), tmp_path / "bundle", revision=REV)
    result = tmp_path / "result.json"
    d = native_fixture(run)
    result.write_bytes(json_bytes(d))
    i = import_grite_result(result, run_file=run, distance_cm=2.4e22)
    assert i.matched_run and i.shape == (2, 2)
    paired = import_grite_result(
        result, experiment=run.parent / "experiment.json", distance_cm=2.4e22
    )
    assert paired.matched_run and paired.result_sha256 == i.result_sha256
    assert json.loads(paired.native_input_json) == d["input"]
    unpaired = import_grite_result(result)
    assert not unpaired.matched_run
    grid = i.eht_grid()
    assert grid.x_rad[0] > 0 and grid.x_rad[-1] < 0
    np.testing.assert_allclose(
        sample_visibility_glambda(grid, np.array([0.0]), np.array([0.0])),
        grid.total_flux_jy,
    )
    with pytest.raises(ValueError):
        unpaired.eht_grid()
    for key, val in (
        ("stop", ["unresolved"] * 4),
        ("intensity_nu", [1.0] * 3),
        ("intensity_unit", "Jy"),
        ("pixel_order", "other"),
        ("engine_revision", "unknown"),
        ("shape", [0, 0]),
    ):
        bad = dict(d, **{key: val})
        result.write_bytes(json_bytes(bad))
        with pytest.raises(ValueError):
            import_grite_result(result, run_file=run)
    bad = dict(d, input=dict(d["input"], fov_m=32))
    result.write_bytes(json_bytes(bad))
    with pytest.raises(ValueError):
        import_grite_result(result, run_file=run)
    bad = dict(d, run_file=dict(d["run_file"], sha256="b" * 64))
    result.write_bytes(json_bytes(bad))
    with pytest.raises(ValueError):
        import_grite_result(result, run_file=run)


def grmhd_fixture(run):
    """Manufactured scalar result matching the native GRMHD output contract."""
    from simularity.transfer.units import gravitational_radius_cm_from_msun

    manifest = read_json_bytes(run.read_bytes())
    p = manifest["parameters"]
    d = native_fixture(run)
    d["engine_revision"] = manifest["engine_revision"]
    d["command"] = "grmhd"
    d["run_file"]["assets"] = manifest["assets"]
    d["input"].pop("test")
    d["input"].pop("inclination_deg")
    d["input"].update(
        a_geom=0.5,
        camera_radius_m=p["camera-radius-m"],
        fov_m=p["fov-m"],
        theta_deg=p["theta-deg"],
        phi_deg=p["phi-deg"],
        r_g_cm=gravitational_radius_cm_from_msun(6.2e9),
        r_stop=1 + np.sqrt(1 - 0.5**2) + p["horizon-gap"],
        r_emit=20,
        r_escape=p["camera-radius-m"],
        lam_max=p["lam-max"],
        model={
            "mass_msun": 6.2e9,
            "r_high": p["r-high"],
            "r_low": p["r-low"],
            "sigma_cut": p["sigma-cut"],
            "gamma_electron": p["gamma-electron"],
            "gamma_proton": p["gamma-proton"],
        },
    )
    return d


def test_grmhd_import_calibration_provenance(tmp_path):
    source = tmp_path / "snapshot.txt"
    source.write_text(SNAPSHOT, encoding="ascii")
    params = dict(
        defaults("grmhd"),
        size=2,
        **{"camera-radius-m": 100, "fov-m": 20, "nu-hz": 2.3e11},
    )
    run = export_experiment(
        "grmhd",
        params,
        tmp_path / "local",
        snapshot=source,
        revision=REV,
        distance_cm=2.4e22,
    )
    moved = tmp_path / "relocated bundle"
    shutil.move(run.parent, moved)
    run = moved / "run.json"
    experiment = moved / "experiment.json"
    result = tmp_path / "result.json"
    native = grmhd_fixture(run)
    result.write_bytes(json_bytes(native))
    valid = import_grite_result(result, experiment=experiment)
    assert valid.matched_run
    grid = valid.eht_grid()
    assert grid.total_flux_jy > 0
    for kwargs in ({}, {"run_file": run}, {"experiment": experiment}):
        for key, value in (
            ("r_g_cm", native["input"]["r_g_cm"] * 2),
            ("mass_msun", 1.24e10),
            ("mass_msun", None),
            ("mass_msun", True),
            ("mass_msun", 0),
            ("mass_msun", -1),
        ):
            bad = json.loads(json_bytes(native))
            if key == "mass_msun":
                bad["input"]["model"][key] = value
            else:
                bad["input"][key] = value
            result.write_bytes(json_bytes(bad))
            with pytest.raises(ValueError, match="mass|gravitational radius"):
                import_grite_result(result, **kwargs)
    modified = json.loads(json_bytes(native))
    modified["input"]["r_g_cm"] *= 2
    modified["input"]["model"]["mass_msun"] *= 2
    result.write_bytes(json_bytes(modified))
    with pytest.raises(ValueError, match="verified snapshot header"):
        import_grite_result(result, experiment=experiment)
    # Bare native run pairing only proves the JSON input reference, not the
    # local asset bytes (which may reside on the remote computer).
    (moved / "assets/snapshot.txt").unlink()
    bare = import_grite_result(result, run_file=run, distance_cm=2.4e22)
    assert bare.matched_run
    assert not import_grite_result(result).matched_run
    with pytest.raises(ValueError, match="missing"):
        import_grite_result(result, experiment=experiment)
    source_bytes = source.read_bytes()
    (moved / "assets/snapshot.txt").write_bytes(source_bytes)
    result.write_bytes(json_bytes(native))
    restored = import_grite_result(result, experiment=experiment).eht_grid()
    assert restored.total_flux_jy == grid.total_flux_jy
    assert restored.pixel_rad == grid.pixel_rad
    (moved / "assets/snapshot.txt").write_bytes(source_bytes + b" ")
    with pytest.raises(ValueError, match="asset hash differs"):
        import_grite_result(result, experiment=experiment)


def test_verified_snapshot_header_stream(tmp_path):
    # Native whitespace-separated format permits field boundaries across
    # read blocks. Hash the exact same stream that supplied the mass.
    from simularity.experiments.grite import _verified_snapshot_mass

    snapshot = tmp_path / "snapshot.txt"
    original = SNAPSHOT.encode("ascii")
    mass_token = b"6200000000"
    for offset in (4093, 8191):
        padding = offset - original.index(mass_token)
        raw = original.replace(mass_token, b" " * padding + mass_token)
        snapshot.write_bytes(raw)
        assert (
            _verified_snapshot_mass(snapshot, hashlib.sha256(raw).hexdigest()) == 6.2e9
        )
        with pytest.raises(ValueError, match="asset hash differs"):
            _verified_snapshot_mass(snapshot, "a" * 64)


def test_imported_sequence_fixed_scale(tmp_path, monkeypatch):
    from PIL import Image

    run = export_experiment("gold", gold(), tmp_path / "run", revision=REV)
    images = []
    for k in (1, 2, 3):
        p = tmp_path / f"r{k}.json"
        p.write_bytes(json_bytes(native_fixture(run, value=k)))
        images.append(import_grite_result(p, run_file=run))
    playback = ImportedPlayback([ImportedFrame(i, k) for k, i in enumerate(images)])
    from simularity.experiments.observables import SpectralImage

    calls = []
    original = SpectralImage.project

    def counted(self, *args, **kwargs):
        calls.append(self.result_sha256)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SpectralImage, "project", counted)
    paths = assemble_imported(playback, tmp_path / "png")
    # One initial scan and one projection per output (+ initial validation).
    assert len(calls) == 7
    playback.seek(1)
    playback.render()
    assert len(calls) == 8
    assert [p.name for p in paths] == [f"frame_{k:05d}.png" for k in range(3)]
    assert [int(np.asarray(Image.open(p))[-1, -1, 0]) for p in paths] == [85, 170, 255]
    with pytest.raises(ValueError):
        ImportedPlayback([ImportedFrame(images[0], 0, 1)], timeline="camera_sweep")
    with pytest.raises(ValueError):
        ImportedPlayback([ImportedFrame(images[0], 0)], timeline="physical_time")
    assert (
        ImportedPlayback(
            [ImportedFrame(images[0], 0, 0), ImportedFrame(images[1], 1, 1)],
            timeline="physical_time",
        ).timeline
        == "physical_time"
    )


@pytest.mark.parametrize("command", ["gold", "riaf", "grmhd"])
def test_installed_standalone_native_roundtrip(tmp_path, command):
    exe = os.environ.get("GRITE_EXE")
    if not exe:
        pytest.skip("GRITE_EXE is set by independent run-file roundtrip CI")
    exe = str(Path(exe).resolve(strict=True))
    params = dict(defaults(command), size=2)
    snapshot = None
    if command != "gold":
        params.update({"camera-radius-m": 100, "fov-m": 20, "nu-hz": 2.3e11})
    if command == "riaf":
        params["r-g-cm"] = 1e14
    if command == "grmhd":
        snapshot = tmp_path / "input.txt"
        snapshot.write_text(SNAPSHOT, encoding="ascii")
    revision = os.environ.get("GRITE_EXPECTED_REVISION")
    if revision:
        from simularity.experiments.grite import SUPPORTED_RUNFILE_REVISION

        assert revision == SUPPORTED_RUNFILE_REVISION
    run = export_experiment(
        command, params, tmp_path / "local", snapshot=snapshot, revision=revision
    )
    relocated = tmp_path / "remote"
    shutil.copytree(run.parent, relocated)
    result = subprocess.run(
        [exe, "run", "run.json"], cwd=relocated, check=True, capture_output=True
    )
    args = [exe, command]
    for key, value in params.items():
        args.extend(["--" + key, str(value)])
    if snapshot is not None:
        args.extend(["--snapshot", "assets/snapshot.txt"])
    raw = subprocess.run(args, cwd=relocated, check=True, capture_output=True)
    # Runtime is a real standalone process in a separate cwd, not a mocked result.
    direct = read_json_bytes(raw.stdout)
    exported = read_json_bytes(result.stdout)
    assert {k: v for k, v in exported.items() if k != "run_file"} == direct
    if revision:
        assert direct["engine_revision"] == revision
    output = tmp_path / "observatory.json"
    output.write_bytes(result.stdout)
    image = import_grite_result(output, run_file=run, distance_cm=2.4e22)
    assert image.matched_run
    assert image.eht_grid().total_flux_jy > 0
    if command == "gold":
        from simularity.transfer import render_gold_test
        from simularity.transfer.backend import native_available

        if revision:
            assert native_available(), "bundled control unavailable in required matrix"
        if native_available():
            control = render_gold_test(1, size=2, workers=1, backend="cpp")
            np.testing.assert_allclose(
                image.intensity_nu, control.intensity_nu, rtol=1e-11, atol=1e-18
            )
            np.testing.assert_allclose(
                image.optical_depth, control.optical_depth, rtol=1e-11, atol=1e-15
            )
    if snapshot is not None:
        # Check actual native output paired with the original full bundle.
        paired = import_grite_result(
            output, experiment=run.parent / "experiment.json", distance_cm=2.4e22
        )
        assert paired.matched_run
        np.testing.assert_array_equal(paired.intensity_nu, image.intensity_nu)
        assert paired.eht_grid().total_flux_jy == image.eht_grid().total_flux_jy
        assert paired.eht_grid().pixel_rad == image.eht_grid().pixel_rad
        changed = read_json_bytes(result.stdout)
        changed["input"]["r_g_cm"] *= 2
        output.write_bytes(json_bytes(changed))
        with pytest.raises(ValueError, match="gravitational radius"):
            import_grite_result(output, experiment=run.parent / "experiment.json")
        changed["input"]["model"]["mass_msun"] *= 2
        output.write_bytes(json_bytes(changed))
        with pytest.raises(ValueError, match="verified snapshot header"):
            import_grite_result(output, experiment=run.parent / "experiment.json")
        (relocated / "assets/snapshot.txt").write_bytes(b"tampered")
        bad = subprocess.run(
            [exe, "run", "run.json"], cwd=relocated, capture_output=True
        )
        assert bad.returncode != 0 and not bad.stdout
