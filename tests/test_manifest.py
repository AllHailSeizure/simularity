"""Capability-manifest serialization, schema sync and instrument gating."""

import json
from importlib.resources import files

import numpy as np
import pytest

from simularity.cli import main
from simularity.manifest import (
    CAPABILITIES,
    FIELD_CATALOG,
    ManifestError,
    build_manifest,
    compatible_instruments,
    infer_legacy_manifest,
    load_archive,
    parse_manifest_json,
    require_instrument,
    retrace_verification,
    validate_manifest,
    write_archive,
)
from simularity.schemas import load_manifest_schema, manifest_schema_text
from tests.schema_subset import assert_schema_invalid, assert_schema_valid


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
        "size": 1,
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


def test_schema_file_loads_via_importlib_resources():
    packaged = files("simularity.schemas").joinpath("manifest.v1.schema.json")
    text = packaged.read_text(encoding="utf-8")
    assert text == manifest_schema_text()
    schema = load_manifest_schema()
    assert schema["properties"]["schema_version"]["const"] == 1
    assert schema["required"] == ["schema_version", "capabilities", "fields"]
    assert schema["additionalProperties"] is False
    assert tuple(schema["properties"]["capabilities"]["items"]["enum"]) == CAPABILITIES
    catalog = schema["x-simularity-field-catalog"]
    assert {
        capability: {
            name: {"units": spec["units"], "color_space": spec["color_space"]}
            for name, spec in fields.items()
        }
        for capability, fields in catalog.items()
    } == FIELD_CATALOG
    assert {
        name for name, spec in catalog["thin_disc"].items() if spec.get("optional")
    } == {"status", "geometric_mass"}


def test_v1_schema_accepts_volumetric_synchrotron_and_rejects_volumetric_230ghz():
    schema = load_manifest_schema()
    accepted = build_manifest(
        FIELD_CATALOG["volumetric_synchrotron"],
        capabilities=["volumetric_synchrotron"],
        physical_scale={
            "M_solar": 6.5e9,
            "distance_pc": 16.8e6,
            "freq_hz": 2.3e11,
        },
    )
    assert_schema_valid(accepted, schema)
    assert validate_manifest(accepted)["capabilities"] == ["volumetric_synchrotron"]

    rejected = dict(accepted)
    rejected["capabilities"] = ["volumetric_230ghz"]
    assert_schema_invalid(rejected, schema)
    with pytest.raises(ManifestError, match="unknown capabilities"):
        validate_manifest(rejected)


def test_runtime_validator_stays_in_sync_with_schema():
    schema = load_manifest_schema()
    manifest = build_manifest(
        FIELD_CATALOG["geodesic"],
        capabilities=["geodesic"],
    )
    assert_schema_valid(manifest, schema)
    assert validate_manifest(manifest)["capabilities"] == ["geodesic"]

    invalid = dict(manifest)
    invalid["spin"] = 0.0
    assert_schema_invalid(invalid, schema)
    with pytest.raises(ManifestError, match="config_json"):
        validate_manifest(invalid)

    bad_version = dict(manifest)
    bad_version["schema_version"] = 2
    assert_schema_invalid(bad_version, schema)
    with pytest.raises(ManifestError, match="schema_version"):
        validate_manifest(bad_version)


@pytest.mark.parametrize(
    ("capabilities", "arrays", "physical_scale"),
    [
        ("geodesic", {name: np.zeros(1) for name in FIELD_CATALOG["geodesic"]}, None),
        ("thin_disc", {name: np.zeros(1) for name in FIELD_CATALOG["thin_disc"]}, None),
        (
            "volumetric_synchrotron",
            {name: np.zeros(1) for name in FIELD_CATALOG["volumetric_synchrotron"]},
            {
                "M_solar": 6.5e9,
                "mdot_eddington": 1.0e-4,
                "distance_pc": 16.8e6,
                "freq_hz": 2.3e11,
                "grmhd_source": {
                    "filename": "sample.h5",
                    "doi": "10.example/grmhd",
                    "R_high": 20.0,
                    "R_low": 1.0,
                    "sigma_cut": 1.0,
                },
            },
        ),
        (
            "physical_sky",
            {
                "g_sky": np.ones((1, 1)),
                "sky_radiance_xyz": np.ones((1, 1, 3)),
            },
            {"sky_catalog": {"name": "hipparcos"}, "sky_map": {"name": "milky-way"}},
        ),
    ],
)
def test_manifest_round_trip_for_each_capability(
    tmp_path, capabilities, arrays, physical_scale
):
    archive = tmp_path / "fields.npz"
    manifest = write_archive(
        archive,
        arrays,
        _config(),
        capabilities=[capabilities],
        physical_scale=physical_scale,
    )
    assert_schema_valid(manifest, load_manifest_schema())
    loaded = load_archive(archive)
    assert loaded.legacy is False
    assert loaded.capabilities == (capabilities,)
    assert set(loaded.fields) == set(arrays)
    if capabilities == "thin_disc":
        assert "physical_scale" not in loaded.manifest
        assert "M_solar" not in loaded.manifest.get("physical_scale", {})
        assert loaded.fields["x"]["units"] == "dimensionless"
        assert loaded.fields["y"]["units"] == "dimensionless"
        assert loaded.fields["phi"]["units"] == "rad"
        assert loaded.fields["fov"]["units"] == "rad"
    if capabilities == "physical_sky":
        assert loaded.fields["sky_radiance_xyz"]["color_space"] == "CIE_1931_XYZ"
        assert loaded.fields["sky_radiance_xyz"]["units"] == "cd m^-2"
    if capabilities == "volumetric_synchrotron":
        assert loaded.manifest["physical_scale"]["freq_hz"] == 2.3e11


def test_cli_checkerboard_and_thin_disc_archives(tmp_path):
    checker = tmp_path / "checker"
    disc = tmp_path / "disc"
    assert main([
        "run", "--backend", "python", "--size", "1", "--yaw", "180",
        "--output-dir", str(checker),
    ]) == 0
    assert main([
        "run", "--backend", "python", "--size", "1", "--disc", "--theta", "60",
        "--output-dir", str(disc),
    ]) == 0

    checker_loaded = load_archive(checker)
    disc_loaded = load_archive(disc)
    assert checker_loaded.capabilities == ("geodesic",)
    assert disc_loaded.capabilities == ("thin_disc",)
    assert "manifest_json" in checker_loaded.arrays
    assert checker_loaded.config == checker_loaded.sidecar_config
    assert "M_solar" not in disc_loaded.manifest.get("physical_scale", {})
    require_instrument(checker_loaded, "checkerboard")
    require_instrument(disc_loaded, "xmm")
    require_instrument(disc_loaded, "thin_disc")
    with pytest.raises(ManifestError, match="missing required"):
        require_instrument(disc_loaded, "eht")
    with pytest.raises(ManifestError, match="missing required"):
        require_instrument(checker_loaded, "xmm")
    assert "eht" not in compatible_instruments(disc_loaded)
    assert "xmm" not in compatible_instruments(checker_loaded)


def test_legacy_config_json_only_archive_is_readable(tmp_path):
    archive = tmp_path / "fields.npz"
    arrays = {
        "ray_class": np.array(["escaped"]),
        "theta": np.array([0.1]),
        "phi": np.array([0.2]),
        "g": np.array([1.0]),
        "g4": np.array([1.0]),
        "temperature_ratio": np.array([1.0]),
        "rgb": np.zeros((1, 3), dtype=np.uint8),
    }
    _write_legacy(archive, arrays, _config())
    loaded = load_archive(archive)
    assert loaded.legacy is True
    assert loaded.capabilities == ("geodesic",)
    inferred = infer_legacy_manifest(arrays)
    assert inferred["fields"]["rgb"]["units"] == "sRGB_u8"
    require_instrument(loaded, "checkerboard")


def test_legacy_thin_disc_archive_infers_fields(tmp_path):
    archive = tmp_path / "fields.npz"
    arrays = {name: np.zeros(1) for name in FIELD_CATALOG["thin_disc"]}
    _write_legacy(archive, arrays, _config(disc=True))
    loaded = load_archive(archive)
    assert loaded.legacy is True
    assert loaded.capabilities == ("thin_disc",)
    require_instrument(loaded, "xmm")
    with pytest.raises(ManifestError):
        require_instrument(loaded, "eht")


def test_legacy_thin_disc_without_optional_fields_stays_compatible(tmp_path):
    archive = tmp_path / "fields.npz"
    optional = {"geometric_mass", "status"}
    arrays = {
        name: np.zeros(1)
        for name in FIELD_CATALOG["thin_disc"]
        if name not in optional
    }
    _write_legacy(archive, arrays, _config(disc=True))
    loaded = load_archive(archive)
    assert loaded.legacy is True
    assert "geometric_mass" not in loaded.arrays
    assert "status" not in loaded.arrays
    require_instrument(loaded, "xmm")
    require_instrument(loaded, "thin_disc")
    require_instrument(loaded, "human_eye")
    compatible = compatible_instruments(loaded)
    assert "xmm" in compatible
    assert "thin_disc" in compatible
    assert "human_eye" in compatible
    assert "eht" not in compatible


def test_resaved_thin_disc_without_optional_fields_round_trips(tmp_path):
    archive = tmp_path / "fields.npz"
    optional = {"geometric_mass", "status"}
    arrays = {
        name: np.zeros(1)
        for name in FIELD_CATALOG["thin_disc"]
        if name not in optional
    }
    write_archive(archive, arrays, _config(disc=True), capabilities=["thin_disc"])
    loaded = load_archive(archive)
    assert loaded.legacy is False
    assert "geometric_mass" not in loaded.arrays
    assert "status" not in loaded.arrays
    assert "geometric_mass" not in loaded.fields
    assert "status" not in loaded.fields
    require_instrument(loaded, "xmm")
    assert loaded.fields["x"]["units"] == "dimensionless"
    assert loaded.fields["y"]["units"] == "dimensionless"


def test_thin_disc_pinhole_coordinates_are_dimensionless():
    assert FIELD_CATALOG["thin_disc"]["x"]["units"] == "dimensionless"
    assert FIELD_CATALOG["thin_disc"]["y"]["units"] == "dimensionless"
    assert FIELD_CATALOG["thin_disc"]["phi"]["units"] == "rad"
    assert FIELD_CATALOG["thin_disc"]["fov"]["units"] == "rad"
    schema = load_manifest_schema()
    catalog = schema["x-simularity-field-catalog"]["thin_disc"]
    assert catalog["x"]["units"] == "dimensionless"
    assert catalog["y"]["units"] == "dimensionless"


def test_thin_disc_physical_scale_rejects_live_mass_keys():
    with pytest.raises(ManifestError, match="M_solar"):
        build_manifest(
            FIELD_CATALOG["thin_disc"],
            capabilities=["thin_disc"],
            physical_scale={"M_solar": 1.0e6, "mdot_eddington": 0.1},
        )


def test_sidecar_mismatch_is_rejected(tmp_path):
    archive = tmp_path / "fields.npz"
    write_archive(
        archive,
        {name: np.zeros(1) for name in FIELD_CATALOG["geodesic"]},
        _config(yaw=0.0),
        capabilities=["geodesic"],
    )
    (tmp_path / "config.json").write_text(json.dumps(_config(yaw=180.0)), encoding="utf-8")
    with pytest.raises(ManifestError, match="sidecar config.json"):
        load_archive(tmp_path)


def test_retrace_verification_requires_backend_tolerances_and_provenance():
    saved = _config()
    assert retrace_verification(saved, dict(saved)) == "verified"
    drifted = dict(saved)
    drifted["rtol"] = 1e-6
    assert retrace_verification(saved, drifted) == "unverified"
    missing = dict(saved)
    missing.pop("provenance")
    assert retrace_verification(saved, missing) == "unverified"
    other_backend = dict(saved)
    other_backend["backend"] = "cpp"
    assert retrace_verification(saved, other_backend) == "unverified"
    unknown_commit = _config()
    unknown_commit["provenance"] = {**unknown_commit["provenance"], "commit": None}
    matching_unknown = _config()
    matching_unknown["provenance"] = {**matching_unknown["provenance"], "commit": None}
    assert retrace_verification(unknown_commit, matching_unknown) == "unverified"
    empty_commit = _config()
    empty_commit["provenance"] = {**empty_commit["provenance"], "commit": ""}
    assert retrace_verification(empty_commit, dict(empty_commit)) == "unverified"


def test_parse_manifest_json_round_trip():
    manifest = build_manifest(FIELD_CATALOG["geodesic"], capabilities=["geodesic"])
    parsed = parse_manifest_json(json.dumps(manifest))
    assert parsed == manifest


def test_schema_text_uses_universal_newlines_but_bytes_remain_verbatim(tmp_path, monkeypatch):
    import simularity.schemas as schemas

    # An installed resource or alternate checkout can use CRLF. The text
    # helper follows pathlib.read_text's newline contract while the byte
    # helper remains useful to consumers verifying original resource bytes.
    raw = b'{\r\n  "type": "object"\r\n}\r\n'
    (tmp_path / schemas.MANIFEST_V1_SCHEMA_NAME).write_bytes(raw)
    (tmp_path / schemas.SEQUENCE_V1_SCHEMA_NAME).write_bytes(raw)
    monkeypatch.setattr(schemas, "files", lambda _: tmp_path)
    assert schemas.manifest_schema_bytes() == raw
    assert schemas.sequence_schema_bytes() == raw
    expected = '{\n  "type": "object"\n}\n'
    assert schemas.manifest_schema_text() == expected
    assert schemas.sequence_schema_text() == expected
