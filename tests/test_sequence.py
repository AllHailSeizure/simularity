"""Pure-KS sequence schema, tetrad lock and sweep/fast-light generators."""

from __future__ import annotations

import json
import math
from importlib.resources import files

import numpy as np
import pytest

from simularity.ks.camera import CartesianObserver
from simularity.ks.charts import BLEvent, bl_to_ks
from simularity.ks.geometry import Geometry
from simularity.bl.observer.observer import Event
from simularity.schemas import load_sequence_schema, sequence_schema_text
from simularity.sequence import (
    FRAME_KEYS,
    SequenceError,
    azimuth_sweep,
    check_sequence_tetrads,
    check_tetrad_orthonormal,
    dumps_sequence,
    frame_from_bl,
    grmhd_fast_light_sequence,
    inclination_sweep,
    orbit_pan,
    parse_sequence_json,
    spin_sweep,
    tetrad_gram,
    validate_sequence,
)
from tests.schema_subset import assert_schema_invalid, assert_schema_valid


def _valid_frame(**overrides):
    frame = frame_from_bl(spin=0.5, r=12.0, theta=math.radians(60.0), phi=0.3)
    frame.update(overrides)
    return frame


def _valid_sequence(**frame_overrides):
    return {"schema_version": 1, "frames": [_valid_frame(**frame_overrides)]}


def test_schema_file_loads_via_importlib_resources():
    packaged = files("simularity.schemas").joinpath("sequence.v1.schema.json")
    text = packaged.read_text(encoding="utf-8")
    assert text == sequence_schema_text()
    schema = load_sequence_schema()
    assert schema["properties"]["schema_version"]["const"] == 1
    assert schema["required"] == ["schema_version", "frames"]
    assert schema["additionalProperties"] is False
    frame = schema["$defs"]["frame"]
    assert frame["required"] == list(FRAME_KEYS)
    assert frame["additionalProperties"] is False
    assert "r" not in frame["properties"]
    assert "theta" not in frame["properties"]
    assert "phi" not in frame["properties"]


def test_runtime_validator_stays_in_sync_with_schema():
    schema = load_sequence_schema()
    sequence = validate_sequence(_valid_sequence())
    assert_schema_valid(sequence, schema)
    dumped = dumps_sequence(sequence)
    restored = parse_sequence_json(dumped)
    assert restored == sequence
    assert_schema_valid(restored, schema)


@pytest.mark.parametrize(
    "mutator, match",
    [
        (lambda seq: seq.update({"spin": 0.1}), "unknown sequence"),
        (lambda seq: seq.pop("frames"), "frames"),
        (lambda seq: seq.update({"schema_version": 2}), "schema_version"),
        (lambda seq: seq["frames"][0].pop("u_ks"), "missing required"),
        (lambda seq: seq["frames"][0].update({"r": 10.0}), "unknown"),
        (lambda seq: seq["frames"][0].update({"theta": 1.0}), "unknown"),
        (lambda seq: seq["frames"][0].update({"T": math.nan}), "finite"),
        (lambda seq: seq["frames"][0].update({"x": math.inf}), "finite"),
        (lambda seq: seq["frames"][0].update({"u_ks": [1.0, 0.0, 0.0]}), "4-component"),
        (lambda seq: seq["frames"][0].update({"e1_ks": [1.0, 0.0, 0.0, 0.0, 0.0]}), "4-component"),
        (lambda seq: seq["frames"][0].update({"e2_ks": [1.0, 0.0, math.nan, 0.0]}), "finite"),
        (lambda seq: seq["frames"][0]["scene"].update({"observer": "zamo"}), "unknown scene"),
        (lambda seq: seq["frames"][0].update({"scene": {"grmhd": {"time": 1.0}}}), "path"),
        (lambda seq: seq.update({"frames": []}), "non-empty"),
        (lambda seq: seq["frames"][0]["scene"].update({"M": -1.0}), "non-negative"),
        (lambda seq: seq["frames"][0]["scene"].update({"disc": {"r_out": 0.0}}), "positive"),
        (lambda seq: seq["frames"][0]["scene"].update({"disc": {"r_out": -2.0}}), "positive"),
    ],
)
def test_strict_rejection_of_invalid_sequence_documents(mutator, match):
    sequence = _valid_sequence()
    mutator(sequence)
    schema = load_sequence_schema()
    # Schema subset cannot express finiteness; runtime validation still must.
    if match != "finite":
        assert_schema_invalid(sequence, schema)
    with pytest.raises(SequenceError, match=match):
        validate_sequence(sequence)


def test_json_round_trip_rejects_nonfinite_literals():
    sequence = _valid_sequence()
    text = dumps_sequence(sequence)
    payload = json.loads(text)
    payload["frames"][0]["z"] = math.nan
    with pytest.raises(SequenceError, match="finite"):
        parse_sequence_json(json.dumps(payload))


def test_generated_bl_sweeps_lock_pure_ks_frames_and_orthonormal_tetrads():
    sweeps = [
        spin_sweep([0.0, 0.5, 0.9], r=15.0, theta=math.radians(70.0)),
        inclination_sweep(
            [math.radians(20.0), math.radians(60.0), math.radians(90.0)],
            spin=0.7,
            r=18.0,
        ),
        azimuth_sweep([0.0, 0.4, 1.1], spin=0.3, r=14.0, theta=math.radians(55.0)),
        orbit_pan(4, spin=0.6, r=12.0, phi_stop=math.pi),
    ]
    schema = load_sequence_schema()
    for sequence in sweeps:
        validated = validate_sequence(sequence)
        assert_schema_valid(validated, schema)
        assert parse_sequence_json(dumps_sequence(validated)) == validated
        residuals = check_sequence_tetrads(validated)
        assert max(residuals) <= 1e-10
        for frame in validated["frames"]:
            assert tuple(frame) == FRAME_KEYS
            assert "r" not in frame and "theta" not in frame and "phi" not in frame
            gram = tetrad_gram(frame)
            np.testing.assert_allclose(gram[0, 0], -1.0, atol=1e-10)
            np.testing.assert_allclose(np.diag(gram)[1:], 1.0, atol=1e-10)
            check_tetrad_orthonormal(frame)


def test_spin_sweep_rewrites_cartesian_embedding_and_scene_spin():
    sequence = spin_sweep([0.0, 0.9], r=10.0, theta=math.pi / 2, phi=0.0)
    first, second = sequence["frames"]
    assert first["scene"]["spin"] == 0.0
    assert second["scene"]["spin"] == 0.9
    zero = bl_to_ks(Geometry(1.0, 0.0), BLEvent(0.0, 10.0, math.pi / 2, 0.0))
    kerr = bl_to_ks(Geometry(1.0, 0.9), BLEvent(0.0, 10.0, math.pi / 2, 0.0))
    assert first["x"] == pytest.approx(zero.x)
    assert first["y"] == pytest.approx(zero.y)
    assert second["x"] == pytest.approx(kerr.x)
    assert second["y"] == pytest.approx(kerr.y)
    assert (first["x"], first["y"]) != (second["x"], second["y"])


def test_inclination_sweep_can_include_the_spin_axis():
    sequence = inclination_sweep([math.radians(5.0), 0.0], spin=0.9, r=50.0)
    axis = sequence["frames"][1]
    assert axis["x"] == pytest.approx(0.0)
    assert axis["y"] == pytest.approx(0.0)
    assert axis["z"] == pytest.approx(50.0)
    check_tetrad_orthonormal(axis)
    camera = CartesianObserver.from_bl(Event(1.0, 0.9, 50.0, 0.0, 0.0), "zamo")
    np.testing.assert_allclose(axis["u_ks"], camera.frame[0], atol=1e-12)


def test_orbit_pan_advances_azimuth_on_a_circular_observer():
    sequence = orbit_pan(3, spin=0.4, r=11.0, phi_start=0.0, phi_stop=math.pi / 2)
    frames = sequence["frames"]
    assert len(frames) == 3
    positions = [(frame["x"], frame["y"]) for frame in frames]
    assert positions[0] != positions[1] != positions[2]
    check_sequence_tetrads(sequence)


def test_fast_light_time_series_scene_list_generation():
    paths = [
        "data/grmhd/dump_0000.h5",
        "data/grmhd/dump_0001.h5",
        "data/grmhd/dump_0002.h5",
    ]
    times = [0.0, 5.0, 10.0]
    sequence = grmhd_fast_light_sequence(
        paths,
        times=times,
        spin=0.94,
        r=20.0,
        theta=math.radians(60.0),
        disc={"enabled": True, "r_out": 25.0},
        sky={"catalog": "hipparcos"},
    )
    schema = load_sequence_schema()
    assert_schema_valid(sequence, schema)
    frames = sequence["frames"]
    assert [frame["scene"]["grmhd"]["path"] for frame in frames] == paths
    assert [frame["scene"]["grmhd"]["time"] for frame in frames] == times
    camera_keys = ("T", "x", "y", "z", "u_ks", "e1_ks", "e2_ks", "e3_ks")
    for frame in frames[1:]:
        for key in camera_keys:
            assert frame[key] == frames[0][key]
        assert frame["scene"]["spin"] == 0.94
        assert frame["scene"]["disc"]["enabled"] is True
        assert frame["scene"]["sky"]["catalog"] == "hipparcos"
    check_sequence_tetrads(sequence)
    restored = parse_sequence_json(dumps_sequence(sequence))
    assert restored == sequence


def test_fast_light_sequence_rejects_unordered_dump_times():
    with pytest.raises(SequenceError, match="time-ordered"):
        grmhd_fast_light_sequence(
            ["a.h5", "b.h5"],
            times=[2.0, 1.0],
            spin=0.5,
            r=12.0,
        )


def test_sweep_generators_accept_numpy_numeric_scalars():
    spins = list(np.linspace(0.0, 0.9, 4))
    assert all(type(spin) is not float for spin in spins)
    sequence = spin_sweep(
        spins,
        M=np.float64(1.0),
        charge=np.float64(0.0),
        r=np.float64(15.0),
        theta=np.float64(math.radians(70.0)),
    )
    assert [frame["scene"]["spin"] for frame in sequence["frames"]] == pytest.approx(
        [float(spin) for spin in spins]
    )
    check_sequence_tetrads(sequence)

    inclinations = inclination_sweep(np.linspace(0.4, 1.2, 3), spin=np.float64(0.5), r=16.0)
    azimuths = azimuth_sweep(np.linspace(0.0, 0.8, 3), spin=0.2, r=np.int64(14))
    pan = orbit_pan(np.int64(3), spin=0.4, r=11.0, phi_stop=np.float64(math.pi / 2))
    movie = grmhd_fast_light_sequence(
        ["a.h5", "b.h5"],
        times=np.linspace(0.0, 5.0, 2),
        spin=np.float64(0.3),
        r=12.0,
    )
    raw_spin_array = spin_sweep(np.linspace(0.0, 0.9, 4), r=15.0, theta=math.radians(70.0))
    check_sequence_tetrads(raw_spin_array)
    for generated in (inclinations, azimuths, pan, movie):
        check_sequence_tetrads(generated)

    with pytest.raises(SequenceError, match="finite"):
        spin_sweep([True], r=12.0)
    with pytest.raises(SequenceError, match="finite"):
        spin_sweep([np.bool_(False)], r=12.0)
    with pytest.raises(SequenceError, match="positive integer"):
        orbit_pan(True, spin=0.4, r=11.0)
    with pytest.raises(SequenceError, match="at least one sample"):
        spin_sweep(np.array([]), r=12.0)
    with pytest.raises(SequenceError, match="at least one sample"):
        inclination_sweep([], spin=0.4, r=12.0)


def test_schema_numeric_bounds_match_runtime_validation():
    schema = load_sequence_schema()
    assert schema["$defs"]["nonnegative_number"]["minimum"] == 0
    assert schema["$defs"]["positive_number"]["exclusiveMinimum"] == 0
    assert schema["$defs"]["scene"]["properties"]["M"]["$ref"] == "#/$defs/nonnegative_number"
    assert schema["$defs"]["disc"]["properties"]["r_out"]["$ref"] == "#/$defs/positive_number"

    valid = _valid_sequence()
    valid["frames"][0]["scene"]["M"] = 0.0
    valid["frames"][0]["scene"]["disc"] = {"enabled": True, "r_out": 20.0}
    assert_schema_valid(validate_sequence(valid), schema)

    negative_mass = _valid_sequence()
    negative_mass["frames"][0]["scene"]["M"] = -1.0
    assert_schema_invalid(negative_mass, schema)
    with pytest.raises(SequenceError, match="non-negative"):
        validate_sequence(negative_mass)

    zero_radius = _valid_sequence()
    zero_radius["frames"][0]["scene"]["disc"] = {"r_out": 0.0}
    assert_schema_invalid(zero_radius, schema)
    with pytest.raises(SequenceError, match="positive"):
        validate_sequence(zero_radius)


def test_schema_accepts_interior_ks_coordinates_without_bl_keys():
    frame = _valid_frame()
    # Structural acceptance of a horizon-crossing sample: KS coordinates
    # remain the stored state even when a Boyer-Lindquist camera would not.
    frame["x"] = 0.4
    frame["y"] = 0.1
    frame["z"] = 0.2
    sequence = validate_sequence({"schema_version": 1, "frames": [frame]})
    assert_schema_valid(sequence, load_sequence_schema())
    assert "r" not in sequence["frames"][0]


def test_grmhd_calibration_schema_roundtrip():
    calibration = {
        "mass_msun": 6.2e9, "distance_pc": 16.9e6, "m_unit_g": 1.672e26,
        "freq_hz": 230e9, "r_high": 3, "r_low": 3, "sigma_cut": 1,
    }
    sequence = grmhd_fast_light_sequence(
        ["sample.h5"], times=[0], spin=0.94, r=1000, calibration=calibration,
    )
    assert_schema_valid(sequence, load_sequence_schema())
    assert parse_sequence_json(dumps_sequence(sequence)) == sequence
    invalid = sequence["frames"][0]["scene"]["grmhd"]
    invalid["freq_hz"] = 0
    assert_schema_invalid(sequence, load_sequence_schema())
    with pytest.raises(SequenceError, match="positive"):
        validate_sequence(sequence)


@pytest.mark.parametrize("key", ["gamma_proton", "gamma_electron"])
@pytest.mark.parametrize("bad", [1., 0., -1., float("inf"), float("nan"), True, "1.5"])
def test_grmhd_species_indices_require_finite_numbers_above_one(key, bad):
    with pytest.raises(SequenceError, match=key):
        grmhd_fast_light_sequence(["dump.h5"], calibration={key: bad})


def test_grmhd_species_calibration_schema_and_serialization():
    seq = grmhd_fast_light_sequence(
        ["dump.h5"], calibration={
            "gamma_proton": 1.55, "gamma_electron": 1.4,
            "heating_model": "moscibrodzka_species_v1",
        },
    )
    assert_schema_valid(seq, load_sequence_schema())
    assert parse_sequence_json(dumps_sequence(seq)) == seq
    for key, invalid in (("gamma_proton", 1.), ("gamma_electron", False), ("heating_model", "unknown")):
        bad = json.loads(dumps_sequence(seq))
        bad["frames"][0]["scene"]["grmhd"][key] = invalid
        assert_schema_invalid(bad, load_sequence_schema())
        with pytest.raises(SequenceError, match=key):
            validate_sequence(bad)
