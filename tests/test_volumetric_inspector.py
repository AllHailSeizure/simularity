"""Replay one actual off-centre transfer pixel from the archived dump."""

from dataclasses import replace
from copy import deepcopy

import json
import numpy as np
import pytest

from simularity.manifest import load_archive
from simularity.sequence import grmhd_fast_light_sequence, run_sequence
from simularity.sequence.runner import frame_directory
from simularity.transfer.backend import native_grmhd_available
from simularity.viewer import inspect_pixel
from tests.test_sequence_runner import CALIBRATION, _dump


@pytest.mark.parametrize("backend", ["cpp"])
def test_grmhd_sequence_inspector_replays_pixel_and_checks_source(tmp_path, backend):
    if backend == "cpp" and not native_grmhd_available():
        pytest.skip("native GRMHD extension not available")
    dump = tmp_path / "snapshot.h5"
    _dump(dump, 1.0, 0.0)
    seq = grmhd_fast_light_sequence(
        [str(dump)], times=[0], calibration=CALIBRATION,
        spin=0.94, r=100, theta=np.pi / 3,
    )
    out = tmp_path / "out"
    run_sequence(seq, out, render_settings={
        "size": 2, "fov": 5, "yaw": 0.5, "backend": backend,
        "rtol": 1e-7, "atol": 1e-9, "workers": 1,
    })
    archive = load_archive(frame_directory(out, 0))
    heating = {
        "heating_model": "moscibrodzka_species_v1",
        "gamma_proton": 5.0 / 3.0,
        "gamma_electron": 4.0 / 3.0,
    }
    for key, value in heating.items():
        assert archive.config["scene"]["grmhd"][key] == value
        assert archive.manifest["physical_scale"]["grmhd_source"][key] == value
        assert key not in seq["frames"][0]["scene"]["grmhd"]
        saved_sequence = json.loads((out / "sequence.json").read_text(encoding="utf8"))
        assert saved_sequence["frames"][0]["scene"]["grmhd"][key] == value
    # The first off-axis pixel is neither the camera centre nor the lower row.
    col, row = 0, 0
    inspection = inspect_pixel(archive, (col, row))
    transfer = inspection.metadata["transfer_retrace"]
    assert transfer["status"] == "matched"
    assert transfer["history_scope"].startswith("geodesic_only")
    assert transfer["dump_sha256"] == archive.config["grmhd_sha256"]
    if archive.config["provenance"].get("commit"):
        assert inspection.verification == "verified"
    else:
        assert inspection.verification == "unverified"
    for key in ("specific_intensity_cgs", "optical_depth"):
        saved = archive.arrays[key][row, col]
        assert saved > 0
        assert transfer[key] == pytest.approx(saved, rel=1e-8, abs=0)

    # Even a very small absolute error must not be certified as equal when
    # the actual specific intensity is tiny.
    altered = {**archive.arrays}
    altered["specific_intensity_cgs"] = np.array(altered["specific_intensity_cgs"], copy=True)
    altered["specific_intensity_cgs"][row, col] *= 1.1
    mismatch = inspect_pixel(replace(archive, arrays=altered), (col, row))
    assert mismatch.verification == "mismatch"
    assert mismatch.metadata["transfer_retrace"]["status"] == "mismatch"

    # A changed source must be skipped, not silently re-used under the old
    # config identity; the geometry-only history remains available.
    _dump(dump, 2.0, 0.0)
    changed = inspect_pixel(archive, (col, row))
    assert changed.verification == "unverified"
    assert "SHA-256" in changed.metadata["transfer_retrace"]["reason"]
    assert changed.history.lam.size > 0
    dump.unlink()
    missing = inspect_pixel(archive, (col, row))
    assert missing.verification == "unverified"
    assert "unavailable" in missing.metadata["transfer_retrace"]["reason"]


def test_unpinned_volumetric_retrace_is_unverified():
    from simularity.viewer.volumetric import retrace_volume_pixel

    result = retrace_volume_pixel({"scene": {}}, None, 0, 0)
    assert result["status"] == "unverified"
    assert "pinned" in result["reason"]


def test_species_heating_cache_identity_and_legacy_replay(tmp_path, monkeypatch):
    """Use the same real dump for both old species and the corrected model."""
    from simularity.sequence.runner import frame_archive_is_valid, frame_config, render_frame_fields, resolve_render_settings
    from simularity.sequence.schema import GRMHD_HEATING_KEYS
    from simularity.transfer.grmhd.medium import GrmhdPlasma, GrmhdMedium
    from simularity.transfer.backend import native_grmhd_medium
    from simularity.viewer.volumetric import retrace_volume_pixel
    from simularity.viewer.archive import camera_from_config

    dump = tmp_path / "snapshot.h5"
    _dump(dump, 1., 0.)
    if not native_grmhd_available():
        pytest.skip("native GRMHD extension not available")
    settings = resolve_render_settings({
        "size": 2, "fov": 5, "yaw": .5, "backend": "cpp",
        "rtol": 1e-7, "atol": 1e-9, "workers": 1,
    })
    # Explicitly emulate the historical bulk-gamma proton value, with the
    # present native engine. This is not a claim about the old native binary.
    old_calibration = {**CALIBRATION, "gamma_proton": 4./3., "gamma_electron": 4./3.}
    seq = grmhd_fast_light_sequence(
        [str(dump)], times=[0], calibration=old_calibration,
        spin=.94, r=100, theta=np.pi/3,
    )
    out = tmp_path / "out"
    run_sequence(seq, out, render_settings=settings)
    old = load_archive(frame_directory(out, 0))
    old_scene = old.config["scene"]["grmhd"]
    assert old_scene["gamma_proton"] == 4./3.
    assert old.manifest["physical_scale"]["grmhd_source"]["gamma_proton"] == 4./3.
    replay = inspect_pixel(old, (0, 0))
    assert replay.metadata["transfer_retrace"]["status"] == "matched"

    # Both species can be overridden, independently of the dump bulk EOS.
    # With R_high=R_low=3, the pair (1.6, 1.4) is accidentally
    # degenerate with the current defaults. Choose a nondegenerate pair.
    custom = {**CALIBRATION, "gamma_proton": 1.55, "gamma_electron": 1.4}
    new_seq = grmhd_fast_light_sequence(
        [str(dump)], times=[0], calibration=custom, spin=.94, r=100, theta=np.pi/3,
    )
    frame = new_seq["frames"][0]
    expected = frame_config(frame, index=0, settings=settings)
    assert expected["grmhd_sha256"] == old.config["grmhd_sha256"]
    assert not frame_archive_is_valid(frame_directory(out, 0), expected)

    # Independent Python fluid reconstruction and native adapter must agree
    # for the same explicit custom species (not merely the default model).
    plasma = GrmhdPlasma.from_file(dump, **{
        key: custom[key] for key in ("mass_msun", "m_unit_g", "r_high", "r_low",
                                    "sigma_cut", "gamma_proton", "gamma_electron")
    })
    assert plasma.dump.gamma == 4./3.
    cpp = native_grmhd_medium(GrmhdMedium(plasma))
    py_state = plasma.fluid_state(5., 0., 0.)
    cpp_state = cpp.fluid_state(5., 0., 0.)
    assert py_state.theta_e > 0
    assert cpp_state["theta_e"] == pytest.approx(py_state.theta_e, rel=1e-10)
    default_seq = grmhd_fast_light_sequence(
        [str(dump)], times=[0], calibration=CALIBRATION, spin=.94, r=100, theta=np.pi/3,
    )
    default_fields, _ = render_frame_fields(default_seq["frames"][0], settings)

    run_sequence(new_seq, out, render_settings=settings)
    new = load_archive(frame_directory(out, 0))
    new_scene = new.config["scene"]["grmhd"]
    assert new_scene["gamma_proton"] == custom["gamma_proton"]
    assert new_scene["gamma_electron"] == custom["gamma_electron"]
    assert inspect_pixel(new, (0, 0)).metadata["transfer_retrace"]["status"] == "matched"
    assert new.config["grmhd_sha256"] == old.config["grmhd_sha256"]
    assert new.arrays["specific_intensity_cgs"][0, 0] != pytest.approx(
        old.arrays["specific_intensity_cgs"][0, 0], rel=1e-3, abs=0
    )
    for key in ("specific_intensity_cgs", "optical_depth"):
        assert new.arrays[key][0, 0] != pytest.approx(default_fields[key][0, 0], rel=1e-3, abs=0)
    assert frame_archive_is_valid(frame_directory(out, 0), expected)

    # Old files without heating metadata must not be reinterpreted as today's
    # default model even if their dump hash and time are identical.
    legacy_config = deepcopy(old.config)
    legacy_manifest = deepcopy(old.manifest)
    for key in GRMHD_HEATING_KEYS:
        del legacy_config["scene"]["grmhd"][key]
        del legacy_manifest["physical_scale"]["grmhd_source"][key]
    legacy_config["provenance"]["commit"] = "c5cffb24" + "0" * 32
    legacy = replace(old, config=legacy_config, manifest=legacy_manifest)
    # Missing species identity alone must block replay, even if a historical
    # config happens to claim the current renderer provenance.
    missing_heating = deepcopy(legacy_config)
    missing_heating["provenance"] = deepcopy(new.config["provenance"])
    # A changed renderer alone is also enough to prohibit comparison.
    wrong_renderer = deepcopy(new.config)
    wrong_renderer["provenance"]["commit"] = "0" * 40
    missing_renderer = deepcopy(new.config)
    missing_renderer.pop("provenance")
    changed_species = deepcopy(new.config)
    changed_species["scene"]["grmhd"]["gamma_electron"] = 1.5
    unknown_model = deepcopy(new.config)
    unknown_model["scene"]["grmhd"]["heating_model"] = "future_model"
    unknown_manifest = deepcopy(new.manifest)
    unknown_manifest["physical_scale"]["grmhd_source"]["heating_model"] = "future_model"
    bad_species = deepcopy(new.config)
    bad_species["scene"]["grmhd"]["gamma_proton"] = 1.
    wrong_time = deepcopy(new.config)
    wrong_time["scene"]["grmhd"]["time"] = 1.
    result = retrace_volume_pixel(wrong_time, camera_from_config(new.config), 0, 0)
    assert result["status"] == "unverified" and "header time" in result["reason"]

    def prohibit_load(*args, **kwargs):
        raise AssertionError("an incompatible archive must not load a dump for transfer replay")
    monkeypatch.setattr(GrmhdPlasma, "from_file", prohibit_load)
    for archive in (
        legacy, replace(old, config=missing_heating, manifest=legacy_manifest),
        replace(new, config=wrong_renderer), replace(new, config=missing_renderer),
        replace(new, config=changed_species),
        replace(new, config=unknown_model, manifest=unknown_manifest),
        replace(new, config=bad_species),
    ):
        before = deepcopy(archive.config)
        inspection = inspect_pixel(archive, (0, 0))
        assert inspection.verification == "unverified"
        assert inspection.metadata["transfer_retrace"]["status"] == "unverified"
        assert inspection.metadata["transfer_retrace"]["reason"]
        assert inspection.history.lam.size > 0
        assert archive.config == before
        assert inspection.archive_values["specific_intensity_cgs"] == archive.arrays["specific_intensity_cgs"][0, 0]
