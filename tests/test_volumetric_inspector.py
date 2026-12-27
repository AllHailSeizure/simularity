"""Replay one actual off-centre transfer pixel from the archived dump."""

from dataclasses import replace

import numpy as np
import pytest

from simularity.manifest import load_archive
from simularity.sequence import grmhd_fast_light_sequence, run_sequence
from simularity.sequence.runner import frame_directory
from simularity.transfer.backend import native_grmhd_available
from simularity.viewer import inspect_pixel
from tests.test_sequence_runner import CALIBRATION, _dump


@pytest.mark.parametrize("backend", ["python", "cpp"])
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
