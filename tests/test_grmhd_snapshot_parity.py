"""Offline numerical-diagnostic tests for the manual real-snapshot runner."""
import numpy as np
import pytest
from scripts.run_grmhd_snapshot_parity import compare_fields


def test_compare_fields_retains_absolute_and_reference_scaled_errors():
    ref = {name: np.array([[0., 2.], [1., 0.]]) for name in
           ("intensity_nu", "optical_depth", "solid_angle")}
    out = compare_fields(ref, ref)
    assert all(x["exact_equal"] and x["relative_l1"] == 0 for x in out.values())
    new = dict(ref, intensity_nu=np.array([[.1, 2.], [1., 0.]]))
    row = compare_fields(ref, new)["intensity_nu"]
    assert not row["exact_equal"]
    assert row["max_absolute"] == pytest.approx(.1)
    assert row["max_error_over_reference_peak"] == pytest.approx(.05)
    assert row["relative_l1"] == pytest.approx(.1/3)


def test_compare_rejects_nonfinite_or_mismatched_shape():
    ref = {name: np.zeros((2, 2)) for name in
           ("intensity_nu", "optical_depth", "solid_angle")}
    assert compare_fields(ref, ref)["optical_depth"]["relative_l1"] is None
    with pytest.raises(ValueError, match="nonmatching"):
        compare_fields(ref, dict(ref, optical_depth=np.zeros((3, 3))))
    with pytest.raises(ValueError, match="nonfinite"):
        compare_fields(ref, dict(ref, intensity_nu=np.full((2,2), np.nan)))
