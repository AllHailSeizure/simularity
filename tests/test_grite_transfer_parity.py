"""Compare the installed observatory adapter to GRITE's independent reference."""
import os

import numpy as np
import pytest

from simularity.transfer.backend import native_available
from simularity.transfer.camera import render_gold_test, render_riaf_230ghz

pytestmark = [
    pytest.mark.skipif(os.environ.get("GRITE_REFERENCE_PARITY") != "1",
                       reason="requires the separately checked out pinned GRITE Python reference"),
    pytest.mark.skipif(not native_available(), reason="native extension is required"),
]

GOLD_PARITY_SIZE = 3
RIAF_PARITY_SIZE = 3
FLUX_RTOL = 2.0e-3
PIXEL_RTOL = 5.0e-3
PIXEL_ATOL = 1.0e-8


def _assert_image_parity(python_image, cpp_image):
    assert cpp_image.intensity_nu.shape == python_image.intensity_nu.shape
    scale = max(float(np.max(np.abs(python_image.intensity_nu))), 1.0e-30)
    delta = np.max(np.abs(cpp_image.intensity_nu - python_image.intensity_nu)) / scale
    assert delta < PIXEL_RTOL or np.allclose(
        cpp_image.intensity_nu, python_image.intensity_nu, rtol=PIXEL_RTOL, atol=PIXEL_ATOL
    )
    if python_image.flux_jy == 0.0:
        assert cpp_image.flux_jy == pytest.approx(0.0)
    else:
        assert cpp_image.flux_jy == pytest.approx(python_image.flux_jy, rel=FLUX_RTOL)


@pytest.mark.parametrize("index", [1, 2, 3, 4, 5])
def test_gold_backend_parity(index):
    from grite_reference.transfer.camera import render_gold_test as reference_gold
    python_image = reference_gold(index, size=GOLD_PARITY_SIZE, workers=4, backend="python")
    cpp_image = render_gold_test(index, size=GOLD_PARITY_SIZE, workers=2, backend="cpp")
    _assert_image_parity(python_image, cpp_image)


def _riaf_pair(**kwargs):
    from grite_reference.transfer.camera import render_riaf_230ghz as reference_riaf
    python_map = reference_riaf(size=RIAF_PARITY_SIZE, workers=4, backend="python", **kwargs)
    cpp_map = render_riaf_230ghz(size=RIAF_PARITY_SIZE, workers=2, backend="cpp", **kwargs)
    _assert_image_parity(python_map.image, cpp_map.image)
    return python_map, cpp_map


def test_riaf_optically_thin_parity():
    _riaf_pair(
        camera_radius=1000.0,
        fov_m=18.0,
        spin=0.94,
        inclination_deg=60.0,
        plasma_kwargs={"n_e0": 3.0e4, "theta_e0": 25.0, "b0": 20.0, "scale_height": 0.45},
    )


def test_riaf_optically_thick_parity():
    python_map, _cpp_map = _riaf_pair(
        camera_radius=1000.0,
        fov_m=18.0,
        spin=0.94,
        inclination_deg=60.0,
        plasma_kwargs={"n_e0": 3.0e6, "theta_e0": 20.0, "b0": 50.0, "scale_height": 0.45},
    )
    assert python_map.image.optical_depth.max() > 1.0


def test_riaf_high_spin_edge_on_parity():
    _riaf_pair(
        camera_radius=1000.0,
        fov_m=18.0,
        spin=0.998,
        inclination_deg=90.0,
        plasma_kwargs={"n_e0": 3.0e5, "theta_e0": 25.0, "b0": 40.0, "scale_height": 0.45},
    )
