"""C++20 volumetric transfer versus the Python/SciPy reference."""

import numpy as np
import pytest

from simularity.transfer.backend import native_available
from simularity.transfer.camera import render_gold_test, render_riaf_230ghz
from simularity.transfer.synchrotron import (
    thermal_synchrotron_absorptivity,
    thermal_synchrotron_emissivity,
)
from simularity.transfer.units import NU_230GHZ_HZ

pytestmark = pytest.mark.skipif(not native_available(), reason="native extension is required")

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
    python_image = render_gold_test(index, size=GOLD_PARITY_SIZE, workers=4, backend="python")
    cpp_image = render_gold_test(index, size=GOLD_PARITY_SIZE, workers=2, backend="cpp")
    _assert_image_parity(python_image, cpp_image)


def _riaf_pair(**kwargs):
    python_map = render_riaf_230ghz(size=RIAF_PARITY_SIZE, workers=4, backend="python", **kwargs)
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


def test_native_synchrotron_matches_python_reference():
    from simularity.ks._native import (
        thermal_synchrotron_absorptivity as cpp_alpha,
        thermal_synchrotron_emissivity as cpp_j,
    )

    j_py = thermal_synchrotron_emissivity(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.7)
    a_py = thermal_synchrotron_absorptivity(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.7)
    assert cpp_j(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.7) == pytest.approx(j_py, rel=1.0e-10)
    assert cpp_alpha(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.7) == pytest.approx(a_py, rel=1.0e-10)
    cold = thermal_synchrotron_emissivity(1.0e11, 1.0e4, 0.05, 20.0, 0.8)
    assert cpp_j(1.0e11, 1.0e4, 0.05, 20.0, 0.8) == pytest.approx(cold, rel=1.0e-8)


def test_cpp_backend_is_default_when_native_is_available():
    from simularity.transfer.backend import default_backend

    assert default_backend() == "cpp"


def test_explicit_cpp_backend_errors_are_loud(monkeypatch):
    from simularity.transfer import backend as transfer_backend

    monkeypatch.setattr(transfer_backend, "native_available", lambda: False)
    with pytest.raises(ImportError, match="backend='cpp'"):
        transfer_backend.require_backend("cpp")
