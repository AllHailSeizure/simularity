"""C++20 volumetric transfer versus the Python/SciPy reference."""

import numpy as np
import pytest

from simularity.ks.geometry import Geometry
from simularity.transfer.backend import native_available
from simularity.transfer.camera import (
    far_field_observer,
    render_gold_test,
    render_medium_image,
    render_riaf_230ghz,
)
from simularity.transfer.fluid import TransferCoefficients
from simularity.transfer.gold2020 import (
    GOLD_CAMERA_RADIUS_M,
    GOLD_FOV_M,
    GOLD_SPIN_INCLINATION_DEG,
    GoldAnalyticMedium,
    gold_medium,
    gold_test,
)
from simularity.transfer.riaf import RiafMedium, RiafPlasma
from simularity.transfer.synchrotron import (
    KappaSynchrotronEmission,
    ThermalSynchrotronEmission,
    kappa_synchrotron_absorptivity,
    kappa_synchrotron_emissivity,
    thermal_synchrotron_absorptivity,
    thermal_synchrotron_emissivity,
)
from simularity.transfer.units import (
    GOLD_DISTANCE_CM,
    GOLD_MASS_CM,
    GOLD_NU_OBS_HZ,
    M87_DISTANCE_CM,
    M87_MASS_MSUN,
    NU_230GHZ_HZ,
    gravitational_radius_cm_from_msun,
)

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
    from simularity.transfer.synchrotron import leung_thermal_fit_emissivity
    from simularity.ks._native import leung_thermal_fit_emissivity as cpp_fit_j
    cold = leung_thermal_fit_emissivity(1.0e11, 1.0e4, 0.05, 20.0, 0.8)
    assert cpp_fit_j(1.0e11, 1.0e4, 0.05, 20.0, 0.8) == pytest.approx(cold, rel=1.0e-8)


@pytest.mark.parametrize("kappa", [3.5, 4.0, 5.0, 7.0, float("inf")])
@pytest.mark.parametrize("nu_hz", [4.3e10, 8.6e10, NU_230GHZ_HZ])
@pytest.mark.parametrize("sine", [0.2, 0.5, 0.9])
def test_native_kappa_synchrotron_matches_python_reference(kappa, nu_hz, sine):
    from simularity.ks._native import (
        kappa_synchrotron_absorptivity as cpp_alpha,
        kappa_synchrotron_emissivity as cpp_j,
    )

    j_py = kappa_synchrotron_emissivity(nu_hz, 1.0e5, 20.0, 30.0, sine, kappa)
    a_py = kappa_synchrotron_absorptivity(nu_hz, 1.0e5, 20.0, 30.0, sine, kappa)
    assert cpp_j(nu_hz, 1.0e5, 20.0, 30.0, sine, kappa) == pytest.approx(j_py, rel=1.0e-10)
    assert cpp_alpha(nu_hz, 1.0e5, 20.0, 30.0, sine, kappa) == pytest.approx(a_py, rel=1.0e-10)


@pytest.mark.parametrize("nu_hz", [4.3e10, 8.6e10, NU_230GHZ_HZ])
@pytest.mark.parametrize("sine", [0.2, 0.5, 0.9])
def test_native_kappa_twenty_small_width_matches_python_reference(nu_hz, sine):
    from simularity.ks._native import (
        kappa_synchrotron_absorptivity as cpp_alpha,
        kappa_synchrotron_emissivity as cpp_j,
    )

    kappa = 20.0
    kappa_width = 0.0445
    j_py = kappa_synchrotron_emissivity(
        nu_hz, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width
    )
    a_py = kappa_synchrotron_absorptivity(
        nu_hz, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width
    )
    assert cpp_j(nu_hz, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width) == pytest.approx(
        j_py, rel=1.0e-10
    )
    assert cpp_alpha(nu_hz, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width) == pytest.approx(
        a_py, rel=1.0e-10
    )


def test_native_kappa_hundred_wide_width_matches_python_reference():
    from math import isfinite

    from simularity.ks._native import (
        kappa_synchrotron_absorptivity as cpp_alpha,
        kappa_synchrotron_emissivity as cpp_j,
    )

    kappa = 100.0
    kappa_width = 20.0
    sine = 0.7
    j_py = kappa_synchrotron_emissivity(
        NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width
    )
    a_py = kappa_synchrotron_absorptivity(
        NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width
    )
    a_cpp = cpp_alpha(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width)
    assert isfinite(a_py) and a_py > 0.0
    assert a_py == pytest.approx(4.194073129919411e-14, rel=1.0e-10)
    assert isfinite(a_cpp) and a_cpp > 0.0
    assert cpp_j(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, sine, kappa, kappa_width) == pytest.approx(
        j_py, rel=1.0e-10
    )
    assert a_cpp == pytest.approx(a_py, rel=1.0e-10)


@pytest.mark.parametrize("kappa", [150.0, 200.0])
@pytest.mark.parametrize("nu_hz", [4.3e10, 8.6e10, NU_230GHZ_HZ])
def test_native_kappa_overflowing_asymptotes_match_reference(kappa, nu_hz):
    from simularity.ks._native import (
        kappa_synchrotron_absorptivity as cpp_alpha,
        kappa_synchrotron_emissivity as cpp_j,
    )

    args = (nu_hz, 1.0e5, 20.0, 30.0, 0.7, kappa, 20.0)
    j_py = kappa_synchrotron_emissivity(*args)
    a_py = kappa_synchrotron_absorptivity(*args)
    assert j_py > 0.0 and a_py > 0.0
    assert cpp_j(*args) == pytest.approx(j_py, rel=1.0e-10, abs=0.0)
    assert cpp_alpha(*args) == pytest.approx(a_py, rel=1.0e-10, abs=0.0)


@pytest.mark.parametrize(
    "kappa,width",
    [(500.0, 0.02), (1000.0, 0.01), (10000.0, 0.1), (20.0, 1.0e16), (3.5, 1.0e160)],
)
def test_native_kappa_incomplete_beta_matches_reference(kappa, width):
    from simularity.ks._native import kappa_synchrotron_absorptivity as cpp_alpha

    args = (NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.7, kappa, width)
    expected = kappa_synchrotron_absorptivity(*args)
    assert expected > 0.0
    assert cpp_alpha(*args) == pytest.approx(expected, rel=1.0e-10, abs=0.0)


def test_native_kappa_rejects_invalid_values():
    from simularity.ks._native import kappa_synchrotron_emissivity as cpp_j

    with pytest.raises(ValueError, match="kappa must be greater than 3"):
        cpp_j(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.7, 3.0)


def test_kappa_riaf_backend_parity():
    geometry = Geometry(1.0, 0.94, 0.0)
    plasma = RiafPlasma(geometry, n_e0=3.0e5, theta_e0=20.0, b0=40.0, scale_height=0.45)
    medium = RiafMedium(plasma, emission=KappaSynchrotronEmission(geometry, 3.5))
    observer = far_field_observer(geometry, 1000.0, 60.0, model="static")
    kwargs = dict(
        size=3,
        fov_m=18.0,
        r_g_cm=gravitational_radius_cm_from_msun(M87_MASS_MSUN),
        distance_cm=M87_DISTANCE_CM,
        nu_obs_hz=NU_230GHZ_HZ,
        workers=1,
    )
    python_image = render_medium_image(observer, medium, backend="python", **kwargs)
    cpp_image = render_medium_image(observer, medium, backend="cpp", **kwargs)
    _assert_image_parity(python_image, cpp_image)
    thermal = render_medium_image(observer, RiafMedium(plasma), backend="python", **kwargs)
    assert python_image.intensity_nu.max() > 0.0
    assert not np.allclose(python_image.intensity_nu, thermal.intensity_nu)


def test_cpp_backend_is_default_when_native_is_available():
    from simularity.transfer.backend import default_backend

    assert default_backend() == "cpp"


def test_explicit_cpp_backend_errors_are_loud(monkeypatch):
    from simularity.transfer import backend as transfer_backend

    monkeypatch.setattr(transfer_backend, "native_available", lambda: False)
    with pytest.raises(ImportError, match="backend='cpp'"):
        transfer_backend.require_backend("cpp")


def _render_gold_medium(medium, *, backend: str):
    observer = far_field_observer(
        medium.geometry(),
        GOLD_CAMERA_RADIUS_M,
        GOLD_SPIN_INCLINATION_DEG,
        model="static",
    )
    return render_medium_image(
        observer,
        medium,
        size=2,
        fov_m=GOLD_FOV_M,
        r_g_cm=GOLD_MASS_CM,
        distance_cm=GOLD_DISTANCE_CM,
        nu_obs_hz=GOLD_NU_OBS_HZ,
        workers=1,
        backend=backend,
    )


def test_custom_gold_coefficients_match_python_backend():
    medium = GoldAnalyticMedium(gold_test(1), cn0=0.0)
    python_image = _render_gold_medium(medium, backend="python")
    cpp_image = _render_gold_medium(medium, backend="cpp")
    assert python_image.intensity_nu.max() == 0.0
    _assert_image_parity(python_image, cpp_image)

    scaled = GoldAnalyticMedium(gold_test(2), cn0=gold_medium(2).cn0 * 0.5, nu_pivot_hz=1.0e14)
    _assert_image_parity(
        _render_gold_medium(scaled, backend="python"),
        _render_gold_medium(scaled, backend="cpp"),
    )


def test_custom_gold_spec_matches_python_backend():
    spec = gold_test(1)
    custom = GoldAnalyticMedium(
        type(spec)(
            spec.index,
            spec.absorption,
            spec.spectral_index,
            spec.scale_height,
            spec.ell0,
            0.5,
        )
    )
    _assert_image_parity(
        _render_gold_medium(custom, backend="python"),
        _render_gold_medium(custom, backend="cpp"),
    )


class _ZeroAbsorption:
    def __init__(self, inner: ThermalSynchrotronEmission) -> None:
        self.inner = inner

    def coefficients(self, fluid, k_cov, nu_hz):
        coeffs = self.inner.coefficients(fluid, k_cov, nu_hz)
        return TransferCoefficients(coeffs.j_nu, 0.0)


def test_custom_riaf_emission_matches_python_backend():
    geometry = Geometry(1.0, 0.94, 0.0)
    plasma = RiafPlasma(geometry, n_e0=3.0e6, theta_e0=20.0, b0=50.0, scale_height=0.45)
    medium = RiafMedium(plasma, emission=_ZeroAbsorption(ThermalSynchrotronEmission(geometry)))
    observer = far_field_observer(geometry, 1000.0, 60.0, model="static")
    kwargs = dict(
        size=3,
        fov_m=18.0,
        r_g_cm=gravitational_radius_cm_from_msun(M87_MASS_MSUN),
        distance_cm=M87_DISTANCE_CM,
        nu_obs_hz=NU_230GHZ_HZ,
        workers=1,
    )
    python_image = render_medium_image(observer, medium, backend="python", **kwargs)
    cpp_image = render_medium_image(observer, medium, backend="cpp", **kwargs)
    _assert_image_parity(python_image, cpp_image)
    default_image = render_medium_image(
        observer, RiafMedium(plasma), backend="python", **kwargs
    )
    assert python_image.optical_depth.max() == pytest.approx(0.0)
    assert default_image.optical_depth.max() > 1.0
    assert not np.allclose(python_image.intensity_nu, default_image.intensity_nu)


class _ZeroDensityPlasma(RiafPlasma):
    def electron_density(self, r: float, theta: float) -> float:
        return 0.0


def test_custom_riaf_plasma_matches_python_backend():
    geometry = Geometry(1.0, 0.94, 0.0)
    plasma = _ZeroDensityPlasma(geometry, n_e0=3.0e5, theta_e0=25.0, b0=40.0, scale_height=0.45)
    medium = RiafMedium(plasma)
    observer = far_field_observer(geometry, 1000.0, 60.0, model="static")
    kwargs = dict(
        size=2,
        fov_m=18.0,
        r_g_cm=GOLD_MASS_CM,
        distance_cm=GOLD_DISTANCE_CM,
        nu_obs_hz=NU_230GHZ_HZ,
        workers=1,
    )
    python_image = render_medium_image(observer, medium, backend="python", **kwargs)
    cpp_image = render_medium_image(observer, medium, backend="cpp", **kwargs)
    assert python_image.intensity_nu.max() == 0.0
    _assert_image_parity(python_image, cpp_image)
    default_image = render_medium_image(
        observer,
        RiafMedium(RiafPlasma(geometry, n_e0=3.0e5, theta_e0=25.0, b0=40.0, scale_height=0.45)),
        backend="python",
        **kwargs,
    )
    assert default_image.intensity_nu.max() > 0.0
