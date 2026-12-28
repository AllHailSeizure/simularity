"""C++20 GRMHD interpolator, pitch angle and volumetric transfer parity."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.backend import native_grmhd_available, resolve_grmhd_backend
from simularity.transfer.camera import far_field_observer, render_medium_image
from simularity.transfer.fluid import TransferCoefficients
from simularity.transfer.grmhd.coords import (
    COORD_FMKS,
    COORD_MKS,
    CoordinateMap,
    cartesian_to_native,
    ks_to_native,
)
from simularity.transfer.grmhd.hdf5 import read_dump
from simularity.transfer.grmhd.interp import interpolate_primitives
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.grmhd.pitch import grmhd_pitch_angle_sine
from simularity.transfer.units import NU_230GHZ_HZ

pytestmark = pytest.mark.skipif(
    not native_grmhd_available(), reason="native GRMHD extension is required"
)

SPIN = 0.94
HSLOPE = 0.3
N1, N2, N3 = 8, 8, 8
R_IN = 1.5
R_OUT = 20.0
GAMMA = 4.0 / 3.0
PIXEL_RTOL = 5.0e-3
PIXEL_ATOL = 1.0e-8
FLUX_RTOL = 2.0e-3


def _coords(system: str, **kwargs) -> CoordinateMap:
    params = dict(
        system=system,
        a=SPIN,
        hslope=HSLOPE,
        r0=0.0,
        startx1=math.log(R_IN),
        poly_xt=0.82,
        poly_alpha=14.0,
        mks_smooth=0.5,
    )
    params.update(kwargs)
    return CoordinateMap(**params)


def _grid_bounds(coords: CoordinateMap):
    startx = (math.log(R_IN - coords.r0), 0.0, 0.0)
    stopx = (math.log(R_OUT - coords.r0), 1.0, 2.0 * math.pi)
    dx = (
        (stopx[0] - startx[0]) / N1,
        (stopx[1] - startx[1]) / N2,
        (stopx[2] - startx[2]) / N3,
    )
    return startx, dx


def _write_dump(path: Path, coords: CoordinateMap, primitives: np.ndarray) -> Path:
    startx, dx = _grid_bounds(coords)
    with h5py.File(path, "w") as handle:
        header = handle.create_group("header")
        header["n1"] = N1
        header["n2"] = N2
        header["n3"] = N3
        header["gam"] = GAMMA
        header["metric"] = np.bytes_(coords.system.upper())
        geom = header.create_group("geom")
        geom["startx1"] = startx[0]
        geom["startx2"] = startx[1]
        geom["startx3"] = startx[2]
        geom["dx1"] = dx[0]
        geom["dx2"] = dx[1]
        geom["dx3"] = dx[2]
        group = geom.create_group("mks" if coords.system == COORD_MKS else "fmks")
        group["a"] = coords.a
        group["hslope"] = coords.hslope
        group["r_in"] = R_IN
        group["r_out"] = R_OUT
        group["R0"] = coords.r0
        if coords.system == COORD_FMKS:
            group["poly_xt"] = coords.poly_xt
            group["poly_alpha"] = coords.poly_alpha
            group["mks_smooth"] = coords.mks_smooth
        names = ("RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3")
        for index, name in enumerate(names):
            handle[name] = primitives[..., index]
        handle["t"] = 0.0
    return path


def _structured_primitives(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    prims = np.zeros((N1, N2, N3, 8), dtype=float)
    prims[..., 0] = 0.8 + 0.3 * rng.random((N1, N2, N3))
    prims[..., 1] = 0.08 + 0.04 * rng.random((N1, N2, N3))
    prims[..., 2] = 0.01 * rng.normal(size=(N1, N2, N3))
    prims[..., 3] = 0.01 * rng.normal(size=(N1, N2, N3))
    prims[..., 4] = 0.02 + 0.01 * rng.normal(size=(N1, N2, N3))
    prims[..., 5] = 0.04 + 0.01 * rng.normal(size=(N1, N2, N3))
    prims[..., 6] = 0.01 * rng.normal(size=(N1, N2, N3))
    prims[..., 7] = 0.01 * rng.normal(size=(N1, N2, N3))
    return prims


def _dump(tmp_path: Path, system: str, primitives: np.ndarray | None = None):
    coords = _coords(system)
    path = _write_dump(
        tmp_path / f"{system}.h5",
        coords,
        _structured_primitives() if primitives is None else primitives,
    )
    return read_dump(path)


def _plasma(dump, geometry, **kwargs):
    params = dict(mass_msun=6.2e9, m_unit_g=1.0e24, r_high=10.0, r_low=1.0, sigma_cut=10.0)
    params.update(kwargs)
    return GrmhdPlasma(dump, geometry, **params)


def _native():
    from simularity.ks.backend import native_module

    return native_module()


def _assert_image_parity(python_image, native_image):
    scale = max(float(np.max(np.abs(python_image.intensity_nu))), 1.0e-30)
    delta = np.max(np.abs(native_image.intensity_nu - python_image.intensity_nu)) / scale
    assert delta < PIXEL_RTOL or np.allclose(
        native_image.intensity_nu,
        python_image.intensity_nu,
        rtol=PIXEL_RTOL,
        atol=PIXEL_ATOL,
    )
    if python_image.flux_jy == 0.0:
        assert native_image.flux_jy == pytest.approx(0.0)
    else:
        assert native_image.flux_jy == pytest.approx(python_image.flux_jy, rel=FLUX_RTOL)


def _render(medium, geometry, *, backend: str, workers: int, size: int = 3):
    observer = far_field_observer(geometry, 100.0 * geometry.M, 60.0)
    return render_medium_image(
        observer,
        medium,
        size=size,
        fov_m=18.0,
        r_g_cm=medium.plasma.units.r_g_cm,
        distance_cm=5.21e25,
        nu_obs_hz=NU_230GHZ_HZ,
        workers=workers,
        backend=backend,
        rtol=1.0e-6,
        atol=1.0e-8,
    )


@pytest.mark.parametrize("system", [COORD_MKS, COORD_FMKS])
def test_native_coordinate_inversion_matches_python(system):
    native = _native()
    coords = _coords(system)
    geometry = Geometry(1.0, SPIN)
    samples = ((5.0, 0.4, 0.2), (7.5, -1.0, 1.1), (4.2, 0.0, 2.0), (6.0, 1.5, -0.7))
    for x, y, z in samples:
        py_native = cartesian_to_native(coords, geometry, x, y, z)
        cpp_native = native.grmhd_cartesian_to_native(
            coords.system,
            coords.a,
            coords.hslope,
            coords.r0,
            coords.startx1,
            coords.poly_xt,
            coords.poly_alpha,
            coords.mks_smooth,
            coords.mass,
            native.Geometry(geometry.M, geometry.a, geometry.charge),
            x,
            y,
            z,
        )
        assert cpp_native[0] == pytest.approx(py_native[0], abs=1.0e-12)
        assert cpp_native[1] == pytest.approx(py_native[1], abs=1.0e-12)
        dphi = abs((cpp_native[2] - py_native[2] + math.pi) % (2.0 * math.pi) - math.pi)
        assert dphi < 1.0e-12
        r, theta, phi = 6.0, 0.7, 1.2
        py_inv = ks_to_native(coords, r, theta, phi)
        cpp_inv = native.grmhd_ks_to_native(
            coords.system,
            coords.a,
            coords.hslope,
            coords.r0,
            coords.startx1,
            coords.poly_xt,
            coords.poly_alpha,
            coords.mks_smooth,
            coords.mass,
            r,
            theta,
            phi,
        )
        assert max(abs(a - b) for a, b in zip(py_inv, cpp_inv)) < 1.0e-12


@pytest.mark.parametrize("system", [COORD_MKS, COORD_FMKS])
def test_native_interpolation_matches_python(tmp_path, system):
    native = _native()
    dump = _dump(tmp_path, system)
    startx, dx = dump.startx, dump.dx
    samples = (
        (startx[0] + 0.5 * dx[0], startx[1] + 0.5 * dx[1], startx[2] + 0.5 * dx[2]),
        (startx[0] + 1.7 * dx[0], startx[1] + 2.3 * dx[1], startx[2] + 3.1 * dx[2]),
        (startx[0] + 0.2 * dx[0], -0.05, startx[2] - 0.2),
        (startx[0] + 7.8 * dx[0], 1.04, startx[2] + 2.0 * math.pi + 0.3),
    )
    for x1, x2, x3 in samples:
        python = interpolate_primitives(dump.primitives, startx, dx, x1, x2, x3)
        cpp = native.grmhd_interpolate_primitives(
            dump.primitives, startx[0], startx[1], startx[2], dx[0], dx[1], dx[2], x1, x2, x3
        )
        np.testing.assert_allclose(cpp[:8], python[:8], rtol=0.0, atol=1.0e-12)


def test_native_pitch_angle_guards_match_python():
    native = _native()
    geometry = Geometry(1.0, SPIN)
    native_geometry = native.Geometry(geometry.M, geometry.a, geometry.charge)
    x, y, z = 8.0, 0.4, 0.3
    gcov = metric(geometry, x, y, z)
    u_up = np.array([1.2, 0.02, -0.01, 0.03])
    u_up = u_up / math.sqrt(-float(u_up @ gcov @ u_up))
    seed = np.array([0.0, 0.2, -0.4, 0.7])
    b_up = seed + float(seed @ gcov @ u_up) * u_up
    k_generic = np.array([-1.0, -0.2, 0.15, 0.35])
    python = grmhd_pitch_angle_sine(geometry, x, y, z, k_generic, u_up, b_up)
    cpp = native.grmhd_pitch_angle_sine(native_geometry, x, y, z, k_generic, u_up, b_up)
    assert cpp == pytest.approx(python, abs=1.0e-12)
    zero_b = np.zeros(4)
    assert native.grmhd_pitch_angle_sine(native_geometry, x, y, z, k_generic, u_up, zero_b) == 0.0
    b2 = float(b_up @ gcov @ b_up)
    b_hat = b_up / math.sqrt(b2)
    k_parallel = (gcov @ u_up) + (gcov @ b_hat)
    sine_parallel = native.grmhd_pitch_angle_sine(
        native_geometry, x, y, z, k_parallel, u_up, b_up
    )
    assert sine_parallel == pytest.approx(0.0, abs=1.0e-10)


@pytest.mark.parametrize("mass", [1.0, 10.0])
@pytest.mark.parametrize("system", [COORD_MKS, COORD_FMKS])
def test_native_fluid_state_matches_python(tmp_path, mass, system):
    from simularity.transfer.backend import native_grmhd_medium

    dump = _dump(tmp_path, system)
    geometry = Geometry(mass, mass * SPIN)
    plasma = _plasma(dump, geometry, r_high=40.0, r_low=1.0, sigma_cut=1.0)
    medium = GrmhdMedium(plasma)
    native_medium = native_grmhd_medium(medium)
    samples = (
        (5.0 * mass, 0.4 * mass, 0.2 * mass),
        (7.5 * mass, -1.0 * mass, 1.1 * mass),
        (4.2 * mass, 0.0, 2.0 * mass),
    )
    k_cov = np.array([-1.0, -0.25, 0.1, 0.3])
    for x, y, z in samples:
        python = plasma.fluid_state(x, y, z)
        cpp = native_medium.fluid_state(x, y, z)
        assert cpp["n_e"] == pytest.approx(python.n_e, rel=1.0e-10, abs=1.0e-12)
        assert cpp["theta_e"] == pytest.approx(python.theta_e, rel=1.0e-10, abs=1.0e-12)
        np.testing.assert_allclose(cpp["u_up"], python.u_up, rtol=1.0e-10, atol=1.0e-12)
        np.testing.assert_allclose(cpp["b_up"], python.b_up, rtol=1.0e-10, atol=1.0e-12)
        python_coeffs = medium.coefficients(python, k_cov, NU_230GHZ_HZ)
        assert python_coeffs.j_nu >= 0.0


def test_zero_copy_contiguous_buffer_ingestion(tmp_path):
    from simularity.transfer.backend import native_grmhd_medium

    dump = _dump(tmp_path, COORD_MKS)
    primitives = np.ascontiguousarray(dump.primitives, dtype=np.float64)
    object.__setattr__(dump, "primitives", primitives)
    geometry = Geometry(1.0, SPIN)
    medium = GrmhdMedium(_plasma(dump, geometry))
    native_medium = native_grmhd_medium(medium)
    assert primitives.flags.c_contiguous
    assert native_medium.primitives_zero_copy
    before = float(primitives[2, 3, 4, 0])
    primitives[2, 3, 4, 0] = before + 0.25
    sample = native_medium.fluid_state(5.0, 0.2, 0.1)
    primitives[2, 3, 4, 0] = before
    restored = native_medium.fluid_state(5.0, 0.2, 0.1)
    # The native medium reads the live NumPy buffer, so a mutated cell can
    # change a nearby interpolated sample and restoring the cell restores it.
    assert math.isfinite(sample["n_e"])
    assert restored["n_e"] == pytest.approx(
        medium.plasma.fluid_state(5.0, 0.2, 0.1).n_e, rel=1.0e-10, abs=1.0e-12
    )


@pytest.mark.parametrize("system", [COORD_MKS, COORD_FMKS])
def test_pixel_parity_native_vs_python(tmp_path, system):
    dump = _dump(tmp_path, system)
    geometry = Geometry(1.0, SPIN)
    medium = GrmhdMedium(_plasma(dump, geometry, r_high=3.0, r_low=3.0, sigma_cut=1.0))
    python_image = _render(medium, geometry, backend="python", workers=1)
    native_image = _render(medium, geometry, backend="native", workers=2)
    _assert_image_parity(python_image, native_image)


def test_nonunit_mass_and_sigma_cut_pixel_parity(tmp_path):
    dump = _dump(tmp_path, COORD_MKS)
    mass = 10.0
    geometry = Geometry(mass, mass * SPIN)
    medium = GrmhdMedium(
        _plasma(dump, geometry, r_high=40.0, r_low=1.0, sigma_cut=1.0)
    )
    python_image = _render(medium, geometry, backend="python", workers=1)
    native_image = _render(medium, geometry, backend="auto", workers=2)
    _assert_image_parity(python_image, native_image)


def test_multithreaded_native_output_is_deterministic(tmp_path):
    dump = _dump(tmp_path, COORD_FMKS)
    geometry = Geometry(1.0, SPIN)
    medium = GrmhdMedium(_plasma(dump, geometry))
    serial = _render(medium, geometry, backend="native", workers=1)
    parallel = _render(medium, geometry, backend="native", workers=4)
    np.testing.assert_array_equal(serial.intensity_nu, parallel.intensity_nu)
    np.testing.assert_array_equal(serial.optical_depth, parallel.optical_depth)


def test_custom_python_distribution_uses_native_callback_transfer(tmp_path):
    dump = _dump(tmp_path, COORD_MKS)
    geometry = Geometry(1.0, SPIN)
    plasma = _plasma(dump, geometry)

    class _MockDistribution:
        def coefficients(self, sample, wavevector, nu_hz):
            del wavevector, nu_hz
            if sample.n_e <= 0.0:
                return TransferCoefficients(0.0, 0.0)
            return TransferCoefficients(1.25e-16, 2.5e-18)

    medium = GrmhdMedium(plasma, emission=_MockDistribution())
    assert resolve_grmhd_backend("native", medium) == "cpp"
    python_image = _render(medium, geometry, backend="python", workers=1)
    native_request = _render(medium, geometry, backend="native", workers=1)
    _assert_image_parity(python_image, native_request)
    assert python_image.flux_jy > 0.0


def test_native_wall_time_speedup_over_python(tmp_path):
    dump = _dump(tmp_path, COORD_MKS)
    geometry = Geometry(1.0, SPIN)
    medium = GrmhdMedium(_plasma(dump, geometry, sigma_cut=1.0))
    python_image = _render(medium, geometry, backend="python", workers=1, size=4)
    native_image = _render(medium, geometry, backend="native", workers=4, size=4)
    _assert_image_parity(python_image, native_image)

    t0 = time.perf_counter()
    _render(medium, geometry, backend="python", workers=1, size=4)
    python_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _render(medium, geometry, backend="native", workers=4, size=4)
    native_s = time.perf_counter() - t1
    speedup = python_s / max(native_s, 1.0e-12)
    print(
        f"GRMHD native speedup: python={python_s:.4f}s native={native_s:.4f}s "
        f"speedup={speedup:.2f}x"
    )
    assert native_s < python_s
    assert speedup > 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"r_high": 0.0},
        {"r_low": 0.0},
        {"r_high": -2.0},
        {"r_low": -1.0},
    ],
)
def test_invalid_electron_temperature_params_raise_on_both_backends(tmp_path, kwargs):
    dump = _dump(tmp_path, COORD_MKS)
    geometry = Geometry(1.0, SPIN)
    plasma = _plasma(dump, geometry, **kwargs)
    medium = GrmhdMedium(plasma)
    with pytest.raises(ValueError):
        medium.fluid_state(5.0, 0.2, 0.1)
    with pytest.raises(ValueError):
        _render(medium, geometry, backend="python", workers=1, size=1)
    with pytest.raises(ValueError):
        _render(medium, geometry, backend="native", workers=1, size=1)
