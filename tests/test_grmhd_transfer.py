"""Offline GRMHD 230 GHz transfer, pitch angle, emission hooks and manifests."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from simularity.ks.camera import pinhole_view
from simularity.ks.geometry import Geometry, metric
from simularity.transfer.camera import far_field_observer
from simularity.transfer.fluid import TransferCoefficients
from simularity.transfer.grmhd.benchmark import (
    render_grmhd_230ghz,
    sample_dump_mks_benchmark,
)
from simularity.transfer.grmhd.coords import COORD_MKS, CoordinateMap
from simularity.transfer.grmhd.hdf5 import read_dump
from simularity.transfer.grmhd.manifest import (
    CONFIG_JSON_KEYS,
    grmhd_source_record,
    manifest_json,
    volumetric_synchrotron_manifest,
    volumetric_field_arrays,
)
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.grmhd.pitch import (
    fluid_frame_frequency_ratio,
    grmhd_pitch_angle_sine,
    magnetic_norm_squared,
    pitch_angle_cosine,
)
from simularity.transfer.grmhd.plasma import temperature_ratio
from simularity.transfer.integrator import integrate_ray, launch_state
from simularity.transfer.synchrotron import pitch_angle_sine
from simularity.transfer.units import NU_230GHZ_HZ

SPIN = 0.94
HSLOPE = 0.3
N1, N2, N3 = 8, 8, 8
R_IN = 1.5
R_OUT = 20.0
GAMMA = 4.0 / 3.0


def _mks_map(**kwargs) -> CoordinateMap:
    params = dict(system=COORD_MKS, a=SPIN, hslope=HSLOPE, r0=0.0, startx1=math.log(R_IN))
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
        group = geom.create_group("mks")
        group["a"] = coords.a
        group["hslope"] = coords.hslope
        group["r_in"] = R_IN
        group["r_out"] = R_OUT
        group["R0"] = coords.r0
        names = ("RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3")
        for index, name in enumerate(names):
            handle[name] = primitives[..., index]
        handle["t"] = 0.0
    return path


def _constant_primitives(rho=1.0, uu=0.1, u=(0.01, 0.0, 0.02), b=(0.05, 0.0, 0.01)):
    prims = np.zeros((N1, N2, N3, 8), dtype=float)
    prims[..., 0] = rho
    prims[..., 1] = uu
    prims[..., 2] = u[0]
    prims[..., 3] = u[1]
    prims[..., 4] = u[2]
    prims[..., 5] = b[0]
    prims[..., 6] = b[1]
    prims[..., 7] = b[2]
    return prims


@pytest.fixture
def mks_dump(tmp_path):
    coords = _mks_map()
    path = _write_dump(tmp_path / "mks.h5", coords, _constant_primitives())
    return read_dump(path)


def _normalize_timelike(geometry, x, y, z, u_up):
    gcov = metric(geometry, x, y, z)
    return u_up / math.sqrt(-float(u_up @ gcov @ u_up))


def _project_orthogonal(geometry, x, y, z, seed, u_up):
    gcov = metric(geometry, x, y, z)
    return seed + float(seed @ gcov @ u_up) * u_up


def test_covariant_pitch_angle_edge_cases_and_formula():
    geometry = Geometry(1.0, SPIN)
    x, y, z = 8.0, 0.4, 0.3
    u_up = _normalize_timelike(geometry, x, y, z, np.array([1.2, 0.02, -0.01, 0.03]))
    seed = np.array([0.0, 0.2, -0.4, 0.7])
    b_up = _project_orthogonal(geometry, x, y, z, seed, u_up)
    gcov = metric(geometry, x, y, z)
    b2 = magnetic_norm_squared(geometry, x, y, z, b_up)
    assert b2 > 0.0
    b_hat = b_up / math.sqrt(b2)
    u_cov = gcov @ u_up
    b_cov = gcov @ b_hat
    # Covariant u_μ already has a negative time component. Adding the
    # lowered magnetic direction keeps −k·u > 0 and aligns the
    # fluid-frame photon with b^μ.
    k_parallel = u_cov + b_cov
    k_generic = np.array([-1.0, -0.2, 0.15, 0.35])

    sine_generic = grmhd_pitch_angle_sine(
        geometry, x, y, z, k_generic, u_up, b_up
    )
    cosine_generic = pitch_angle_cosine(geometry, x, y, z, k_generic, u_up, b_up)
    nu_ratio = fluid_frame_frequency_ratio(k_generic, u_up)
    expected_cos = float(k_generic @ b_up) / (nu_ratio * math.sqrt(b2))
    expected_cos = max(-1.0, min(1.0, expected_cos))
    assert nu_ratio > 0.0
    assert cosine_generic == pytest.approx(expected_cos, abs=1.0e-12)
    assert sine_generic == pytest.approx(math.sqrt(max(0.0, 1.0 - expected_cos**2)))
    assert sine_generic == pytest.approx(
        pitch_angle_sine(geometry, x, y, z, k_generic, u_up, b_up), abs=1.0e-12
    )
    assert 0.0 <= sine_generic <= 1.0

    # Parallel k ∥ b: sin θ_B → 0.
    sine_parallel = grmhd_pitch_angle_sine(
        geometry, x, y, z, k_parallel, u_up, b_up
    )
    cosine_parallel = pitch_angle_cosine(
        geometry, x, y, z, k_parallel, u_up, b_up
    )
    assert abs(cosine_parallel) == pytest.approx(1.0, abs=1.0e-10)
    assert sine_parallel == pytest.approx(0.0, abs=1.0e-10)

    # Vanishing field: b² ≤ 0 returns a clean zero sine.
    zero_b = np.zeros(4)
    assert magnetic_norm_squared(geometry, x, y, z, zero_b) == 0.0
    assert grmhd_pitch_angle_sine(geometry, x, y, z, k_generic, u_up, zero_b) == 0.0
    assert pitch_angle_cosine(geometry, x, y, z, k_generic, u_up, zero_b) == 0.0

    # A tiny residual spacelike field still reports a finite angle.
    tiny = b_up * 1.0e-18
    sine_tiny = grmhd_pitch_angle_sine(geometry, x, y, z, k_generic, u_up, tiny)
    assert math.isfinite(sine_tiny)
    assert 0.0 <= sine_tiny <= 1.0


def test_pitch_angle_respects_nonunit_geometric_mass(mks_dump):
    plasma_unit = GrmhdPlasma(
        mks_dump, Geometry(1.0, SPIN), mass_msun=6.2e9, m_unit_g=1.0e24, sigma_cut=10.0
    )
    mass = 10.0
    plasma_scaled = GrmhdPlasma(
        mks_dump,
        Geometry(mass, mass * SPIN),
        mass_msun=6.2e9,
        m_unit_g=1.0e24,
        sigma_cut=10.0,
    )
    k_cov = np.array([-1.0, -0.25, 0.1, 0.3])
    samples = ((5.0, 0.4, 0.2), (7.5, -1.0, 1.1), (4.2, 0.0, 2.0))
    for x, y, z in samples:
        unit = plasma_unit.fluid_state(x, y, z)
        scaled = plasma_scaled.fluid_state(mass * x, mass * y, mass * z)
        assert unit.n_e > 0.0
        sine_unit = grmhd_pitch_angle_sine(
            plasma_unit.geometry, x, y, z, k_cov, unit.u_up, unit.b_up
        )
        sine_scaled = grmhd_pitch_angle_sine(
            plasma_scaled.geometry,
            mass * x,
            mass * y,
            mass * z,
            k_cov,
            scaled.u_up,
            scaled.b_up,
        )
        assert sine_unit == pytest.approx(sine_scaled, abs=1.0e-12)
        medium = GrmhdMedium(plasma_scaled)
        assert medium.pitch_angle_sine(scaled, k_cov) == pytest.approx(
            sine_scaled, abs=1.0e-14
        )


def test_step_size_convergence_on_synthetic_snapshot(mks_dump):
    geometry = Geometry(1.0, SPIN)
    plasma = GrmhdPlasma(
        mks_dump, geometry, mass_msun=6.2e9, m_unit_g=1.0e24, sigma_cut=10.0
    )
    medium = GrmhdMedium(plasma)
    observer = far_field_observer(geometry, 100.0, 60.0)
    state0 = launch_state(observer, pinhole_view(0.02, -0.01))
    kwargs = dict(
        geometry=geometry,
        state0=state0,
        observer_u=observer.u,
        medium=medium,
        r_g_cm=plasma.units.r_g_cm,
        nu_obs_hz=NU_230GHZ_HZ,
        r_obs=100.0,
        r_stop=geometry.outer_horizon() + 1.0e-4,
        r_escape=100.0,
        lam_max=800.0,
        r_emit=R_OUT,
        backend="python",
    )
    coarse = integrate_ray(**kwargs, n_sub=4)
    mid = integrate_ray(**kwargs, n_sub=8)
    fine = integrate_ray(**kwargs, n_sub=16)
    assert coarse.n_steps > 0 and fine.n_steps > coarse.n_steps
    assert math.isfinite(fine.intensity_nu)
    assert fine.intensity_nu > 0.0
    d_coarse = abs(coarse.intensity_nu - mid.intensity_nu)
    d_fine = abs(mid.intensity_nu - fine.intensity_nu)
    scale = max(abs(fine.intensity_nu), 1.0e-30)
    # Refining the emission substep shrinks the intensity change and the
    # finest pair agrees at the few-percent level on this small grid.
    assert d_fine < d_coarse
    assert d_fine / scale < 0.02
    assert abs(fine.optical_depth - mid.optical_depth) / max(
        abs(fine.optical_depth), 1.0e-30
    ) < 0.02


def test_pluggable_electron_distribution_hook(mks_dump):
    geometry = Geometry(1.0, SPIN)
    plasma = GrmhdPlasma(
        mks_dump, geometry, mass_msun=6.2e9, m_unit_g=1.0e24, sigma_cut=10.0
    )
    fluid = plasma.fluid_state(5.0, 0.2, 0.1)
    k_cov = np.array([-1.0, 0.0, 0.0, 1.0])

    class _MockDistribution:
        def coefficients(self, sample, wavevector, nu_hz):
            del wavevector, nu_hz
            if sample.n_e <= 0.0:
                return TransferCoefficients(0.0, 0.0)
            return TransferCoefficients(1.25e-16, 2.5e-18)

    def _callable_distribution(sample, wavevector, nu_hz):
        del sample, wavevector, nu_hz
        return (3.0e-16, 4.0e-18)

    thermal = GrmhdMedium(plasma)
    mocked = GrmhdMedium(plasma, emission=_MockDistribution())
    called = GrmhdMedium(plasma, emission=_callable_distribution)
    thermal_coeffs = thermal.coefficients(fluid, k_cov, NU_230GHZ_HZ)
    mock_coeffs = mocked.coefficients(fluid, k_cov, NU_230GHZ_HZ)
    call_coeffs = called.coefficients(fluid, k_cov, NU_230GHZ_HZ)
    assert thermal_coeffs.j_nu >= 0.0
    assert mock_coeffs.j_nu == pytest.approx(1.25e-16)
    assert mock_coeffs.alpha_nu == pytest.approx(2.5e-18)
    assert call_coeffs.j_nu == pytest.approx(3.0e-16)
    assert call_coeffs.alpha_nu == pytest.approx(4.0e-18)
    # The mock path never consults the thermal evaluator.
    assert mock_coeffs.j_nu == pytest.approx(1.25e-16)
    assert thermal_coeffs.j_nu != mock_coeffs.j_nu


def test_sigma_cut_and_temperature_prescription_affect_transfer(tmp_path):
    coords = _mks_map()
    geometry = Geometry(1.0, SPIN)
    quiet = read_dump(
        _write_dump(tmp_path / "quiet.h5", coords, _constant_primitives(b=(0.01, 0.0, 0.0)))
    )
    loud = read_dump(
        _write_dump(
            tmp_path / "loud.h5",
            coords,
            _constant_primitives(rho=0.01, b=(1.0, 0.0, 0.0)),
        )
    )
    point = (5.0, 0.4, 0.3)
    k_cov = np.array([-1.0, -0.1, 0.2, 0.3])
    quiet_medium = GrmhdMedium(
        GrmhdPlasma(
            quiet,
            geometry,
            mass_msun=6.2e9,
            m_unit_g=1.0e24,
            r_high=3.0,
            r_low=3.0,
            sigma_cut=1.0,
        )
    )
    loud_medium = GrmhdMedium(
        GrmhdPlasma(
            loud,
            geometry,
            mass_msun=6.2e9,
            m_unit_g=1.0e24,
            r_high=3.0,
            r_low=3.0,
            sigma_cut=1.0,
        )
    )
    quiet_fluid = quiet_medium.fluid_state(*point)
    loud_fluid = loud_medium.fluid_state(*point)
    quiet_coeffs = quiet_medium.coefficients(quiet_fluid, k_cov, NU_230GHZ_HZ)
    loud_coeffs = loud_medium.coefficients(loud_fluid, k_cov, NU_230GHZ_HZ)
    assert quiet_fluid.n_e > 0.0
    assert loud_fluid.n_e == 0.0
    assert loud_coeffs.j_nu == 0.0
    assert loud_coeffs.alpha_nu == 0.0
    assert quiet_coeffs.j_nu >= 0.0

    # R_high = R_low = 3 is a constant ion/electron ratio, independent of β.
    assert temperature_ratio(0.1, 3.0, 3.0) == pytest.approx(3.0)
    assert temperature_ratio(10.0, 3.0, 3.0) == pytest.approx(3.0)
    low = GrmhdPlasma(
        quiet, geometry, m_unit_g=1.0e24, r_high=1.0, r_low=1.0, sigma_cut=10.0
    )
    high = GrmhdPlasma(
        quiet, geometry, m_unit_g=1.0e24, r_high=40.0, r_low=1.0, sigma_cut=10.0
    )
    equal = GrmhdPlasma(
        quiet, geometry, m_unit_g=1.0e24, r_high=3.0, r_low=3.0, sigma_cut=10.0
    )
    assert low.fluid_state(*point).theta_e > equal.fluid_state(*point).theta_e
    assert equal.fluid_state(*point).theta_e > high.fluid_state(*point).theta_e
    assert high.fluid_state(*point).theta_e > 0.0


def test_benchmark_helper_and_manifest_contract():
    spec = sample_dump_mks_benchmark()
    values = spec.as_dict()
    assert spec.rcam_m == pytest.approx(1.0e4)
    assert spec.thetacam_deg == pytest.approx(163.0)
    assert spec.fov_uas == pytest.approx(160.0)
    assert spec.freq_hz == pytest.approx(230.0e9)
    assert spec.mass_msun == pytest.approx(6.2e9)
    assert spec.distance_mpc == pytest.approx(16.9)
    assert spec.m_unit_g == pytest.approx(1.672e26)
    assert spec.r_low == pytest.approx(3.0)
    assert spec.r_high == pytest.approx(3.0)
    assert spec.sigma_cut == pytest.approx(1.0)
    assert spec.spin == pytest.approx(0.9375)
    assert spec.transfer == "unpolarized"
    assert spec.scalar_flux_anchor_jy == pytest.approx(0.50)
    assert spec.fov_m() == pytest.approx(spec.dx_rg, rel=0.01)
    assert "k_φ = 0" in spec.image_coordinate_convention()
    assert "North" in spec.image_coordinate_convention()
    assert "East" in spec.image_coordinate_convention()
    assert values["m_unit_g"] == pytest.approx(1.672e26)
    assert spec.geometry().a == pytest.approx(0.9375)

    source = grmhd_source_record(
        r_high=spec.r_high,
        r_low=spec.r_low,
        sigma_cut=spec.sigma_cut,
        filename=spec.dump_filename,
        doi="10.7910/DVN/XZECPF",
    )
    manifest = volumetric_synchrotron_manifest(
        mass_msun=spec.mass_msun,
        distance_pc=spec.distance_pc,
        freq_hz=spec.freq_hz,
        grmhd_source=source,
    )
    assert manifest["schema_version"] == 1
    assert manifest["capabilities"] == ["geodesic", "volumetric_synchrotron"]
    assert manifest["fields"]["specific_intensity_cgs"] == {
        "units": "erg s^-1 cm^-2 Hz^-1 sr^-1",
        "color_space": None,
    }
    assert manifest["fields"]["optical_depth"] == {
        "units": "dimensionless",
        "color_space": None,
    }
    scale = manifest["physical_scale"]
    assert scale["M_solar"] == pytest.approx(6.2e9)
    assert scale["distance_pc"] == pytest.approx(16.9e6)
    assert scale["freq_hz"] == pytest.approx(230.0e9)
    assert scale["grmhd_source"]["R_high"] == pytest.approx(3.0)
    assert scale["grmhd_source"]["R_low"] == pytest.approx(3.0)
    assert scale["grmhd_source"]["sigma_cut"] == pytest.approx(1.0)
    leaked = CONFIG_JSON_KEYS.intersection(manifest)
    assert not leaked
    leaked_scale = CONFIG_JSON_KEYS.intersection(scale)
    assert not leaked_scale
    payload = json.loads(manifest_json(manifest))
    assert payload["schema_version"] == 1
    arrays = volumetric_field_arrays(np.zeros((2, 2)), np.zeros((2, 2)))
    assert set(arrays) == {"specific_intensity_cgs", "optical_depth"}

    size_param = inspect.signature(render_grmhd_230ghz).parameters["size"]
    assert size_param.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        render_grmhd_230ghz("missing.h5")
    with pytest.raises(ValueError, match="positive integer"):
        render_grmhd_230ghz("missing.h5", size=0)
