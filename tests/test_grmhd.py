"""Offline GRMHD dump ingestion, coordinate maps and FluidState adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from simularity.ks.camera import pinhole_view
from simularity.ks.geometry import Geometry, metric
from simularity.transfer.camera import far_field_observer
from simularity.transfer.grmhd.coords import (
    COORD_FMKS,
    COORD_MKS,
    CoordinateMap,
    cartesian_to_native,
    ks_to_native,
    native_dtheta_dx1,
    native_dtheta_dx2,
    native_to_cartesian,
    native_to_ks,
)
from simularity.transfer.grmhd.hdf5 import read_dump
from simularity.transfer.grmhd.interp import cell_centers, interpolate_primitives
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.grmhd.plasma import (
    CodeUnits,
    electron_theta,
    plasma_beta,
    temperature_ratio,
)
from simularity.transfer.grmhd import provenance
from simularity.transfer.integrator import integrate_ray, launch_state
from simularity.transfer.synchrotron import magnetic_field_gauss
from simularity.transfer.units import M_PROTON_G, NU_230GHZ_HZ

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


def _fmks_map(**kwargs) -> CoordinateMap:
    params = dict(
        system=COORD_FMKS,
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


def _linear_primitives(coords: CoordinateMap) -> np.ndarray:
    startx, dx = _grid_bounds(coords)
    c1 = cell_centers(startx[0], dx[0], N1)
    c2 = cell_centers(startx[1], dx[1], N2)
    c3 = cell_centers(startx[2], dx[2], N3)
    prims = np.zeros((N1, N2, N3, 8), dtype=float)
    for i, x1 in enumerate(c1):
        for j, x2 in enumerate(c2):
            for k, x3 in enumerate(c3):
                prims[i, j, k, 0] = 1.0 + 0.1 * x1 + 0.2 * x2
                prims[i, j, k, 1] = 0.05 + 0.01 * x1
                prims[i, j, k, 2] = 0.02 * x1
                prims[i, j, k, 3] = 0.03 * (x2 - 0.5)
                prims[i, j, k, 4] = 0.01 * math.cos(x3)
                prims[i, j, k, 5] = 0.04
                prims[i, j, k, 6] = 0.02 * (x2 - 0.5)
                prims[i, j, k, 7] = 0.01 * math.sin(x3)
    return prims


@pytest.fixture
def mks_dump(tmp_path):
    coords = _mks_map()
    path = _write_dump(tmp_path / "mks.h5", coords, _constant_primitives())
    return read_dump(path)


def test_mks_and_fmks_round_trip_below_1e12():
    samples = [
        (0.4, 0.15, 0.2),
        (1.1, 0.5, 1.7),
        (2.0, 0.85, 5.9),
        (0.7, 0.02, 0.0),
        (1.4, 0.98, 3.1),
    ]
    for coords in (_mks_map(), _fmks_map(), _mks_map(r0=-0.5)):
        geometry = Geometry(1.0, coords.a)
        for x1, x2, x3 in samples:
            r, theta, phi = native_to_ks(coords, x1, x2, x3)
            back = ks_to_native(coords, r, theta, phi)
            assert max(abs(a - b) for a, b in zip(back, (x1, x2, x3))) < 1.0e-12
            x, y, z = native_to_cartesian(coords, geometry, x1, x2, x3)
            native = cartesian_to_native(coords, geometry, x, y, z)
            err = max(abs(a - b) for a, b in zip(native, (x1, x2, x3)))
            # φ is periodic; compare the wrapped difference.
            dphi = abs((native[2] - x3 + math.pi) % (2.0 * math.pi) - math.pi)
            err = max(abs(native[0] - x1), abs(native[1] - x2), dphi)
            assert err < 1.0e-12


def test_fmks_theta_derivatives_match_finite_difference():
    coords = _fmks_map()
    x1, x2 = 0.8, 0.37
    eps = 1.0e-6
    d1 = (
        native_to_ks(coords, x1 + eps, x2, 0.0)[1]
        - native_to_ks(coords, x1 - eps, x2, 0.0)[1]
    ) / (2.0 * eps)
    d2 = (
        native_to_ks(coords, x1, x2 + eps, 0.0)[1]
        - native_to_ks(coords, x1, x2 - eps, 0.0)[1]
    ) / (2.0 * eps)
    assert abs(d1 - native_dtheta_dx1(coords, x1, x2)) < 1.0e-8
    assert abs(d2 - native_dtheta_dx2(coords, x1, x2)) < 1.0e-8


def test_reader_parses_named_primitives_and_metadata(mks_dump):
    assert mks_dump.n1 == N1
    assert mks_dump.coords.system == COORD_MKS
    assert mks_dump.coords.a == pytest.approx(SPIN)
    assert mks_dump.coords.hslope == pytest.approx(HSLOPE)
    assert mks_dump.r_in == pytest.approx(R_IN)
    assert mks_dump.r_out == pytest.approx(R_OUT)
    assert mks_dump.primitives.shape == (N1, N2, N3, 8)
    assert mks_dump.primitives[0, 0, 0, 0] == pytest.approx(1.0)


def test_reader_accepts_packed_prims(tmp_path):
    coords = _mks_map()
    prims = _constant_primitives(rho=0.7)
    path = tmp_path / "prims.h5"
    startx, dx = _grid_bounds(coords)
    with h5py.File(path, "w") as handle:
        header = handle.create_group("header")
        header["n1"] = N1
        header["n2"] = N2
        header["n3"] = N3
        header["gam"] = GAMMA
        header["metric"] = np.bytes_("MKS")
        geom = header.create_group("geom")
        geom["startx1"], geom["startx2"], geom["startx3"] = startx
        geom["dx1"], geom["dx2"], geom["dx3"] = dx
        group = geom.create_group("mks")
        group["a"] = SPIN
        group["hslope"] = HSLOPE
        group["Rin"] = R_IN
        group["Rout"] = R_OUT
        handle["prims"] = prims
    dump = read_dump(path)
    assert dump.primitives[1, 2, 3, 0] == pytest.approx(0.7)


def test_cell_center_interpolation_recovers_stored_primitives(tmp_path):
    coords = _mks_map()
    prims = _linear_primitives(coords)
    path = _write_dump(tmp_path / "linear.h5", coords, prims)
    dump = read_dump(path)
    startx, dx = dump.startx, dump.dx
    c1 = cell_centers(startx[0], dx[0], N1)
    c2 = cell_centers(startx[1], dx[1], N2)
    c3 = cell_centers(startx[2], dx[2], N3)
    for i in (0, 3, 7):
        for j in (0, 4, 7):
            for k in (0, 5, 7):
                sample = interpolate_primitives(
                    dump.primitives, startx, dx, c1[i], c2[j], c3[k]
                )
                np.testing.assert_allclose(sample, prims[i, j, k], atol=1.0e-14)


def test_analytic_trilinear_field_including_phi_seam_and_poles(tmp_path):
    coords = _mks_map()
    prims = _linear_primitives(coords)
    dump = read_dump(_write_dump(tmp_path / "analytic.h5", coords, prims))
    startx, dx = dump.startx, dump.dx
    # Interior point: linear native fields are exact under trilinear interpolation.
    x1 = startx[0] + 3.25 * dx[0]
    x2 = startx[1] + 2.40 * dx[1]
    x3 = startx[2] + 1.10 * dx[2]
    sample = interpolate_primitives(dump.primitives, startx, dx, x1, x2, x3)
    assert sample[0] == pytest.approx(1.0 + 0.1 * x1 + 0.2 * x2, abs=1.0e-12)
    assert sample[3] == pytest.approx(0.03 * (x2 - 0.5), abs=1.0e-12)

    # Periodic φ seam: interpolate across x3 = 0 / 2π.
    seam = interpolate_primitives(
        dump.primitives, startx, dx, x1, x2, startx[2] + 0.1 * dx[2]
    )
    wrapped = interpolate_primitives(
        dump.primitives, startx, dx, x1, x2, startx[2] + 0.1 * dx[2] + 2.0 * math.pi
    )
    np.testing.assert_allclose(seam, wrapped, atol=1.0e-14)

    # Polar reflection: U2 and B2 are odd, scalars even.
    north = interpolate_primitives(dump.primitives, startx, dx, x1, 0.02, x3)
    north_ghost = interpolate_primitives(dump.primitives, startx, dx, x1, -0.02, x3)
    assert north[0] == pytest.approx(north_ghost[0], abs=1.0e-12)
    assert north[3] == pytest.approx(-north_ghost[3], abs=1.0e-12)
    assert north[6] == pytest.approx(-north_ghost[6], abs=1.0e-12)
    south = interpolate_primitives(dump.primitives, startx, dx, x1, 0.98, x3)
    south_ghost = interpolate_primitives(dump.primitives, startx, dx, x1, 1.02, x3)
    assert south[0] == pytest.approx(south_ghost[0], abs=1.0e-12)
    assert south[3] == pytest.approx(-south_ghost[3], abs=1.0e-12)


def test_four_velocity_and_magnetic_orthogonality_at_interpolated_points(mks_dump):
    geometry = Geometry(1.0, SPIN)
    plasma = GrmhdPlasma(mks_dump, geometry, mass_msun=6.5e9, m_unit_g=1.0e24, sigma_cut=10.0)
    samples = [
        (4.0, 0.3, 0.2),
        (6.5, -1.1, 1.4),
        (8.0, 2.0, -0.5),
        (3.2, 0.0, 2.5),
    ]
    for x, y, z in samples:
        fluid = plasma.fluid_state(x, y, z)
        if fluid.n_e == 0.0 and np.allclose(fluid.b_up, 0.0) and np.allclose(
            fluid.u_up, [1.0, 0.0, 0.0, 0.0]
        ):
            continue
        gcov = metric(geometry, x, y, z)
        u_norm = float(fluid.u_up @ gcov @ fluid.u_up)
        ub = float(fluid.u_up @ gcov @ fluid.b_up)
        assert u_norm == pytest.approx(-1.0, abs=1.0e-12)
        assert ub == pytest.approx(0.0, abs=1.0e-12)


def test_fluid_state_matches_across_geometric_mass(mks_dump):
    plasma_unit = GrmhdPlasma(
        mks_dump, Geometry(1.0, SPIN), mass_msun=6.5e9, m_unit_g=1.0e24, sigma_cut=10.0
    )
    mass = 10.0
    plasma_scaled = GrmhdPlasma(
        mks_dump,
        Geometry(mass, mass * SPIN),
        mass_msun=6.5e9,
        m_unit_g=1.0e24,
        sigma_cut=10.0,
    )
    samples = [
        (4.0, 0.3, 0.2),
        (6.5, -1.1, 1.4),
        (5.0, 0.0, 0.0),
    ]
    for x, y, z in samples:
        unit = plasma_unit.fluid_state(x, y, z)
        scaled = plasma_scaled.fluid_state(mass * x, mass * y, mass * z)
        assert unit.n_e > 0.0
        assert scaled.n_e == pytest.approx(unit.n_e)
        assert scaled.theta_e == pytest.approx(unit.theta_e)
        np.testing.assert_allclose(scaled.u_up, unit.u_up, atol=1.0e-12)
        g_unit = metric(plasma_unit.geometry, x, y, z)
        g_scaled = metric(plasma_scaled.geometry, mass * x, mass * y, mass * z)
        assert float(scaled.u_up @ g_scaled @ scaled.u_up) == pytest.approx(-1.0, abs=1.0e-12)
        assert float(scaled.u_up @ g_scaled @ scaled.b_up) == pytest.approx(0.0, abs=1.0e-12)
        b_unit = magnetic_field_gauss(plasma_unit.geometry, x, y, z, unit.b_up)
        b_scaled = magnetic_field_gauss(
            plasma_scaled.geometry, mass * x, mass * y, mass * z, scaled.b_up
        )
        assert b_scaled == pytest.approx(b_unit, rel=1.0e-12, abs=1.0e-12)
        assert float(unit.u_up @ g_unit @ unit.u_up) == pytest.approx(-1.0, abs=1.0e-12)


def test_sigma_cut_masks_funnel_and_temperature_ratios(tmp_path):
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
    quiet_plasma = GrmhdPlasma(quiet, geometry, m_unit_g=1.0e24, sigma_cut=1.0)
    loud_plasma = GrmhdPlasma(loud, geometry, m_unit_g=1.0e24, sigma_cut=1.0)
    quiet_fluid = quiet_plasma.fluid_state(*point)
    loud_fluid = loud_plasma.fluid_state(*point)
    assert quiet_fluid.n_e > 0.0
    assert loud_fluid.n_e == 0.0
    assert loud_fluid.theta_e == 0.0
    np.testing.assert_array_equal(loud_fluid.b_up, np.zeros(4))

    low = GrmhdPlasma(quiet, geometry, m_unit_g=1.0e24, r_high=1.0, r_low=1.0, sigma_cut=10.0)
    high = GrmhdPlasma(quiet, geometry, m_unit_g=1.0e24, r_high=40.0, r_low=1.0, sigma_cut=10.0)
    theta_low = low.fluid_state(*point).theta_e
    theta_high = high.fluid_state(*point).theta_e
    assert theta_low > theta_high > 0.0

    units = CodeUnits(6.5e9, 1.0e24)
    rho = 1.0
    expected_ne = rho * units.rho_unit / M_PROTON_G
    assert quiet_fluid.n_e == pytest.approx(expected_ne)
    assert units.r_g_cm == pytest.approx(units.l_unit_cm)
    beta = plasma_beta(0.1, 1.0e-4, GAMMA)
    assert temperature_ratio(beta, 10.0, 1.0) > 1.0
    assert electron_theta(0.1, 1.0, 10.0, GAMMA) > 0.0


def test_integrator_accepts_grmhd_medium(mks_dump):
    geometry = Geometry(1.0, SPIN)
    plasma = GrmhdPlasma(
        mks_dump, geometry, mass_msun=6.5e9, m_unit_g=1.0e22, sigma_cut=10.0
    )
    medium = GrmhdMedium(plasma)
    observer = far_field_observer(geometry, 100.0, 60.0)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))
    ray = integrate_ray(
        geometry,
        state0,
        observer.u,
        medium,
        r_g_cm=plasma.units.r_g_cm,
        nu_obs_hz=NU_230GHZ_HZ,
        r_obs=100.0,
        r_stop=geometry.outer_horizon() + 1.0e-4,
        r_escape=100.0,
        lam_max=800.0,
        r_emit=R_OUT,
        backend="cpp",
    )
    assert math.isfinite(ray.intensity_nu)
    assert math.isfinite(ray.optical_depth)
    assert ray.n_steps > 0
    fluid = medium.fluid_state(5.0, 0.2, 0.1)
    coeffs = medium.coefficients(fluid, np.array([-1.0, 0.0, 0.0, 1.0]), NU_230GHZ_HZ)
    assert math.isfinite(coeffs.j_nu)
    assert coeffs.alpha_nu >= 0.0


def test_provenance_record_is_pinned_and_offline():
    meta = provenance.metadata()
    assert provenance.DOI == "10.7910/DVN/XZECPF"
    assert provenance.FILENAME.endswith(".h5")
    assert provenance.FILESIZE == 302010648
    assert provenance.MD5 == "dc8cf9b45136cd9b28bdb8ed197cfd69"
    assert len(provenance.MD5) == 32
    assert provenance.LICENSE == "CC0 1.0"
    assert provenance.DOWNLOAD_URL.startswith("https://dataverse.harvard.edu/")
    assert meta["md5"] == provenance.MD5
    assert meta["sha256"] == provenance.SHA256 == "c2d1dfdc8c92320ec77d22953f55c2b5d71b685496f5199c73a1280f20a0d537"
    assert meta["time_gm_c3"] == 4501.677840911209
    assert meta["nominal_time_gm_c3"] == 4500.0
    json.dumps(meta)


def test_sha256_helper_matches_hashlib(tmp_path):
    payload = b"simularity grmhd provenance test vector"
    path = tmp_path / "vector.bin"
    path.write_bytes(payload)
    import hashlib

    assert provenance.sha256_file(path) == hashlib.sha256(payload).hexdigest()
    assert provenance.md5_file(path) == hashlib.md5(payload).hexdigest()
    assert provenance.verify_sample(path) is False


def test_pinned_sha256_cannot_be_overridden(tmp_path, monkeypatch):
    import hashlib
    path = tmp_path / "sample.bin"
    path.write_bytes(b"exact archive fixture")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(provenance, "FILESIZE", path.stat().st_size)
    monkeypatch.setattr(provenance, "MD5", provenance.md5_file(path))
    monkeypatch.setattr(provenance, "SHA256", digest)
    assert provenance.verify_sample(path)
    assert provenance.verify_sample(path, sha256=digest)
    assert not provenance.verify_sample(path, sha256="")
    assert not provenance.verify_sample(path, sha256="0" * 64)
    monkeypatch.setattr(provenance, "SHA256", "0" * 64)
    assert not provenance.verify_sample(path, sha256=digest)
    assert not provenance.verify_sample(path)
