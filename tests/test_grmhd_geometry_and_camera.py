"""Controls for uncharged GRMHD dump geometry and the benchmark camera."""
from dataclasses import replace
import math

import numpy as np
import pytest

from simularity.ks.camera import pinhole_view
from simularity.ks.geometry import Geometry, metric
from simularity.transfer.camera import far_field_observer
from simularity.transfer.grmhd.benchmark import sample_dump_mks_benchmark
from simularity.transfer.grmhd.medium import GrmhdPlasma
from simularity.transfer.grmhd.plasma import native_four_vectors


@pytest.fixture
def dump_path(tmp_path):
    pytest.importorskip("h5py")
    from tests.test_grmhd_transfer import _constant_primitives, _mks_map, _write_dump

    return _write_dump(
        tmp_path / "sample.h5", _mks_map(), _constant_primitives(b=(.01, 0., .01))
    )


@pytest.mark.parametrize("charge", [-.3, .3, 1.e-12])
def test_reject_charged_geometry_python(dump_path, charge):
    with pytest.raises(ValueError, match="uncharged"):
        GrmhdPlasma.from_file(dump_path, geometry=Geometry(1., .94, charge))


def _native_constructor(plasma, charge):
    native = pytest.importorskip("simularity.ks._native")
    dump = plasma.dump
    coords = dump.coords
    return native.GrmhdMedium(
        dump.primitives, coords.system, coords.a, coords.hslope,
        coords.r0, coords.startx1, coords.poly_xt, coords.poly_alpha,
        coords.mks_smooth, coords.mass, dump.n1, dump.n2, dump.n3,
        *dump.startx, *dump.dx, dump.r_in, dump.r_out, dump.gamma,
        native.Geometry(plasma.geometry.M, plasma.geometry.a, charge),
        plasma.mass_msun, plasma.m_unit_g, plasma.r_high, plasma.r_low,
        plasma.sigma_cut, plasma.gamma_electron, gamma_proton=plasma.gamma_proton,
    )


@pytest.mark.parametrize("charge", [-.3, .3, 1.e-12])
def test_reject_charged_geometry_native(dump_path, charge):
    plasma = GrmhdPlasma.from_file(dump_path)
    with pytest.raises(ValueError, match="uncharged"):
        _native_constructor(plasma, charge)


@pytest.mark.parametrize("mass", [1., 2.])
def test_uncharged_magnetic_invariant(dump_path, mass):
    plasma = GrmhdPlasma.from_file(
        dump_path, geometry=Geometry(mass, .94 * mass)
    )
    point = (2. * mass, 0., 0.)
    native_coords = plasma.native_coordinates(*point)
    expected = native_four_vectors(
        plasma.dump.coords, *native_coords, plasma.interpolated_primitives(*point)
    )[2]
    state = plasma.fluid_state(*point)
    cpp = _native_constructor(plasma, 0.).fluid_state(*point)
    g = metric(plasma.geometry, *point)
    assert state.n_e > 0. and cpp["n_e"] > 0.
    for b_up in (state.b_up, np.asarray(cpp["b_up"])):
        assert b_up @ g @ b_up / plasma.units.b_unit**2 == pytest.approx(expected, rel=2.e-10)


@pytest.mark.parametrize("radius", [100., 1.e4])
def test_benchmark_static_camera_convention(radius):
    spec = replace(sample_dump_mks_benchmark(), rcam_m=radius)
    geometry = spec.geometry(spin=spec.dump_spin)
    theta = math.radians(spec.thetacam_deg)
    sigma = radius**2 + geometry.a**2 * math.cos(theta)**2
    # For a static BL observer the radial tetrad has zero covariant
    # azimuthal component, so Lz = u_phi = g_tphi/sqrt(-g_tt).
    expected = (-2 * geometry.M * geometry.a * radius * math.sin(theta)**2 / sigma
                / math.sqrt(1. - 2. * geometry.M * radius / sigma))
    observer = spec.camera_observer(geometry)
    lz = observer.launch(pinhole_view(0., 0.)).Lz
    zamo = far_field_observer(geometry, radius, spec.thetacam_deg, model="zamo")
    assert lz == pytest.approx(expected, abs=1.e-12)
    assert abs(zamo.launch(pinhole_view(0., 0.)).Lz) < 1.e-12
    convention = spec.as_dict()["image_coordinate_convention"]
    assert "static" in convention and "approximation" in convention
    assert "reference" in convention and "k_φ = 0" in convention
    assert f"{lz / geometry.M:.9e}" in convention
