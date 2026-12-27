"""Independent Eq. 11 and variable-R heating controls for both backends."""
import pytest

h5py = pytest.importorskip("h5py")

from tests.test_grmhd_transfer import _constant_primitives, _mks_map, _write_dump
from simularity.ks.geometry import Geometry
from simularity.transfer.backend import native_medium
from simularity.transfer.grmhd.benchmark import sample_dump_mks_benchmark
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.grmhd.plasma import cartesian_four_vectors
from simularity.transfer.units import M_PROTON_G, M_ELECTRON_G


@pytest.mark.parametrize("bulk_gamma", [4./3., 13./9., 5./3.])
@pytest.mark.parametrize("backend", ["python", "native"])
def test_benchmark_species_equation_11(tmp_path, bulk_gamma, backend):
    path = _write_dump(tmp_path / "species.h5", _mks_map(),
                       _constant_primitives(b=(.01, 0., .01)))
    with h5py.File(path, "r+") as handle:
        handle["header/gam"][()] = bulk_gamma
    spec = sample_dump_mks_benchmark()
    assert spec.as_dict()["gamma_proton"] == 5./3.
    assert spec.as_dict()["gamma_electron"] == 4./3.
    plasma = GrmhdPlasma.from_file(path, **spec.plasma_kwargs())
    expected = (2./15.) * M_PROTON_G / M_ELECTRON_G * 0.1
    assert plasma.fluid_state(6., 0., 0.).theta_e == pytest.approx(expected)
    if backend == "native":
        pytest.importorskip("simularity.ks._native")
        assert native_medium(GrmhdMedium(plasma)).fluid_state(6., 0., 0.)["theta_e"] == pytest.approx(expected)


@pytest.mark.parametrize("backend", ["python", "native"])
def test_variable_ratio_with_independent_species(tmp_path, backend):
    path = _write_dump(tmp_path / "species.h5", _mks_map(), _constant_primitives())
    plasma = GrmhdPlasma.from_file(path, r_high=10., r_low=1., sigma_cut=10.,
                                 gamma_proton=1.5, gamma_electron=1.25)
    point = (6., 0., 0.)
    coords = plasma.native_coordinates(*point)
    primitives = plasma.interpolated_primitives(*point)
    _, _, b2 = cartesian_four_vectors(plasma.dump.coords, plasma.geometry, *coords, primitives)
    rho, uu = primitives[:2]
    beta = 2.0 * (plasma.dump.gamma - 1.0) * uu / b2
    ratio = (10.0 * beta**2 + 1.0) / (1.0 + beta**2)
    expected = (uu / rho) * (M_PROTON_G / M_ELECTRON_G) / (ratio / .5 + 1.0 / .25)
    assert plasma.fluid_state(*point).theta_e == pytest.approx(expected)
    if backend == "native":
        pytest.importorskip("simularity.ks._native")
        assert native_medium(GrmhdMedium(plasma)).fluid_state(*point)["theta_e"] == pytest.approx(expected)


def test_mad_metadata_separates_bulk_and_species(tmp_path):
    from simularity.transfer.grmhd.mad import MadJetSheathPlasma

    path = _write_dump(tmp_path / "mad.h5", _mks_map(), _constant_primitives())
    plasma = MadJetSheathPlasma.from_file(path, gamma_proton=1.5, gamma_electron=1.25)
    record = plasma.sheath_metadata()
    assert record["gamma_bulk"] == plasma.dump.gamma
    assert record["gamma_proton"] == 1.5
    assert record["gamma_electron"] == 1.25
