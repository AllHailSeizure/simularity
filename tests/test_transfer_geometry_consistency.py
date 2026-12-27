"""Metric consistency at transfer boundaries, independently of backend dispatch."""

import numpy as np
import pytest

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.backend import native_available, native_camera, native_medium
from simularity.transfer.camera import far_field_observer, render_medium_image
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.gold2020 import gold_medium
from simularity.transfer.integrator import integrate_ray, launch_state
from simularity.transfer.jet import ParabolicJetMedium, ParabolicJetPlasma
from simularity.transfer.riaf import RiafMedium, RiafPlasma, riaf_medium
from simularity.transfer.synchrotron import ThermalSynchrotronEmission


BACKENDS = [
    "python",
    pytest.param("cpp", marks=pytest.mark.skipif(
        not native_available(), reason="native extension required")),
]
IMAGE = dict(size=1, fov_m=20., r_g_cm=1.e15, distance_cm=1.e25, nu_obs_hz=230.e9,
             workers=1)
RAY = dict(r_g_cm=1.e15, nu_obs_hz=230.e9, r_obs=100., r_stop=2.0001, lam_max=.1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("geo", [Geometry(.5), Geometry(1., .9), Geometry(1., 0., .3)])
def test_explicit_ray_geometry_mismatch(backend, geo):
    observer = far_field_observer(Geometry(1.), 100., 90.)
    state = launch_state(observer, observer.pointing())
    with pytest.raises(ValueError, match="observer and propagation geometry"):
        integrate_ray(geo, state, observer.u, gold_medium(2),
                      observer=observer, backend=backend, **RAY)


@pytest.mark.parametrize("backend", BACKENDS)
def test_camera_and_plasma_geometry_mismatch(backend):
    geo = Geometry(1.)
    observer = far_field_observer(geo, 100., 90.)
    medium = riaf_medium(geometry=Geometry(1., .9))
    sample = medium.fluid_state(2.1, 0., 0.)
    # The actual corrected RIAF flow is normalized in its own geometry,
    # not in the metric used by this incompatible camera.
    assert sample.u_up @ metric(geo, 2.1, 0., 0.) @ sample.u_up != pytest.approx(-1.)
    with pytest.raises(ValueError, match="geometry must match"):
        render_medium_image(observer, medium, backend=backend, **IMAGE)
    with pytest.raises(ValueError, match="geometry must match"):
        integrate_ray(geo, launch_state(observer, observer.pointing()), observer.u,
                      medium, backend=backend, observer=observer, **RAY)


@pytest.mark.parametrize("backend", BACKENDS)
def test_emission_geometry_mismatch(backend):
    geo = Geometry(1.)
    observer = far_field_observer(geo, 100., 90.)
    medium = RiafMedium(RiafPlasma(geo), ThermalSynchrotronEmission(Geometry(1., .9)))
    with pytest.raises(ValueError, match="geometry must match"):
        render_medium_image(observer, medium, backend=backend, **IMAGE)


@pytest.mark.parametrize("backend", BACKENDS)
def test_equal_geometry_and_geometry_free_medium_allowed(backend):
    class Vacuum:
        def fluid_state(self, x, y, z):
            return FluidState(x, y, z, np.array([1., 0., 0., 0.]))

        def coefficients(self, fluid, k_cov, nu_hz):
            return TransferCoefficients(0., 0.)

    observer = far_field_observer(Geometry(1.), 100., 90.)
    geo = Geometry(1.)
    assert observer.geometry is not geo
    state = launch_state(observer, observer.pointing())
    result = integrate_ray(geo, state, observer.u, Vacuum(),
                           observer=observer, backend=backend, **RAY)
    assert result.stop == "affine_limit"
    assert result.intensity_nu == 0.
    result = integrate_ray(geo, state, observer.u, gold_medium(2),
                           observer=observer, backend=backend, **RAY)
    assert result.stop == "affine_limit"


@pytest.mark.skipif(not native_available(), reason="native extension required")
@pytest.mark.parametrize("name", ["gold", "riaf", "jet", "grmhd"])
def test_native_direct_entry_points_reject_builtin_geometry(name, tmp_path):
    from simularity.ks.backend import native_module

    if name == "gold":
        medium = gold_medium(1)
    elif name == "riaf":
        medium = riaf_medium(geometry=Geometry(1., .9))
    elif name == "jet":
        medium = ParabolicJetMedium(ParabolicJetPlasma(Geometry(1., .9)))
    else:
        from tests.test_grmhd_transfer import _write_dump, _mks_map, _constant_primitives
        from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma

        path = _write_dump(tmp_path / "metric_sample.h5", _mks_map(), _constant_primitives())
        medium = GrmhdMedium(GrmhdPlasma.from_file(path, geometry=Geometry(1., .94)))
    observer = far_field_observer(Geometry(1.), 100., 90.)
    native = native_module()
    state = launch_state(observer, observer.pointing())
    obs = native_camera(observer)
    med = native_medium(medium)
    with pytest.raises(ValueError, match="geometry must match"):
        native.integrate_transfer_ray(obs, state, med, **RAY)
    with pytest.raises(ValueError, match="geometry must match"):
        native.render_transfer_batch(obs, np.empty(0), np.empty(0), med,
                                     r_g_cm=1.e15, nu_obs_hz=230.e9,
                                     tau_cut=25., rtol=1e-8, atol=1e-10,
                                     workers=1, r_stop=2.0001)
