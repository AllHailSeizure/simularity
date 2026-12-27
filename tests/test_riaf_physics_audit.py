"""Independent controls for RIAF angular/radial mixing and field conventions."""
import math

import numpy as np
import pytest

from simularity.ks.backend import native_module
from simularity.ks.geometry import Geometry, metric
from simularity.transfer.riaf import RiafPlasma
from simularity.transfer.synchrotron import pitch_angle_sine
from simularity.transfer.units import C_CM_S, M_ELECTRON_G


def _fluid(backend, mass, xyz, **options):
    if backend == "python":
        return vars(RiafPlasma(Geometry(mass, 0), **options).fluid_state(*xyz))
    native = native_module()
    if native is None:
        pytest.skip("native extension unavailable")
    plasma = native.RiafPlasma(native.Geometry(mass, 0, 0))
    for name, value in options.items():
        setattr(plasma, name, value)
    plasma.validate()
    return plasma.fluid_state(*xyz)


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("r", [10., 4., 2.001])
@pytest.mark.parametrize("radial_weight", [0., .3, 1.])
def test_riaf_independent_velocity_weights(backend, r, radial_weight):
    # Schwarzschild circular and ISCO plunge branches have closed-form
    # E=sqrt(8/9), L=sqrt(12) at r=6, in geometric mass units.
    lapse = 1 - 2/r
    E, L = math.sqrt(8/9), math.sqrt(12)
    ur_k = 0. if r >= 6 else -math.sqrt(E**2 - lapse*(1+L**2/r**2))
    omega_k = r**-1.5 if r >= 6 else lapse * L/(E*r**2)
    expected_ur = ur_k + radial_weight*(-math.sqrt(2/r)-ur_k)
    for k in [0., .5, .85, 1.]:
        u = np.array(_fluid(backend, 1., (r,0.,0.), kappa_k=k,
                            kappa_ff=radial_weight)["u_up"])
        # At +x, KS radial component = u^r; transform time back to BL.
        ut = u[0] - 2/(r-2)*u[1]
        assert u[1] == pytest.approx(expected_ur, abs=2e-9)
        assert u[2]/r/ut == pytest.approx(k*omega_k, abs=2e-10, rel=1e-8)
        if r < 6 and k == 1. and radial_weight == 0.:
            assert lapse*ut == pytest.approx(E, rel=2e-9)
            assert r*u[2] == pytest.approx(L, rel=2e-9)


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("ratio", [0., 1., 3., 10.])
def test_riaf_beta_total_species_pressure(backend, ratio):
    geometry = Geometry(1.,0.)
    xyz = (6.,0.,0.)
    f = _fluid(backend, 1., xyz, b_norm="beta", plasma_beta=2.,
               ion_temperature_ratio=ratio)
    pe = f["n_e"] * f["theta_e"] * M_ELECTRON_G * C_CM_S**2
    b = np.array(f["b_up"])
    assert b @ metric(geometry,*xyz) @ b == pytest.approx(8*math.pi*(1+ratio)*pe/2, rel=1e-10)


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("b_geometry", ["toroidal","vertical","helical"])
@pytest.mark.parametrize("point", [(6.,0.,0.), (0.,0.,6.), (4.,2.,3.)])
def test_riaf_field_direction_mass_scaling(backend, b_geometry, point):
    reference = None
    for mass in [1., .1, 2.]:
        xyz = tuple(mass*x for x in point)
        f = _fluid(backend, mass, xyz, b_geometry=b_geometry, helical_pitch=.5)
        b, u = np.array(f["b_up"]), np.array(f["u_up"])
        geom = Geometry(mass,0.)
        # Inward radial null covector in Schwarzschild KS coordinates is
        # proportional to (-1,-rhat), identical at corresponding events.
        k_cov = np.r_[-1., -np.array(point)/np.linalg.norm(point)]
        sine = pitch_angle_sine(geom,*xyz,k_cov,u,b)
        if reference is None:
            reference = (b,sine)
        else:
            np.testing.assert_allclose(b,reference[0],rtol=1e-10,atol=1e-10)
            # Near exactly parallel rays, sqrt(1-cos²) amplifies roundoff.
            assert sine == pytest.approx(reference[1], abs=5e-8)
