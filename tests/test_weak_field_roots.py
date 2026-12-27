"""Weak-field source-image roots and finite-pixel flux controls."""
import math

import numpy as np
import pytest

from simularity.sky.milkyway import SkyMap
from simularity.sky.project import point_source_magnification
from simularity.sky.render import render_physical_sky


def _render(size, star, *, mass=1., theta_o=math.pi/2, phi_o=0., backend='python'):
    return render_physical_sky(size,.6,SkyMap(np.zeros((2,4,3))),[star],[1.],
        lens='weak-field',mass=mass,distance=400.,theta_o=theta_o,phi_o=phi_o,
        backend=backend,workers=1)


@pytest.mark.parametrize('size',[32,65])
@pytest.mark.parametrize('backend',['python','cpp'])
def test_weak_field_two_roots_and_solid_angle_jacobian(size,backend):
    # Observer at +X, inward optical axis -X; camera transverse +x is +Y.
    beta=.1
    star=[-math.cos(beta), .8*math.sin(beta), .6*math.sin(beta)]
    result=_render(size,star,backend=backend)
    flux=result['star_intensity']*result['observed_omega']
    expected=np.zeros_like(flux)
    theta_e=.1
    for theta in np.roots([1.,-beta,-theta_e**2]):
        # Compute root pixel from its signed angular position, not the
        # rendered source-map corner directions. Analytic spherical
        # Jacobian from dOmega_obs/dOmega_src of the angular lens map.
        tanx=.8*math.tan(theta); tany=.6*math.tan(theta)
        half=math.tan(.3); dx=2*half/size
        row=math.floor((tany+half)/dx); col=math.floor((tanx+half)/dx)
        jac=abs(math.sin(theta)/math.sin(beta)/(1+theta_e**2/theta**2))
        expected[row,col]+=jac
    assert np.count_nonzero(flux)==2
    np.testing.assert_allclose(flux,expected,atol=1e-13,rtol=1e-12)
    assert flux.sum()==pytest.approx(point_source_magnification(1.),rel=.005)


@pytest.mark.parametrize('size',[32,65])
def test_exact_aligned_source_fails_explicitly(size):
    # Point source on the caustic has divergent magnification: a finite
    # source profile is necessary to predict a finite rendered ring flux.
    with pytest.raises(ValueError,match='aligned Einstein-ring'):
        _render(size,[-1.,0.,0.])
    # Zero point mass is exactly unlensed and retains finite unit flux.
    assert _render(size,[-1.,0.,0.],mass=0.)['integrated_star_flux']==pytest.approx(1.,rel=1e-12)


def test_close_secondary_is_not_discarded_by_central_pixel_mask():
    from simularity.sky.project import observed_omega_grid, project_weak_field_stars
    size=17; fov=.6; beta=.20; mass=.01; distance=400.
    omega=observed_omega_grid(size,fov,backend='python')
    star=[math.cos(beta),0.,math.sin(beta)]
    intensity=project_weak_field_stars([star],[1.],omega,fov,mass,distance)
    flux=intensity*omega
    # Secondary root is much closer to the axis than half a pixel.
    assert flux[size//2,size//2]>0.
    assert np.count_nonzero(flux)==2
    root_minus=-(4*mass/distance)/((beta+math.hypot(beta,2*math.sqrt(4*mass/distance)))/2)
    expected=abs(math.sin(root_minus)/math.sin(beta)/(1+4*mass/distance/root_minus**2))
    assert flux[size//2,size//2]==pytest.approx(expected,rel=1e-12)


def test_rotated_observer_roots_match_local_lens():
    from simularity.sky.render import _weak_field_observer_basis
    local=np.array([math.cos(.12),-.6*math.sin(.12),.8*math.sin(.12)])
    baseline=_render(21,local@_weak_field_observer_basis(math.pi/2,0.))
    for th,ph in [(0.,1.1),(.8,2.1)]:
        rotated=_render(21,local@_weak_field_observer_basis(th,ph),theta_o=th,phi_o=ph)
        np.testing.assert_allclose(rotated['star_intensity'],baseline['star_intensity'],rtol=1e-12,atol=1e-13)


def test_field_stop_and_source_plane_scope():
    from simularity.sky.project import observed_omega_grid, project_weak_field_stars
    size=31; fov=.12; beta=.3; mass=1.; distance=400.
    omega=observed_omega_grid(size,fov,backend='python')
    star=np.array([math.cos(beta), math.sin(beta),0.])
    flux=project_weak_field_stars([star,-star,[1.,0.,0.]],[1.,1.,0.],omega,fov,mass,distance)*omega
    # Primary is outside the square camera. Only the secondary is in it.
    # A source behind the forward source plane is not periodically wrapped
    # through the singularity, and a zero-flux aligned entry is immaterial.
    assert np.count_nonzero(flux)==1
    root_minus=-(4*mass/distance)/((beta+math.hypot(beta,2*math.sqrt(4*mass/distance)))/2)
    expected=abs(math.sin(root_minus)/math.sin(beta)/(1+4*mass/distance/root_minus**2))
    assert flux.sum()==pytest.approx(expected,rel=1e-12)


@pytest.mark.parametrize('backend',['python','cpp'])
@pytest.mark.parametrize('size',[32,65])
def test_generic_corner_projector_rejects_singular_lens_map(size,backend):
    from simularity.sky.project import (
        observed_omega_grid, project_stars_quads, weak_field_corner_sky,
    )
    omega=observed_omega_grid(size,.6,backend=backend,workers=1)
    star=[math.cos(.1), .8*math.sin(.1), .6*math.sin(.1)]
    # Original public API composition from #190 must not silently return
    # a third image. The marker survives an ordinary ndarray copy/rotation.
    corners=weak_field_corner_sky(size,.6,1.,400.)
    for mapped in (corners, corners.copy(), corners @ np.eye(3)):
        with pytest.raises(ValueError, match='use project_weak_field_stars'):
            project_stars_quads([star],[1.],mapped,omega,backend=backend,workers=1)
    # No lens singularity for mass zero; the generic projector stays valid.
    flat=weak_field_corner_sky(size,.6,0.,400.)
    intensity=project_stars_quads([star],[1.],flat,omega,backend=backend,workers=1)
    assert np.sum(intensity*omega)==pytest.approx(1.,rel=1e-12)
