"""Independent spherical area and unlensed flux controls."""
import math

import numpy as np
import pytest

from simularity.ks.backend import native_module
from simularity.sky.milkyway import SkyMap
from simularity.sky.project import (
    observed_omega_grid, project_stars_quads, quad_solid_angle_grid,
    spherical_triangle_area,
)
from simularity.sky.render import render_physical_sky
from simularity.sky.adaptive import _triangle_area


@pytest.mark.parametrize('backend', ['python','cpp'])
@pytest.mark.parametrize('size', [3,9,33])
@pytest.mark.parametrize('fov', [math.radians(20), math.radians(120)])
def test_unlensed_unit_flux_at_finite_pixel_size(backend,size,fov):
    if backend == 'cpp' and native_module() is None:
        pytest.skip('native extension unavailable')
    for lens, mass in [('unlensed', 1.),('weak-field',0.)]:
        # Central star and an off-axis direction, strictly inside distinct pixels.
        off = np.array([-1., .1*math.tan(fov/2), .2*math.tan(fov/2)])
        off /= np.linalg.norm(off)
        for star in ([-1.,0.,0.], off):
            result = render_physical_sky(size,fov,SkyMap(np.zeros((2,4,3))),
                [star],[1.],lens=lens,mass=mass,backend=backend,workers=1)
            assert result['integrated_star_flux'] == pytest.approx(1., rel=1e-12)
    # Analytic solid angle of a rectangle seen from unit distance.
    t = math.tan(fov/2)
    assert np.sum(observed_omega_grid(size,fov)) == pytest.approx(
        4*math.atan(t*t/math.sqrt(1+2*t*t)), rel=1e-12)


@pytest.mark.parametrize('backend', ['python','cpp'])
def test_large_triangle_quad_and_flux(backend):
    if backend == 'cpp' and native_module() is None:
        pytest.skip('native extension unavailable')
    angles=np.deg2rad([0.,120.,240.,300.])
    v=np.column_stack([np.cos(angles),np.sin(angles),np.full(4,.1)])
    v/=np.linalg.norm(v,axis=1)[:,None]
    a,b,c,d=v
    pole=np.array([0.,0.,1.])
    # Evaluate independent minor triangle areas using spherical excess
    # from angles between the two tangent directions at each vertex.
    def excess(x,y,z):
        def angle(p,q,r):
            q=q-(p@q)*p; r=r-(p@r)*p
            return math.atan2(np.linalg.norm(np.cross(q,r)), q@r)
        return angle(x,y,z)+angle(y,z,x)+angle(z,x,y)-math.pi
    expected=sum(excess(pole,v[i],v[(i+1)%4]) for i in range(4))
    expected_triangle=excess(a,b,c)
    assert expected_triangle > math.pi
    for x,y,z in [(a,b,c),(b,c,a),(c,a,b),(a,c,b)]:
        assert spherical_triangle_area(x,y,z) == pytest.approx(expected_triangle,rel=1e-12)
        assert _triangle_area(x,y,z) == pytest.approx(expected_triangle,rel=1e-12)
    corners=np.array([[a,b],[d,c]])
    omega=quad_solid_angle_grid(corners,backend=backend,workers=1)
    assert omega[0,0] == pytest.approx(expected,rel=1e-12)
    intensity=project_stars_quads([pole],[1.],corners,np.ones((1,1)),backend=backend,workers=1)
    assert intensity[0,0] == pytest.approx(1/expected,rel=1e-12)


def test_degenerate_triangle_has_no_area():
    x=np.array([1.,0.,0.]); y=np.array([0.,1.,0.]); z=-x
    for area in (spherical_triangle_area,_triangle_area):
        assert area(x,x,y) == 0.
        assert area(x,y,z) == 0.
        x1=np.array([.123,.456,.789]); x1/=np.linalg.norm(x1)
        y1=np.array([.46,.34,.23]); y1/=np.linalg.norm(y1)
        assert area(x1,y1,-x1) == 0.
