"""Independent flat-sky, mixed mask and per-star spectral regression gates."""
import numpy as np
import pytest

from simularity.sky.adaptive import Ray, adaptive_stars
from simularity.sky.project import pinhole_corner_directions, quad_solid_angle_grid
from simularity.sky.render import render_traced_sky
from simularity.sky.shift import star_observed_xyz
from simularity.ks.camera import CartesianObserver
from simularity.ks.geometry import Geometry
from simularity.sky.milkyway import SkyMap


def _unit(x,y):
    a=np.array([1.,x,y])
    return a/np.linalg.norm(a)


def test_hanging_edges_flux_and_subpixel_mask():
    # Exact identity map, with a vertical synthetic capture boundary x<0.23.
    # A refined cell next to an unrefined neighbour introduces hanging nodes.
    size=2
    half=.5
    omega=quad_solid_angle_grid(pinhole_corner_directions(size,2*np.arctan(half)),backend="python")
    def trace(keys,scale):
        result={}
        for key in keys:
            x,y=np.asarray(key)/(size*scale)-half
            u=_unit(x,y)
            kind="captured" if x<-.27 else "escaped"
            result[key]=Ray(u,u,1.,kind)
        return result
    stars=np.array([_unit(-.1,.1),_unit(0.,.0),_unit(.1,.1),_unit(-.4,.1)])
    flux=np.array([1.,2.,3.,8.])
    temps=np.full(4,5772.)
    coarse=adaptive_stars(size,0,trace,stars,flux,temps,omega)
    fine=adaptive_stars(size,3,trace,stars,flux,temps,omega)
    assert fine["unresolved_star_omega"] < coarse["unresolved_star_omega"]
    assert np.sum(fine["star_intensity"]*omega)==pytest.approx(6.,abs=1e-11)
    assert np.sum(coarse["star_intensity"]*omega)<6.
    np.testing.assert_allclose(fine["resolved_star_omega_grid"]+fine["captured_star_omega_grid"]+fine["unresolved_star_omega_grid"],omega,atol=1e-13)


def test_per_star_temperature_not_flux_averaged():
    observer=CartesianObserver(Geometry(0,0),30.,0.,0.,"static")
    sky=SkyMap(np.zeros((4,8,3)))
    vectors=[[-1.,0.,0.],[-1.,0.,0.]]
    flux=[1.,2.]
    result=render_traced_sky(observer,3,.3,sky,vectors,flux,star_temperatures_k=[3000.,10000.],backend="python")
    omega=result["observed_omega"][1,1]
    wanted=star_observed_xyz(3000.,1.,1.,omega,backend="python")+star_observed_xyz(10000.,1.,2.,omega,backend="python")
    np.testing.assert_allclose(result["star_xyz"][1,1],wanted,rtol=1e-12)
    assert result["integrated_star_flux"]==pytest.approx(3.,abs=1e-12)
    assert result["unresolved_star_omega"]==0
    assert result["adaptive_ray_count"]==25


def test_actual_schwarzschild_adaptive_mask_area():
    observer=CartesianObserver(Geometry(1.,0.),20.,0.,0.,"static")
    sky=SkyMap(np.zeros((4,8,3)))
    kw=dict(observer=observer,size=5,fov=.9,sky_map=sky,star_vectors=[],star_flux=[],backend="cpp",workers=2,star_temperatures_k=[])
    pytest.importorskip("simularity.ks._native")
    coarse=render_traced_sky(**kw)
    fine=render_traced_sky(**kw,max_refinement_depth=2)
    assert fine["adaptive_ray_count"]>coarse["adaptive_ray_count"]
    assert fine["unresolved_star_omega"]<coarse["unresolved_star_omega"]
    np.testing.assert_allclose(fine["resolved_star_omega_grid"]+fine["unresolved_star_omega_grid"]+fine["captured_star_omega_grid"],fine["observed_omega"],atol=1e-11)


def test_explicit_ray_budget():
    observer=CartesianObserver(Geometry(0,0),30.,0.,0.,"static")
    sky=SkyMap(np.zeros((4,8,3)))
    with pytest.raises(ValueError,match="ray_budget"):
        render_traced_sky(observer,3,.3,sky,[],[],backend="python",max_refinement_depth=1,refinement_ray_budget=20)

def test_two_images_against_independent_fold_jacobian():
    # Smooth synthetic two-image map (x,y)->(x^2,y). Point-source flux
    # is the sum of two Jacobians, not split across the two images.
    # Its tangent-plane solid angle is dx dy/(1+x^2+y^2)^1.5.
    x,y=.2,.027
    expected=(1+x**4+y*y)**1.5/(1+x*x+y*y)**1.5/x
    star=[_unit(x*x,y)]
    errors=[]
    for size in (16,32,64):
        omega=quad_solid_angle_grid(pinhole_corner_directions(size,2*np.arctan(.5)),backend="python")
        def trace(keys,scale):
            out={}
            for key in keys:
                a,b=np.asarray(key)/(size*scale)-.5
                out[key]=Ray(_unit(a,b),_unit(a*a,b),1.,"escaped")
            return out
        result=adaptive_stars(size,1,trace,star,[1.],[5772.],omega)
        measured=float(np.sum(result["star_intensity"]*omega))
        errors.append(abs(measured/expected-1))
        assert np.count_nonzero(result["star_intensity"])==2
    assert errors[-1]<.04
    assert errors[-1]<errors[0]


def test_targeted_jacobian_refinement_improves_smooth_image_flux():
    # One-to-one smooth lens (x,y)->(x+.7*x^2,y) has no fold/mask.
    # At fixed base grid, independently computed local spherical Jacobian
    # demands refinement even where coarse samples form a regular quad.
    size=4
    omega=quad_solid_angle_grid(pinhole_corner_directions(size,2*np.arctan(.5)),backend="python")
    x,y=-.23,.12
    u=x+.7*x*x
    expected=(1+u*u+y*y)**1.5/((1+x*x+y*y)**1.5*(1+1.4*x))
    def trace(keys,scale):
        result={}
        for k in keys:
            a,b=np.asarray(k)/(size*scale)-.5
            result[k]=Ray(_unit(a,b),_unit(a+.7*a*a,b),1.,"escaped")
        return result
    star=[_unit(u,y)]
    coarse=adaptive_stars(size,4,trace,star,[1.],[5772.],omega)
    fine=adaptive_stars(size,4,trace,star,[1.],[5772.],omega,jacobian_rtol=.05)
    before=coarse["star_flux_by_catalog_index"][0]
    after=fine["star_flux_by_catalog_index"][0]
    assert fine["adaptive_ray_count"]>coarse["adaptive_ray_count"]
    assert fine["star_image_count_by_catalog_index"][0]==1
    assert abs(after/expected-1)<.025
    assert abs(after-expected)<abs(before-expected)
    assert np.sum(fine["star_flux_by_catalog_index"])==pytest.approx(np.sum(fine["star_intensity"]*omega))
    # A limited-depth run is explicit about discarded Jacobian-variable
    # area rather than silently claiming the threshold has been met.
    limited=adaptive_stars(size,0,trace,star,[1.],[5772.],omega,jacobian_rtol=.05)
    assert limited["jacobian_unresolved_omega"]>0
    assert limited["jacobian_unresolved_omega"]<=limited["unresolved_star_omega"]


def test_tiny_spherical_triangle_area_and_containment():
    from scipy.spatial import cKDTree
    from simularity.sky.adaptive import _triangle_area, _triangle_hits
    # Rotate a tiny right triangle away from axis-aligned coordinates.
    # Its O(eps^2) solid angle must not be dominated by O(machine-eps)
    # cancellation, and the source containment solve is nearly singular
    # if directly using three unit vectors as columns.
    a=np.array([1.,2.,3.]);a/=np.linalg.norm(a)
    ex=np.cross(a,[0.,0.,1.]);ex/=np.linalg.norm(ex)
    ey=np.cross(a,ex)
    eps=1e-8
    b=a+eps*ex;b/=np.linalg.norm(b)
    c=a+eps*ey;c/=np.linalg.norm(c)
    area=_triangle_area(a,b,c)
    assert area==pytest.approx(.5*eps*eps,rel=2e-7)
    s=a+.3*eps*ex+.2*eps*ey;s/=np.linalg.norm(s)
    rays=[Ray(q,q,1.,"escaped") for q in (a,b,c)]
    hits=_triangle_hits(cKDTree([s]),np.array([s]),rays,[(0,0),(1,0),(0,1)])
    assert len(hits)==1
    np.testing.assert_allclose(hits[0][1],[.3,.2],atol=1e-7,rtol=0)
