"""Known answers that total-intensity or real-pixel tests cannot distinguish."""
import itertools
import math

import numpy as np
import pytest

from simularity.instruments.eht.polar_visibility import (
    circular_to_stokes, closure_trace_product, reverse_circular_baseline,
    grite_static_screen_to_north,
    sample_stokes_visibilities, stokes_to_circular,
)
from simularity.instruments.eht.visibility import ImageGrid

# Independent two-point formula: phase exp[-2pi i (u east+v north)],
# the second point at (1/8,1/6), coordinates deliberately synthetic.
STATIONS = {"A": (0, 0), "B": (1, 0), "C": (0, 1), "D": (2, 1)}
POINTS = np.array([[1, .2, .1, .05], [.4, -.08, .12, -.02]])
JONES = {
    "A": np.array([[1+.2j, .1], [.03j, .9]]),
    "B": np.array([[.8, .02j], [-.09, 1.2-.1j]]),
    "C": np.array([[1, -.08j], [.07, 1+.4j]]),
    "D": np.array([[1.1-.2j, .12j], [-.05+.03j, .75]]),
}
EXPECTED_AB = np.array([1.318700576851+.268700576851j, 1.246984848098+.296984848098j,
                        .058578643763+.128284271247j, .228284271247-.241421356237j])
EXPECTED_TRACES = (1.511090478198+.516728453371j, .629481003191-.201465498609j,
                   1.055305705633+.020838148572j)
QUAD = ("AB", "CB", "CD", "AD")


def grids(points=POINTS):
    x = np.arange(5)/24
    y = x[::-1]
    maps = np.zeros((4, 5, 5))
    maps[:, 4, 0] = points[0]
    maps[:, 0, 3] = points[1]
    return ImageGrid(maps[0], x, y, 1/24, 5/24), maps


def measured(points=POINTS, *, pa=0.0):
    grid, maps = grids(points)
    pairs = list(itertools.permutations(STATIONS, 2))
    uv = np.array([np.subtract(STATIONS[a], STATIONS[b]) for a, b in pairs])
    stokes = sample_stokes_visibilities(grid, *maps[1:], uv[:, 0], uv[:, 1], position_angle_rad=pa)
    return {a+b: h for (a,b),h in zip(pairs,stokes_to_circular(stokes))}


def independent_hands(a,b,points=POINTS):
    u,v = np.subtract(STATIONS[a], STATIONS[b])
    ph = np.exp(-2j*np.pi*(u/8+v/6))
    # Explicit analytical complex values from the two-point formula.
    i,q,s,t = points[0]+ph*points[1]
    return np.array([i+t,i-t,q+1j*s,q-1j*s])


def matrix(h):
    return np.array([[h[0],h[2]],[h[3],h[1]]])


def hands(m):
    return np.array([m[0,0],m[1,1],m[0,1],m[1,0]])


def trace(h):
    return closure_trace_product(*(h[k] for k in QUAD),weights=np.ones((4,4)),max_condition=1e6)


def test_signed_fourier_hands_and_reversal():
    m = measured()
    np.testing.assert_allclose(m["AB"], EXPECTED_AB, atol=1e-12, rtol=0)
    for a,b in itertools.permutations(STATIONS,2):
        np.testing.assert_allclose(m[a+b], independent_hands(a,b), atol=2e-15, rtol=0)
        rev, rw = reverse_circular_baseline(m[a+b], [1,2,0,-3])
        np.testing.assert_allclose(rev, m[b+a], atol=2e-15, rtol=0)
        np.testing.assert_array_equal(rw,[1,2,-3,0])
        np.testing.assert_allclose(stokes_to_circular(circular_to_stokes(m[a+b])),m[a+b],atol=1e-15,rtol=0)
    np.testing.assert_allclose(circular_to_stokes(m["AB"]), POINTS[0] + np.exp(1j*np.pi/4)*POINTS[1], atol=2e-15, rtol=0)
    assert abs(m["AB"][3]-m["AB"][2].conjugate()) > .1


def test_evpa_and_sky_rotation_independent_known_points():
    g,m = grids()
    pa=math.pi/4
    result=sample_stokes_visibilities(g,*m[1:],[0,2],[0,1],position_angle_rad=pa)
    # At zero spacing positive physical +45 degree rotation gives Q'=-U, U'=Q.
    np.testing.assert_allclose(result[0],[1.4,-.22,.12,.03],atol=1e-15,rtol=0)
    ph=np.exp(-2j*np.pi*(2*(math.cos(pa)/8+math.sin(pa)/6)+(-math.sin(pa)/8+math.cos(pa)/6)))
    i,q,u,v=POINTS[0]+ph*POINTS[1]
    np.testing.assert_allclose(result[1],[i,-u,q,v],atol=1e-15,rtol=0)


def test_closure_trace_product_station_jones_invariance():
    m=measured()
    j={k:hands(JONES[k[0]]@matrix(v)@JONES[k[1]].conj().T) for k,v in m.items()}
    for result in [trace(m),trace(j)]:
        np.testing.assert_allclose([result.trace_abcd,result.trace_adcb,result.product],EXPECTED_TRACES,atol=1e-12,rtol=0)
    # A common polarization basis rotation changes EVPA, but not closure traces.
    rotate = np.diag([np.exp(.37j), np.exp(-.37j)])
    rotated = {k:hands(rotate@matrix(v)@rotate.conj().T) for k,v in m.items()}
    assert not np.allclose(rotated["AB"], m["AB"])
    np.testing.assert_allclose(trace(rotated).product, EXPECTED_TRACES[2], atol=1e-12, rtol=0)
    # Wrong baseline reversal (without cross-hand swap) on the CB baseline.
    wrong=dict(j)
    wrong["CB"]=j["BC"].conj()
    np.testing.assert_allclose(trace(wrong).product,1.174762334276+.133989999172j,atol=1e-12,rtol=0)
    wrong={k:np.array([v[0],v[1],v[2],v[2].conjugate()]) for k,v in m.items()}
    np.testing.assert_allclose(trace(wrong).product,1.087333972144-.032652821768j,atol=1e-12,rtol=0)


@pytest.mark.parametrize('fractions',[[0,0,0],[.2,.1,.05]])
def test_unity_is_not_proof_of_unpolarized_source(fractions):
    p=POINTS.copy()
    p[:,1:]=p[:,:1]*fractions
    m=measured(p)
    j={k:hands(JONES[k[0]]@matrix(v)@JONES[k[1]].conj().T) for k,v in m.items()}
    np.testing.assert_allclose(trace(m).product,1,atol=1e-14,rtol=0)
    np.testing.assert_allclose(trace(j).product,1,atol=1e-14,rtol=0)


def test_reject_flags_ill_conditioning_and_bad_shape():
    m=measured()
    w=np.ones((4,4));w[2,3]=0
    with pytest.raises(ValueError,match='unflagged'):
        closure_trace_product(*(m[k] for k in QUAD),weights=w,max_condition=1e6)
    m["CB"]=np.array([1,1e-12,0,0])
    with pytest.raises(ValueError,match='ill-conditioned'):
        trace(m)
    with pytest.raises(ValueError,match='four components'):
        circular_to_stokes([1,2,3])
    with pytest.raises(ValueError,match='matching'):
        reverse_circular_baseline([1,2,3,4],[1,2,3])


def test_grite_static_basis_exact_projected_north_and_elliptical_jones():
    # Known electric-field states in a direct projected local orthonormal basis.
    a,b=np.meshgrid([-.012,0.,.012],[-.012,0.,.012])
    native=[];expected=[]
    for x,y in zip(a.ravel(),b.ravel()):
        n=np.array([1.,y,-x]);n/=np.linalg.norm(n)
        west=np.array([0.,0.,1.]);west-=np.dot(west,n)*n;west/=np.linalg.norm(west)
        second=np.cross(n,west)
        north=np.array([0.,-1.,0.]);north-=np.dot(north,n)*n;north/=np.linalg.norm(north)
        east=np.cross(n,north)
        # Mix North and East with complex amplitude to test linear and signed circular algebra.
        field=(.6+.3j)*north+(-.2+.7j)*east
        def stokes(e,f):
            z=e*np.conj(f)
            # IAU/ipole coherency convention (the rotation leaves either V convention invariant).
            return [abs(e)**2+abs(f)**2,abs(e)**2-abs(f)**2,2*z.real,-2*z.imag]
        native.append(stokes(np.dot(field,west),np.dot(field,second)))
        expected.append(stokes(.6+.3j,-.2+.7j))
    actual=grite_static_screen_to_north(np.array(native).reshape(3,3,4),a,b)
    np.testing.assert_allclose(actual,np.array(expected).reshape(3,3,4),atol=2e-15,rtol=0)
    central=grite_static_screen_to_north([1.,.3,-.2,.1],0.,0.)
    np.testing.assert_allclose(central,[1.,-.3,.2,.1],atol=1e-15,rtol=0)
    # A fixed central 90 degree rule is insufficient away from the center.
    assert abs(actual[0,0,2]+np.array(native).reshape(3,3,4)[0,0,2])>1e-5
    with pytest.raises(ValueError,match="coordinate"):
        grite_static_screen_to_north(np.ones((3,3,4)),a,0.)
    with pytest.raises(ValueError,match="degenerate"):
        grite_static_screen_to_north([1.,0.,0.,0.],1e12,0.)
