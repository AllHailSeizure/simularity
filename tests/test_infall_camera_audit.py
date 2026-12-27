"""Known-answer near-horizon infall frame controls."""
import math

import numpy as np
import pytest

from simularity.bl.observer.observer import Event, Observer
from simularity.ks.camera import CartesianObserver
from simularity.ks.charts import jacobian_bl_to_ks
from simularity.ks.geometry import Geometry
from simularity.ks.backend import native_module
from simularity.transfer.backend import native_available


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("a,charge", [(0.,0.), (.9,0.), (.5,.6)])
@pytest.mark.parametrize("theta", [0., 1.1, math.pi])
def test_exterior_infall_frame_regular_near_horizon(backend, a, charge, theta):
    if backend == "cpp" and not native_available():
        pytest.skip("native extension required")
    geometry = Geometry(1., a, charge)
    for gap in [1e-3, 1e-5, 1e-7, 1e-9, 1e-11]:
        r = geometry.outer_horizon() + gap
        if backend == "cpp":
            o = native_module().CartesianObserver.from_bl(
                1., a, r, theta, .4, charge, "infall",
            )
        else:
            o = CartesianObserver.from_bl(Event(1., a, r, theta, .4, charge), "infall")
        np.testing.assert_allclose(o.frame @ o.metric @ o.frame.T,
                                   np.diag([-1.,1.,1.,1.]), atol=5e-14, rtol=0.)
        p = o.metric @ o.u
        assert -p[0] == pytest.approx(1., abs=5e-14)
        assert o.event.x*p[2] - o.event.y*p[1] == pytest.approx(0., abs=5e-14)
        if a == charge == 0.:
            speed = math.sqrt(2./r)
            assert o.u[0] == pytest.approx(1.+speed**2/(1.+speed), rel=5e-14)
            radial = np.array([o.event.x,o.event.y,o.event.z])/r
            assert o.u[1:] @ radial == pytest.approx(-speed, rel=5e-14)
        for direction in ([1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,0.,1.]):
            launch = o.launch(direction)
            p_cov = launch["p_cov"] if backend == "cpp" else launch.p_cov
            p_up = launch["p_up"] if backend == "cpp" else launch.p_up
            assert p_cov @ p_up == pytest.approx(0., abs=5e-14)
            assert p_cov @ o.u == pytest.approx(-1., abs=5e-14)
        if backend == "cpp":
            py = CartesianObserver.from_bl(Event(1.,a,r,theta,.4,charge), "infall")
            np.testing.assert_allclose(o.frame, py.frame, atol=5e-13, rtol=0.)


@pytest.mark.parametrize("a,charge", [(0.,0.),(.9,0.),(.5,.6)])
def test_regular_infall_frame_matches_original_boost_well_outside_horizon(a, charge):
    event = Event(1., a, 6., 1.1, .4, charge)
    geometry = Geometry(1., a, charge)
    old = Observer(event, "infall")
    jac = jacobian_bl_to_ks(geometry, event.r, event.theta, event.phi)
    regular = CartesianObserver.from_bl(event, "infall")
    np.testing.assert_allclose(regular.frame, old.frame @ jac.T, atol=3e-14, rtol=0)
