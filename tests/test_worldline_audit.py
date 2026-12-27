"""Independent worldline audit regressions."""
import numpy as np
import pytest

from simularity.ks.geometry import Geometry
from simularity.ks.camera import CartesianObserver
from simularity.bl.observer.observer import Event
from simularity.worldline import integrate_worldline
from simularity.worldline.connection import (
    covariant_derivative_along, carter_constant, killing_yano_covariant,
)
from simularity.transfer.backend import native_available


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("origin", [0., .02, 10.02])
@pytest.mark.parametrize("acceleration", [None, lambda t: [0., .01 if t > .01 else 0., 0., 0.]])
def test_flat_worldline_no_fictitious_boundary(backend, origin, acceleration):
    if backend == "cpp" and not native_available():
        pytest.skip("native extension is required")
    result = integrate_worldline(
        Geometry(0.), [0.,origin,0.,0.], [1.25,-.75,0.,0.],
        tau_max=.06, max_step=.0005, acceleration=acceleration, backend=backend,
    )
    assert result.success and result.stop == "tau_max"
    assert result.tau[-1] == pytest.approx(.06)
    if acceleration is None:
        assert result.x[-1] == pytest.approx(origin-.045, abs=2e-12)
    else:
        # This forcing depends solely on proper time; translation cannot
        # affect the trajectory in Minkowski space.
        reference = integrate_worldline(
            Geometry(0.), [0., 10.02, 0., 0.], [1.25, -.75, 0., 0.],
            tau_max=.06, max_step=.0005, acceleration=acceleration, backend=backend,
        )
        assert result.x[-1] - origin == pytest.approx(reference.x[-1] - 10.02, abs=2e-11)
        if origin == .02:
            assert result.x[-1] < 0
    assert max(abs(s.four_velocity_norm + 1) for s in result.samples) < 1e-9


def test_component_derivative_is_separate_from_connection():
    args = (Geometry(0.), 2., 0., 0., [0,1,0,0], [0,2,0,0])
    np.testing.assert_array_equal(covariant_derivative_along(*args), np.zeros(4))
    np.testing.assert_array_equal(
        covariant_derivative_along(*args, component_derivative=[0,1,0,0]),
        [0,1,0,0],
    )


def test_carter_positive_killing_yano_contraction():
    geometry = Geometry(1., .9)
    o = CartesianObserver.from_bl(Event(1., .9, 6.), "infall")
    pos = [o.event.T,o.event.x,o.event.y,o.event.z]
    f = killing_yano_covariant(geometry, *pos[1:])
    assert carter_constant(geometry, pos, o.u) == pytest.approx(.81)
    assert o.u @ f.T @ o.inverse_metric @ f @ o.u == pytest.approx(.81)
