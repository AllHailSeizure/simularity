"""Exact on-axis observers, the circular Kerr shadow and the C7 limit."""

from math import pi, radians

import numpy as np
import pytest

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.configs import CONFIGS
from simularity.bl.geodesic.settings import V3_ANGLE, V5_ANGLE
from simularity.ks.axial import (
    axial_observer,
    check_circular_shadow,
    check_v3,
    check_v4,
    check_v5,
    check_v10_v11,
    check_v12,
    classify_pinhole,
    inclination_sequence,
    pinhole_view,
    shadow_radii,
    trace_pinhole,
)
from simularity.bl.observer.observer import Event
from simularity.ks.camera import CartesianObserver
from simularity.ks.configs import C7_AXIAL, C7_AXIAL_SOUTH, C7_INCLINATION_SEQUENCE_DEG
from simularity.ks.critical import axial_curve_for_observer, axial_shadow_angle
from simularity.ks.geometry import Geometry
from simularity.ks.trace import CHART_BOYER_LINDQUIST, CHART_KERR_SCHILD, trace_launch, trace_observer


def test_c7_axial_configuration_matches_the_planning_view():
    assert C7_AXIAL.a == pytest.approx(0.9)
    assert C7_AXIAL.r_o == 50.0
    assert C7_AXIAL.theta_o == 0.0
    assert C7_AXIAL.fov == pytest.approx(radians(60.0))
    assert C7_AXIAL.charge == 0.0
    assert CONFIGS["C7"].theta_o == pytest.approx(radians(5.0))
    assert C7_AXIAL_SOUTH.theta_o == pytest.approx(pi)
    assert C7_INCLINATION_SEQUENCE_DEG == (5.0, 1.0, 0.2, 0.0)


@pytest.mark.parametrize("z", [50.0, -50.0])
def test_axial_static_equals_zamo_and_circular_orbits_are_rejected(z):
    geometry = Geometry(1.0, 0.9, 0.0)
    static = CartesianObserver(geometry, 0.0, 0.0, z, "static")
    zamo = CartesianObserver(geometry, 0.0, 0.0, z, "zamo")
    np.testing.assert_allclose(static.frame, zamo.frame, atol=1e-14)
    assert static.on_axis and zamo.on_axis
    with pytest.raises(ValueError, match="spin axis"):
        CartesianObserver(geometry, 0.0, 0.0, z, "prograde")
    with pytest.raises(ValueError, match="spin axis"):
        CartesianObserver(geometry, 0.0, 0.0, z, "retrograde")
    launch = static.launch(static.pointing(outward=False))
    assert launch.Lz == pytest.approx(0.0, abs=1e-14)


def test_zero_spin_north_pole_pins_the_image_axes():
    camera = CartesianObserver(Geometry(1.0, 0.0, 0.0), 0.0, 0.0, 50.0, "static")
    # Image +x follows +e_φ and image +y follows -e_θ.
    # At zero spin the θ → 0⁺ limit puts +e_θ along +x̂ and +e_φ along +ŷ,
    # so image +x is +ŷ and image +y is -x̂.
    np.testing.assert_allclose(camera.frame[2], [0.0, 1.0, 0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(camera.frame[3], [0.0, 0.0, 1.0, 0.0], atol=1e-14)


def test_analytic_axial_shadow_matches_the_l_zero_orbit():
    curve = axial_shadow_angle(1.0, 0.9, 50.0)
    assert curve.r_photon == pytest.approx(2.559996869365683, rel=1e-12)
    assert curve.alpha_deg == pytest.approx(5.52728844040132, rel=1e-12)
    assert curve.rho == pytest.approx(0.09676975921681066, rel=1e-12)
    # Zero spin recovers the Schwarzschild circle seen by C1.
    schw = axial_shadow_angle(1.0, 0.0, 50.0)
    assert schw.alpha_deg == pytest.approx(5.8441783, abs=5e-8)
    # A uniform rescaling of C7 is the same geometry in smaller units.
    scaled = axial_shadow_angle(1e-13, 9e-14, 5e-12)
    assert scaled.alpha == pytest.approx(curve.alpha, rel=1e-12)
    assert scaled.rho == pytest.approx(curve.rho, rel=1e-12)
    assert scaled.r_photon == pytest.approx(curve.r_photon * 1e-13, rel=1e-12)


def test_close_axial_observer_brackets_the_wide_shadow():
    curve = axial_shadow_angle(1.0, 0.0, 3.5)
    assert curve.alpha == pytest.approx(1.3332089953329984, rel=1e-12)
    assert curve.alpha > 1.2
    observer = CartesianObserver(Geometry(1.0, 0.0, 0.0), 0.0, 0.0, 3.5, "static")
    result = check_circular_shadow(observer, n_psi=8)
    assert result.passed, result.detail
    radii = shadow_radii(observer, 8)
    assert float(np.max(np.abs(radii - curve.rho))) < 1e-6


@pytest.mark.parametrize("cfg", [C7_AXIAL, C7_AXIAL_SOUTH])
def test_traced_axial_shadow_is_circular(cfg):
    observer = axial_observer(cfg)
    result = check_circular_shadow(observer)
    assert result.passed, result.detail
    radii = shadow_radii(observer, 8)
    assert float(np.max(radii) - np.min(radii)) < 1e-9


def test_camera_roll_preserves_the_circle_and_rotates_sky_labels():
    geometry = Geometry(1.0, 0.9, 0.0)
    plain = CartesianObserver(geometry, 0.0, 0.0, 50.0, "static")
    roll = radians(30.0)
    rolled = CartesianObserver(geometry, 0.0, 0.0, 50.0, "static", roll=roll)
    gram = rolled.frame @ rolled.metric @ rolled.frame.T
    assert np.max(np.abs(gram - np.diag([-1.0, 1.0, 1.0, 1.0]))) < 1e-12
    plain_radii = shadow_radii(plain, 8)
    rolled_radii = shadow_radii(rolled, 8)
    np.testing.assert_allclose(rolled_radii, plain_radii, atol=1e-9)
    curve = axial_shadow_angle(1.0, 0.9, 50.0)
    assert abs(float(np.mean(rolled_radii)) - curve.rho) < 1e-8

    x, y = 0.22, 0.0
    base = trace_pinhole(plain, x, y, rtol=1e-12, atol=1e-13)
    # Positive roll turns image +x toward image +y, so the same physical
    # direction sits at the oppositely rotated pixel on the rolled camera.
    xr = x * np.cos(-roll) - y * np.sin(-roll)
    yr = x * np.sin(-roll) + y * np.cos(-roll)
    moved = trace_pinhole(rolled, float(xr), float(yr), rtol=1e-12, atol=1e-13)
    assert base.ray_class == moved.ray_class == "escaped"
    assert great_circle(base.theta, base.phi, moved.theta, moved.phi) < V3_ANGLE
    # The unrotated pixel on the rolled camera sees a different sky label.
    other = trace_pinhole(rolled, x, y, rtol=1e-12, atol=1e-13)
    assert great_circle(base.theta, base.phi, other.theta, other.phi) > 0.05


def test_near_axis_c7_converges_with_zero_roll_offset():
    rows = inclination_sequence()
    assert [row["theta_deg"] for row in rows] == [5.0, 1.0, 0.2, 0.0]
    sky = [row["sky_gap"] for row in rows]
    radius = [row["radius_gap"] for row in rows]
    assert sky[0] > sky[1] > sky[2] > sky[3]
    assert radius[0] > radius[1] > radius[2] > radius[3]
    assert sky[2] < 0.01
    assert sky[3] == 0.0
    assert radius[3] < 1e-8
    # A leftover roll would keep the same-pixel sky gap from falling with θ.
    assert sky[2] < 0.25 * sky[0]


@pytest.mark.parametrize("cfg,south", [(C7_AXIAL, False), (C7_AXIAL_SOUTH, True)])
def test_axial_view_meets_milestone_v3(cfg, south):
    result = check_v3(axial_observer(cfg), south=south)
    assert result.passed, result.detail


@pytest.mark.parametrize("cfg,south", [(C7_AXIAL, False), (C7_AXIAL_SOUTH, True)])
def test_rolled_axial_view_meets_milestone_v3_and_v4(cfg, south):
    observer = axial_observer(cfg, roll=radians(30.0))
    v3 = check_v3(observer, south=south)
    v4 = check_v4(observer, south=south)
    assert v3.passed, v3.detail
    assert v4.passed, v4.detail


def test_axial_view_meets_milestone_v4_v5_and_v10_v12():
    observer = axial_observer(C7_AXIAL)
    v4 = check_v4(observer, south=False)
    v5 = check_v5(observer)
    v10, v11 = check_v10_v11(observer)
    v12 = check_v12(observer, C7_AXIAL, size=16)
    assert v4.passed, v4.detail
    assert v5.passed, v5.detail
    assert v10.passed, v10.detail
    assert v11.passed, v11.detail
    assert v12.passed, v12.detail
    assert v5.detail  # scored at the milestone angle limit
    curve = axial_shadow_angle(1.0, 0.9, 50.0)
    # Just inside and just outside the analytic circle, classification is uniform.
    for psi in np.linspace(0.0, 2.0 * pi, 8, endpoint=False):
        inner = 0.98 * curve.rho
        outer = 1.02 * curve.rho
        assert classify_pinhole(observer, inner * np.cos(psi), inner * np.sin(psi)) == "captured"
        assert classify_pinhole(observer, outer * np.cos(psi), outer * np.sin(psi)) == "escaped"


def test_axial_handoff_radius_leaves_the_sky_converged():
    observer = axial_observer(C7_AXIAL)
    direction = pinhole_view(0.18, -0.07)
    launch = observer.launch(direction)
    near = trace_launch(observer, launch.p_cov, rtol=1e-12, atol=1e-13, handoff_r=80.0)
    far = trace_launch(observer, launch.p_cov, rtol=1e-12, atol=1e-13, handoff_r=200.0)
    assert near.ray_class == far.ray_class == "escaped"
    assert near.failure is None and far.failure is None
    assert near.handoff_r is not None and near.handoff_r >= 80.0 - 1e-8
    assert great_circle(near.theta, near.phi, far.theta, far.phi) < V3_ANGLE
    south = axial_observer(C7_AXIAL_SOUTH)
    south_launch = south.launch(direction)
    south_ray = trace_launch(
        south, south_launch.p_cov, rtol=1e-12, atol=1e-13, handoff_r=80.0
    )
    assert south_ray.ray_class == "escaped" and south_ray.failure is None
    assert south_ray.theta is not None and south_ray.theta < pi


def test_rolled_off_axis_charts_trace_the_same_physical_ray():
    event = Event(1.0, 0.9, 20.0, 1.1, 0.3)
    roll = radians(35.0)
    rolled = CartesianObserver.from_bl(event, "static", roll=roll)
    direction = np.array([-0.8, 0.3, -0.5])
    direction /= np.linalg.norm(direction)
    ks = trace_observer(
        rolled, direction, chart=CHART_KERR_SCHILD, rtol=1e-10, atol=1e-12
    )
    bl = trace_observer(
        rolled, direction, chart=CHART_BOYER_LINDQUIST, rtol=1e-10, atol=1e-12
    )
    assert ks.ray_class == bl.ray_class == "escaped"
    assert ks.theta is not None and bl.theta is not None
    assert great_circle(ks.theta, ks.phi, bl.theta, bl.phi) < 1e-8
    # The unrolled camera at the same local direction is a different ray.
    plain = CartesianObserver.from_bl(event, "static")
    other = trace_observer(
        plain, direction, chart=CHART_BOYER_LINDQUIST, rtol=1e-10, atol=1e-12
    )
    assert other.ray_class == "escaped"
    assert great_circle(ks.theta, ks.phi, other.theta, other.phi) > 0.05


@pytest.mark.parametrize(
    "model,beta",
    [
        ("infall", None),
        ("boost", (0.2, 0.0, 0.0)),
        ("boost", (0.0, 0.15, -0.1)),
    ],
)
def test_axial_critical_curve_rejects_moving_observers(model, beta):
    if beta is None:
        observer = axial_observer(C7_AXIAL, model=model)
    else:
        observer = CartesianObserver(
            Geometry(1.0, 0.9, 0.0), 0.0, 0.0, 50.0, "boost", beta=beta
        )
    with pytest.raises(ValueError, match="static or ZAMO"):
        axial_curve_for_observer(observer)
    with pytest.raises(ValueError, match="static or ZAMO"):
        check_circular_shadow(observer)
    static = axial_observer(C7_AXIAL, model="static")
    zamo = axial_observer(C7_AXIAL, model="zamo")
    assert axial_curve_for_observer(static).rho == axial_curve_for_observer(zamo).rho


def test_v5_limit_is_the_milestone_threshold():
    assert V5_ANGLE == 1e-7
    assert V3_ANGLE == 1e-8
