"""Unpolarized backward transfer, slab limits, r_g scaling and Gold tests."""

import inspect
from math import exp, inf, isclose, hypot, sqrt, log, pi
from types import SimpleNamespace

import numpy as np
import pytest

from simularity.ks.camera import pinhole_view
from simularity.ks.geometry import Geometry, kerr_radius, metric
from simularity.transfer.camera import (
    far_field_observer,
    render_gold_test,
    render_medium_image,
)
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.gold2020 import (
    GOLD_EXACT_FLUX_JY,
    GOLD_FAR_CAMERA_RADIUS_M,
    GOLD_PRODUCTION_SIZE,
    gold_four_velocity_ks,
    gold_medium,
    gold_test,
)
from simularity.transfer.integrator import (
    accumulate_invariant_step,
    integrate_constant_slab,
    integrate_ray,
    launch_state,
)
from simularity.transfer.units import (
    GOLD_MASS_CM,
    GOLD_NU_OBS_HZ,
    affine_step_cgs,
    length_unit_cm,
)

# CI images stay below the published 128² production grid so the offline
# pytest suite finishes inside the repository time budget. The 6² fluxes
# already sit within a few percent of the Gold et al. (2020) EXACT values;
# the documented gate is 5 percent.
GOLD_CI_SIZE = 6
GOLD_CI_FLUX_TOLERANCE = 0.05


class _ConstantMedium:
    """Uniform isotropic absorber used by the analytic transfer limits."""

    def __init__(self, j_nu: float, alpha_nu: float, u_up=None):
        self.j_nu = float(j_nu)
        self.alpha_nu = float(alpha_nu)
        self.u_up = np.array([1.0, 0.0, 0.0, 0.0] if u_up is None else u_up, dtype=float)

    def fluid_state(self, x, y, z):
        return FluidState(x, y, z, self.u_up, n_e=1.0)

    def coefficients(self, fluid, k_cov, nu_hz):
        return TransferCoefficients(self.j_nu, self.alpha_nu)


@pytest.fixture(scope="module")
def gold_ci_images():
    return {index: render_gold_test(index, size=GOLD_CI_SIZE) for index in range(1, 6)}


def test_affine_step_includes_rg_and_frequency_normalisation():
    dlam = affine_step_cgs(
        2.0, r_g_cm=6.0e11, geometric_mass=1.0, nu_unit_hz=2.3e11
    )
    assert dlam == pytest.approx(2.0 * 6.0e11 / 2.3e11)
    doubled = affine_step_cgs(
        2.0, r_g_cm=1.2e12, geometric_mass=1.0, nu_unit_hz=2.3e11
    )
    assert doubled == pytest.approx(2.0 * dlam)
    assert length_unit_cm(6.0e11, 1.0) == pytest.approx(6.0e11)


def test_constant_slab_thin_and_thick_blackbody_limits():
    nu = GOLD_NU_OBS_HZ
    brightness = 2.5e-5
    alpha = 4.0e-14
    j_nu = alpha * brightness
    source = brightness / nu**3

    intensity_thin, tau_thin = integrate_constant_slab(
        j_nu=j_nu, alpha_nu=alpha, nu_hz=nu, path_cm=1.0e11, n_steps=48
    )
    assert tau_thin == pytest.approx(alpha * 1.0e11, rel=1e-12)
    assert tau_thin < 0.01
    assert intensity_thin == pytest.approx(source * (1.0 - exp(-tau_thin)), rel=1e-10)

    intensity_thick, tau_thick = integrate_constant_slab(
        j_nu=j_nu, alpha_nu=alpha, nu_hz=nu, path_cm=1.0e16, tau_cut=25.0, n_steps=64
    )
    assert tau_thick == pytest.approx(25.0)
    assert intensity_thick == pytest.approx(source * (1.0 - exp(-25.0)), rel=1e-12)

    intensity_deep, tau_deep = integrate_constant_slab(
        j_nu=j_nu, alpha_nu=alpha, nu_hz=nu, path_cm=1.0e16, tau_cut=40.0, n_steps=64
    )
    assert tau_deep > 30.0
    assert intensity_deep == pytest.approx(source * (1.0 - exp(-tau_deep)), rel=1e-12)


def test_optical_depth_scales_linearly_with_gravitational_radius():
    """Fixed physical α_ν: τ must follow r_g, never r_g² or a missing r_g."""
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 200.0, 60.0)
    medium = _ConstantMedium(j_nu=0.0, alpha_nu=1.0e-16)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))
    kwargs = dict(
        geometry=geometry,
        state0=state0,
        observer_u=observer.u,
        medium=medium,
        nu_obs_hz=GOLD_NU_OBS_HZ,
        r_obs=200.0,
        r_stop=geometry.outer_horizon() + 1.0e-4,
        r_escape=200.0,
        tau_cut=1.0e6,
        r_emit=80.0,
    )
    light = integrate_ray(**kwargs, r_g_cm=GOLD_MASS_CM)
    heavy = integrate_ray(**kwargs, r_g_cm=2.0 * GOLD_MASS_CM)
    assert light.optical_depth > 0.0
    assert heavy.optical_depth == pytest.approx(2.0 * light.optical_depth, rel=1e-10)
    # A missing r_g would make τ independent of mass; r_g² would quadruple it.
    assert not isclose(heavy.optical_depth, light.optical_depth, rel_tol=0.1)
    assert heavy.optical_depth < 3.0 * light.optical_depth


@pytest.mark.parametrize("index", [1, 2, 3, 4, 5])
def test_gold_four_velocity_is_normalised(index):
    spec = gold_test(index)
    geometry = spec.geometry()
    samples = ((6.0, 0.0, 0.0), (0.0, 0.0, 8.0), (3.0, 4.0, 2.0), (4.0, -2.0, 1.5))
    for x, y, z in samples:
        velocity = gold_four_velocity_ks(geometry, x, y, z, spec.ell0)
        norm = float(velocity @ metric(geometry, x, y, z) @ velocity)
        assert norm == pytest.approx(-1.0, abs=1e-12)


@pytest.mark.parametrize("index", [1, 2, 3, 4, 5])
def test_gold_flux_and_morphology(gold_ci_images, index):
    image = gold_ci_images[index]
    exact = GOLD_EXACT_FLUX_JY[index]
    assert image.flux_jy == pytest.approx(exact, rel=GOLD_CI_FLUX_TOLERANCE)
    assert image.intensity_nu.shape == (GOLD_CI_SIZE, GOLD_CI_SIZE)
    assert np.all(np.isfinite(image.intensity_nu))
    assert image.intensity_nu.max() > 0.0
    # Every Gold image has a darker shadow than its brightest pixel.
    assert image.intensity_nu.min() < 0.5 * image.intensity_nu.max()
    if index == 2:
        flipped = image.intensity_nu[:, ::-1]
        scale = max(float(image.intensity_nu.max()), 1e-30)
        assert np.max(np.abs(image.intensity_nu - flipped)) / scale < 0.05
    if index == 1:
        flipped = image.intensity_nu[:, ::-1]
        scale = max(float(image.intensity_nu.max()), 1e-30)
        assert np.max(np.abs(image.intensity_nu - flipped)) / scale > 0.01


def test_gold_flux_ordering_matches_published_trend(gold_ci_images):
    fluxes = [gold_ci_images[index].flux_jy for index in (3, 4, 5)]
    assert fluxes[0] > fluxes[1] > fluxes[2]
    assert gold_ci_images[1].flux_jy > gold_ci_images[3].flux_jy
    # Test 5 is the optically thick, vertically extended absorbed disk.
    assert gold_ci_images[5].intensity_nu.min() < 1.0e-3 * gold_ci_images[5].intensity_nu.max()
    assert gold_ci_images[5].intensity_nu.max() < gold_ci_images[4].intensity_nu.max()


def test_far_field_camera_accepts_gold_and_larger_radii():
    geometry = gold_test(1).geometry()
    near = far_field_observer(geometry, 1000.0, 60.0)
    far = far_field_observer(geometry, GOLD_FAR_CAMERA_RADIUS_M, 60.0)
    assert near.r == pytest.approx(1000.0)
    assert far.r == pytest.approx(GOLD_FAR_CAMERA_RADIUS_M)
    with pytest.raises(ValueError, match="far-field"):
        far_field_observer(geometry, 20.0, 60.0)


def test_accumulate_zero_step_is_identity():
    intensity, tau = accumulate_invariant_step(1.2, 0.4, 3.0, 0.5, 0.0)
    assert intensity == 1.2
    assert tau == 0.4


def test_gold_medium_vanishes_outside_cutoff():
    medium = gold_medium(1)
    fluid = medium.fluid_state(0.0, 0.0, 200.0)
    assert fluid.n_e == 0.0
    coeffs = medium.coefficients(fluid, np.array([-1.0, 0.0, 0.0, 1.0]), GOLD_NU_OBS_HZ)
    assert coeffs.j_nu == 0.0
    assert coeffs.alpha_nu == 0.0


def test_gold_render_defaults_to_production_resolution():
    default = inspect.signature(render_gold_test).parameters["size"].default
    assert default == GOLD_PRODUCTION_SIZE
    assert default == 128


class _BrokenMedium:
    def fluid_state(self, x, y, z):
        raise ValueError("broken fluid sample")

    def coefficients(self, fluid, k_cov, nu_hz):
        raise ValueError("broken coefficients")


def test_medium_failures_propagate():
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 200.0, 60.0)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))
    with pytest.raises(ValueError, match="broken fluid sample"):
        integrate_ray(
            geometry,
            state0,
            observer.u,
            _BrokenMedium(),
            r_g_cm=GOLD_MASS_CM,
            nu_obs_hz=GOLD_NU_OBS_HZ,
            r_obs=200.0,
            r_stop=geometry.outer_horizon() + 1.0e-4,
            r_escape=200.0,
            r_emit=80.0,
        )


def test_flat_image_flux_uses_unit_geometric_mass():
    geometry = Geometry(0.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 100.0, 60.0)
    image = render_medium_image(
        observer,
        _ConstantMedium(j_nu=0.0, alpha_nu=0.0),
        size=2,
        fov_m=10.0,
        r_g_cm=1.0,
        distance_cm=100.0,
        nu_obs_hz=1.0,
        workers=1,
    )
    assert np.all(np.isfinite(image.intensity_nu))
    assert image.flux_jy == pytest.approx(0.0)


class _BoundedFlatMedium(_ConstantMedium):
    r_max = 20.0


def test_flat_medium_keeps_positive_emission_cutoff():
    geometry = Geometry(0.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 100.0, 60.0)
    image = render_medium_image(
        observer,
        _BoundedFlatMedium(j_nu=1.0e-4, alpha_nu=0.0),
        size=2,
        fov_m=10.0,
        r_g_cm=1.0,
        distance_cm=100.0,
        nu_obs_hz=1.0,
        workers=1,
    )
    assert image.intensity_nu.max() > 0.0
    assert image.flux_jy > 0.0


def test_distant_camera_ray_reaches_escape():
    geometry = gold_test(2).geometry()
    observer = far_field_observer(geometry, 30000.0, 60.0)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))
    ray = integrate_ray(
        geometry,
        state0,
        observer.u,
        gold_medium(2),
        r_g_cm=GOLD_MASS_CM,
        nu_obs_hz=GOLD_NU_OBS_HZ,
        r_obs=30000.0,
        r_stop=geometry.outer_horizon() + 1.0e-4,
        r_escape=30000.0,
        lam_max=max(2.0e4, 4.0 * 30000.0),
        r_emit=80.0,
    )
    assert ray.stop in {"escape", "capture", "tau_cut"}
    assert ray.intensity_nu > 0.0


class _InnerDomainMedium(_ConstantMedium):
    """Uniform absorber that rejects samples inside the stopping radius."""

    def __init__(self, r_stop: float, spin: float = 0.0):
        super().__init__(j_nu=0.0, alpha_nu=1.0e-16)
        self.r_stop = float(r_stop)
        self.spin = float(spin)
        self.min_radius = inf

    def fluid_state(self, x, y, z):
        radius = kerr_radius(x, y, z, self.spin)
        self.min_radius = min(self.min_radius, radius)
        if radius < self.r_stop:
            raise ValueError(f"sampled inside stopping radius: {radius}")
        return super().fluid_state(x, y, z)


def test_capture_clips_transfer_at_the_inner_stop():
    """A captured ray must not sample or accumulate inside ``r_stop``."""
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 200.0, 60.0)
    r_stop = 10.0
    medium = _InnerDomainMedium(r_stop)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))
    ray = integrate_ray(
        geometry,
        state0,
        observer.u,
        medium,
        r_g_cm=1.0,
        nu_obs_hz=1.0,
        r_obs=200.0,
        r_stop=r_stop,
        r_escape=200.0,
        tau_cut=1.0e6,
    )
    assert ray.stop == "capture"
    assert ray.r_min == pytest.approx(r_stop, abs=1.0e-6)
    assert medium.min_radius >= r_stop
    assert ray.optical_depth > 0.0


def _radial_state(state, radius):
    moved = np.asarray(state, dtype=float).copy()
    current = float(np.linalg.norm(moved[1:4]))
    moved[1:4] *= float(radius) / current
    return moved


def test_solver_failure_uses_last_valid_state_not_historical_rmin(monkeypatch):
    """A later integrator failure must not be rewritten as capture by r_min."""
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 200.0, 90.0)
    r_stop = 10.0
    medium = _ConstantMedium(j_nu=0.0, alpha_nu=0.0)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))
    calls = {"n": 0}

    def fake_solve(_fun, t_span, y0, **_kwargs):
        calls["n"] += 1
        start = np.asarray(y0, dtype=float)
        if calls["n"] == 1:
            inward = _radial_state(start, r_stop + 0.05)
            return SimpleNamespace(
                status=0,
                message="",
                t=np.array([t_span[0], t_span[1]], dtype=float),
                y=np.column_stack([start, inward]),
                sol=lambda t: start + (inward-start)*(t-t_span[0])/(t_span[1]-t_span[0]),
            )
        retreated = _radial_state(start, 50.0)
        return SimpleNamespace(
            status=-1,
            message="forced failure",
            t=np.array([t_span[0], t_span[0] + 0.1], dtype=float),
            y=np.column_stack([start, retreated]),
            sol=lambda t: start + (retreated-start)*(t-t_span[0])/.1,
        )

    monkeypatch.setattr("simularity.transfer.integrator.solve_ivp", fake_solve)
    ray = integrate_ray(
        geometry,
        state0,
        observer.u,
        medium,
        r_g_cm=1.0,
        nu_obs_hz=1.0,
        r_obs=200.0,
        r_stop=r_stop,
        r_escape=200.0,
        tau_cut=1.0e6,
        backend="python",
    )
    assert calls["n"] == 2
    assert ray.r_min == pytest.approx(r_stop + 0.05, abs=1.0e-9)
    assert ray.stop == "solver_failure"


def test_solver_failure_near_horizon_gap_is_not_capture(monkeypatch):
    """A near approach without a crossing is a failure, with accepted steps retained."""
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 200.0, 90.0)
    r_stop = 10.0
    medium = _ConstantMedium(j_nu=0.0, alpha_nu=0.0)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))

    def fake_solve(_fun, t_span, y0, **_kwargs):
        start = np.asarray(y0, dtype=float)
        last = _radial_state(start, r_stop + 5.0e-4)
        return SimpleNamespace(
            status=-1,
            message="forced failure",
            t=np.array([t_span[0], t_span[0] + 0.1], dtype=float),
            y=np.column_stack([start, last]),
            sol=lambda t: start + (last-start)*(t-t_span[0])/.1,
        )

    monkeypatch.setattr("simularity.transfer.integrator.solve_ivp", fake_solve)
    ray = integrate_ray(
        geometry,
        state0,
        observer.u,
        medium,
        r_g_cm=1.0,
        nu_obs_hz=1.0,
        r_obs=200.0,
        r_stop=r_stop,
        r_escape=200.0,
        tau_cut=1.0e6,
        backend="python",
    )
    assert ray.stop == "solver_failure"
    assert ray.r_min == pytest.approx(r_stop + 5e-4)
    assert ray.n_steps == 1


def test_escape_clips_transfer_at_the_camera_sphere():
    """A uniform flat medium must not accumulate past the escape radius."""
    geometry = Geometry(0.0, 0.0, 0.0)
    observer = far_field_observer(geometry, 100.0, 0.0)
    medium = _ConstantMedium(j_nu=0.0, alpha_nu=1.0e-3)
    state0 = launch_state(observer, pinhole_view(0.0, 0.0))
    ray = integrate_ray(
        geometry,
        state0,
        observer.u,
        medium,
        r_g_cm=1.0,
        nu_obs_hz=1.0,
        r_obs=100.0,
        r_stop=0.0,
        r_escape=100.0,
        tau_cut=1.0e6,
    )
    assert ray.stop == "escape"
    # Centre ray crosses the diameter, path length 200. Affine conversion
    # uses unit r_g, unit mass and unit observed frequency.
    assert ray.optical_depth == pytest.approx(0.2, rel=1e-3)

class _InfallAbsorber:
    def __init__(self, mass):
        self.mass = mass

    def fluid_state(self, x, y, z):
        s = sqrt(2*self.mass/hypot(x,y,z))
        return FluidState(x,y,z,np.array([1+s*s/(1+s), -s, 0., 0.]), n_e=1.)

    def coefficients(self, fluid,k,nu):
        return TransferCoefficients(0.,1.)


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("mass", [1., .01, .001])
def test_infall_depth_converges_at_coordinate_scales(backend, mass):
    from simularity.ks.camera import CartesianObserver
    from simularity.bl.observer.observer import Event
    from simularity.transfer.backend import native_available

    if backend == "cpp" and not native_available():
        pytest.skip("native backend not built")
    obs = CartesianObserver.from_bl(Event(mass,0.,6*mass,pi/2), "static")
    ray = integrate_ray(Geometry(mass), launch_state(obs,obs.pointing()), obs.u,
                        _InfallAbsorber(mass), r_g_cm=1., nu_obs_hz=1.,
                        r_obs=obs.r, r_stop=2.0001*mass, tau_cut=100.,
                        n_sub=32, observer=obs, backend=backend)
    def primitive(r):
        return r+4*sqrt(r/2)+4*log(sqrt(r/2)-1)
    assert ray.stop == "capture"
    assert ray.r_min/mass == pytest.approx(2.0001, abs=1e-8)
    assert ray.optical_depth == pytest.approx(primitive(6)-primitive(2.0001), rel=1e-4)


class _OpaqueForeground(_ConstantMedium):
    def __init__(self):
        super().__init__(0., 1e6)

    def coefficients(self, fluid, k_cov, nu_hz):
        return TransferCoefficients(1e6 if fluid.x < 9.9999 else 0., 1e6)


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("n_sub", [1,4,16,1024])
def test_cutoff_does_not_sample_bright_source_behind_foreground(backend,n_sub):
    from simularity.ks.camera import CartesianObserver
    from simularity.bl.observer.observer import Event
    from simularity.transfer.backend import native_available

    if backend == "cpp" and not native_available():
        pytest.skip("native backend not built")
    obs = CartesianObserver.from_bl(Event(0.,0.,10.,pi/2),"static")
    ray = integrate_ray(Geometry(0.),launch_state(obs,obs.pointing()),obs.u,
                        _OpaqueForeground(), r_g_cm=1., nu_obs_hz=1., r_obs=10.,
                        r_stop=0., tau_cut=30.,n_sub=n_sub,observer=obs,backend=backend)
    assert ray.stop == "tau_cut"
    assert ray.optical_depth == pytest.approx(30.)
    assert ray.r_min == pytest.approx(9.99997,abs=1e-10)
    assert ray.intensity_nu == 0.


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_cutoff_at_nonzero_affine_time_keeps_relative_precision(backend):
    """An opaque interval after a vacuum path must not lose its short length."""
    from simularity.ks.camera import CartesianObserver
    from simularity.bl.observer.observer import Event
    from simularity.transfer.backend import native_available

    if backend == "cpp" and not native_available():
        pytest.skip("native backend not built")
    obs = CartesianObserver.from_bl(Event(0.,0.,100.,pi/2),"static")
    common = dict(r_g_cm=1., nu_obs_hz=1., r_obs=100., r_stop=0.,
                  observer=obs, backend=backend, r_emit=90.)
    medium = _ConstantMedium(1e6, 1e6)
    # The vacuum/emitter boundary is known, so both the cutoff position and
    # the difference between two cuts follow the exact constant-opacity path.
    results = [
        integrate_ray(Geometry(0.), launch_state(obs,obs.pointing()), obs.u,
                      medium, tau_cut=cut, **common)
        for cut in (15., 30.)
    ]
    for ray, cut in zip(results, (15.,30.)):
        assert ray.stop == "tau_cut"
        assert ray.optical_depth == pytest.approx(cut, abs=1e-12)
        assert ray.intensity_nu == pytest.approx(-np.expm1(-cut), abs=1e-12)
        assert ray.r_min == pytest.approx(90. - cut/1e6, abs=1e-10)
    assert results[0].r_min - results[1].r_min == pytest.approx(15e-6, abs=1e-10)


class _SmoothCutoffMedium(_ConstantMedium):
    def __init__(self):
        super().__init__(0., 0.)

    def coefficients(self, fluid, k_cov, nu_hz):
        alpha = (30 / 1.98) / (1e-4 + 10 - fluid.x)
        return TransferCoefficients(alpha, alpha)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_cutoff_safeguards_slowly_contracting_opacity(backend):
    """A steep smooth absorber has an independent analytic cutoff distance."""
    from simularity.ks.camera import CartesianObserver
    from simularity.bl.observer.observer import Event
    from simularity.transfer.backend import native_available

    if backend == "cpp" and not native_available():
        pytest.skip("native backend not built")
    obs = CartesianObserver.from_bl(Event(0., 0., 10., pi/2), "static", t=100.)
    ray = integrate_ray(Geometry(0.), launch_state(obs, obs.pointing()), obs.u,
                        _SmoothCutoffMedium(), r_g_cm=1., nu_obs_hz=1.,
                        r_obs=10., r_stop=0., tau_cut=30., lam_max=.03,
                        n_sub=1, observer=obs, backend=backend)
    # tau(s)=(30/1.98)*log(1+s/1e-4); the source function j/alpha=1.
    expected_distance = 1e-4 * np.expm1(1.98)
    assert ray.stop == "tau_cut"
    assert ray.optical_depth == pytest.approx(30., abs=1e-12)
    assert ray.intensity_nu == pytest.approx(-np.expm1(-30.), abs=1e-12)
    assert 10. - ray.r_min == pytest.approx(expected_distance, rel=5e-4)
