"""Physics checks and small offline renders for the analytic radio jet."""

from dataclasses import replace
import math

import numpy as np
import pytest

from simularity.ks.camera import pinhole_view
from simularity.ks.geometry import Geometry, metric
from simularity.ks.backend import native_module
from simularity.manifest import load_archive, require_fields
from simularity.transfer.backend import native_available, native_camera, native_medium
from simularity.transfer.camera import far_field_observer
from simularity.transfer.integrator import integrate_ray, launch_state
from simularity.transfer.jet import (
    RADIO_FREQUENCIES_HZ,
    JET_MODEL,
    JetRenderConfig,
    ParabolicJetMedium,
    ParabolicJetPlasma,
    _static_jet_frame,
    save_jet_archive,
)
from simularity.transfer.jet_cli import main
from simularity.transfer.units import gravitational_radius_cm_from_msun, M87_MASS_MSUN


def _point_on_surface(plasma, height_m, fraction):
    psi = fraction * plasma.psi_edge
    rho = math.sqrt(psi**2 + 2.0 * psi * abs(height_m))
    mass = plasma.geometry.M
    return (rho * mass, 0.0, height_m * mass)


@pytest.mark.parametrize("mass,spin", [(1.0, 0.94), (2.0, -0.94), (0.1, 0.0)])
@pytest.mark.parametrize("height_m", [10.0, 100.0, -500.0, 900.0])
def test_parabolic_streamline_and_kerr_fluid_invariants(mass, spin, height_m):
    plasma = ParabolicJetPlasma(Geometry(mass, spin * mass), r_max=1000.0)
    x, y, z = _point_on_surface(plasma, height_m, 0.75)
    f = plasma.fluid_state(x, y, z)
    g = metric(plasma.geometry, x, y, z)
    assert f.n_e > 0.0 and f.theta_e > 0.0 and f.u_up[0] > 0.0
    assert plasma.flux_label(x / mass, z / mass) == pytest.approx(0.75 * plasma.psi_edge)
    assert float(f.u_up @ g @ f.u_up) == pytest.approx(-1.0, abs=1.0e-12)
    assert float(f.u_up @ g @ f.b_up) == pytest.approx(0.0, abs=1.0e-10)
    # Flux surface tangency holds also in KS coordinate-space: dR/d|z|=psi/R.
    assert f.u_up[3] * height_m > 0.0
    assert f.u_up[1] / abs(f.u_up[3]) == pytest.approx(0.75 * plasma.psi_edge / (x / mass), abs=1.0e-12)
    # The measured magnetic invariant B^2-E^2 is positive and unaffected
    # by the chosen parallel boost. Use the independent analytic field norm.
    radius = math.hypot(x, z) / mass
    q = (x / mass) * plasma.omega_f_m
    g2 = 0.5 * (1.0 + abs(height_m) / radius)
    field_scale = 2.0 * plasma.b0 * plasma.r_ref / (radius + abs(height_m))
    expected = field_scale**2 * (g2 + q*q * (1.0 - g2))
    assert float(f.b_up @ g @ f.b_up) == pytest.approx(expected, rel=1.0e-11, abs=0.0)


def test_floor_free_sheath_has_exact_vacuum_and_bipolar_symmetry():
    plasma = ParabolicJetPlasma(Geometry(1.0, 0.94), r_max=100.0)
    medium = ParabolicJetMedium(plasma)
    for point in (
        (0.0, 0.0, 30.0),  # axis
        _point_on_surface(plasma, 30.0, 0.1),  # inner funnel
        _point_on_surface(plasma, 30.0, 1.1),  # outside last surface
        _point_on_surface(plasma, 3.0, 0.75),  # launch mask
        _point_on_surface(plasma, 101.0, 0.75),  # radial cutoff
    ):
        state = medium.fluid_state(*point)
        assert state.n_e == state.theta_e == 0.0
        assert np.all(state.b_up == 0.0)
        g = metric(plasma.geometry, *point)
        assert float(state.u_up @ g @ state.u_up) == pytest.approx(-1.0)
        coeff = medium.coefficients(state, np.array([-1.0, 1.0, 0.0, 0.0]), 230e9)
        assert coeff.j_nu == coeff.alpha_nu == 0.0
    north = plasma.fluid_state(*_point_on_surface(plasma, 30.0, 0.75))
    south = plasma.fluid_state(*_point_on_surface(plasma, -30.0, 0.75))
    assert north.n_e == pytest.approx(south.n_e)
    assert north.theta_e == pytest.approx(south.theta_e)
    assert north.u_up[3] == pytest.approx(-south.u_up[3])


def test_poloidal_doppler_ratio_and_signed_field_rotation():
    plasma = ParabolicJetPlasma(Geometry(1.0, 0.94))
    x, y, z = _point_on_surface(plasma, 50.0, 0.75)
    g = metric(plasma.geometry, x, y, z)
    state = plasma.fluid_state(x, y, z)
    psi = 0.75 * plasma.psi_edge
    observer, ep, ephi = _static_jet_frame(g, x, y, z, x, psi)
    # Future null directions to/from the local observer along the poloidal
    # axis. Their frequency shifts must obey the relativistic Doppler ratio
    # for the analytically prescribed drift plus injection velocity.
    k_approach = g @ (observer + ep)
    k_recede = g @ (observer - ep)
    delta_approach = 1.0 / -float(k_approach @ state.u_up)
    delta_recede = 1.0 / -float(k_recede @ state.u_up)
    q = x * plasma.omega_f_m
    g2 = 0.5 * (1.0 + z / math.hypot(x, z))
    expected_vp = q*q * math.sqrt(g2) / (g2 + q*q)
    expected_vp += (
        plasma.parallel_beta * math.sqrt(1.0 - q*q*g2/(g2+q*q))
        * math.sqrt(g2/(g2+q*q))
    )
    expected_ratio = (1.0 + expected_vp) / (1.0 - expected_vp)
    assert delta_approach / delta_recede == pytest.approx(expected_ratio, rel=1e-12)
    assert expected_ratio > 10.0
    # A spin reversal changes the sign of rotation without changing the
    # outward poloidal drift or thermodynamic profile.
    reversed_plasma = replace(plasma, geometry=Geometry(1.0, -0.94))
    rev = reversed_plasma.fluid_state(x, y, z)
    gr = metric(reversed_plasma.geometry, x, y, z)
    u0r, epr, ephir = _static_jet_frame(gr, x, y, z, x, psi)
    assert float(state.u_up @ g @ ep) / -float(state.u_up @ g @ observer) == pytest.approx(
        float(rev.u_up @ gr @ epr) / -float(rev.u_up @ gr @ u0r), rel=1e-12
    )
    assert float(state.u_up @ g @ ephi) / -float(state.u_up @ g @ observer) == pytest.approx(
        -float(rev.u_up @ gr @ ephir) / -float(rev.u_up @ gr @ u0r), rel=1e-12
    )


@pytest.mark.skipif(not native_available(), reason="requires native transfer engine")
def test_actual_jet_limb_profile_and_quadrature_convergence():
    plasma = ParabolicJetPlasma(Geometry(1.0, 0.94), r_max=100.0, n_e0=100.0)
    medium = ParabolicJetMedium(plasma)
    radius, height = 200.0, 40.0
    xs = plasma.jet_radius(height) * np.array([-1.1, -0.8, 0.0, 0.8, 1.1])
    ys = np.full_like(xs, height)
    camera = native_camera(far_field_observer(plasma.geometry, radius, 90.0))
    native = native_module()
    cpp_medium = native_medium(medium)

    def trace(n_sub):
        return native.render_transfer_batch(
            camera, xs/radius, ys/radius, cpp_medium,
            r_g_cm=gravitational_radius_cm_from_msun(M87_MASS_MSUN),
            nu_obs_hz=230e9, workers=1,
            r_stop=plasma.geometry.outer_horizon() + 1e-4,
            r_emit=plasma.r_max, n_sub=n_sub,
        )

    coarse = trace(2)
    fine = trace(4)
    bright = np.asarray(fine["intensity_nu"])
    depth = np.asarray(fine["optical_depth"])
    assert bright[2] > 0.0
    assert bright[1] > 1.5 * bright[2] and bright[3] > 1.5 * bright[2]
    assert bright[0] == bright[4] == 0.0
    assert np.max(depth) < 0.01  # explicitly in the optically thin regime
    np.testing.assert_allclose(coarse["intensity_nu"], bright, rtol=2e-4, atol=0.0)
    np.testing.assert_allclose(coarse["optical_depth"], depth, rtol=2e-4, atol=0.0)


@pytest.mark.skipif(not native_available(), reason="requires native transfer engine")
def test_same_jet_ray_python_native_parity():
    plasma = ParabolicJetPlasma(Geometry(1.0, 0.94), r_max=100.0)
    medium = ParabolicJetMedium(plasma)
    observer = far_field_observer(plasma.geometry, 120.0, 60.0)
    state = launch_state(observer, pinhole_view(0.0, 20.0/120.0))
    options = dict(
        r_g_cm=gravitational_radius_cm_from_msun(M87_MASS_MSUN), nu_obs_hz=230e9,
        r_obs=120.0, r_stop=plasma.geometry.outer_horizon()+1e-4,
        r_escape=120.0, n_sub=4, r_emit=100.0, observer=observer,
    )
    py = integrate_ray(plasma.geometry, state, observer.u, medium, backend="python", **options)
    cpp = integrate_ray(plasma.geometry, state, observer.u, medium, backend="cpp", **options)
    assert py.stop == cpp.stop == "escape"
    assert py.intensity_nu > 0.0 and py.optical_depth > 0.0
    assert cpp.intensity_nu == pytest.approx(py.intensity_nu, rel=1e-6, abs=0.0)
    assert cpp.optical_depth == pytest.approx(py.optical_depth, rel=1e-6, abs=0.0)


@pytest.mark.skipif(not native_available(), reason="requires native transfer engine")
def test_three_frequency_actual_archives_and_approaching_jet(tmp_path):
    plasma = ParabolicJetPlasma(Geometry(1.0, 0.94), r_max=100.0)
    images = []
    depths = []
    for freq in RADIO_FREQUENCIES_HZ:
        config = JetRenderConfig(
            size=3, freq_hz=freq, plasma=plasma, camera_radius=120.0,
            inclination_deg=60.0, fov_m=60.0, n_sub=2, workers=1, backend="cpp",
        )
        archive_path = tmp_path / f"{freq:g}" / "fields.npz"
        image = save_jet_archive(config, archive_path)
        archive = load_archive(archive_path)
        assert archive.capabilities == ("volumetric_synchrotron",)
        require_fields(archive, ("specific_intensity_cgs", "optical_depth"))
        assert archive.manifest["physical_scale"]["freq_hz"] == freq
        assert archive.config["scene"] == JET_MODEL
        assert archive.config["jet"]["n_sub"] == config.n_sub
        angular_fov = math.radians(archive.config["fov"])
        assert 2.0 * archive.config["r"] * math.tan(angular_fov/2.0) == pytest.approx(config.fov_m)
        intensity = archive.arrays["specific_intensity_cgs"]
        tau = archive.arrays["optical_depth"]
        assert intensity.shape == tau.shape == (3, 3)
        assert intensity[0, 1] > 2.0 * intensity[2, 1] > 0.0  # approaching vs receding
        assert np.all(np.isfinite(intensity)) and np.all(tau >= 0.0)
        np.testing.assert_array_equal(intensity, image.image.intensity_nu)
        np.testing.assert_array_equal(tau, image.image.optical_depth)
        assert image.image.nu_obs_hz == freq
        assert image.image.flux_jy > 0.0
        images.append(intensity)
        depths.append(tau)
        with pytest.raises(FileExistsError):
            save_jet_archive(config, archive_path)
    assert not np.array_equal(images[0], images[1]) and not np.array_equal(images[1], images[2])
    assert depths[0][0,1] > depths[1][0,1] > depths[2][0,1] > 0.0


def test_validation_rejects_incomplete_or_nonphysical_setup(tmp_path):
    plasma = ParabolicJetPlasma(Geometry(1.0, 0.94), r_max=1000.0)
    for kwargs in ({"freq_hz": 0.0}, {"size": 0}, {"camera_radius": 1000.0}, {"kappa": 3.0}, {"n_sub": 0}):
        options = {"size": 3, "freq_hz": 43e9, "plasma": plasma, "backend": "python", **kwargs}
        with pytest.raises(ValueError):
            JetRenderConfig(**options)
    for kwargs in ({"z_min": 1.8}, {"parallel_beta": 1.0}, {"sheath_inner_flux": 0.0}):
        with pytest.raises(ValueError):
            replace(plasma, **kwargs)
    with pytest.raises(SystemExit) as exc:
        main(["--freq-ghz", "43", "--output", str(tmp_path / "fields.npz")])
    assert exc.value.code != 0 and not (tmp_path / "fields.npz").exists()
    config = JetRenderConfig(3, 43e9, plasma, backend="python")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="sidecar"):
        save_jet_archive(config, tmp_path / "fields.npz")
