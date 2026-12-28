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
        options = {"size": 3, "freq_hz": 43e9, "plasma": plasma, "backend": "cpp", **kwargs}
        with pytest.raises(ValueError):
            JetRenderConfig(**options)
    for kwargs in ({"z_min": 1.8}, {"parallel_beta": 1.0}, {"sheath_inner_flux": 0.0}):
        with pytest.raises(ValueError):
            replace(plasma, **kwargs)
    with pytest.raises(SystemExit) as exc:
        main(["--freq-ghz", "43", "--output", str(tmp_path / "fields.npz")])
    assert exc.value.code != 0 and not (tmp_path / "fields.npz").exists()
    config = JetRenderConfig(3, 43e9, plasma, backend="cpp")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="sidecar"):
        save_jet_archive(config, tmp_path / "fields.npz")
