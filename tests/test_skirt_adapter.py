"""SKIRT adapter tests: native contract, physical arrays and UI boundary."""

from pathlib import Path
import hashlib
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from simularity.experiments import skirt
from simularity.experiments.skirt_products import (
    ARCSEC_PER_RAD, BUNIT, SED_UNIT, import_cube,
)


def parameters(**overrides):
    return dict(skirt.defaults(), **{
        "packets": 100_000, "radial_cells": 40, "vertical_cells": 40,
        "pixels_x": 4, "pixels_y": 3, "wavelength_count": 3,
        **overrides,
    })


def test_native_bundle_relocatable_and_tamper_fails(tmp_path):
    run = skirt.export_experiment(parameters(), tmp_path / "a")
    cfg = ET.fromstring(run.read_bytes())
    assert cfg.tag == "skirt-simulation-hierarchy" and cfg.get("format") == "9"
    sim = cfg.find("MonteCarloSimulation")
    assert sim.get("simulationMode") == "ExtinctionOnly"
    assert sim.find(".//BlackBodySED").get("temperature") == "5000 K"
    assert sim.find(".//OpticalDepthMaterialNormalization").get("opticalDepth") == "0.5"
    assert sim.find(".//FullInstrument").get("numPixelsX") == "4"
    assert sim.find(".//LogWavelengthGrid").get("numWavelengths") == "3"
    assert "filename" not in run.read_text()
    old = run.parent
    root = old.rename(tmp_path / "moved")
    doc = skirt.load_experiment(root / skirt.META_NAME)
    assert doc["sha256"] == hashlib.sha256((root / skirt.NATIVE_NAME).read_bytes()).hexdigest()
    assert doc["expected_core_sha256"] == skirt.CORE_SHA256
    with pytest.raises(FileExistsError):
        skirt.export_experiment(parameters(), root)
    (root / skirt.NATIVE_NAME).write_bytes(b"<tampered/>")
    with pytest.raises(ValueError, match="match"):
        skirt.load_experiment(root / skirt.META_NAME)


def test_dust_free_and_draft(tmp_path):
    cfg = ET.fromstring(skirt.native_xml(parameters(dust_tau=0)))
    sim = cfg.find("MonteCarloSimulation")
    assert sim.get("simulationMode") == "NoMedium"
    assert sim.find("mediumSystem") is None
    d = skirt.make_draft(parameters(packets="incomplete"))
    path = tmp_path / "draft.json"
    from simularity.experiments.grite import json_bytes
    path.write_bytes(json_bytes(d))
    assert skirt.read_draft(path) == d
    with pytest.raises(ValueError):
        skirt.export_experiment(d["parameters"], tmp_path / "bad")


@pytest.mark.parametrize("bad", [
    {"packets": None}, {"pixels_x": True}, {"pixels_y": 1},
    {"distance": 0.1}, {"dust_tau": -1}, {"dust_tau": float("nan")},
    {"wavelength_min": 1.5, "wavelength_max": 0.8},
    {"wavelength_count": 2, "wavelength_min": .2, "wavelength_max": 3},
    {"pixels_x": 2048, "pixels_y": 2048, "wavelength_count": 128},
    {"outer_radius": 10}, {"unknown": 0},
])
def test_invalid_fields_rejected(bad):
    with pytest.raises(ValueError):
        skirt.native_xml(parameters(**bad))


def fixture(root, p=None, *, unit=BUNIT, sed_ratio=1.0, flip_wave=False, negative=False):
    from astropy.io import fits
    if p is None:
        p = parameters()
    nx, ny, nz = p["pixels_x"], p["pixels_y"], p["wavelength_count"]
    values = np.arange(1, 1 + nx * ny * nz, dtype=np.float32).reshape(nz, ny, nx)
    if negative:
        values[0, 0, 0] = -1
    wavelengths = np.geomspace(p["wavelength_min"], p["wavelength_max"], nz)
    dx = 2 * math.atan(p["fov_x"] / p["distance"] / 1e6 / nx / 2) * ARCSEC_PER_RAD
    dy = 2 * math.atan(p["fov_y"] / p["distance"] / 1e6 / ny / 2) * ARCSEC_PER_RAD
    header = fits.Header()
    header["ORIGIN"] = "SKIRT simulation"
    header["BUNIT"] = unit
    for index, n, step in ((1, nx, dx), (2, ny, dy)):
        header[f"CUNIT{index}"] = "arcsec"
        header[f"CTYPE{index}"] = " "
        header[f"CRPIX{index}"] = (n + 1) / 2
        header[f"CRVAL{index}"] = 0.0
        header[f"CDELT{index}"] = step
    header["CUNIT3"] = "micron"
    header["DISTUNIT"] = "Mpc"
    header["DISTLUMI"] = header["DISTANGD"] = p["distance"]
    header["REDSHIFT"] = header["CROTA2"] = header["CROTA3"] = 0.0
    header["CROTA1"] = p["inclination"]
    wave = wavelengths[::-1] if flip_wave else wavelengths
    table = fits.TableHDU.from_columns([fits.Column(name="GRID_POINTS", format="E16.9", unit="micron", array=wave)])
    table.header["EXTNAME"] = "Z-axis coordinate values"
    path = root / skirt.FITS_NAME
    fits.HDUList([fits.PrimaryHDU(values, header=header), table]).writeto(path)
    sed = root / skirt.SED_NAME
    with sed.open("w", encoding="ascii") as h:
        h.write(f'# SED at inclination {p["inclination"]} deg, azimuth 0 deg, distance {p["distance"]} Mpc\n')
        h.write("# column 1: wavelength; lambda (micron)\n# column 2: total flux; F_lambda (W/m2/micron)\n")
        np.savetxt(h, np.column_stack((wavelengths, values.astype(float).sum(axis=(1, 2)) * dx * dy * sed_ratio)), fmt="%.12e")
    return path, sed, values


def test_spectral_axes_aperture_energy_and_display_orientation(tmp_path):
    p = parameters()
    run = skirt.export_experiment(p, tmp_path / "bundle")
    path, sed, original = fixture(tmp_path, p, sed_ratio=2.0)
    cube = import_cube(path, sed=sed, experiment=run.parent / skirt.META_NAME)
    np.testing.assert_array_equal(cube.surface_brightness, original)
    assert cube.surface_brightness.shape == (3, 3, 4)
    np.testing.assert_array_equal(cube.project(0).image, original[0, ::-1, :])
    assert cube.project(1).units == BUNIT
    assert 0 < cube.aperture_energy_flux
    np.testing.assert_allclose(cube.aperture_flux_density, cube.total_flux_density / 2, rtol=1e-8)
    assert cube.pixel_width_arcsec != cube.pixel_height_arcsec
    assert cube.compatible_input_sha256 is not None
    assert cube.declared_revision == skirt.SKIRT_REVISION
    assert cube.fits_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.all(np.diff(cube.wavelength_micron) > 0)
    assert cube.wavelength_edges_micron.size == cube.wavelength_micron.size + 1
    unpaired = import_cube(path)
    assert unpaired.compatible_input_sha256 is None and unpaired.sed_sha256 is None
    with pytest.raises(ValueError, match="edges"):
        _ = unpaired.aperture_energy_flux


@pytest.mark.parametrize("bad", [
    {"unit": "Jy/pixel"}, {"flip_wave": True}, {"negative": True}, {"sed_ratio": .9},
])
def test_reject_bad_products(tmp_path, bad):
    path, sed, _ = fixture(tmp_path, **bad)
    with pytest.raises(ValueError):
        import_cube(path, sed=sed)


def test_manifest_geometry_mismatch(tmp_path):
    run = skirt.export_experiment(parameters(), tmp_path / "bundle")
    path, sed, _ = fixture(tmp_path, parameters(distance=20.0))
    with pytest.raises(ValueError, match="axes"):
        import_cube(path, sed=sed, experiment=run.parent / skirt.META_NAME)
    raw = sed.read_text().replace(SED_UNIT, "Jy")
    sed.write_text(raw)
    with pytest.raises(ValueError, match="SED"):
        import_cube(path, sed=sed)


def test_gui_skirt_roundtrip(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from simularity.viewer.qt.window import ViewerWindow
    from PIL import Image
    app = QApplication.instance() or QApplication([])
    window = ViewerWindow()
    panel = window.skirt_panel
    assert window.tabs.indexOf(panel) >= 0
    window.tabs.setCurrentWidget(panel)
    with pytest.raises(ValueError):
        panel.export(tmp_path / "bad")
    p = parameters()
    for k, v in p.items():
        panel.edits[k].setText(str(v))
    panel.save_draft(tmp_path / "draft.json")
    panel.edits["packets"].setText("broken")
    panel.open_draft(tmp_path / "draft.json")
    path = panel.export(tmp_path / "gui")
    other = skirt.export_experiment(p, tmp_path / "headless")
    assert path.read_bytes() == other.read_bytes()
    fits, sed, _ = fixture(tmp_path, p, sed_ratio=1.1)
    panel.import_result(fits, sed=sed, experiment=path.parent / skirt.META_NAME)
    app.processEvents()
    panel.wavelength.setValue(2)
    assert panel.image._rgb.shape == (3, 4, 3)
    assert "execution unverified" in panel.caption.text()
    assert "micron" in panel.caption.text()
    png = tmp_path / "plane.png"
    panel.export_png(png)
    assert Image.open(png).size == (4, 3)
    window.close()

def test_reject_unmatched_observer_even_if_same_angular_grid(tmp_path):
    p = parameters()
    run = skirt.export_experiment(p, tmp_path / "bundle")
    path, sed, _ = fixture(tmp_path, parameters(inclination=30.0))
    with pytest.raises(ValueError, match="axes"):
        import_cube(path, sed=sed, experiment=run.parent / skirt.META_NAME)
    sed.write_text(sed.read_text().replace("inclination 30.0", "inclination 75.0"))
    with pytest.raises(ValueError, match="observer"):
        import_cube(path, sed=sed)


@pytest.mark.parametrize("matrix", [
    {"PC1_1": 2.0, "PC2_2": 3.0},  # changes solid angle sixfold
    {"CD1_1": 4.0, "CD2_2": 9.0, "CD3_3": 1.0},
    {"PC1_2": 0.5},  # shear
    {"PC1_1": 0.0, "PC1_2": -1.0, "PC2_1": 1.0, "PC2_2": 0.0},
    {"PC1_3": 0.25},  # spatial/spectral coupling
    {"CD3_2": 0.25},
    {"PC1_1": 1.0, "PC2_2": 1.0, "PC3_3": 1.0},  # explicit identity is non-native
    {"PC1_1A": 1.0},  # alternate WCS
    {"CD1_1B": 1.0},
    {"PC001001": 2.0},  # legacy matrix spelling
    {"PC1_1": "invalid"},
    {"PC1_1": "NaN"},
    {"CD1_1": "Inf"},
    {"PC0_1": None},
])
def test_reject_nonnative_fits_axis_matrix(tmp_path, matrix):
    from astropy.io import fits

    p = parameters()
    run = skirt.export_experiment(p, tmp_path / "bundle")
    path, sed, _ = fixture(tmp_path, p, sed_ratio=6.0)
    with fits.open(path, mode="update") as hdus:
        for key, value in matrix.items():
            hdus[0].header[key] = value
    with pytest.raises(ValueError, match="PC/CD axis matrix"):
        import_cube(path)
    with pytest.raises(ValueError, match="PC/CD axis matrix"):
        import_cube(path, sed=sed, experiment=run.parent / skirt.META_NAME)


def test_pc_scaling_would_change_physical_aperture_area(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS

    p = parameters()
    run = skirt.export_experiment(p, tmp_path / "bundle")
    path, sed, original = fixture(tmp_path, p)
    manifest = run.parent / skirt.META_NAME
    native = import_cube(path, sed=sed, experiment=manifest)
    with fits.open(path) as hdus:
        header = hdus[0].header.copy()
    expected_area = abs(np.linalg.det(WCS(header, naxis=2).pixel_scale_matrix))
    np.testing.assert_allclose(native.pixel_area_arcsec2, expected_area, rtol=1e-12)
    np.testing.assert_allclose(native.aperture_flux_density,
                               original.astype(float).sum(axis=(1, 2)) * expected_area,
                               rtol=1e-12)
    np.testing.assert_allclose(native.aperture_flux_density, native.total_flux_density, rtol=1e-11)
    assert native.compatible_input_sha256 is not None

    with fits.open(path, mode="update") as hdus:
        hdus[0].header["PC1_1"] = 2.0
        hdus[0].header["PC2_2"] = 3.0
        header = hdus[0].header.copy()
    transformed_area = abs(np.linalg.det(WCS(header, naxis=2).pixel_scale_matrix))
    np.testing.assert_allclose(transformed_area, expected_area * 6, rtol=1e-12)
    # Even if the SED agrees with the changed WCS, the bounded native importer
    # must refuse the alternate geometry instead of treating it as a crop.
    with sed.open("w", encoding="ascii") as stream:
        stream.write(f'# SED at inclination {p["inclination"]} deg, azimuth 0 deg, distance {p["distance"]} Mpc\n')
        stream.write("# column 1: wavelength; lambda (micron)\n# column 2: total flux; F_lambda (W/m2/micron)\n")
        total = original.astype(float).sum(axis=(1, 2)) * transformed_area
        np.savetxt(stream, np.column_stack((native.wavelength_micron, total)), fmt="%.12e")
    with pytest.raises(ValueError, match="PC/CD axis matrix"):
        import_cube(path, sed=sed, experiment=manifest)
