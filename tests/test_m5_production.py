"""Suite helpers, report writing and a tiny C++ display integration."""

from math import radians
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from simularity.bl.observer.observer import Event
from simularity.ks.backend import BACKEND_CPP
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc
from simularity.disc.display import png_is_valid
from simularity.disc.observables import trace_disc_image
from simularity.disc.production import (
    INCLINATIONS,
    SPINS,
    camera_for,
    configuration_matrix,
    disc_for,
    draw_line_profiles,
    render_configuration_figures,
    spectrum_metrics,
    write_markdown,
)


def test_configuration_matrix_covers_required_spins_and_inclinations():
    rows = configuration_matrix()
    assert len(rows) == len(SPINS) * len(INCLINATIONS)
    spins = {row["a_star"] for row in rows}
    inclinations = {row["inclination"] for row in rows}
    assert spins == {0.0, 0.7, 0.998, -0.9}
    assert inclinations == {"face_on", "moderate", "edge_on"}
    names = [row["name"] for row in rows]
    assert len(names) == len(set(names))
    face = next(row for row in rows if row["name"] == "a0_face_on")
    camera = camera_for(face)
    assert camera.on_axis
    disc = disc_for(face)
    assert disc.a_star == 0.0
    assert disc.r_out == face["r_out"]


def test_spectrum_metrics_and_line_profile_figure(tmp_path):
    camera = CartesianObserver.from_bl(Event(1.0, 0.0, 40.0, radians(60.0), 0.0), "static")
    disc = ThinDisc(1.0, 0.0, 20.0)
    hit_map = trace_disc_image(
        camera, disc, 8, 8, np.deg2rad(50.0), backend=BACKEND_CPP, rtol=1e-8, atol=1e-10
    )
    metrics = spectrum_metrics(hit_map, disc)
    assert metrics["g_min"] is not None
    assert metrics["line_flux"] > 0.0
    path = tmp_path / "profiles.png"
    draw_line_profiles(
        [{"label": "schw", "energy": metrics["energy"], "energy_flux": metrics["energy_flux"]}],
        path,
    )
    assert png_is_valid(path)


def test_render_configuration_figures_write_valid_pngs(tmp_path):
    camera = CartesianObserver.from_bl(Event(1.0, 0.7, 40.0, radians(60.0), 0.0), "static")
    disc = ThinDisc(1.0, 0.7, 20.0)
    hit_map = trace_disc_image(
        camera, disc, 8, 8, np.deg2rad(50.0), backend=BACKEND_CPP, rtol=1e-8, atol=1e-10
    )
    figures = render_configuration_figures(hit_map, disc, tmp_path, "demo")
    for path in figures["paths"].values():
        assert png_is_valid(path)
        with Image.open(path) as image:
            assert image.size == (8, 8)
    assert figures["chroma_span"] >= 0.0
    assert figures["display"]["scaling"]["mode"] == "mass_accretion"
    assert figures["display"]["scaling"]["M_solar"] == pytest.approx(10.0)
    assert figures["display"]["scaling"]["mdot_eddington"] == pytest.approx(0.1)
    assert figures["display"]["brightness_mode"] == "visible"
    assert "rgb_physical" not in figures["paths"]


def test_write_markdown_includes_validation_table(tmp_path):
    payload = {
        "hardware": {
            "cpu_model": "test-cpu",
            "logical_cores": 4,
            "workers": 4,
            "platform": "test",
            "python": "3.12",
            "compiler": {"version": "g++"},
            "git_revision": "abc",
        },
        "backend": "cpp",
        "rtol": 1e-10,
        "atol": 1e-12,
        "size": 512,
        "M_solar": 10.0,
        "mdot_eddington": 0.1,
        "brightness": "visible",
        "matrix": [
            {
                "name": "a0_moderate",
                "a_star": 0.0,
                "theta_deg": 60.0,
                "timing": {"n_hit": 10, "wall_seconds": 0.1},
                "metrics": {
                    "g_min": 0.5,
                    "g_max": 1.2,
                    "line_peak_kev": 7.1,
                    "line_flux": 1.0e-4,
                },
                "figures": {
                    "chroma_span": 0.4,
                    "paths": {
                        "rgb": str(tmp_path / "a0_moderate_rgb.png"),
                        "feka": str(tmp_path / "a0_moderate_feka.png"),
                    },
                },
            }
        ],
        "validation": [
            {"name": "png figures valid", "value": 1, "limit": 1, "passed": True}
        ],
        "convergence": {
            "config": "a0.7_moderate",
            "passed": True,
            "rows": [
                {
                    "size": 16,
                    "line_flux": 1.0e-4,
                    "line_peak_kev": 7.0,
                    "timing": {"wall_seconds": 0.2},
                }
            ],
        },
        "benchmarks": [
            {
                "config": "a0_moderate",
                "size": 8,
                "python": {"wall_seconds": 2.0, "core_hours": 0.001},
                "cpp": {"wall_seconds": 0.1, "core_hours": 0.0001},
                "wall_speedup": 20.0,
                "core_speedup": 10.0,
                "hit_match": True,
                "g_max_abs": 1.0e-9,
            }
        ],
        "figures": {
            "line_profiles": str(tmp_path / "line_profiles.png"),
            "rgb_mosaic": str(tmp_path / "matrix_rgb.png"),
            "flux_mosaic": str(tmp_path / "matrix_flux.png"),
            "g_mosaic": str(tmp_path / "matrix_g.png"),
            "order_mosaic": str(tmp_path / "matrix_order.png"),
            "feka_mosaic": str(tmp_path / "matrix_feka.png"),
        },
        "totals": {
            "matrix_wall_seconds": 1.0,
            "matrix_core_hours": 0.001,
            "suite_wall_seconds": 2.0,
            "suite_core_hours": 0.002,
        },
        "passed": True,
    }
    path = tmp_path / "m5_thin_disc.md"
    write_markdown(payload, path, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "α" in text
    assert "Thin-disc display suite" in text
    assert "Validation summary" in text
    assert "backend=\"cpp\"" in text
    assert "PASS" in text
    assert "X-ray band" in text
    assert "0.53 nm" in text
    assert "far UV" not in text
    assert "visible-light CIE `Y`" in text
    assert "physical" in text
    assert Path(path).stat().st_size > 0
