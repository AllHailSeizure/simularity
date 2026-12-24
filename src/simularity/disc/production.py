"""Validated thin-disc production suite and report.

``python3 -m simularity.disc.production`` traces the compact spin/inclination matrix
with ``backend="cpp"``, writes downstream display figures, checks Fe Kα
resolution convergence, measures C++ speedup against ``backend="python"``,
and writes a Markdown report and JSON summary. Raw
``.npz`` archives stay out of Git.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from simularity.bl.geodesic.render_identity import repository_root, source_commit
from simularity.bl.observer.observer import Event
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON, default_workers
from simularity.ks.benchmark import core_hours, hardware_record, speedup_factor
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc
from simularity.disc.display import (
    FIDUCIAL_M_SOLAR,
    FIDUCIAL_MDOT_EDDINGTON,
    FIDUCIAL_T_MAX_K,
    blackbody_rgb,
    bolometric_flux_map,
    fe_ka_composite_map,
    mosaic,
    order_map,
    png_is_valid,
    redshift_map,
    resolve_temperature_scale,
    save_png,
)
from simularity.disc.observables import (
    continuum_bolometric_intensity,
    line_spectrum,
    observed_flux,
    trace_disc_image,
)

# Cheap Cartesian rung used by earlier production reports.
SUITE_RTOL = 1.0e-10
SUITE_ATOL = 1.0e-12
SUITE_FOV = math.radians(50.0)
SUITE_RADIUS = 40.0
SUITE_R_OUT = 20.0
SUITE_SIZE = 64
CONVERGENCE_SIZES = (32, 48, 64)
BENCHMARK_SIZE = 12
LINE_Q = 3.0
LINE_SIGMA = 0.05
ENERGY_GRID = np.linspace(3.2, 8.8, 561)

SPINS = (0.0, 0.7, 0.998, -0.9)
INCLINATIONS = (
    ("face_on", 0.0),
    ("moderate", 60.0),
    ("edge_on", 80.0),
)


def package_location() -> Path:
    return repository_root()


def default_output_root() -> Path:
    location = package_location()
    if source_commit(location) is not None:
        return location
    return Path.cwd().resolve()


def resolve_output_root(root: Path | None = None) -> Path:
    if root is None:
        return default_output_root()
    return Path(root).expanduser().resolve()


def configuration_matrix() -> list[dict]:
    """Compact spin/inclination production matrix."""
    rows = []
    for a_star in SPINS:
        for inclination, theta in INCLINATIONS:
            spin_label = f"a{a_star:g}".replace("-", "m")
            rows.append(
                {
                    "name": f"{spin_label}_{inclination}",
                    "a_star": float(a_star),
                    "inclination": inclination,
                    "theta_deg": float(theta),
                    "r_o": SUITE_RADIUS,
                    "r_out": SUITE_R_OUT,
                    "fov": SUITE_FOV,
                }
            )
    return rows


def camera_for(config: dict) -> CartesianObserver:
    event = Event(1.0, config["a_star"], config["r_o"], math.radians(config["theta_deg"]), 0.0)
    return CartesianObserver.from_bl(event, "static")


def disc_for(config: dict) -> ThinDisc:
    return ThinDisc(1.0, config["a_star"], config["r_out"])


def _cpu_seconds(started: float) -> float:
    return time.process_time() - started


def trace_configuration(
    config: dict,
    size: int,
    *,
    backend: str = BACKEND_CPP,
    workers: int | None = None,
    rtol: float = SUITE_RTOL,
    atol: float = SUITE_ATOL,
) -> tuple[object, dict]:
    camera = camera_for(config)
    disc = disc_for(config)
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    hit_map = trace_disc_image(
        camera,
        disc,
        size,
        size,
        config["fov"],
        rtol=rtol,
        atol=atol,
        backend=backend,
        workers=workers,
    )
    timing = {
        "wall_seconds": time.perf_counter() - wall0,
        "core_seconds": _cpu_seconds(cpu0),
        "backend": backend,
        "size": int(size),
        "n_hit": int(np.count_nonzero(hit_map.hit)),
        "n_unresolved": int(hit_map.unresolved_count()),
        "n_pixels": int(size * size),
    }
    if timing["n_unresolved"]:
        raise RuntimeError(
            f"disc trace left {timing['n_unresolved']} unresolved pixels; refusing an incomplete hit map"
        )
    timing["core_hours"] = core_hours(timing["core_seconds"])
    return hit_map, timing


def spectrum_metrics(hit_map, disc: ThinDisc) -> dict:
    energy = ENERGY_GRID
    spectrum = line_spectrum(
        hit_map,
        energy,
        q=LINE_Q,
        angular_law="limb_darkened",
        smoothing_sigma=LINE_SIGMA,
    )
    hits = hit_map.hit & np.isfinite(hit_map.g)
    g_min = float(np.min(hit_map.g[hits])) if np.any(hits) else None
    g_max = float(np.max(hit_map.g[hits])) if np.any(hits) else None
    peak = float(energy[int(np.argmax(spectrum.energy_flux))])
    bolo = continuum_bolometric_intensity(hit_map, disc)
    return {
        "g_min": g_min,
        "g_max": g_max,
        "line_peak_kev": peak,
        "line_flux": float(spectrum.integrated_energy_flux),
        "continuum_flux": float(observed_flux(bolo, hit_map.delta_omega)),
        "energy": energy.tolist(),
        "energy_flux": spectrum.energy_flux.tolist(),
        "r_isco": float(disc.r_isco),
    }


def render_configuration_figures(hit_map, disc: ThinDisc, folder: Path, name: str) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    rgb = blackbody_rgb(hit_map, disc, t_max=FIDUCIAL_T_MAX_K)
    flux = bolometric_flux_map(hit_map, disc)
    redshift = redshift_map(hit_map)
    order = order_map(hit_map)
    bands = fe_ka_composite_map(hit_map, q=LINE_Q, angular_law="limb_darkened")
    paths = {
        "rgb": folder / f"{name}_rgb.png",
        "flux": folder / f"{name}_flux.png",
        "g": folder / f"{name}_g.png",
        "order": folder / f"{name}_order.png",
        "feka": folder / f"{name}_feka.png",
    }
    save_png(paths["rgb"], rgb.rgb)
    save_png(paths["flux"], flux.rgb)
    save_png(paths["g"], redshift.rgb)
    save_png(paths["order"], order.rgb)
    save_png(paths["feka"], bands.rgb)
    physical = resolve_temperature_scale(
        disc, t_max=None, M_solar=FIDUCIAL_M_SOLAR, mdot_eddington=FIDUCIAL_MDOT_EDDINGTON
    )
    clipped = blackbody_rgb(
        hit_map,
        disc,
        t_max=None,
        M_solar=FIDUCIAL_M_SOLAR,
        mdot_eddington=FIDUCIAL_MDOT_EDDINGTON,
    )
    paths["rgb_physical"] = folder / f"{name}_rgb_physical.png"
    save_png(paths["rgb_physical"], clipped.rgb)
    chroma = _chromaticity_span(rgb.rgb, hit_map.hit)
    chroma_phys = _chromaticity_span(clipped.rgb, hit_map.hit)
    return {
        "paths": {key: str(path) for key, path in paths.items()},
        "fiducial": rgb.metadata,
        "physical": {**clipped.metadata, "scaling": physical},
        "chroma_span_fiducial": chroma,
        "chroma_span_physical": chroma_phys,
        "band_edges": bands.metadata,
    }


def _chromaticity_span(rgb, mask) -> float:
    """Span of encoded chromaticity ``(R-B)/(R+G+B)`` on bright hits."""
    hit = np.asarray(mask, dtype=bool)
    sample = np.asarray(rgb, dtype=float)
    bright = hit & (sample.sum(axis=-1) > 8.0)
    if not np.any(bright):
        return 0.0
    chroma = sample[bright]
    total = np.maximum(chroma.sum(axis=-1), 1.0)
    delta = (chroma[:, 0] - chroma[:, 2]) / total
    return float(np.max(delta) - np.min(delta))


def draw_line_profiles(series: list[dict], path: Path) -> None:
    width, height = 960, 540
    image = Image.new("RGB", (width, height), (12, 12, 16))
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = 70, 930, 30, 490
    draw.rectangle((left, top, right, bottom), outline=(80, 80, 90))
    colours = (
        (230, 90, 70),
        (80, 180, 230),
        (240, 200, 70),
        (140, 210, 120),
        (210, 130, 230),
        (230, 150, 80),
    )
    e_min, e_max = float(ENERGY_GRID[0]), float(ENERGY_GRID[-1])
    for index, row in enumerate(series):
        colour = colours[index % len(colours)]
        peak = max(row["energy_flux"]) if row["energy_flux"] else 1.0
        peak = peak if peak > 0.0 else 1.0
        points = []
        for energy, flux in zip(row["energy"], row["energy_flux"]):
            x = left + (energy - e_min) / (e_max - e_min) * (right - left)
            y = bottom - (flux / peak) * (bottom - top)
            points.append((x, y))
        if len(points) >= 2:
            draw.line(points, fill=colour, width=2)
        draw.text((left + 8, top + 8 + 16 * index), row["label"], fill=colour)
    draw.text((left, bottom + 8), f"{e_min:.1f} keV", fill=(200, 200, 200))
    draw.text((right - 70, bottom + 8), f"{e_max:.1f} keV", fill=(200, 200, 200))
    draw.text((8, top), "F(E)", fill=(200, 200, 200))
    image.save(path)


def convergence_check(config: dict, sizes=CONVERGENCE_SIZES, *, workers: int | None = None) -> dict:
    rows = []
    previous = None
    for size in sizes:
        hit_map, timing = trace_configuration(config, size, backend=BACKEND_CPP, workers=workers)
        metrics = spectrum_metrics(hit_map, disc_for(config))
        row = {
            "size": int(size),
            "timing": timing,
            "line_flux": metrics["line_flux"],
            "line_peak_kev": metrics["line_peak_kev"],
            "g_min": metrics["g_min"],
            "g_max": metrics["g_max"],
        }
        if previous is not None:
            flux_rel = abs(row["line_flux"] - previous["line_flux"]) / max(abs(previous["line_flux"]), 1.0e-30)
            peak_abs = abs(row["line_peak_kev"] - previous["line_peak_kev"])
            row["flux_rel_change"] = flux_rel
            row["peak_abs_change"] = peak_abs
        rows.append(row)
        previous = row
    last = rows[-1]
    passed = True
    if "flux_rel_change" in last:
        passed = last["flux_rel_change"] < 0.20 and last["peak_abs_change"] < 0.40
    return {"config": config["name"], "rows": rows, "passed": passed}


def benchmark_pair(config: dict, size: int = BENCHMARK_SIZE, *, workers: int | None = None) -> dict:
    python_map, python_timing = trace_configuration(
        config, size, backend=BACKEND_PYTHON, workers=1
    )
    cpp_map, cpp_timing = trace_configuration(
        config, size, backend=BACKEND_CPP, workers=workers
    )
    hit_match = bool(np.array_equal(python_map.hit, cpp_map.hit))
    g_err = None
    both = python_map.hit & cpp_map.hit
    if np.any(both):
        g_err = float(np.max(np.abs(python_map.g[both] - cpp_map.g[both])))
    return {
        "config": config["name"],
        "size": int(size),
        "python": python_timing,
        "cpp": cpp_timing,
        "wall_speedup": speedup_factor(python_timing["wall_seconds"], cpp_timing["wall_seconds"]),
        "core_speedup": speedup_factor(python_timing["core_seconds"], cpp_timing["core_seconds"]),
        "hit_match": hit_match,
        "g_max_abs": g_err,
        "n_hit_python": int(np.count_nonzero(python_map.hit)),
        "n_hit_cpp": int(np.count_nonzero(cpp_map.hit)),
    }


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def os_relpath(path: Path, start: Path) -> str:
    return os.path.relpath(path.resolve(), start.resolve())


def write_markdown(payload: dict, path: Path, root: Path) -> None:
    hardware = payload["hardware"]
    lines = [
        "# Thin-disc display suite",
        "",
        "The disc production suite uses the",
        '`backend="cpp"` equatorial-crossing engine. Every figure below is a',
        "downstream display of those physical arrays: bolometric flux, redshift",
        "`g`, crossing `order`, Fe Kα red-wing / blue-horn maps, and a",
        "fiducial-temperature Planck RGB image whose brightness is bolometric",
        "intensity with Planck chromaticity.",
        "",
        "## Hardware and software",
        "",
        f"- CPU: {hardware.get('cpu_model')}",
        f"- Logical cores: {hardware.get('logical_cores')}",
        f"- Workers: {hardware.get('workers')}",
        f"- OS: {hardware.get('platform')}",
        f"- Python: {hardware.get('python')}",
        f"- Compiler: {(hardware.get('compiler') or {}).get('version')}",
        f"- Git revision: `{hardware.get('git_revision')}`",
        f"- Backend: `{payload['backend']}`",
        f"- Tolerance: `rtol={payload['rtol']}`, `atol={payload['atol']}`",
        f"- Fiducial `T_max`: {payload['t_max']} K",
        f"- Physical comparison: `{payload['M_solar']} M_sun`, `{payload['mdot_eddington']} Ṁ_Edd`",
        "",
        "## Display scaling",
        "",
        "Dimensionless Page–Thorne temperatures are scaled so the disc peak",
        f"equals the fiducial `T_max = {payload['t_max']}` K. Observed colour uses",
        "`T_obs = g T_emit(r)`, CIE 1931 XYZ and sRGB. Fiducial RGB brightness",
        "is bolometric intensity with Planck chromaticity, not visible-light",
        "CIE `Y`. The same maps with a",
        f"physical `({payload['M_solar']} M_sun, {payload['mdot_eddington']} Ṁ_Edd)`",
        "temperature peak near 5.5 million K. A blackbody at that temperature",
        "peaks near 0.53 nm in wavelength units, in the X-ray band, and the",
        "physical RGB frames clip toward blue-white; those frames are stored",
        "beside the fiducial RGB images. Physical scaling evaluates the",
        "geometric profile at unit accretion, so the reported peak depends",
        "only on mass and the Eddington fraction.",
        "",
        "## Spin / inclination matrix",
        "",
        "| Config | a | θ_o | hits | g min | g max | line peak (keV) | line flux | chroma span | wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["matrix"]:
        metrics = row["metrics"]
        lines.append(
            "| {name} | {a:.3g} | {theta:.0f}° | {hits} | {gmin} | {gmax} | {peak:.3f} | {flux:.4e} | {chroma:.3f} | {wall:.3f} |".format(
                name=row["name"],
                a=row["a_star"],
                theta=row["theta_deg"],
                hits=row["timing"]["n_hit"],
                gmin="—" if metrics["g_min"] is None else f"{metrics['g_min']:.4f}",
                gmax="—" if metrics["g_max"] is None else f"{metrics['g_max']:.4f}",
                peak=metrics["line_peak_kev"],
                flux=metrics["line_flux"],
                chroma=row["figures"]["chroma_span_fiducial"],
                wall=row["timing"]["wall_seconds"],
            )
        )
    lines.extend(
        [
            "",
            "## Validation summary",
            "",
            "| Check | Value | Limit | Result |",
            "|---|---:|---:|---|",
        ]
    )
    for check in payload["validation"]:
        value = check["value"]
        value_s = f"{value:.6g}" if isinstance(value, float) else str(value)
        lines.append(
            f"| {check['name']} | {value_s} | {check['limit']} | {'PASS' if check['passed'] else 'FAIL'} |"
        )
    conv = payload["convergence"]
    lines.extend(
        [
            "",
            "## Fe Kα resolution convergence",
            "",
            f"- Configuration: `{conv['config']}`",
            f"- Result: {'PASS' if conv['passed'] else 'FAIL'}",
            "",
            "| Size | line flux | peak (keV) | flux rel. change | peak abs. change (keV) | wall (s) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in conv["rows"]:
        lines.append(
            "| {size}² | {flux:.4e} | {peak:.3f} | {dflux} | {dpeak} | {wall:.3f} |".format(
                size=row["size"],
                flux=row["line_flux"],
                peak=row["line_peak_kev"],
                dflux="—" if "flux_rel_change" not in row else f"{row['flux_rel_change']:.3e}",
                dpeak="—" if "peak_abs_change" not in row else f"{row['peak_abs_change']:.3f}",
                wall=row["timing"]["wall_seconds"],
            )
        )
    lines.extend(
        [
            "",
            "## Timing: `backend=\"cpp\"` versus `backend=\"python\"`",
            "",
            "| Config | size | Python wall (s) | C++ wall (s) | wall speedup | Python core-hours | C++ core-hours | core speedup | hit match | max abs Δg |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in payload["benchmarks"]:
        lines.append(
            "| {name} | {size}² | {pw:.3f} | {cw:.3f} | {ws} | {pc:.5f} | {cc:.5f} | {cs} | {hit} | {gerr} |".format(
                name=row["config"],
                size=row["size"],
                pw=row["python"]["wall_seconds"],
                cw=row["cpp"]["wall_seconds"],
                ws="—" if row["wall_speedup"] is None else f"{row['wall_speedup']:.2f}×",
                pc=row["python"]["core_hours"],
                cc=row["cpp"]["core_hours"],
                cs="—" if row["core_speedup"] is None else f"{row['core_speedup']:.2f}×",
                hit="yes" if row["hit_match"] else "no",
                gerr="—" if row["g_max_abs"] is None else f"{row['g_max_abs']:.3e}",
            )
        )
    lines.extend(
        [
            "",
            "## Figures",
            "",
            f"- Line profiles: `{_relative(Path(payload['figures']['line_profiles']), root)}`",
            f"- RGB mosaic: `{_relative(Path(payload['figures']['rgb_mosaic']), root)}`",
            f"- Bolometric flux mosaic: `{_relative(Path(payload['figures']['flux_mosaic']), root)}`",
            f"- Redshift mosaic: `{_relative(Path(payload['figures']['g_mosaic']), root)}`",
            f"- Order mosaic: `{_relative(Path(payload['figures']['order_mosaic']), root)}`",
            f"- Fe Kα mosaic: `{_relative(Path(payload['figures']['feka_mosaic']), root)}`",
            "",
        ]
    )
    for row in payload["matrix"]:
        rgb = Path(row["figures"]["paths"]["rgb"])
        feka = Path(row["figures"]["paths"]["feka"])
        report_dir = path.parent
        rgb_rel = Path(os_relpath(rgb, report_dir))
        feka_rel = Path(os_relpath(feka, report_dir))
        lines.append(f"### {row['name']}")
        lines.append("")
        lines.append(
            f"![{row['name']} fiducial RGB, bolometric intensity with Planck chromaticity]({rgb_rel.as_posix()})"
        )
        lines.append("")
        lines.append(f"![{row['name']} Fe Kα bands]({feka_rel.as_posix()})")
        lines.append("")
    lines.extend(
        [
            "## Totals",
            "",
            f"- Matrix wall time: {payload['totals']['matrix_wall_seconds']:.3f} s",
            f"- Matrix core-hours: {payload['totals']['matrix_core_hours']:.5f}",
            f"- Suite wall time: {payload['totals']['suite_wall_seconds']:.3f} s",
            f"- Suite core-hours: {payload['totals']['suite_core_hours']:.5f}",
            f"- Validation: {'PASS' if payload['passed'] else 'FAIL'}",
            "",
            "Reproducible commands:",
            "",
            "    python3 -m simularity.disc.production",
            "    python3 -m pytest tests/test_m5_display.py tests/test_m5_production.py",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_suite(
    *,
    output_root: Path | None = None,
    size: int = SUITE_SIZE,
    workers: int | None = None,
    fast: bool = False,
) -> dict:
    root = resolve_output_root(output_root)
    workers = default_workers(workers)
    figure_dir = root / "renders" / "m5"
    report_dir = root / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    if fast:
        size = min(size, 16)
        configs = [row for row in configuration_matrix() if row["inclination"] == "moderate"]
        convergence_sizes = (8, 12, 16)
        benchmark_size = 8
        benchmark_configs = configs[:1]
    else:
        configs = configuration_matrix()
        convergence_sizes = CONVERGENCE_SIZES
        benchmark_size = BENCHMARK_SIZE
        benchmark_configs = [
            row for row in configuration_matrix() if row["name"] in {"a0_moderate", "a0.998_edge_on"}
        ]

    suite_wall0 = time.perf_counter()
    suite_cpu0 = time.process_time()
    matrix_rows = []
    rgb_tiles = []
    flux_tiles = []
    g_tiles = []
    order_tiles = []
    feka_tiles = []
    profile_series = []
    matrix_wall = 0.0
    matrix_core = 0.0

    for config in configs:
        hit_map, timing = trace_configuration(
            config, size, backend=BACKEND_CPP, workers=workers
        )
        disc = disc_for(config)
        metrics = spectrum_metrics(hit_map, disc)
        figures = render_configuration_figures(hit_map, disc, figure_dir, config["name"])
        rgb_tiles.append(np.asarray(Image.open(figures["paths"]["rgb"])))
        flux_tiles.append(np.asarray(Image.open(figures["paths"]["flux"])))
        g_tiles.append(np.asarray(Image.open(figures["paths"]["g"])))
        order_tiles.append(np.asarray(Image.open(figures["paths"]["order"])))
        feka_tiles.append(np.asarray(Image.open(figures["paths"]["feka"])))
        if config["inclination"] == "moderate" or fast:
            profile_series.append(
                {
                    "label": config["name"],
                    "energy": metrics["energy"],
                    "energy_flux": metrics["energy_flux"],
                }
            )
        # Spectra stored in JSON without the full energy grid of every pixel product.
        metrics_public = {key: metrics[key] for key in metrics if key not in {"energy", "energy_flux"}}
        matrix_rows.append(
            {
                **config,
                "timing": timing,
                "metrics": metrics_public,
                "figures": figures,
            }
        )
        matrix_wall += timing["wall_seconds"]
        matrix_core += timing["core_seconds"]

    columns = 3 if not fast else max(1, len(configs))
    mosaics = {
        "rgb_mosaic": figure_dir / "matrix_rgb.png",
        "flux_mosaic": figure_dir / "matrix_flux.png",
        "g_mosaic": figure_dir / "matrix_g.png",
        "order_mosaic": figure_dir / "matrix_order.png",
        "feka_mosaic": figure_dir / "matrix_feka.png",
        "line_profiles": figure_dir / "line_profiles.png",
    }
    save_png(mosaics["rgb_mosaic"], mosaic(rgb_tiles, columns=min(columns, len(rgb_tiles))))
    save_png(mosaics["flux_mosaic"], mosaic(flux_tiles, columns=min(columns, len(flux_tiles))))
    save_png(mosaics["g_mosaic"], mosaic(g_tiles, columns=min(columns, len(g_tiles))))
    save_png(mosaics["order_mosaic"], mosaic(order_tiles, columns=min(columns, len(order_tiles))))
    save_png(mosaics["feka_mosaic"], mosaic(feka_tiles, columns=min(columns, len(feka_tiles))))
    draw_line_profiles(profile_series, mosaics["line_profiles"])

    convergence = convergence_check(
        next(row for row in configuration_matrix() if row["name"] == "a0.7_moderate"),
        sizes=convergence_sizes,
        workers=workers,
    )
    benchmarks = [
        benchmark_pair(config, size=benchmark_size, workers=workers) for config in benchmark_configs
    ]

    png_paths = list(figure_dir.glob("*.png"))
    png_ok = all(png_is_valid(path) and path.stat().st_size > 0 for path in png_paths)
    chroma_ok = all(row["figures"]["chroma_span_fiducial"] > row["figures"]["chroma_span_physical"] for row in matrix_rows)
    hits_ok = all(row["timing"]["n_hit"] > 0 for row in matrix_rows)
    bench_ok = all(row["hit_match"] and (row["g_max_abs"] or 0.0) < 5.0e-6 for row in benchmarks)
    kerr_row = next((row for row in matrix_rows if row["name"].startswith("a0.998") and row["inclination"] != "face_on"), None)
    schw_row = next((row for row in matrix_rows if row["name"].startswith("a0_") and row["inclination"] != "face_on"), None)
    red_wing_ok = True
    if kerr_row and schw_row and kerr_row["metrics"]["g_min"] is not None and schw_row["metrics"]["g_min"] is not None:
        red_wing_ok = kerr_row["metrics"]["g_min"] < schw_row["metrics"]["g_min"]

    validation = [
        {"name": "png figures valid", "value": int(png_ok), "limit": 1, "passed": png_ok},
        {"name": "every configuration hits the disc", "value": int(hits_ok), "limit": 1, "passed": hits_ok},
        {"name": "Fe Kα resolution convergence", "value": int(convergence["passed"]), "limit": 1, "passed": convergence["passed"]},
        {"name": "C++ / Python hit-mask and g parity", "value": int(bench_ok), "limit": 1, "passed": bench_ok},
        {"name": "fiducial chroma span exceeds physical clip", "value": int(chroma_ok), "limit": 1, "passed": chroma_ok},
        {"name": "high-spin red wing extends below Schwarzschild", "value": int(red_wing_ok), "limit": 1, "passed": red_wing_ok},
    ]
    passed = all(item["passed"] for item in validation)
    payload = {
        "issue": 54,
        "backend": BACKEND_CPP,
        "rtol": SUITE_RTOL,
        "atol": SUITE_ATOL,
        "size": size,
        "fast": bool(fast),
        "t_max": FIDUCIAL_T_MAX_K,
        "M_solar": FIDUCIAL_M_SOLAR,
        "mdot_eddington": FIDUCIAL_MDOT_EDDINGTON,
        "hardware": hardware_record(workers, "cold process start; frames rendered in memory"),
        "matrix": matrix_rows,
        "convergence": convergence,
        "benchmarks": benchmarks,
        "figures": {key: str(path) for key, path in mosaics.items()},
        "validation": validation,
        "passed": passed,
        "totals": {
            "matrix_wall_seconds": matrix_wall,
            "matrix_core_hours": core_hours(matrix_core),
            "suite_wall_seconds": time.perf_counter() - suite_wall0,
            "suite_core_hours": core_hours(time.process_time() - suite_cpu0),
        },
    }
    json_path = report_dir / "m5_thin_disc.json"
    md_path = report_dir / "m5_thin_disc.md"
    json_path.write_text(json.dumps(_json_ready(payload), indent=2) + "\n")
    write_markdown(payload, md_path, root)
    payload["report_json"] = str(json_path)
    payload["report_md"] = str(md_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the thin-disc display suite")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--size", type=int, default=SUITE_SIZE)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args(argv)
    payload = run_suite(
        output_root=args.output_dir,
        size=args.size,
        workers=args.workers,
        fast=args.fast,
    )
    print(f"wrote {payload['report_md']}")
    print(f"validation: {'PASS' if payload['passed'] else 'FAIL'}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
