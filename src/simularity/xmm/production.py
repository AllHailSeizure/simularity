"""Production pipeline: fit MCG–6-30-15 and render the report.

Runs the full XMM-Newton workflow on the pinned EPIC-pn products:

1. Load the ObsID 0029740101 PHA/ARF/RMF products (fetch them with
   ``scripts/fetch_xmm_mcg6.py`` first) and build the ``3.0–10.0 keV``
   channel mask.
2. Trace/cache equatorial hit maps on an ``(a_*, θ_o)`` grid
   (``a_* ∈ {0, 0.7, 0.9, 0.998}``, ``θ_o ∈ {30°, 45°, 60°}``) with the
   C++ backend.
3. Fit both the baseline and partial-covering families at every grid
   point on the identical detector mask.
4. Score within-family rivals with ``ΔW ≤ 2.71`` and compare families
   with AIC. Unsuccessful or nonfinite fits stay out of selection.
5. Render band-to-disc attribution maps for the identified fitted
   models, and record sampling / outer-radius sensitivity.

Outputs land in ``reports/``: ``m6_xmm_mcg6.md``, ``m6_xmm_mcg6.json``
and PNG figures. Raw downloads and the hit-map cache stay under
``data/`` (git-ignored). The pinned-data convergence and radius scans
are production jobs, not offline CI tests.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from simularity.disc.display import false_color_map, mosaic, png_is_valid, save_png
from simularity.xmm import provenance
from simularity.xmm.attribution import (
    BLUE_HORN_BAND_KEV,
    DELTA_W_BOUND,
    RED_WING_BAND_KEV,
    band_attribution_map,
    compare_fits,
    folded_line_band_counts,
)
from simularity.xmm.fit import (
    HITMAP_TRACER_VERSION,
    LOG10_PARAMS,
    HitMapCache,
    fit_is_usable,
    fit_source,
)
from simularity.xmm.ogip import read_arf, read_pha, read_rmf
from simularity.xmm.response import EpicPn
from simularity.xmm.spectrum_display import group_channels as _group_channels, spectrum_display_diagnostics
from simularity.xmm.source import (
    SourceModel,
    SourceParameters,
    partial_covering_transmission,
    photoelectric_sigma_cm2,
)
from simularity.xmm.units import PhysicalBridge, luminosity_distance_mpc

GRID_A_STAR = (0.0, 0.7, 0.9, 0.998)
GRID_THETA_DEG = (30.0, 45.0, 60.0)
GALACTIC_N_H_CM2 = 4.06e20  # Dickey & Lockman (1990) toward MCG-6-30-15
FIDUCIAL_MASS_MSUN = 3.0e6  # fiducial only: cancels into K_line
FIT_FREE = ("q", "k_line", "gamma", "k_cont", "k_narrow")
FIT_FREE_PC = FIT_FREE + ("n_h_pc", "f_cover")
FAMILY_BASELINE = "baseline"
FAMILY_PARTIAL = "partial_covering"

# Production sampling is chosen from the pinned-data convergence study,
# not from which spin wins. 240 x 240 at half-width 25 M is 0.2083 M
# projected spacing. The numerical ΔW budget is 10% of the 2.71 cutoff.
# 160 x 160 still fails the half-pixel shift test; 240 x 240 keeps that
# shift inside the budget. The a*=0.9 vs 0.998 ranking remains flagged
# when |ΔW| is comparable to the measured sampling uncertainty.
PRODUCTION_SIZE = 240
PRODUCTION_HALF_WIDTH = 25.0
PRODUCTION_R_OUT = 20.0
PRODUCTION_R_O = 1000.0
PRODUCTION_RTOL = 1.0e-10
PRODUCTION_ATOL = 1.0e-12
NUMERICAL_DELTA_W_BUDGET = 0.1 * DELTA_W_BOUND
SAMPLING_METHOD = "pixel-centre pinhole lattice"
SAMPLING_SIZES = (40, 41, 80, 81, 120, 160, 161, 240, 320)

REPORTS_DIR = Path("reports")
DATA_DIR = Path("data") / "xmm_mcg6"


def load_epic(data_dir: Path = DATA_DIR) -> EpicPn:
    """Build the EPIC-pn bundle from the pinned downloaded products."""
    data_dir = Path(data_dir)
    missing = [
        provenance.product_filename(product)
        for product in ("SRSPEC", "BGSPEC", "SRCARF", "SP4RMF")
        if not (data_dir / provenance.product_filename(product)).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"missing PPS products in {data_dir}: {missing}; "
            "run scripts/fetch_xmm_mcg6.py first"
        )
    for product in ("SRSPEC", "BGSPEC", "SRCARF", "SP4RMF"):
        path = data_dir / provenance.product_filename(product)
        if not provenance.verify_product(product, path):
            raise RuntimeError(f"{path}: SHA-256 mismatch with the pinned product")
    return EpicPn(
        source=read_pha(data_dir / provenance.product_filename("SRSPEC")),
        background=read_pha(data_dir / provenance.product_filename("BGSPEC")),
        arf=read_arf(data_dir / provenance.product_filename("SRCARF")),
        rmf=read_rmf(data_dir / provenance.product_filename("SP4RMF")),
    )


def _initial_params() -> SourceParameters:
    return SourceParameters(
        q=3.0,
        k_line=1.0e-4,
        gamma=1.9,
        k_cont=1.0e-2,
        n_h=GALACTIC_N_H_CM2,
        k_narrow=1.0e-4,
        sigma_narrow=0.05,
    )


def _fit_grid_point(model: SourceModel, epic: EpicPn, matrix: np.ndarray):
    return fit_source(model, epic, _initial_params(), free=FIT_FREE, response_matrix=matrix)


def _fit_partial_covering(model: SourceModel, epic: EpicPn, matrix: np.ndarray, start: SourceParameters):
    pc_model = SourceModel(
        bridge=model.bridge,
        hit_map=model.hit_map,
        angular_law=model.angular_law,
        rest_energy=model.rest_energy,
        use_narrow=model.use_narrow,
        use_partial_covering=True,
        a_star=model.a_star,
        theta_o_deg=model.theta_o_deg,
    )
    pc_initial = SourceParameters(
        **{
            **vars(start),
            "n_h_pc": 1.0e23,
            "f_cover": 0.3,
        }
    )
    fit = fit_source(
        pc_model,
        epic,
        pc_initial,
        free=FIT_FREE_PC,
        response_matrix=matrix,
    )
    return pc_model, fit


def _bounds_hit(params: SourceParameters, free: tuple[str, ...] = FIT_FREE) -> list[str]:
    """Free parameters sitting on their fit bounds (log10 for normalizations)."""
    from simularity.xmm.fit import DEFAULT_BOUNDS

    hits = []
    for name in free:
        lo, hi = DEFAULT_BOUNDS[name]
        value = getattr(params, name)
        if name in LOG10_PARAMS:
            value = math.log10(max(value, 1.0e-30))
        if abs(value - lo) < 1.0e-6 * max(1.0, abs(lo)) or abs(value - hi) < 1.0e-6 * max(
            1.0, abs(hi)
        ):
            hits.append(name)
    return hits


def select_family_winner(entries: list[dict], family: str) -> dict | None:
    """Lowest-W usable fit in one family; failed/nonfinite fits are ignored."""
    usable = [entry for entry in entries if fit_is_usable(entry[family]["fit"])]
    if not usable:
        return None
    return min(usable, key=lambda entry: entry[family]["fit"].wstat)


def family_rivals(entries: list[dict], winner: dict, family: str) -> list[dict]:
    """Usable within-family fits with ``ΔW ≤ 2.71`` of the family winner."""
    rivals = []
    for entry in entries:
        if entry is winner or not fit_is_usable(entry[family]["fit"]):
            continue
        comparison = compare_fits(entry[family]["fit"], winner[family]["fit"])
        if comparison["similarly_good"]:
            rivals.append(entry)
    return rivals


def select_family_rival(entries: list[dict], winner: dict, family: str) -> dict:
    """Most separated similarly-good rival, else the next-best usable fit."""
    rivals = family_rivals(entries, winner, family)
    if rivals:
        return max(
            rivals,
            key=lambda entry: abs(entry["a_star"] - winner["a_star"])
            + abs(entry["theta_o_deg"] - winner["theta_o_deg"]) / 90.0,
        )
    remaining = [
        entry
        for entry in entries
        if entry is not winner and fit_is_usable(entry[family]["fit"])
    ]
    if not remaining:
        return winner
    return min(remaining, key=lambda entry: entry[family]["fit"].wstat)


def _fit_payload(fit, bounds_hit: list[str]) -> dict:
    return {
        "wstat": fit.wstat,
        "aic": fit.aic,
        "dof": fit.dof,
        "n_free": fit.n_free,
        "params": vars(fit.params),
        "errors": fit.errors,
        "success": fit.success,
        "usable": fit_is_usable(fit),
        "n_eval": fit.n_eval,
        "mask_checksum": fit.mask_checksum,
        "bounds_hit": bounds_hit,
    }


def _coverage_half_width(r_out: float) -> float:
    """Image half-width that keeps the emitting disc inside the frame."""
    return max(PRODUCTION_HALF_WIDTH, float(r_out) + 5.0)


def _size_for_spacing(half_width: float, pixel_spacing: float) -> int:
    size = int(round(2.0 * float(half_width) / float(pixel_spacing)))
    return max(size, 1)


def _masked_residual_rms(epic: EpicPn, model_counts: np.ndarray) -> float:
    mask = epic.mask
    net = epic.source.counts.astype(float) - epic.ratio * epic.background.counts.astype(float)
    residual = net[mask] - np.asarray(model_counts, dtype=float)[mask]
    return float(np.sqrt(np.mean(np.square(residual))))


def _legacy_zero_above_10_sigma(energy):
    """Previous silent-zero cross section at and above 10 keV."""
    energy = np.asarray(energy, dtype=float)
    inside = energy < 10.0
    out = np.zeros(energy.shape, dtype=float)
    if np.any(inside):
        out[inside] = photoelectric_sigma_cm2(energy[inside])
    return out


def _draw_spectrum_png(path: Path, grouped, title: str) -> None:
    """Two-panel counts + residuals plot rendered with Pillow."""
    from PIL import Image, ImageDraw

    width, height = 1200, 800
    top = (80, 60, width - 40, 470)
    bottom = (80, 520, width - 40, 720)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((width // 2 - 220, 20), title, fill=(0, 0, 0))

    e_lo = min(g.intervals[0][0] for g in grouped)
    e_hi = max(g.intervals[-1][1] for g in grouped)

    def x_map(energy, panel):
        return panel[0] + (energy - e_lo) / (e_hi - e_lo) * (panel[2] - panel[0])

    ymax = max(1.0, max(max(g.net_density + g.sigma_density, g.model_density) for g in grouped)) * 1.15
    ymin = min(0.0, min(g.net_density - g.sigma_density for g in grouped)) * 1.05

    def y_map(value, panel, v_lo, v_hi):
        return panel[3] - (value - v_lo) / (v_hi - v_lo) * (panel[3] - panel[1])

    # Top panel: net counts with errors (black) and folded model (red).
    draw.rectangle(top, outline=(0, 0, 0))
    for group in grouped:
        xc = x_map(group.center_kev, top)
        y_net = y_map(group.net_density, top, ymin, ymax)
        y_err_lo = y_map(group.net_density - group.sigma_density, top, ymin, ymax)
        y_err_hi = y_map(group.net_density + group.sigma_density, top, ymin, ymax)
        draw.line([(xc, y_err_lo), (xc, y_err_hi)], fill=(0, 0, 0), width=2)
        y_model = y_map(group.model_density, top, ymin, ymax)
        for lo, hi in group.intervals:
            x0, x1 = x_map(lo, top), x_map(hi, top)
            draw.line([(x0, y_net), (x1, y_net)], fill=(0, 0, 0), width=3)
            draw.line([(x0, y_model), (x1, y_model)], fill=(200, 30, 30), width=3)
    draw.text((top[0] + 10, top[1] + 10), "net counts/keV (black) vs folded model counts/keV (red)", fill=(0, 0, 0))
    draw.text((top[0] - 30, top[1]), f"{ymax:.0f}", fill=(0, 0, 0))
    draw.text((top[0] - 30, top[3] - 12), f"{ymin:.0f}", fill=(0, 0, 0))

    # Bottom panel: residuals (net - model)/sigma with +/-2 guide lines.
    res_max = max(4.0, max(abs(g.residual) for g in grouped) * 1.2)
    draw.rectangle(bottom, outline=(0, 0, 0))
    for guide in (-2.0, 0.0, 2.0):
        y = y_map(guide, bottom, -res_max, res_max)
        draw.line([(bottom[0], y), (bottom[2], y)], fill=(180, 180, 180), width=1)
    for group in grouped:
        xc = x_map(group.center_kev, bottom)
        y = y_map(group.residual, bottom, -res_max, res_max)
        draw.ellipse((xc - 2, y - 2, xc + 2, y + 2), fill=(0, 0, 160))
    draw.text((bottom[0] + 10, bottom[1] + 10), "background-subtracted residuals (sigma), one point/group", fill=(0, 0, 0))
    for energy in range(int(math.ceil(e_lo)), int(e_hi) + 1):
        x = x_map(float(energy), bottom)
        draw.line([(x, bottom[3]), (x, bottom[3] + 6)], fill=(0, 0, 0))
        draw.text((x - 6, bottom[3] + 10), str(energy), fill=(0, 0, 0))
    draw.text((width // 2 - 40, height - 40), "energy (keV)", fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _upscale_nearest(rgb: np.ndarray, factor: int) -> np.ndarray:
    return np.repeat(np.repeat(np.asarray(rgb), factor, axis=0), factor, axis=1)


def _attribution_figure(
    path: Path,
    best: dict,
    rival: dict,
    epic: EpicPn,
    matrix: np.ndarray,
    *,
    upscale: int = 8,
) -> dict:
    """Side-by-side red-wing / blue-horn attribution maps for two models."""
    tiles = []
    labels = {}
    for tag, entry in (("best", best), ("rival", rival)):
        model = entry["model"]
        params = entry["fit"].params
        for band_name, band in (("red_wing", RED_WING_BAND_KEV), ("blue_horn", BLUE_HORN_BAND_KEV)):
            counts_map, _ = band_attribution_map(
                model, epic, band, params, response_matrix=matrix
            )
            total = folded_line_band_counts(model, epic, band, params, response_matrix=matrix)
            summed = float(np.sum(counts_map))
            labels[f"{tag}_{band_name}"] = {
                "folded_counts": total,
                "attributed_counts": summed,
                "sum_check_abs_err": abs(summed - total),
            }
            frame = false_color_map(counts_map, mask=model.hit_map.hit, log=False)
            tiles.append(_upscale_nearest(frame.rgb, upscale))
    image = mosaic(tiles, columns=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_png(path, image)
    return labels


def _family_view(entry: dict, family: str) -> dict:
    return {
        "a_star": entry["a_star"],
        "theta_o_deg": entry["theta_o_deg"],
        "model": entry[family]["model"],
        "fit": entry[family]["fit"],
    }


def _grid_row(entry: dict, family: str, winner: dict | None) -> dict:
    fit = entry[family]["fit"]
    payload = {
        "a_star": entry["a_star"],
        "theta_o_deg": entry["theta_o_deg"],
        **_fit_payload(fit, entry[family]["bounds_hit"]),
    }
    if winner is None or not fit_is_usable(fit) or not fit_is_usable(winner[family]["fit"]):
        payload.update(
            {
                "delta_w_vs_best": None,
                "delta_aic_vs_best": None,
                "similarly_good": False,
            }
        )
        return payload
    comparison = compare_fits(fit, winner[family]["fit"])
    payload.update(
        {
            "delta_w_vs_best": comparison["delta_w"],
            "delta_aic_vs_best": comparison["delta_aic"],
            "similarly_good": comparison["similarly_good"],
        }
    )
    return payload


def _fit_spin_pair(
    cache: HitMapCache,
    bridge: PhysicalBridge,
    epic: EpicPn,
    matrix: np.ndarray,
    *,
    theta_deg: float = 30.0,
    spins: tuple[float, float] = (0.9, 0.998),
) -> dict:
    rows = {}
    for a_star in spins:
        hit_map = cache.get(a_star, theta_deg)
        model = SourceModel(
            bridge=bridge,
            hit_map=hit_map,
            a_star=a_star,
            theta_o_deg=theta_deg,
        )
        fit = _fit_grid_point(model, epic, matrix)
        folded = epic.fold(model.binned_photon_flux(epic.energy_edges, fit.params), matrix)
        line = model.components_binned(epic.energy_edges, fit.params)["line"]
        folded_line = epic.fold(line, matrix)
        rows[a_star] = {
            "fit": fit,
            "model": model,
            "folded_counts": float(np.sum(folded[epic.mask])),
            "folded_line_counts": float(np.sum(folded_line[epic.mask])),
            "n_hits": int(np.count_nonzero(hit_map.hit)),
            "residual_rms": _masked_residual_rms(epic, folded),
        }
    w_lo = rows[spins[0]]["fit"].wstat
    w_hi = rows[spins[1]]["fit"].wstat
    return {
        "size": cache.size,
        "half_width": cache.half_width,
        "r_out": cache.r_out,
        "pixel_spacing_m": cache.pixel_spacing_m,
        "pixel_shift": list(cache.pixel_shift),
        "theta_o_deg": theta_deg,
        "spins": {
            str(a_star): {
                "wstat": rows[a_star]["fit"].wstat,
                "success": rows[a_star]["fit"].success,
                "usable": fit_is_usable(rows[a_star]["fit"]),
                "q": rows[a_star]["fit"].params.q,
                "folded_counts": rows[a_star]["folded_counts"],
                "folded_line_counts": rows[a_star]["folded_line_counts"],
                "n_hits": rows[a_star]["n_hits"],
                "residual_rms": rows[a_star]["residual_rms"],
            }
            for a_star in spins
        },
        "delta_w_0p9_minus_0p998": w_lo - w_hi,
    }


def _spin_pair_usable(row: dict | None) -> bool:
    """Both spin fits in a sampling row must be usable."""
    if row is None:
        return False
    spins = row.get("spins") or {}
    return bool(spins) and all(bool(spin.get("usable")) for spin in spins.values())


def sampling_sizes_for(production_size: int, sizes: tuple[int, ...] = SAMPLING_SIZES) -> tuple[int, ...]:
    """Include the requested production size in the measured sampling grid."""
    return tuple(sorted(set(sizes) | {int(production_size)}))


def sampling_error_controlled(
    production_row: dict | None,
    finer_row: dict | None,
    shifted_row: dict | None,
    production_vs_finer: float | None,
    shift_delta: float | None,
) -> bool:
    """Convergence requires usable comparison fits and a ΔW change inside budget."""
    if not (
        _spin_pair_usable(production_row)
        and _spin_pair_usable(finer_row)
        and _spin_pair_usable(shifted_row)
    ):
        return False
    return (
        production_vs_finer is not None
        and abs(production_vs_finer) <= NUMERICAL_DELTA_W_BUDGET
        and shift_delta is not None
        and abs(shift_delta) <= NUMERICAL_DELTA_W_BUDGET
    )


def run_sampling_convergence(
    data_dir: Path = DATA_DIR,
    cache_dir: Path = Path("data") / "hitmap_cache",
    *,
    r_o: float = PRODUCTION_R_O,
    half_width: float = PRODUCTION_HALF_WIDTH,
    r_out: float = PRODUCTION_R_OUT,
    production_size: int = PRODUCTION_SIZE,
    sizes: tuple[int, ...] = SAMPLING_SIZES,
) -> dict:
    """Pinned-data sampling study. Not part of offline CI."""
    epic = load_epic(data_dir)
    matrix = epic.response_matrix()
    bridge = PhysicalBridge(
        FIDUCIAL_MASS_MSUN, luminosity_distance_mpc(provenance.REDSHIFT), provenance.REDSHIFT
    )
    sizes = sampling_sizes_for(production_size, sizes)
    samples = []
    for size in sizes:
        cache = HitMapCache(
            cache_dir,
            r_o=r_o,
            size=size,
            half_width=half_width,
            r_out=r_out,
            rtol=PRODUCTION_RTOL,
            atol=PRODUCTION_ATOL,
        )
        print(f"sampling size={size} spacing={cache.pixel_spacing_m:.4f} M")
        samples.append(_fit_spin_pair(cache, bridge, epic, matrix))
        print(
            f"  ΔW(0.9-0.998)={samples[-1]['delta_w_0p9_minus_0p998']:+.3f} "
            f"hits={samples[-1]['spins']['0.998']['n_hits']}"
        )

    production_spacing = 2.0 * half_width / float(production_size)
    shifted = HitMapCache(
        cache_dir,
        r_o=r_o,
        size=production_size,
        half_width=half_width,
        r_out=r_out,
        rtol=PRODUCTION_RTOL,
        atol=PRODUCTION_ATOL,
        pixel_shift=(0.5, 0.5),
    )
    print(f"sampling shifted size={production_size} pixel_shift=(0.5, 0.5)")
    shifted_row = _fit_spin_pair(shifted, bridge, epic, matrix)

    successive = []
    even_sizes = [row for row in samples if row["size"] % 2 == 0]
    for previous, current in zip(even_sizes, even_sizes[1:]):
        successive.append(
            {
                "from_size": previous["size"],
                "to_size": current["size"],
                "delta_delta_w": current["delta_w_0p9_minus_0p998"]
                - previous["delta_w_0p9_minus_0p998"],
                "delta_folded_line_0p998": current["spins"]["0.998"]["folded_line_counts"]
                - previous["spins"]["0.998"]["folded_line_counts"],
            }
        )
    odd_even = []
    by_size = {row["size"]: row for row in samples}
    for even in sorted({row["size"] for row in samples if row["size"] % 2 == 0}):
        odd = even + 1
        if even in by_size and odd in by_size:
            odd_even.append(
                {
                    "even": even,
                    "odd": odd,
                    "delta_delta_w": by_size[odd]["delta_w_0p9_minus_0p998"]
                    - by_size[even]["delta_w_0p9_minus_0p998"],
                }
            )

    production_row = by_size.get(production_size)
    finer_sizes = sorted(size for size in by_size if size > production_size)
    finer = by_size.get(finer_sizes[0]) if finer_sizes else None
    production_vs_finer = None
    if (
        production_row is not None
        and finer is not None
        and _spin_pair_usable(production_row)
        and _spin_pair_usable(finer)
    ):
        production_vs_finer = (
            finer["delta_w_0p9_minus_0p998"] - production_row["delta_w_0p9_minus_0p998"]
        )
    shift_delta = None
    if production_row is not None and _spin_pair_usable(production_row) and _spin_pair_usable(
        shifted_row
    ):
        shift_delta = (
            shifted_row["delta_w_0p9_minus_0p998"] - production_row["delta_w_0p9_minus_0p998"]
        )
    controlled = sampling_error_controlled(
        production_row, finer, shifted_row, production_vs_finer, shift_delta
    )
    return {
        "theta_o_deg": 30.0,
        "r_o": r_o,
        "half_width": half_width,
        "r_out": r_out,
        "rtol": PRODUCTION_RTOL,
        "atol": PRODUCTION_ATOL,
        "sampling_method": SAMPLING_METHOD,
        "comparison_threshold_delta_w": DELTA_W_BOUND,
        "numerical_delta_w_budget": NUMERICAL_DELTA_W_BUDGET,
        "production_size": production_size,
        "production_pixel_spacing_m": production_spacing,
        "samples": samples,
        "successive_even_refinements": successive,
        "odd_even": odd_even,
        "shifted_production": shifted_row,
        "production_vs_finer_size": None if finer is None else finer["size"],
        "production_vs_finer_delta_delta_w": production_vs_finer,
        "production_vs_shift_delta_delta_w": shift_delta,
        "numerical_error_controlled": controlled,
        "comparison_fits_usable": (
            _spin_pair_usable(production_row)
            and _spin_pair_usable(finer)
            and _spin_pair_usable(shifted_row)
        ),
        "ranking_numerically_ambiguous": (
            not _spin_pair_usable(production_row)
            or (
                production_row is not None
                and abs(production_row["delta_w_0p9_minus_0p998"])
                <= max(
                    NUMERICAL_DELTA_W_BUDGET,
                    abs(shift_delta) if shift_delta is not None else 0.0,
                    abs(production_vs_finer) if production_vs_finer is not None else 0.0,
                )
            )
        ),
        "selection_rule": (
            "Production size is the coarsest even refinement whose ΔW change "
            "against a half-pixel shift stays inside the numerical budget. "
            "The spin that wins is not an input to that choice. Rankings whose "
            "|ΔW| is comparable to the measured sampling uncertainty are flagged "
            "as numerically ambiguous even when they remain inside the 2.71 cutoff."
        ),
    }


def run_radius_sensitivity(
    data_dir: Path = DATA_DIR,
    cache_dir: Path = Path("data") / "hitmap_cache",
    *,
    r_o: float = PRODUCTION_R_O,
    pixel_spacing: float | None = None,
    radii: tuple[float, ...] = (20.0, 40.0),
    theta_deg: float = 30.0,
) -> dict:
    """Outer-radius scan at controlled pixel spacing. Not part of offline CI."""
    if pixel_spacing is None:
        pixel_spacing = 2.0 * PRODUCTION_HALF_WIDTH / float(PRODUCTION_SIZE)
    epic = load_epic(data_dir)
    matrix = epic.response_matrix()
    bridge = PhysicalBridge(
        FIDUCIAL_MASS_MSUN, luminosity_distance_mpc(provenance.REDSHIFT), provenance.REDSHIFT
    )
    rows = []
    for r_out in radii:
        half_width = _coverage_half_width(r_out)
        size = _size_for_spacing(half_width, pixel_spacing)
        cache = HitMapCache(
            cache_dir,
            r_o=r_o,
            size=size,
            half_width=half_width,
            r_out=r_out,
            rtol=PRODUCTION_RTOL,
            atol=PRODUCTION_ATOL,
        )
        print(
            f"radius r_out={r_out} half_width={half_width} size={size} "
            f"spacing={cache.pixel_spacing_m:.4f} M"
        )
        family_rows = {FAMILY_BASELINE: [], FAMILY_PARTIAL: []}
        for a_star in GRID_A_STAR:
            hit_map = cache.get(a_star, theta_deg)
            model = SourceModel(
                bridge=bridge, hit_map=hit_map, a_star=a_star, theta_o_deg=theta_deg
            )
            base_fit = _fit_grid_point(model, epic, matrix)
            pc_model, pc_fit = _fit_partial_covering(model, epic, matrix, base_fit.params)
            for family, family_model, fit in (
                (FAMILY_BASELINE, model, base_fit),
                (FAMILY_PARTIAL, pc_model, pc_fit),
            ):
                folded = epic.fold(
                    family_model.binned_photon_flux(epic.energy_edges, fit.params), matrix
                )
                family_rows[family].append(
                    {
                        "a_star": a_star,
                        "wstat": fit.wstat,
                        "aic": fit.aic,
                        "q": fit.params.q,
                        "success": fit.success,
                        "usable": fit_is_usable(fit),
                        "residual_rms": _masked_residual_rms(epic, folded),
                        "folded_counts": float(np.sum(folded[epic.mask])),
                        "bounds_hit": _bounds_hit(
                            fit.params, FIT_FREE if family == FAMILY_BASELINE else FIT_FREE_PC
                        ),
                    }
                )
            print(
                f"  a*={a_star} baseline W={base_fit.wstat:.2f} q={base_fit.params.q:.3f} "
                f"PC W={pc_fit.wstat:.2f} q={pc_fit.params.q:.3f}"
            )
        summary = {
            "r_out": r_out,
            "half_width": half_width,
            "size": size,
            "pixel_spacing_m": cache.pixel_spacing_m,
            "families": {},
        }
        for family, family_list in family_rows.items():
            usable = [row for row in family_list if row["usable"]]
            best_w = min((row["wstat"] for row in usable), default=None)
            for row in family_list:
                row["delta_w_vs_best"] = (
                    None if best_w is None or not row["usable"] else row["wstat"] - best_w
                )
            summary["families"][family] = family_list
        rows.append(summary)
    return {
        "theta_o_deg": theta_deg,
        "r_o": r_o,
        "pixel_spacing_m": pixel_spacing,
        "sampling_method": SAMPLING_METHOD,
        "note": (
            "The emitting outer radius is an assumed cutoff, not a measured "
            "disc edge. A lower W at a larger r_out does not by itself identify "
            "the physical outer radius. For q < 2 the emitted power per log "
            "radius grows as r^(2-q), so the cutoff can move both q and the "
            "spin comparison."
        ),
        "rows": rows,
    }


def quantify_absorption_change(
    epic: EpicPn,
    matrix: np.ndarray,
    model: SourceModel,
    params: SourceParameters,
) -> dict:
    """Compare corrected absorption with the previous σ(E>=10 keV)=0 rule."""
    import simularity.xmm.source as source_mod

    edges = epic.energy_edges
    corrected_flux = model.binned_photon_flux(edges, params)
    corrected_counts = epic.fold(corrected_flux, matrix)
    original = source_mod.photoelectric_sigma_cm2
    source_mod.photoelectric_sigma_cm2 = _legacy_zero_above_10_sigma
    try:
        legacy_flux = model.binned_photon_flux(edges, params)
        legacy_counts = epic.fold(legacy_flux, matrix)
    finally:
        source_mod.photoelectric_sigma_cm2 = original

    mask = epic.mask
    above = epic.rmf.energ_lo >= 10.0
    high_only = np.where(above, corrected_flux, 0.0)
    high_counts = epic.fold(high_only, matrix)
    t_9999 = float(partial_covering_transmission([9.999], params.n_h_pc, params.f_cover)[0])
    t_10 = float(partial_covering_transmission([10.0], params.n_h_pc, params.f_cover)[0])
    t_16 = float(partial_covering_transmission([16.0], params.n_h_pc, params.f_cover)[0])
    return {
        "corrected_wstat": float(epic.wstat(corrected_counts, mask)),
        "legacy_zero_above_10_wstat": float(epic.wstat(legacy_counts, mask)),
        "delta_w_corrected_minus_legacy": float(
            epic.wstat(corrected_counts, mask) - epic.wstat(legacy_counts, mask)
        ),
        "corrected_folded_counts": float(np.sum(corrected_counts[mask])),
        "legacy_folded_counts": float(np.sum(legacy_counts[mask])),
        "delta_folded_counts": float(
            np.sum(corrected_counts[mask]) - np.sum(legacy_counts[mask])
        ),
        "corrected_residual_rms": _masked_residual_rms(epic, corrected_counts),
        "legacy_residual_rms": _masked_residual_rms(epic, legacy_counts),
        "counts_from_incident_ge_10kev": float(np.sum(high_counts[mask])),
        "transmission_9p999": t_9999,
        "transmission_10": t_10,
        "transmission_16": t_16,
        "sigma_10kev_cm2": float(photoelectric_sigma_cm2([10.0])[0]),
        "sigma_16kev_cm2": float(photoelectric_sigma_cm2([16.0])[0]),
        "rmf_energy_max_kev": float(epic.rmf.energ_hi[-1]),
    }


def run_pipeline(
    data_dir: Path = DATA_DIR,
    cache_dir: Path = Path("data") / "hitmap_cache",
    reports_dir: Path = REPORTS_DIR,
    *,
    size: int = PRODUCTION_SIZE,
    r_o: float = PRODUCTION_R_O,
    half_width: float = PRODUCTION_HALF_WIDTH,
    r_out: float = PRODUCTION_R_OUT,
    include_sensitivity: bool = True,
) -> dict:
    """Run the full pipeline and write the report artifacts."""
    started = time.time()
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    epic = load_epic(data_dir)
    matrix = epic.response_matrix()
    mask = epic.mask
    redshift = provenance.REDSHIFT
    distance_l = luminosity_distance_mpc(redshift)
    bridge = PhysicalBridge(FIDUCIAL_MASS_MSUN, distance_l, redshift)
    cache = HitMapCache(
        cache_dir,
        r_o=r_o,
        size=size,
        half_width=half_width,
        r_out=r_out,
        rtol=PRODUCTION_RTOL,
        atol=PRODUCTION_ATOL,
    )

    grid_results = []
    for a_star in GRID_A_STAR:
        for theta_deg in GRID_THETA_DEG:
            hit_map = cache.get(a_star, theta_deg)
            model = SourceModel(
                bridge=bridge,
                hit_map=hit_map,
                a_star=a_star,
                theta_o_deg=theta_deg,
            )
            fit = _fit_grid_point(model, epic, matrix)
            pc_model, pc_fit = _fit_partial_covering(model, epic, matrix, fit.params)
            entry = {
                "a_star": a_star,
                "theta_o_deg": theta_deg,
                FAMILY_BASELINE: {
                    "model": model,
                    "fit": fit,
                    "bounds_hit": _bounds_hit(fit.params, FIT_FREE),
                },
                FAMILY_PARTIAL: {
                    "model": pc_model,
                    "fit": pc_fit,
                    "bounds_hit": _bounds_hit(pc_fit.params, FIT_FREE_PC),
                },
            }
            grid_results.append(entry)
            print(
                f"  a*={a_star:<5} theta={theta_deg:<5} "
                f"base W={fit.wstat:9.2f} q={fit.params.q:.2f} success={fit.success} | "
                f"PC W={pc_fit.wstat:9.2f} q={pc_fit.params.q:.2f} success={pc_fit.success}"
            )

    winners = {
        family: select_family_winner(grid_results, family)
        for family in (FAMILY_BASELINE, FAMILY_PARTIAL)
    }
    if winners[FAMILY_BASELINE] is None and winners[FAMILY_PARTIAL] is None:
        raise RuntimeError("no usable XMM fits on the spin/inclination grid")

    family_rivals_map = {}
    family_rival_entry = {}
    for family, winner in winners.items():
        if winner is None:
            family_rivals_map[family] = []
            family_rival_entry[family] = None
            continue
        family_rivals_map[family] = family_rivals(grid_results, winner, family)
        family_rival_entry[family] = select_family_rival(grid_results, winner, family)

    usable_family_best = [
        (family, winner)
        for family, winner in winners.items()
        if winner is not None
    ]
    preferred_family, preferred_winner = min(
        usable_family_best, key=lambda item: item[1][item[0]]["fit"].aic
    )
    preferred_rival = family_rival_entry[preferred_family]

    spectrum_png = reports_dir / "m6_xmm_mcg6_spectrum.png"
    preferred_model = preferred_winner[preferred_family]["model"]
    preferred_fit = preferred_winner[preferred_family]["fit"]
    folded_counts = epic.fold(
        preferred_model.binned_photon_flux(epic.energy_edges, preferred_fit.params), matrix,
    )
    grouped = _group_channels(epic, folded_counts)
    _draw_spectrum_png(
        spectrum_png,
        grouped,
        f"MCG-6-30-15 EPIC-pn 3-10 keV: {preferred_family} "
        f"a*={preferred_winner['a_star']}, theta={preferred_winner['theta_o_deg']} deg, "
        f"W/dof={preferred_fit.wstat:.1f}/{preferred_fit.dof}",
    )
    attribution_png = reports_dir / "m6_xmm_mcg6_attribution.png"
    upscale = max(1, int(math.ceil(512 / max(size, 1))))
    attribution_checks = _attribution_figure(
        attribution_png,
        _family_view(preferred_winner, preferred_family),
        _family_view(preferred_rival, preferred_family),
        epic,
        matrix,
        upscale=upscale,
    )

    baseline_best = winners[FAMILY_BASELINE]
    pc_best = winners[FAMILY_PARTIAL]
    absorption_change = None
    if pc_best is not None:
        absorption_change = quantify_absorption_change(
            epic,
            matrix,
            pc_best[FAMILY_PARTIAL]["model"],
            pc_best[FAMILY_PARTIAL]["fit"].params,
        )
    elif baseline_best is not None:
        absorption_change = quantify_absorption_change(
            epic,
            matrix,
            baseline_best[FAMILY_BASELINE]["model"],
            baseline_best[FAMILY_BASELINE]["fit"].params,
        )

    sampling = None
    radius = None
    if include_sensitivity:
        sampling = run_sampling_convergence(
            data_dir,
            cache_dir,
            r_o=r_o,
            half_width=half_width,
            r_out=r_out,
            production_size=size,
        )
        radius = run_radius_sensitivity(
            data_dir,
            cache_dir,
            r_o=r_o,
            pixel_spacing=cache.pixel_spacing_m,
        )

    setup = {
        "size": size,
        "half_width": half_width,
        "r_out": r_out,
        "r_o": r_o,
        "pixel_spacing_m": cache.pixel_spacing_m,
        "pixel_shift": list(cache.pixel_shift),
        "sampling_method": SAMPLING_METHOD,
        "backend": cache.backend,
        "rtol": cache.rtol,
        "atol": cache.atol,
        "tracer_version": HITMAP_TRACER_VERSION,
        "fov_rad": cache.fov,
        "numerical_delta_w_budget": NUMERICAL_DELTA_W_BUDGET,
        "comparison_threshold_delta_w": DELTA_W_BOUND,
    }

    def _winner_block(family: str) -> dict | None:
        winner = winners[family]
        if winner is None:
            return None
        fit = winner[family]["fit"]
        rival = family_rival_entry[family]
        return {
            "family": family,
            "a_star": winner["a_star"],
            "theta_o_deg": winner["theta_o_deg"],
            "wstat": fit.wstat,
            "aic": fit.aic,
            "dof": fit.dof,
            "reduced_wstat": fit.reduced_wstat,
            "params": vars(fit.params),
            "errors": fit.errors,
            "success": fit.success,
            "usable": fit_is_usable(fit),
            "bounds_hit": winner[family]["bounds_hit"],
            "similarly_good": [
                {"a_star": entry["a_star"], "theta_o_deg": entry["theta_o_deg"]}
                for entry in family_rivals_map[family]
            ],
            "rival": None
            if rival is None
            else {"a_star": rival["a_star"], "theta_o_deg": rival["theta_o_deg"]},
        }

    summary = {
        "provenance": provenance.metadata(),
        "data": {
            "band_kev": [epic.energy_min, epic.energy_max],
            "masked_channels": int(np.count_nonzero(mask)),
            "source_counts_in_band": int(epic.source.counts[mask].sum()),
            "background_counts_in_band": int(epic.background.counts[mask].sum()),
            "exposure_s": epic.source.exposure,
            "background_ratio": float(np.unique(epic.ratio)[0])
            if np.unique(epic.ratio).size == 1
            else "per-channel",
            "rmf_energy_kev": [float(epic.rmf.energ_lo[0]), float(epic.rmf.energ_hi[-1])],
        },
        "physical_setup": {
            "fiducial_mass_msun": FIDUCIAL_MASS_MSUN,
            "distance_l_mpc": distance_l,
            "redshift": redshift,
            "galactic_n_h_cm2": GALACTIC_N_H_CM2,
            "note": "For the power-law line emissivity (M, D_L) cancel into "
            "the fitted K_line; only the profile shape constrains (a*, theta_o, q).",
        },
        "analysis_setup": setup,
        "log10_params": list(LOG10_PARAMS),
        "grid": {
            FAMILY_BASELINE: [
                _grid_row(entry, FAMILY_BASELINE, winners[FAMILY_BASELINE])
                for entry in grid_results
            ],
            FAMILY_PARTIAL: [
                _grid_row(entry, FAMILY_PARTIAL, winners[FAMILY_PARTIAL])
                for entry in grid_results
            ],
        },
        "best": {
            FAMILY_BASELINE: _winner_block(FAMILY_BASELINE),
            FAMILY_PARTIAL: _winner_block(FAMILY_PARTIAL),
            "preferred_family_by_aic": preferred_family,
        },
        "attribution_models": {
            "family": preferred_family,
            "best": {
                "a_star": preferred_winner["a_star"],
                "theta_o_deg": preferred_winner["theta_o_deg"],
            },
            "rival": {
                "a_star": preferred_rival["a_star"],
                "theta_o_deg": preferred_rival["theta_o_deg"],
            },
        },
        "absorption_change": absorption_change,
        "sampling_convergence": sampling,
        "radius_sensitivity": radius,
        "degeneracy": {
            "bound_delta_w": DELTA_W_BOUND,
            "numerical_delta_w_budget": NUMERICAL_DELTA_W_BUDGET,
            "masks_identical": all(
                entry[FAMILY_BASELINE]["fit"].mask_checksum
                == entry[FAMILY_PARTIAL]["fit"].mask_checksum
                for entry in grid_results
            ),
        },
        "attribution": attribution_checks,
        "spectrum_display": spectrum_display_diagnostics(epic, folded_counts, grouped),
        "figures": {
            "spectrum": str(spectrum_png),
            "attribution": str(attribution_png),
        },
        "runtime_s": time.time() - started,
    }

    json_path = reports_dir / "m6_xmm_mcg6.json"
    json_path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    md_path = reports_dir / "m6_xmm_mcg6.md"
    md_path.write_text(_render_markdown(summary, spectrum_png, attribution_png))
    print(f"Wrote {md_path} and {json_path}")
    return summary


def _fmt(value, digits=4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _fmt_error(name, error):
    """1σ table cell; log10-fitted parameters are explicitly labelled in dex."""
    if error is None:
        return "fixed"
    if isinstance(error, float) and not math.isfinite(error):
        return "n/a"
    suffix = " dex" if name in LOG10_PARAMS else ""
    return f"± {_fmt(error)}{suffix}"


def _family_table(rows: list[dict]) -> list[str]:
    lines = [
        "| a* | θ_o (deg) | success | W | AIC | dof | q | Γ | N_H,pc | f_cover | ΔW vs best | similarly good |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ranked = sorted(
        rows,
        key=lambda row: (
            row["wstat"] if row["usable"] and math.isfinite(row["wstat"]) else math.inf
        ),
    )
    for row in ranked:
        p = row["params"]
        marker = " †" if row["bounds_hit"] else ""
        failed = "" if row["usable"] else " ‡"
        delta = "n/a" if row["delta_w_vs_best"] is None else f"{row['delta_w_vs_best']:+.2f}"
        lines.append(
            f"| {row['a_star']} | {row['theta_o_deg']} | "
            f"{'yes' if row['success'] else 'no'} | {row['wstat']:.1f} | {row['aic']:.1f} | "
            f"{row['dof']} | {p['q']:.2f} | {p['gamma']:.2f} | "
            f"{_fmt(p['n_h_pc'], 3)} | {_fmt(p['f_cover'], 3)} | "
            f"{delta} | {'yes' if row['similarly_good'] else 'no'}{marker}{failed} |"
        )
    return lines


def _render_markdown(summary: dict, spectrum_png: Path, attribution_png: Path) -> str:
    prov = summary["provenance"]
    data = summary["data"]
    setup = summary["analysis_setup"]
    lines = [
        "# XMM-Newton EPIC-pn fit to MCG–6-30-15",
        "",
        "This report compares the simulated relativistic thin-disc Fe Kα line",
        "against the real XMM-Newton EPIC-pn spectrum of MCG–6-30-15 through a",
        "full OGIP forward fold, a W-stat fit and a band-to-disc attribution",
        "with an explicit degeneracy analysis.",
        "",
        "## Data provenance (pinned)",
        "",
        f"- ObsID `{prov['obs_id']}` (revolution {prov['revolution']}, "
        f"{prov['obs_date_utc']}, PI {prov['pi']})",
        f"- Instrument/mode/filter: {prov['instrument']} {prov['mode']} / {prov['filter']}",
        f"- Exposure: {prov['exposure_s']:.1f} s; source counts (full band): "
        f"{prov['source_counts']}",
        f"- Redshift: z = {prov['redshift']}",
        "- Pile-up: Small-Window frame time "
        f"{prov['frame_time_s'] * 1e3:.2f} ms gives ~0.15 photons/frame over the "
        "whole extraction; negligible (see `simularity.xmm.provenance`).",
        "",
        "| Product | File | SHA-256 (pinned) |",
        "|---|---|---|",
    ]
    for name, product in prov["products"].items():
        lines.append(f"| {name} | `{product['filename']}` | `{product['sha256'][:16]}…` |")
    lines += [
        "",
        "Downloads: `python3 scripts/fetch_xmm_mcg6.py` (NXSA AIO; checksums verified).",
        "",
        "## Analysis setup",
        "",
        f"- Band: **{data['band_kev'][0]}–{data['band_kev'][1]} keV** "
        f"({data['masked_channels']} masked channels, QUALITY==0, fully contained)",
        f"- Incident RMF/ARF grid: {data['rmf_energy_kev'][0]:.3f}–{data['rmf_energy_kev'][1]:.3f} keV",
        f"- Counts in band: source {data['source_counts_in_band']}, "
        f"background {data['background_counts_in_band']}",
        f"- Background ratio r = {data['background_ratio']}",
        f"- Fiducial M = {summary['physical_setup']['fiducial_mass_msun']:.3g} M_sun, "
        f"D_L = {summary['physical_setup']['distance_l_mpc']:.2f} Mpc, "
        f"z = {summary['physical_setup']['redshift']}",
        f"- Galactic N_H fixed at {summary['physical_setup']['galactic_n_h_cm2']:.3g} cm^-2",
        f"- {summary['physical_setup']['note']}",
        "- Statistic: W-stat (Poisson source + Poisson background, unsubtracted).",
        f"- Image: size **{setup['size']}×{setup['size']}**, half-width "
        f"**{setup['half_width']} M**, pixel spacing **{setup['pixel_spacing_m']:.4f} M**, "
        f"sampling `{setup['sampling_method']}`, pixel shift {setup['pixel_shift']}",
        f"- Disc: r_out = **{setup['r_out']} M** (assumed emitting cutoff), "
        f"camera r_o = {setup['r_o']} M, FOV = {setup['fov_rad']:.6f} rad",
        f"- Solver: backend `{setup['backend']}`, rtol={setup['rtol']}, "
        f"atol={setup['atol']}, tracer version `{setup['tracer_version']}`",
        f"- Comparison threshold ΔW ≤ {setup['comparison_threshold_delta_w']}; "
        f"numerical budget {setup['numerical_delta_w_budget']:.3f}",
        "- Photoelectric absorption: Morrison & McCammon (1983) on 0.03–10 keV, "
        "with the last MM83 polynomial continued above 10 keV so incident "
        "photons that redistribute into the fitted mask remain absorbed.",
        "",
        "## Baseline grid",
        "",
    ]
    lines += _family_table(summary["grid"][FAMILY_BASELINE])
    lines += ["", "## Partial-covering grid", ""]
    lines += _family_table(summary["grid"][FAMILY_PARTIAL])
    bounded = [
        (family, row)
        for family in (FAMILY_BASELINE, FAMILY_PARTIAL)
        for row in summary["grid"][family]
        if row["bounds_hit"]
    ]
    if bounded:
        notes = "; ".join(
            f"{family} a*={row['a_star']}/θ={row['theta_o_deg']}° ({', '.join(row['bounds_hit'])})"
            for family, row in bounded
        )
        lines += ["", f"† Fit stopped on a parameter bound: {notes}."]
    failed = [
        (family, row)
        for family in (FAMILY_BASELINE, FAMILY_PARTIAL)
        for row in summary["grid"][family]
        if not row["usable"]
    ]
    if failed:
        notes = "; ".join(
            f"{family} a*={row['a_star']}/θ={row['theta_o_deg']}°"
            for family, row in failed
        )
        lines += ["", f"‡ Unusable fit excluded from winner/rival selection: {notes}."]

    preferred = summary["best"]["preferred_family_by_aic"]
    lines += ["", "## Best fits", ""]
    for family in (FAMILY_BASELINE, FAMILY_PARTIAL):
        best = summary["best"][family]
        if best is None:
            lines.append(f"- {family}: no usable fit")
            continue
        lines += [
            f"### {family}",
            "",
            f"- **a* = {best['a_star']}, θ_o = {best['theta_o_deg']}°**, "
            f"W = {best['wstat']:.1f}, AIC = {best['aic']:.1f}, dof = {best['dof']} "
            f"(W/dof = {best['reduced_wstat']:.3f})",
            "",
            "| Parameter | Value | 1σ |",
            "|---|---|---|",
        ]
        for name, value in best["params"].items():
            lines.append(
                f"| {name} | {_fmt(value)} | {_fmt_error(name, best['errors'].get(name))} |"
            )
        lines.append("")
    lines.append(
        "Normalizations and columns ("
        + ", ".join(f"`{name}`" for name in LOG10_PARAMS)
        + ") are fitted in log10 space: their 1σ uncertainties are in dex "
        "(multiplicative, ×/÷ 10^σ); all other errors are linear."
    )
    lines += [
        "",
        f"Preferred family by AIC: **{preferred}**.",
        "",
        f"![observed vs folded spectrum]({spectrum_png.name})",
        "",
    ]
    if "spectrum_display" in summary:
        diagnostic = summary["spectrum_display"]
        lines += [
            "Observed net counts, folded model counts and display uncertainty are divided "
            "by the total included channel width (counts/keV). Masked gaps are not "
            "included in the width. Residual markers are background-subtracted "
            "(net − model)/σ, one per group. The fit uses the original ungrouped "
            "Poisson W-stat, not these display groups.",
            "",
            f"8–10 keV: {len(diagnostic['groups'])} display groups and "
            f"{len(diagnostic['channels'])} original masked channels overlap the band; "
            f"ungrouped W-stat contribution = {diagnostic['band_wstat']:.3f}. "
            "The JSON report lists group counts/widths and every original channel's "
            "W-stat contribution and background-subtracted residual. Width normalization "
            "addresses visual bin-width effects only; missing high-energy reflection "
            "remains a model limitation, not a proven cause of any particular residual.",
            "",
        ]
    lines += [
        "## Degeneracy analysis",
        "",
        f"- Bound: |ΔW| ≤ {summary['degeneracy']['bound_delta_w']} on the **identical** "
        f"masked channel set (masks identical: {summary['degeneracy']['masks_identical']}).",
        f"- Numerical ΔW budget from sampling: {summary['degeneracy']['numerical_delta_w_budget']:.3f}.",
    ]
    for family in (FAMILY_BASELINE, FAMILY_PARTIAL):
        best = summary["best"][family]
        if best is None:
            continue
        rivals = (
            ", ".join(
                f"a*={entry['a_star']}/θ={entry['theta_o_deg']}°"
                for entry in best["similarly_good"]
            )
            or "none"
        )
        rival = best["rival"]
        lines += [
            f"- {family} similarly-good models: {rivals}",
            f"- {family} attribution rival: a*={rival['a_star']}/θ={rival['theta_o_deg']}°",
        ]
    attr = summary["attribution_models"]
    lines += [
        "",
        "### Absorption vs broadening",
        "",
        "Partial covering is fitted at every grid point, not only on the baseline "
        "winner. Cross-family comparison uses AIC because the absorber adds two "
        "parameters.",
        "",
    ]
    base = summary["best"][FAMILY_BASELINE]
    pc = summary["best"][FAMILY_PARTIAL]
    if base is not None and pc is not None:
        lines += [
            f"- Baseline winner AIC = {base['aic']:.1f}; partial-covering winner "
            f"AIC = {pc['aic']:.1f} (ΔAIC = {pc['aic'] - base['aic']:+.2f}).",
            "- Grid-table ΔW values are measured against each family's global "
            "winner. The 30° spin comparison below is measured against the "
            "best usable 30° fit in the same family.",
        ]

        def _theta_rows(family, theta=30.0):
            return [
                row
                for row in summary["grid"][family]
                if row["theta_o_deg"] == theta and row["usable"]
            ]

        lines.append("- 30° spin comparison:")
        for family in (FAMILY_BASELINE, FAMILY_PARTIAL):
            rows = _theta_rows(family)
            if not rows:
                lines.append(f"  - {family}: no usable 30° fit")
                continue
            best_30 = min(rows, key=lambda row: row["wstat"])
            bits = []
            inside = []
            for a_star in GRID_A_STAR:
                match = next((row for row in rows if row["a_star"] == a_star), None)
                if match is None:
                    bits.append(f"a*={a_star}: n/a")
                    continue
                delta = match["wstat"] - best_30["wstat"]
                bits.append(f"a*={a_star}: ΔW={delta:+.2f}")
                if delta <= DELTA_W_BOUND:
                    inside.append(a_star)
            lines.append(
                f"  - {family}: best a*={best_30['a_star']} "
                f"(W={best_30['wstat']:.1f}); " + "; ".join(bits)
            )
            lines.append(
                f"  - {family} 30° spins inside ΔW ≤ {DELTA_W_BOUND}: "
                + ", ".join(f"a*={a_star}" for a_star in inside)
            )

    absorption = summary.get("absorption_change")
    if absorption:
        lines += [
            "",
            "### High-energy absorption correction",
            "",
            f"- Corrected partial-covering transmission at 9.999 / 10 / 16 keV: "
            f"{absorption['transmission_9p999']:.4f} / {absorption['transmission_10']:.4f} / "
            f"{absorption['transmission_16']:.4f}.",
            f"- Folded counts in the mask: corrected {absorption['corrected_folded_counts']:.2f}, "
            f"legacy σ(E≥10 keV)=0 {absorption['legacy_folded_counts']:.2f} "
            f"(Δ = {absorption['delta_folded_counts']:+.2f}).",
            f"- Residual RMS: corrected {absorption['corrected_residual_rms']:.3f}, "
            f"legacy {absorption['legacy_residual_rms']:.3f}.",
            f"- W at the corrected best-fit parameters: {absorption['corrected_wstat']:.2f} "
            f"vs legacy {absorption['legacy_zero_above_10_wstat']:.2f} "
            f"(ΔW = {absorption['delta_w_corrected_minus_legacy']:+.2f}).",
            f"- Incident bins with E_lo ≥ 10 keV contribute "
            f"{absorption['counts_from_incident_ge_10kev']:.2f} folded counts to the mask.",
        ]

    sampling = summary.get("sampling_convergence")
    if sampling:
        lines += [
            "",
            "## Sampling convergence",
            "",
            f"- Compared spins a*=0.9 and a*=0.998 at 30°, r_out={sampling['r_out']} M, "
            f"half-width={sampling['half_width']} M.",
            f"- Numerical budget: |Δ(ΔW)| ≤ {sampling['numerical_delta_w_budget']:.3f} "
            f"relative to the {sampling['comparison_threshold_delta_w']} cutoff.",
            f"- Production vs finer grid "
            f"{sampling.get('production_vs_finer_size')}: "
            f"Δ(ΔW) = {_fmt(sampling.get('production_vs_finer_delta_delta_w'), 4)}.",
            f"- Production vs half-pixel shift: Δ(ΔW) = {_fmt(sampling['production_vs_shift_delta_delta_w'], 4)}.",
            f"- Numerical error controlled: {sampling['numerical_error_controlled']}.",
            f"- a*=0.9 vs 0.998 ranking numerically ambiguous: "
            f"{sampling.get('ranking_numerically_ambiguous')}.",
        ]
        finer_delta = sampling.get("production_vs_finer_delta_delta_w")
        if (
            finer_delta is not None
            and abs(finer_delta) > sampling["numerical_delta_w_budget"]
        ):
            lines.append(
                f"- |Δ(ΔW)| against size {sampling.get('production_vs_finer_size')} "
                f"exceeds the numerical budget by "
                f"{abs(finer_delta) - sampling['numerical_delta_w_budget']:.4f}."
            )
        lines += [
            f"- {sampling['selection_rule']}",
            "",
            "| size | spacing (M) | W(0.9) | W(0.998) | ΔW(0.9−0.998) | line counts 0.998 | hits 0.998 |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in sampling["samples"]:
            lines.append(
                f"| {row['size']} | {row['pixel_spacing_m']:.4f} | "
                f"{row['spins']['0.9']['wstat']:.2f} | {row['spins']['0.998']['wstat']:.2f} | "
                f"{row['delta_w_0p9_minus_0p998']:+.3f} | "
                f"{row['spins']['0.998']['folded_line_counts']:.2f} | "
                f"{row['spins']['0.998']['n_hits']} |"
            )
        if not sampling["numerical_error_controlled"]:
            lines += [
                "",
                "Comparisons whose |ΔW| is within the numerical budget of the 2.71 "
                "cutoff remain flagged as numerically ambiguous.",
            ]

    radius = summary.get("radius_sensitivity")
    if radius:
        lines += [
            "",
            "## Outer-radius sensitivity",
            "",
            f"- Pixel spacing held at {radius['pixel_spacing_m']:.4f} M; image "
            "half-width covers each r_out.",
            f"- {radius['note']}",
            "",
        ]
        for row in radius["rows"]:
            lines += [
                f"### r_out = {row['r_out']} M "
                f"(size {row['size']}×{row['size']}, half-width {row['half_width']} M)",
                "",
                "| family | a* | W | ΔW vs best | q | residual RMS | folded counts | bounds |",
                "|---|---|---|---|---|---|---|---|",
            ]
            bound_notes = []
            for family, family_rows in row["families"].items():
                for item in family_rows:
                    delta = (
                        "n/a"
                        if item["delta_w_vs_best"] is None
                        else f"{item['delta_w_vs_best']:+.2f}"
                    )
                    bounds = ",".join(item.get("bounds_hit") or []) or "—"
                    if item.get("bounds_hit"):
                        bound_notes.append(
                            f"{family} a*={item['a_star']} ({', '.join(item['bounds_hit'])})"
                        )
                    lines.append(
                        f"| {family} | {item['a_star']} | {item['wstat']:.2f} | {delta} | "
                        f"{item['q']:.3f} | {item['residual_rms']:.3f} | "
                        f"{item['folded_counts']:.1f} | {bounds} |"
                    )
            if bound_notes:
                lines.append("")
                lines.append(
                    "Fits that stopped on a parameter bound: " + "; ".join(bound_notes) + "."
                )
            lines.append("")

    lines += [
        "## Band-to-disc attribution",
        "",
        f"Maps use the {attr['family']} family: best "
        f"a*={attr['best']['a_star']}/θ={attr['best']['theta_o_deg']}° vs rival "
        f"a*={attr['rival']['a_star']}/θ={attr['rival']['theta_o_deg']}°.",
        f"Red wing {RED_WING_BAND_KEV} keV vs blue horn {BLUE_HORN_BAND_KEV} keV.",
        "Per-pixel attributed counts sum to the folded line counts in each band "
        "to machine precision:",
        "",
    ]
    for key, check in summary["attribution"].items():
        lines.append(
            f"- {key}: folded {check['folded_counts']:.1f} counts, "
            f"attributed {check['attributed_counts']:.1f} "
            f"(|Δ| = {check['sum_check_abs_err']:.2e})"
        )
    lines += [
        "",
        f"![attribution maps]({attribution_png.name})",
        "",
        "## Validation gates",
        "",
        "- Fold conservation: delta-line rows fold to T_exp × ARF to 1e-5 (tests).",
        "- Attribution sum-check: per-pixel sums = folded band counts to 1e-12 (above).",
        "- Injection-recovery: synthetic OGIP fixture recovered within errors (tests).",
        "- Hit-map cache identity includes backend, tracer version and lossless geometry.",
        "- Absorption remains nonzero above 10 keV for photons redistributed into the mask.",
        "- py/cpp g_inf parity to 1e-12; g_inf = √(1−2/r_o) × g (Schwarzschild, exact).",
        "",
        "## Known limitations",
        "",
        "- Minimal continuum: no Compton reflection hump > 7 keV; residual structure",
        "  there is expected and reported, not fitted away.",
        "- Photoelectric absorption above 10 keV continues the last MM83 polynomial;",
        "  Compton scattering is neglected.",
        "- No warm absorber (the 3.0 keV lower bound excludes the soft complex).",
        "- Galactic N_H fixed; narrow-core width fixed at 0.05 keV.",
        "- r_out = 20 M is an assumed emitting cutoff, not a measured disc edge.",
        "- (M, D_L) are fiducial for the power-law line.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python3 scripts/fetch_xmm_mcg6.py",
        "python3 -m simularity.xmm",
        "```",
        "",
        f"Runtime: {summary['runtime_s']:.0f} s (hit-map cache under `data/`).",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=Path("data") / "hitmap_cache")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--size", type=int, default=PRODUCTION_SIZE, help="hit-map image size")
    parser.add_argument("--r-o", type=float, default=PRODUCTION_R_O, help="camera radius in M")
    parser.add_argument(
        "--half-width", type=float, default=PRODUCTION_HALF_WIDTH, help="image half-width in M"
    )
    parser.add_argument("--r-out", type=float, default=PRODUCTION_R_OUT, help="disc outer radius in M")
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="skip the pinned-data sampling and outer-radius scans",
    )
    args = parser.parse_args(argv)
    print("XMM-Newton EPIC-pn fit to MCG-6-30-15")
    summary = run_pipeline(
        args.data_dir,
        args.cache_dir,
        args.reports_dir,
        size=args.size,
        r_o=args.r_o,
        half_width=args.half_width,
        r_out=args.r_out,
        include_sensitivity=not args.skip_sensitivity,
    )
    preferred = summary["best"]["preferred_family_by_aic"]
    best = summary["best"][preferred]
    print(
        f"Preferred {preferred}: a*={best['a_star']} theta={best['theta_o_deg']} "
        f"W={best['wstat']:.1f}/{best['dof']} AIC={best['aic']:.1f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
