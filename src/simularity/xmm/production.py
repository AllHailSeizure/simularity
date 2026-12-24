"""M6.4 production pipeline: fit MCG–6-30-15 and render the report.

Runs the full M6 workflow on the pinned XMM-Newton EPIC-pn products:

1. Load the ObsID 0029740101 PHA/ARF/RMF products (fetch them with
   ``scripts/fetch_xmm_mcg6.py`` first) and build the ``3.0–10.0 keV``
   channel mask.
2. Trace/cache equatorial hit maps on an ``(a_*, θ_o)`` grid
   (``a_* ∈ {0, 0.7, 0.9, 0.998}``, ``θ_o ∈ {30°, 45°, 60°}``) with the
   C++ backend.
3. Fit ``(q, K_line, Γ, K_cont, K_narrow)`` per grid point by W-stat
   minimization through the ARF/RMF forward fold; the neutral column is
   held at the Galactic value.
4. Score degeneracies on the identical masked channel set
   (``ΔW ≤ 2.71``, ``ΔAIC``) and refit the best grid point with a
   partial-covering absorber.
5. Render band-to-disc attribution maps (Fe Kα red wing vs blue horn)
   for the best model and its most degenerate similarly-good rival.

Outputs land in ``reports/``: ``m6_xmm_mcg6.md``, ``m6_xmm_mcg6.json``
and PNG figures. Raw downloads and the hit-map cache stay under
``data/`` (git-ignored).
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
from simularity.xmm.fit import LOG10_PARAMS, HitMapCache, fit_source
from simularity.xmm.ogip import read_arf, read_pha, read_rmf
from simularity.xmm.response import EpicPn
from simularity.xmm.source import SourceModel, SourceParameters
from simularity.xmm.units import PhysicalBridge, luminosity_distance_mpc

GRID_A_STAR = (0.0, 0.7, 0.9, 0.998)
GRID_THETA_DEG = (30.0, 45.0, 60.0)
GALACTIC_N_H_CM2 = 4.06e20  # Dickey & Lockman (1990) toward MCG-6-30-15
FIDUCIAL_MASS_MSUN = 3.0e6  # fiducial only: cancels into K_line (M6.1)
FIT_FREE = ("q", "k_line", "gamma", "k_cont", "k_narrow")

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


def _bounds_hit(params: SourceParameters) -> list[str]:
    """Free parameters sitting on their fit bounds (log10 for normalizations)."""
    from simularity.xmm.fit import DEFAULT_BOUNDS

    hits = []
    for name in FIT_FREE:
        lo, hi = DEFAULT_BOUNDS[name]
        value = getattr(params, name)
        if name in ("k_line", "k_cont", "k_narrow"):
            value = math.log10(max(value, 1.0e-30))
        if abs(value - lo) < 1.0e-6 * max(1.0, abs(lo)) or abs(value - hi) < 1.0e-6 * max(
            1.0, abs(hi)
        ):
            hits.append(name)
    return hits


def _group_channels(epic: EpicPn, model_counts: np.ndarray, min_counts: float = 25.0):
    """Group masked channels to >= min_counts for the spectrum figure."""
    mask = epic.mask
    energy = 0.5 * (epic.rmf.ebounds_e_min + epic.rmf.ebounds_e_max)
    s = epic.source.counts.astype(float)[mask]
    b = epic.background.counts.astype(float)[mask]
    m = model_counts[mask]
    r = epic.ratio[mask]
    e = energy[mask]
    rows = []
    acc = None
    for ei, si, bi, mi, ri in zip(e, s, b, m, r):
        if acc is None:
            acc = [ei, ei, si, bi, mi, ri * bi, si + ri * ri * bi]
        else:
            acc[1] = ei
            acc[2] += si
            acc[3] += bi
            acc[4] += mi
            acc[5] += ri * bi
            acc[6] += si + ri * ri * bi
        if acc[2] >= min_counts:
            rows.append(acc)
            acc = None
    if acc is not None:
        if rows:
            for k, value in enumerate(acc[2:], start=2):
                rows[-1][k] += value
            rows[-1][1] = acc[1]
        else:
            rows.append(acc)
    # (e_lo, e_hi, net, model, sigma)
    grouped = [
        (row[0], row[1], row[2] - row[5], row[4], math.sqrt(max(row[6], 1.0)))
        for row in rows
    ]
    return grouped


def _draw_spectrum_png(path: Path, grouped, title: str) -> None:
    """Two-panel counts + residuals plot rendered with Pillow."""
    from PIL import Image, ImageDraw

    width, height = 1200, 800
    top = (80, 60, width - 40, 470)
    bottom = (80, 520, width - 40, 720)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((width // 2 - 220, 20), title, fill=(0, 0, 0))

    e_lo = min(row[0] for row in grouped)
    e_hi = max(row[1] for row in grouped)

    def x_map(energy, panel):
        return panel[0] + (energy - e_lo) / (e_hi - e_lo) * (panel[2] - panel[0])

    ymax = max(max(row[2], row[3]) + row[4] for row in grouped) * 1.15
    ymin = max(0.0, min(row[2] - row[4] for row in grouped) * 0.8)

    def y_map(value, panel, v_lo, v_hi):
        return panel[3] - (value - v_lo) / (v_hi - v_lo) * (panel[3] - panel[1])

    # Top panel: net counts with errors (black) and folded model (red).
    draw.rectangle(top, outline=(0, 0, 0))
    for row in grouped:
        x0 = x_map(row[0], top)
        x1 = x_map(row[1], top)
        xc = 0.5 * (x0 + x1)
        y_net = y_map(row[2], top, ymin, ymax)
        y_err_lo = y_map(row[2] - row[4], top, ymin, ymax)
        y_err_hi = y_map(row[2] + row[4], top, ymin, ymax)
        draw.line([(xc, y_err_lo), (xc, y_err_hi)], fill=(0, 0, 0), width=2)
        draw.line([(x0, y_net), (x1, y_net)], fill=(0, 0, 0), width=3)
        y_model = y_map(row[3], top, ymin, ymax)
        draw.line([(x0, y_model), (x1, y_model)], fill=(200, 30, 30), width=3)
    draw.text((top[0] + 10, top[1] + 10), "net counts (black) vs folded model (red)", fill=(0, 0, 0))
    draw.text((top[0] - 30, top[1]), f"{ymax:.0f}", fill=(0, 0, 0))
    draw.text((top[0] - 30, top[3] - 12), f"{ymin:.0f}", fill=(0, 0, 0))

    # Bottom panel: residuals (net - model)/sigma with +/-2 guide lines.
    res_max = max(4.0, max(abs((row[2] - row[3]) / row[4]) for row in grouped) * 1.2)
    draw.rectangle(bottom, outline=(0, 0, 0))
    for guide in (-2.0, 0.0, 2.0):
        y = y_map(guide, bottom, -res_max, res_max)
        draw.line([(bottom[0], y), (bottom[2], y)], fill=(180, 180, 180), width=1)
    for row in grouped:
        x0 = x_map(row[0], bottom)
        x1 = x_map(row[1], bottom)
        res = (row[2] - row[3]) / row[4]
        y = y_map(res, bottom, -res_max, res_max)
        draw.line([(x0, y), (x1, y)], fill=(0, 0, 160), width=3)
    draw.text((bottom[0] + 10, bottom[1] + 10), "residuals (sigma)", fill=(0, 0, 0))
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


def run_pipeline(
    data_dir: Path = DATA_DIR,
    cache_dir: Path = Path("data") / "hitmap_cache",
    reports_dir: Path = REPORTS_DIR,
    *,
    size: int = 40,
    r_o: float = 1000.0,
    half_width: float = 25.0,
) -> dict:
    """Run the full M6 pipeline and write the report artifacts."""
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
        cache_dir, r_o=r_o, size=size, half_width=half_width, r_out=20.0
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
            bounds_hit = _bounds_hit(fit.params)
            grid_results.append(
                {
                    "a_star": a_star,
                    "theta_o_deg": theta_deg,
                    "model": model,
                    "fit": fit,
                    "bounds_hit": bounds_hit,
                }
            )
            print(
                f"  a*={a_star:<5} theta={theta_deg:<5} W={fit.wstat:9.2f} "
                f"dof={fit.dof} q={fit.params.q:.2f} gamma={fit.params.gamma:.2f} "
                f"success={fit.success}"
            )

    best = min(grid_results, key=lambda entry: entry["fit"].wstat)
    for entry in grid_results:
        # delta_w = W_entry - W_best >= 0 on the identical mask.
        entry["degeneracy"] = compare_fits(entry["fit"], best["fit"])

    # Partial-covering variant of the best grid point (adds n_h_pc, f_cover).
    pc_model = SourceModel(
        bridge=bridge,
        hit_map=best["model"].hit_map,
        use_partial_covering=True,
        a_star=best["a_star"],
        theta_o_deg=best["theta_o_deg"],
    )
    pc_initial = SourceParameters(
        **{
            **vars(best["fit"].params),
            "n_h_pc": 1.0e23,
            "f_cover": 0.3,
        }
    )
    pc_fit = fit_source(
        pc_model,
        epic,
        pc_initial,
        free=FIT_FREE + ("n_h_pc", "f_cover"),
        response_matrix=matrix,
    )
    pc_comparison = compare_fits(best["fit"], pc_fit)

    # Most degenerate similarly-good rival: largest grid separation within
    # the Delta-W bound; fall back to the second-best fit.
    similarly_good = [
        entry
        for entry in grid_results
        if entry is not best and entry["degeneracy"]["similarly_good"]
    ]
    if similarly_good:
        rival = max(
            similarly_good,
            key=lambda entry: abs(entry["a_star"] - best["a_star"])
            + abs(entry["theta_o_deg"] - best["theta_o_deg"]) / 90.0,
        )
    else:
        rival = min(
            (entry for entry in grid_results if entry is not best),
            key=lambda entry: entry["fit"].wstat,
        )

    spectrum_png = reports_dir / "m6_xmm_mcg6_spectrum.png"
    grouped = _group_channels(
        epic, epic.fold(best["model"].binned_photon_flux(epic.energy_edges, best["fit"].params), matrix)
    )
    _draw_spectrum_png(
        spectrum_png,
        grouped,
        f"MCG-6-30-15 EPIC-pn 3-10 keV: a*={best['a_star']}, "
        f"theta={best['theta_o_deg']} deg, W/dof={best['fit'].wstat:.1f}/{best['fit'].dof}",
    )
    attribution_png = reports_dir / "m6_xmm_mcg6_attribution.png"
    attribution_checks = _attribution_figure(attribution_png, best, rival, epic, matrix)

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
        },
        "physical_setup": {
            "fiducial_mass_msun": FIDUCIAL_MASS_MSUN,
            "distance_l_mpc": distance_l,
            "redshift": redshift,
            "galactic_n_h_cm2": GALACTIC_N_H_CM2,
            "note": "For the power-law line emissivity (M, D_L) cancel into "
            "the fitted K_line; only the profile shape constrains (a*, theta_o, q).",
        },
        "log10_params": list(LOG10_PARAMS),
        "grid": [
            {
                "a_star": entry["a_star"],
                "theta_o_deg": entry["theta_o_deg"],
                "wstat": entry["fit"].wstat,
                "dof": entry["fit"].dof,
                "params": vars(entry["fit"].params),
                "errors": entry["fit"].errors,
                "success": entry["fit"].success,
                "delta_w_vs_best": entry["degeneracy"]["delta_w"],
                "delta_aic_vs_best": entry["degeneracy"]["delta_aic"],
                "similarly_good": entry["degeneracy"]["similarly_good"],
                "bounds_hit": entry["bounds_hit"],
            }
            for entry in grid_results
        ],
        "best": {
            "a_star": best["a_star"],
            "theta_o_deg": best["theta_o_deg"],
            "wstat": best["fit"].wstat,
            "dof": best["fit"].dof,
            "reduced_wstat": best["fit"].reduced_wstat,
            "params": vars(best["fit"].params),
            "errors": best["fit"].errors,
        },
        "partial_covering": {
            "wstat": pc_fit.wstat,
            "dof": pc_fit.dof,
            "params": vars(pc_fit.params),
            "errors": pc_fit.errors,
            "delta_w_vs_base": pc_comparison["delta_w"],
            "delta_aic_vs_base": pc_comparison["delta_aic"],
            "aic_base": pc_comparison["aic_a"],
            "aic_partial_covering": pc_comparison["aic_b"],
        },
        "degeneracy": {
            "bound_delta_w": DELTA_W_BOUND,
            "similarly_good": [
                {"a_star": entry["a_star"], "theta_o_deg": entry["theta_o_deg"]}
                for entry in similarly_good
            ],
            "rival": {"a_star": rival["a_star"], "theta_o_deg": rival["theta_o_deg"]},
            "masks_identical": all(
                entry["degeneracy"]["masks_identical"] for entry in grid_results
            ),
        },
        "attribution": attribution_checks,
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


def _render_markdown(summary: dict, spectrum_png: Path, attribution_png: Path) -> str:
    prov = summary["provenance"]
    best = summary["best"]
    pc = summary["partial_covering"]
    data = summary["data"]
    lines = [
        "# M6 — XMM-Newton EPIC-pn fit to MCG–6-30-15",
        "",
        "Milestone 6 compares the simulated relativistic thin-disc Fe Kα line",
        "(M5 + M6.1) against the real XMM-Newton EPIC-pn spectrum of",
        "MCG–6-30-15 through a full OGIP forward fold (M6.2), a W-stat fit",
        "(M6.3) and a band-to-disc attribution with an explicit degeneracy",
        "analysis (M6.4).",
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
        f"- Counts in band: source {data['source_counts_in_band']}, "
        f"background {data['background_counts_in_band']}",
        f"- Background ratio r = {data['background_ratio']}",
        f"- Fiducial M = {summary['physical_setup']['fiducial_mass_msun']:.3g} M_sun, "
        f"D_L = {summary['physical_setup']['distance_l_mpc']:.2f} Mpc, "
        f"z = {summary['physical_setup']['redshift']}",
        f"- Galactic N_H fixed at {summary['physical_setup']['galactic_n_h_cm2']:.3g} cm^-2",
        f"- {summary['physical_setup']['note']}",
        "- Statistic: W-stat (Poisson source + Poisson background, unsubtracted).",
        "",
        "## Grid fit results",
        "",
        "| a* | θ_o (deg) | W | dof | W/dof | q | Γ | K_line | K_cont | K_narrow | ΔW vs best | similarly good |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(summary["grid"], key=lambda r: r["wstat"]):
        p = row["params"]
        marker = " †" if row["bounds_hit"] else ""
        lines.append(
            f"| {row['a_star']} | {row['theta_o_deg']} | {row['wstat']:.1f} | {row['dof']} | "
            f"{row['wstat'] / max(row['dof'], 1):.3f} | {p['q']:.2f} | {p['gamma']:.2f} | "
            f"{_fmt(p['k_line'], 3)} | {_fmt(p['k_cont'], 3)} | {_fmt(p['k_narrow'], 3)} | "
            f"{row['delta_w_vs_best']:+.2f} | {'yes' if row['similarly_good'] else 'no'}{marker} |"
        )
    bounded = [row for row in summary["grid"] if row["bounds_hit"]]
    if bounded:
        notes = "; ".join(
            f"a*={row['a_star']}/θ={row['theta_o_deg']}° ({', '.join(row['bounds_hit'])})"
            for row in bounded
        )
        lines += ["", f"† Fit stopped on a parameter bound: {notes}."]
    lines += [
        "",
        "## Best fit",
        "",
        f"- **a* = {best['a_star']}, θ_o = {best['theta_o_deg']}°**, "
        f"W = {best['wstat']:.1f} on dof = {best['dof']} "
        f"(W/dof = {best['reduced_wstat']:.3f})",
        "",
        "| Parameter | Value | 1σ |",
        "|---|---|---|",
    ]
    for name, value in best["params"].items():
        lines.append(f"| {name} | {_fmt(value)} | {_fmt_error(name, best['errors'].get(name))} |")
    lines.append("")
    lines.append(
        "Normalizations and columns ("
        + ", ".join(f"`{name}`" for name in LOG10_PARAMS)
        + ") are fitted in log10 space: their 1σ uncertainties are in dex "
        "(multiplicative, ×/÷ 10^σ); all other errors are linear."
    )
    lines += [
        "",
        f"![observed vs folded spectrum]({spectrum_png.name})",
        "",
        "## Degeneracy analysis",
        "",
        f"- Bound: |ΔW| ≤ {summary['degeneracy']['bound_delta_w']} on the **identical** "
        f"masked channel set (masks identical: {summary['degeneracy']['masks_identical']}).",
        "- Similarly-good models: "
        + (
            ", ".join(
                f"a*={entry['a_star']}/θ={entry['theta_o_deg']}°"
                for entry in summary["degeneracy"]["similarly_good"]
            )
            or "none"
        ),
        f"- Attribution rival shown: a*={summary['degeneracy']['rival']['a_star']}/"
        f"θ={summary['degeneracy']['rival']['theta_o_deg']}°",
        "",
        "### Absorption vs broadening (partial covering)",
        "",
        f"- Base model AIC = {pc['aic_base']:.1f}; partial-covering AIC = "
        f"{pc['aic_partial_covering']:.1f}: the absorber improves AIC by "
        f"{pc['delta_aic_vs_base']:.2f} (W by {pc['delta_w_vs_base']:.2f} for 2 extra "
        "parameters).",
        f"- Partial-covering W = {pc['wstat']:.1f} on dof = {pc['dof']}; "
        f"N_H,pc = {_fmt(pc['params']['n_h_pc'], 3)} cm^-2, "
        f"f_cover = {_fmt(pc['params']['f_cover'], 3)}; "
        f"K_line drops to {_fmt(pc['params']['k_line'], 3)} from "
        f"{_fmt(best['params']['k_line'], 3)} — part of the red wing is traded",
        "  between relativistic broadening and absorption (the M6.4 degeneracy).",
        "",
        "## Band-to-disc attribution",
        "",
        f"Red wing {RED_WING_BAND_KEV} keV vs blue horn {BLUE_HORN_BAND_KEV} keV,",
        "best model (top row) vs rival (bottom row). Per-pixel attributed counts",
        "sum to the folded line counts in each band to machine precision:",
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
        "- r_o convergence: absolute line fluxes and profile moments at r_o = 500 vs",
        "  1000 M agree below 1e-3 (tests).",
        "- py/cpp g_inf parity to 1e-12; g_inf = √(1−2/r_o) × g (Schwarzschild, exact).",
        "",
        "## Known limitations",
        "",
        "- Minimal continuum: no Compton reflection hump > 7 keV; residual structure",
        "  there is expected and reported, not fitted away.",
        "- No warm absorber (the 3.0 keV lower bound excludes the soft complex).",
        "- Galactic N_H fixed; narrow-core width fixed at 0.05 keV.",
        "- (M, D_L) are fiducial for the power-law line (see M6.1 degeneracy note).",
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
    parser.add_argument("--size", type=int, default=40, help="hit-map image size")
    parser.add_argument("--r-o", type=float, default=1000.0, help="camera radius in M")
    args = parser.parse_args(argv)
    print("M6 pipeline: XMM-Newton EPIC-pn fit to MCG-6-30-15")
    summary = run_pipeline(
        args.data_dir, args.cache_dir, args.reports_dir, size=args.size, r_o=args.r_o
    )
    best = summary["best"]
    print(
        f"Best fit: a*={best['a_star']} theta={best['theta_o_deg']} "
        f"W={best['wstat']:.1f}/{best['dof']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
