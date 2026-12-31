"""Replot the archived preferred MCG-6-30-15 fit without reoptimizing.

Fetch pinned PPS files first using fetch_xmm_mcg6.py; run from repository
root with the installed package and native engine. This is an explicit
production job, not an offline test. Keep the archived fit report intact:
the current tracer may differ from the original.
"""

import argparse
import hashlib
import json
from pathlib import Path

from simularity.xmm.fit import HITMAP_TRACER_VERSION, HitMapCache
from simularity.xmm.production import _draw_spectrum_png, load_epic
from simularity.xmm.source import SourceModel, SourceParameters
from simularity.xmm.spectrum_display import group_channels, spectrum_display_diagnostics
from simularity.xmm.units import PhysicalBridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/m6_xmm_mcg6.json"))
    parser.add_argument("--data", type=Path, default=Path("data/xmm_mcg6"))
    parser.add_argument("--cache", type=Path, default=Path("data/xmm-spectrum-replay-cache"))
    parser.add_argument("--output", type=Path, default=Path("data/xmm-spectrum-replay"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    report_bytes = args.report.read_bytes()
    report = json.loads(report_bytes)
    best = report["best"][report["best"]["preferred_family_by_aic"]]
    setup, physical = report["analysis_setup"], report["physical_setup"]
    epic = load_epic(args.data)
    cache = HitMapCache(
        args.cache, size=setup["size"], r_o=setup["r_o"], r_out=setup["r_out"],
        half_width=setup["half_width"], rtol=setup["rtol"], atol=setup["atol"],
        workers=args.workers, pixel_shift=tuple(setup["pixel_shift"]),
    )
    model = SourceModel(
        bridge=PhysicalBridge(physical["fiducial_mass_msun"], physical["distance_l_mpc"], physical["redshift"]),
        hit_map=cache.get(best["a_star"], best["theta_o_deg"]),
        a_star=best["a_star"], theta_o_deg=best["theta_o_deg"],
        use_partial_covering=best["family"] == "partial_covering",
    )
    counts = epic.fold(model.binned_photon_flux(epic.energy_edges, SourceParameters(**best["params"])))
    groups = group_channels(epic, counts)
    diagnostics = spectrum_display_diagnostics(epic, counts, groups)
    diagnostics["provenance"] = {
        "archived_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "engine": cache.engine, "old_setup": setup,
        "replay_tracer_version": HITMAP_TRACER_VERSION,
        "frozen_fit": best, "observation": report["provenance"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    _draw_spectrum_png(
        args.output / "spectrum.png", groups,
        f"MCG-6-30-15 EPIC-pn fixed-parameter replay W={diagnostics['all_masked_wstat']:.3f}",
    )
    print(f"Archived W={best['wstat']:.12g}; replay W={diagnostics['all_masked_wstat']:.12g}")
    print(args.output)


if __name__ == "__main__":
    main()
