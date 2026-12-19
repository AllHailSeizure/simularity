"""1024² final renders at the calibrated cheap setting and at the tight setting.

The pixel rule is unchanged: zero colour differences away from the shadow
edge, and at most 1% of the shadow-edge pixels, with class masks compared
separately. This script does not lower the resolution, the tolerance or the
sample. It reads ``reports/calibrated_settings.json`` written by ``python -m m1``.

Usage:
    python scripts/render_final.py
    python scripts/render_final.py C3 C4
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m1.configs import CONFIG_ORDER, CONFIGS  # noqa: E402
from m1.render import (  # noqa: E402
    colour_difference,
    render_configuration,
    shadow_edge,
    unresolved_population,
)
from m1.settings import VALIDATION_ATOL, VALIDATION_RTOL  # noqa: E402


def _frame_problem(cfg, image) -> str | None:
    """Why a final frame cannot support the pixel comparison.

    Identical unresolved frames have the same colours and masks. The pixel
    rule then passes unless the unresolved population is checked first, with
    the same limit the 512² suite uses. Escaped pixels that never took a step
    likewise leave the diagnostic maxima at zero and are not a finished render.
    """
    population = unresolved_population(cfg, image)
    if population["problem"]:
        return population["problem"]
    if int(image.get("n_escaped") or 0) > 0 and int(image.get("n_steps") or 0) <= 0:
        return "escaped pixels were not integrated"
    return None


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    settings_path = ROOT / "reports" / "calibrated_settings.json"
    if settings_path.exists():
        settings = json.loads(settings_path.read_text())
        cheap = settings["cheap"]
    else:
        raise SystemExit("run python -m m1 first so the cheap setting is calibrated")
    if cheap is None:
        raise SystemExit("the 512² calibration did not find a rung that meets the pixel rule")
    names = args or list(CONFIG_ORDER)
    out_dir = ROOT / "renders" / "1024"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in names:
        cfg = CONFIGS[name]
        frames = {}
        for label, rtol, atol in (
            ("cheap", cheap["rtol"], cheap["atol"]),
            ("tight", VALIDATION_RTOL, VALIDATION_ATOL),
        ):
            print(f"{name} {label} rtol={rtol} atol={atol}", flush=True)
            started = time.perf_counter()
            image = render_configuration(cfg, 1024, 1024, rtol, atol)
            wall = time.perf_counter() - started
            stem = out_dir / f"{name}_{label}"
            Image.fromarray(image["rgb"], mode="RGB").save(stem.with_suffix(".png"))
            Image.fromarray(image["mask"], mode="L").save(stem.with_name(stem.name + "_class.png"))
            meta = {
                "wall_seconds": wall,
                "core_seconds": image["core_seconds"],
                "n_captured": image["n_captured"],
                "n_escaped": image["n_escaped"],
                "n_unresolved": image["n_unresolved"],
                "n_steps": image["n_steps"],
                "max_h": image["max_h"],
                "max_k_rel": image["max_k_rel"],
                "max_k_abs_dimless": image["max_k_abs_dimless"],
                "max_k_abs_small": image.get("max_k_abs_small"),
                "rtol": rtol,
                "atol": atol,
                "scipy": image["scipy"],
                "rtol_effective": image["rtol_effective"],
            }
            stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
            frames[label] = image
            print(f"  {wall:.1f}s unresolved={image['n_unresolved']}", flush=True)
        edge = shadow_edge(frames["tight"]["mask"])
        diff = colour_difference(frames["cheap"]["rgb"], frames["tight"]["rgb"], edge)
        class_diff = int(np.count_nonzero(frames["cheap"]["mask"] != frames["tight"]["mask"]))
        limit = 0.01 * diff["n_edge"]
        pixel_ok = diff["off_edge"] == 0 and diff["on_edge"] <= limit
        cheap_problem = _frame_problem(cfg, frames["cheap"])
        tight_problem = _frame_problem(cfg, frames["tight"])
        passed = pixel_ok and cheap_problem is None and tight_problem is None
        row = {
            "config": name,
            "passed": passed,
            "class_mask_diffs": class_diff,
            **diff,
            "edge_limit": limit,
            "unresolved_cheap": frames["cheap"].get("n_unresolved"),
            "unresolved_tight": frames["tight"].get("n_unresolved"),
            "frame_problem": "; ".join(part for part in (cheap_problem, tight_problem) if part),
        }
        summary.append(row)
        print(f"  final {'PASS' if passed else 'FAIL'} {row}", flush=True)
    comparison = out_dir / "comparison.json"
    comparison.write_text(json.dumps(summary, indent=2))
    failed = [row["config"] for row in summary if not row["passed"]]
    if failed:
        print(f"final render failed for {', '.join(failed)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
