"""1024² final renders at the calibrated cheap setting and at the tight setting.

The pixel rule is unchanged: zero colour differences away from the shadow
edge, and at most 1% of the shadow-edge pixels, with class masks compared
separately. This script does not lower the resolution, the tolerance or the
sample. It reads ``reports/calibrated_settings.json`` written by ``python -m m1``.

Each finished configuration is recorded on its own, with the git commit,
resolution, tolerances and SciPy version, before ``comparison.json`` is
replaced. A later invocation reuses a pair only when that record still matches
and both frames are present. The aggregate is complete only when all ten
configurations have a matching pair. An interrupted configuration leaves the
pairs that already finished in the report and is rendered again on retry.

Usage:
    python scripts/render_final.py
    python scripts/render_final.py C3 C4
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m1.configs import CONFIG_ORDER, CONFIGS  # noqa: E402
from m1.integrator import SCIPY_VERSION  # noqa: E402
from m1.render import (  # noqa: E402
    colour_difference,
    render_configuration,
    shadow_edge,
    unresolved_population,
)
from m1.settings import VALIDATION_ATOL, VALIDATION_RTOL  # noqa: E402

WIDTH = 1024
HEIGHT = 1024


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


def _source_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(json.dumps(payload, indent=2))
    os.replace(partial, path)


def _atomic_image(array: np.ndarray, path: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial.png")
    Image.fromarray(array, mode=mode).save(partial)
    os.replace(partial, path)


def _pair_path(out_dir: Path, name: str) -> Path:
    return out_dir / "pairs" / f"{name}.json"


def _frame_paths(directory: Path, name: str, label: str) -> tuple[Path, Path, Path]:
    stem = directory / f"{name}_{label}"
    return (
        stem.with_suffix(".png"),
        stem.with_name(stem.name + "_class.png"),
        stem.with_suffix(".json"),
    )


def _identity(commit: str, name: str, cheap: dict) -> dict:
    return {
        "commit": commit,
        "config": name,
        "resolution": [WIDTH, HEIGHT],
        "cheap": {"rtol": cheap["rtol"], "atol": cheap["atol"]},
        "tight": {"rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL},
        "scipy": SCIPY_VERSION,
    }


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _frames_present(out_dir: Path, name: str) -> bool:
    return all(
        path.exists()
        for label in ("cheap", "tight")
        for path in _frame_paths(out_dir, name, label)
    )


def _pair_matches(out_dir: Path, record, commit: str, cheap: dict) -> bool:
    if not isinstance(record, dict):
        return False
    name = record.get("config")
    if name not in CONFIGS:
        return False
    expected = _identity(commit, name, cheap)
    if any(record.get(key) != value for key, value in expected.items()):
        return False
    row = record.get("row")
    if not isinstance(row, dict) or row.get("config") != name:
        return False
    return _frames_present(out_dir, name)


def _publish_aggregate(out_dir: Path, commit: str, cheap: dict) -> dict:
    pairs = []
    for name in CONFIG_ORDER:
        record = _load_json(_pair_path(out_dir, name))
        if _pair_matches(out_dir, record, commit, cheap):
            pairs.append(record["row"])
    payload = {
        "complete": len(pairs) == len(CONFIG_ORDER),
        "commit": commit,
        "resolution": [WIDTH, HEIGHT],
        "cheap": {"rtol": cheap["rtol"], "atol": cheap["atol"]},
        "tight": {"rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL},
        "scipy": SCIPY_VERSION,
        "pairs": pairs,
    }
    _atomic_json(out_dir / "comparison.json", payload)
    return payload


def _render_pair(cfg, out_dir: Path, cheap: dict) -> dict:
    """Render both passes into a staging directory, then publish the pair."""
    name = cfg.name
    staging = out_dir / ".staging" / name
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    frames = {}
    try:
        for label, rtol, atol in (
            ("cheap", cheap["rtol"], cheap["atol"]),
            ("tight", VALIDATION_RTOL, VALIDATION_ATOL),
        ):
            print(f"{name} {label} rtol={rtol} atol={atol}", flush=True)
            started = time.perf_counter()
            image = render_configuration(cfg, WIDTH, HEIGHT, rtol, atol)
            wall = time.perf_counter() - started
            rgb_path, mask_path, meta_path = _frame_paths(staging, name, label)
            _atomic_image(image["rgb"], rgb_path, "RGB")
            _atomic_image(image["mask"], mask_path, "L")
            _atomic_json(meta_path, {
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
            })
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
        for label in ("cheap", "tight"):
            for src, dest in zip(_frame_paths(staging, name, label), _frame_paths(out_dir, name, label)):
                os.replace(src, dest)
        return row
    finally:
        shutil.rmtree(staging, ignore_errors=True)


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
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configuration: {', '.join(unknown)}")
    out_dir = ROOT / "renders" / "1024"
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = _source_commit()
    # Rebuild from finished pairs first, so a stale aggregate cannot describe
    # frames this invocation is about to replace.
    _publish_aggregate(out_dir, commit, cheap)
    for name in names:
        record = _load_json(_pair_path(out_dir, name))
        if _pair_matches(out_dir, record, commit, cheap):
            print(f"{name} reuse matching pair", flush=True)
            continue
        # Drop the old record before replacing its frames. A crash while
        # rendering then leaves this configuration out of the aggregate.
        pair_path = _pair_path(out_dir, name)
        if pair_path.exists():
            pair_path.unlink()
            _publish_aggregate(out_dir, commit, cheap)
        row = _render_pair(CONFIGS[name], out_dir, cheap)
        _atomic_json(pair_path, {**_identity(commit, name, cheap), "row": row})
        print(f"  final {'PASS' if row['passed'] else 'FAIL'} {row}", flush=True)
        _publish_aggregate(out_dir, commit, cheap)
    payload = _publish_aggregate(out_dir, commit, cheap)
    failed = [name for name in names if not any(
        row["config"] == name and row["passed"] for row in payload["pairs"]
    )]
    state = "complete" if payload["complete"] else f"partial {len(payload['pairs'])}/{len(CONFIG_ORDER)}"
    print(f"aggregate {state}", flush=True)
    if failed:
        print(f"final render failed for {', '.join(failed)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
