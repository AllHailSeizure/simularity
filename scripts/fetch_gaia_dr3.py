"""Fetch the optional Gaia DR3 bright subset and merge it with Hipparcos.

Runs a TAP/ADQL query for Gaia DR3 sources with ``G`` brighter than the
chosen limit (default 12), converts photometry onto the unified catalog
schema, and optionally merges with the cached Hipparcos default while
keeping Hipparcos for the saturated bright end. Raw downloads stay in
git-ignored ``data/``. Pytest never runs this script.

Usage::

    python3 scripts/fetch_gaia_dr3.py [--output-dir data/sky] [--g-max 12]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from simularity.sky.gaia import build_gaia_cache, load_gaia_catalog
from simularity.sky.hipparcos import load_hipparcos_catalog
from simularity.sky.merge import merge_hipparcos_gaia
from simularity.sky.provenance import (
    GAIA_DEFAULT_G_MAX,
    gaia_metadata,
    merged_binary_name,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "sky",
        help="cache directory (default: data/sky)",
    )
    parser.add_argument(
        "--g-max",
        type=float,
        default=GAIA_DEFAULT_G_MAX,
        help=f"Gaia G magnitude limit (default: {GAIA_DEFAULT_G_MAX})",
    )
    parser.add_argument("--force", action="store_true", help="re-query and rebuild")
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="write the Gaia cache only, without merging Hipparcos",
    )
    args = parser.parse_args(argv)
    meta = gaia_metadata(g_max=args.g_max)
    print(meta["acknowledgement"])
    print(f"Querying Gaia DR3 TAP for G <= {args.g_max}")
    binary = build_gaia_cache(
        args.output_dir, g_max=args.g_max, force=args.force, fetch=True
    )
    gaia = load_gaia_catalog(args.output_dir, g_max=args.g_max, fetch=False)
    print(f"  {binary.name}: {len(gaia)} stars")
    if not args.no_merge:
        hip = load_hipparcos_catalog(args.output_dir, fetch=True)
        merged = merge_hipparcos_gaia(hip, gaia, g_max=args.g_max)
        merged_path = args.output_dir / merged_binary_name(args.g_max)
        merged.save(merged_path)
        print(f"  {merged_path.name}: {len(merged)} stars after bright-end merge")
    print(meta["citation"])
    print(meta["credit"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
