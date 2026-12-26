"""Download the pinned Hipparcos main catalog and write the default cache.

Fetches CDS I/239 ``hip_main.dat`` from a pinned mirror, verifies the
recorded SHA-256 checksum, and writes the compact binary catalog under
git-ignored ``data/sky/``. Pytest never runs this script.

Usage::

    python3 scripts/fetch_hipparcos.py [--output-dir data/sky]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from simularity.sky.hipparcos import build_hipparcos_cache, fetch_hipparcos_raw
from simularity.sky.provenance import HIPPARCOS_SHA256, hipparcos_metadata
from simularity.sky.schema import StarCatalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "sky",
        help="cache directory (default: data/sky)",
    )
    parser.add_argument("--force", action="store_true", help="re-download and rebuild")
    args = parser.parse_args(argv)
    meta = hipparcos_metadata()
    print(f"Fetching {meta['credit']}")
    print(f"Pinned SHA-256 {HIPPARCOS_SHA256}")
    raw = fetch_hipparcos_raw(args.output_dir, force=args.force)
    print(f"  {raw.name}: checksum OK")
    binary = build_hipparcos_cache(args.output_dir, force=True, fetch=False)
    catalog = StarCatalog.load(binary, meta)
    print(f"  {binary.name}: {len(catalog)} stars")
    print(meta["citation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
