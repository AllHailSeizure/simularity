"""Download the pinned linear star-subtracted Milky Way panorama.

Fetches the NASA/GSFC Deep Star Maps 2020 Milky Way background EXR,
verifies the recorded SHA-256 checksum, and stores the file under
git-ignored ``data/sky/``. Pytest never runs this script.

Usage::

    python3 scripts/fetch_milkyway.py [--output-dir data/sky]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from simularity.sky.milkyway import (
    MILKYWAY_SHA256,
    fetch_milkyway_raw,
    milkyway_metadata,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "sky",
        help="cache directory (default: data/sky)",
    )
    parser.add_argument("--force", action="store_true", help="re-download the panorama")
    args = parser.parse_args(argv)
    meta = milkyway_metadata()
    print(f"Fetching {meta['credit']}")
    print(f"License {meta['license']}")
    print(f"Pinned SHA-256 {MILKYWAY_SHA256}")
    path = fetch_milkyway_raw(args.output_dir, force=args.force)
    print(f"  {path.name}: checksum OK")
    print(meta["citation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
