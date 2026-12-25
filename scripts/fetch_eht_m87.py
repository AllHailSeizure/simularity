"""Download the pinned 2017 EHT M87* April 11 calibrated CSV visibilities.

Fetches the official 2019-D01-01 low- and high-band CSV products recorded
in ``simularity.instruments.eht.provenance`` into ``data/eht_m87/`` and
verifies their pinned SHA-256 checksums. Raw downloads stay out of git
(``data/`` is ignored).

Usage::

    python3 scripts/fetch_eht_m87.py [--output-dir data/eht_m87]
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from simularity.instruments.eht import provenance


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "simularity-eht/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def fetch_product(band: str, output_dir: Path, *, force: bool = False) -> Path:
    """Download one pinned CSV, verify its SHA-256 and return its path."""
    filename = provenance.product_filename(band)
    target = output_dir / filename
    if target.exists() and not force:
        if provenance.verify_product(band, target):
            print(f"  {filename}: present, checksum OK")
            return target
        print(f"  {filename}: present but checksum mismatch; re-downloading")
    url = provenance.product_url(band)
    print(f"  {filename}: downloading {url}")
    payload = _download(url)
    output_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    if not provenance.verify_product(band, target):
        target.unlink()
        raise RuntimeError(
            f"{filename}: SHA-256 mismatch after download; the archive product "
            "changed or the download was corrupted"
        )
    print(f"  {filename}: checksum OK ({len(payload)} bytes)")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "eht_m87",
        help="download directory (default: data/eht_m87)",
    )
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)
    print(
        f"Fetching M87 {provenance.OBS_DATE_UTC} {provenance.DATA_PRODUCT} "
        "CSV products from the pinned GitHub release"
    )
    for band in provenance.PRODUCTS:
        fetch_product(band, args.output_dir, force=args.force)
    print("All products verified against pinned SHA-256 checksums.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
