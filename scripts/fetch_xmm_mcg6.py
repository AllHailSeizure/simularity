"""Download the pinned MCG–6-30-15 XMM-Newton EPIC-pn PPS products.

Fetches the ObsID 0029740101 PHA/ARF/RMF products recorded in
``simularity.xmm.provenance`` from the XMM-Newton Science Archive
(nxsa.esac.esa.int) into ``data/xmm_mcg6/`` and verifies their pinned
SHA-256 checksums. Raw downloads stay out of git (``data/`` is ignored).

Usage::

    python3 scripts/fetch_xmm_mcg6.py [--output-dir data/xmm_mcg6]
"""

from __future__ import annotations

import argparse
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

from simularity.xmm import provenance

# Product classes delivered as a tar of every field source; the target is
# SRCNUM 0001. SP4RMF arrives as the single gzipped FITS file itself.
_TAR_PRODUCTS = ("SRSPEC", "BGSPEC", "SRCARF")
_RAW_PRODUCTS = ("SP4RMF",)


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "simularity-m6/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def _extract_tar_member(payload: bytes, filename: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive.getmembers():
            if member.name.endswith(filename):
                extracted = archive.extractfile(member)
                if extracted is None:
                    break
                return extracted.read()
    raise RuntimeError(f"{filename} not found in archive tar")


def fetch_product(product: str, output_dir: Path, *, force: bool = False) -> Path:
    """Download one pinned product, verify its SHA-256 and return its path."""
    filename = provenance.product_filename(product)
    target = output_dir / filename
    if target.exists() and not force:
        if provenance.verify_product(product, target):
            print(f"  {filename}: present, checksum OK")
            return target
        print(f"  {filename}: present but checksum mismatch; re-downloading")
    url = provenance.product_url(product)
    print(f"  {filename}: downloading {url}")
    payload = _download(url)
    if product in _TAR_PRODUCTS:
        payload = _extract_tar_member(payload, filename)
    elif product not in _RAW_PRODUCTS:
        raise RuntimeError(f"unhandled product class {product}")
    output_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    if not provenance.verify_product(product, target):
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
        default=Path("data") / "xmm_mcg6",
        help="download directory (default: data/xmm_mcg6)",
    )
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)
    print(f"Fetching MCG-6-30-15 ObsID {provenance.OBS_ID} PPS products from NXSA")
    for product in (*_TAR_PRODUCTS, *_RAW_PRODUCTS):
        fetch_product(product, args.output_dir, force=args.force)
    print("All products verified against pinned SHA-256 checksums.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
