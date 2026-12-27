"""Fetch the pinned Illinois KHARMA v3 MAD snapshot under data/grmhd.

The archive is distributed under CC BY 4.0; cite Dhruv et al. (2025),
ApJS 277, 16, https://doi.org/10.3847/1538-4365/adaea6.
The raw download and its sidecar remain git-ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.request
from pathlib import Path

from simularity.transfer.grmhd import mad_provenance as provenance


def _download(path: Path) -> None:
    req = urllib.request.Request(
        provenance.DOWNLOAD_URL, headers={"User-Agent": "simularity-grmhd/1.0"}
    )
    with urllib.request.urlopen(req, timeout=600) as response, path.open("wb") as handle:
        total = 0
        while chunk := response.read(1 << 20):
            total += len(chunk)
            if total > provenance.FILESIZE:
                raise RuntimeError("MAD snapshot exceeded the pinned byte count")
            handle.write(chunk)


def _write_sidecar(path: Path) -> None:
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(provenance.metadata(), handle, indent=2)
            handle.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fetch_sample(output_dir: Path, *, force: bool = False) -> Path:
    """Keep existing bytes untouched unless a full replacement verifies."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / provenance.FILENAME
    sidecar = output_dir / (provenance.FILENAME + ".provenance.json")
    if not force and provenance.verify_sample(target):
        _write_sidecar(sidecar)
        print(f"{provenance.FILENAME}: already present, checksum OK")
        return target
    fd, name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    temp = Path(name)
    try:
        print(f"{provenance.FILENAME}: downloading {provenance.DOWNLOAD_URL}")
        _download(temp)
        if not provenance.verify_sample(temp):
            raise RuntimeError("MAD snapshot size or SHA-256 mismatch after download")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    _write_sidecar(sidecar)
    print(f"{provenance.FILENAME}: checksum OK ({provenance.FILESIZE} bytes)")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data") / "grmhd" / "mad_a+0.94",
        help="download directory (default: data/grmhd/mad_a+0.94)"
    )
    parser.add_argument("--force", action="store_true", help="re-download an existing file")
    args = parser.parse_args(argv)
    print(provenance.CITATION)
    fetch_sample(args.output_dir, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
