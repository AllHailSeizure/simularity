"""Download the pinned Harvard Dataverse GRMHD benchmark snapshot.

Fetches ``sample_dump_SANE_a+0.94_MKS_0900.h5`` (doi:10.7910/DVN/XZECPF,
CC0 1.0) into ``data/grmhd/`` and verifies the pinned file size, archive
MD5 and SHA-256. Raw downloads stay out of git (``data/`` is ignored).

Usage::

    python3 scripts/fetch_grmhd_sample.py [--output-dir data/grmhd]

The archive publishes an MD5 checksum. After the MD5 and file size match,
the fetcher records the SHA-256 of the verified bytes in a provenance
sidecar and checks that digest on later runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from simularity.transfer.grmhd import provenance


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "simularity-grmhd/1.0"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def fetch_sample(output_dir: Path, *, force: bool = False) -> Path:
    """Download the pinned snapshot, verify checksums and write provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / provenance.FILENAME
    sidecar = output_dir / (provenance.FILENAME + ".provenance.json")
    expected_sha256 = provenance.SHA256 or None
    if sidecar.exists():
        try:
            recorded = json.loads(sidecar.read_text()).get("sha256") or None
        except json.JSONDecodeError:
            recorded = None
        if recorded:
            expected_sha256 = recorded
    if target.exists() and not force:
        if provenance.verify_sample(target, sha256=expected_sha256):
            print(f"  {provenance.FILENAME}: present, checksum OK")
            _write_sidecar(sidecar, target)
            return target
        print(f"  {provenance.FILENAME}: present but checksum mismatch; re-downloading")
    print(f"  {provenance.FILENAME}: downloading {provenance.DOWNLOAD_URL}")
    payload = _download(provenance.DOWNLOAD_URL)
    target.write_bytes(payload)
    if not provenance.verify_sample(target, sha256=expected_sha256):
        target.unlink()
        raise RuntimeError(
            f"{provenance.FILENAME}: checksum or size mismatch after download; "
            "the archive product changed or the download was corrupted"
        )
    _write_sidecar(sidecar, target)
    print(f"  {provenance.FILENAME}: checksum OK ({len(payload)} bytes)")
    return target


def _write_sidecar(sidecar: Path, target: Path) -> None:
    record = provenance.metadata()
    record["sha256"] = provenance.sha256_file(target)
    sidecar.write_text(json.dumps(record, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "grmhd",
        help="download directory (default: data/grmhd)",
    )
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)
    print(
        f"Fetching {provenance.FILENAME} from Harvard Dataverse "
        f"({provenance.DOI}, {provenance.LICENSE})"
    )
    fetch_sample(args.output_dir, force=args.force)
    print("Snapshot verified against the pinned archive checksums.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
