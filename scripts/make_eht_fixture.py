"""Write the tiny real-data EHT fixture from the verified April 11 CSV.

The fixture is one fully sampled scan of the pinned low-band release:
every visibility at UTC ``04.74305570``, copied verbatim after the
source file's SHA-256 has been checked. It is not a synthetic
observation.

Regenerate with::

    python3 scripts/fetch_eht_m87.py
    python3 scripts/make_eht_fixture.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from simularity.instruments.eht import provenance

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "eht_m87" / provenance.product_filename(provenance.PRIMARY_BAND)
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "eht"
FIXTURE_CSV = FIXTURE_DIR / provenance.FIXTURE_FILENAME
FIXTURE_META = FIXTURE_DIR / "fixture_provenance.json"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def extract_scan(source: Path, time_utc: str) -> bytes:
    """Return header lines plus every CSV row at ``time_utc``."""
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if len(lines) < 3:
        raise RuntimeError(f"{source}: expected a header and visibility rows")
    kept = [lines[0], lines[1]]
    for line in lines[2:]:
        if line.startswith(time_utc + ","):
            kept.append(line if line.endswith("\n") else line + "\n")
    if len(kept) <= 2:
        raise RuntimeError(f"{source}: no visibilities at UTC {time_utc}")
    return "".join(kept).encode("utf-8")


def main() -> int:
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"missing {SOURCE}; run scripts/fetch_eht_m87.py first"
        )
    if not provenance.verify_product(provenance.PRIMARY_BAND, SOURCE):
        raise RuntimeError(f"{SOURCE}: SHA-256 mismatch with the pinned April 11 CSV")
    payload = extract_scan(SOURCE, provenance.FIXTURE_SCAN_UTC)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURE_CSV.write_bytes(payload)
    digest = _sha256_bytes(payload)
    meta = {
        "source_filename": provenance.product_filename(provenance.PRIMARY_BAND),
        "source_sha256": provenance.product_sha256(provenance.PRIMARY_BAND),
        "source_url": provenance.product_url(provenance.PRIMARY_BAND),
        "scan_utc": provenance.FIXTURE_SCAN_UTC,
        "fixture_filename": provenance.FIXTURE_FILENAME,
        "fixture_sha256": digest,
        "n_bytes": len(payload),
        "note": (
            "Rows are copied verbatim from the verified April 11 2017 "
            "low-band CSV. No synthetic visibilities are added."
        ),
    }
    FIXTURE_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Fixture written to {FIXTURE_CSV} ({digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
