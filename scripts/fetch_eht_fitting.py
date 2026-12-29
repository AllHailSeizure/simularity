"""Fetch explicitly selected frozen M87* observation products."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from simularity.instruments.eht.catalog import LICENSE_URL, products


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True,
                        choices=("train", "validation", "heldout", "external"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--include-secondary", action="store_true")
    args = parser.parse_args(argv)
    args.directory.mkdir(parents=True, exist_ok=True)
    inventory = []
    for product in products(role=args.role, primary_only=not args.include_secondary):
        path = args.directory / product.filename
        if not path.exists():
            with TemporaryDirectory(dir=args.directory) as scratch:
                downloaded = Path(scratch) / product.filename
                with urlopen(product.url, timeout=60) as response:
                    downloaded.write_bytes(response.read(product.bytes + 1))
                product.load(scratch)
                downloaded.replace(path)
        table = product.load(args.directory)
        inventory.append({**asdict(product), "url": product.url,
                          "release": product.release, "revision": product.revision,
                          "role": product.role, "primary": product.primary,
                          "license": LICENSE_URL, "canonical_stations": table.stations,
                          "first_utc": min(r.utc_datetime for r in table.records).isoformat(),
                          "last_utc": max(r.utc_datetime for r in table.records).isoformat()})
    print(json.dumps(inventory, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
