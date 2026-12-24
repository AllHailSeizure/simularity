"""Pinned MCG–6-30-15 XMM-Newton EPIC-pn provenance metadata.

ObsID ``0029740101`` (revolution 0301, 2001-07-31, PI A. Fabian) is the
first pointing of the 2001 XMM-Newton campaign on MCG–6-30-15. EPIC-pn
took data in ``PrimeSmallWindow`` mode with the Medium filter, the mode
chosen by the PI to mitigate pile-up on this bright source; the standard
archive PPS extraction used for the campaign's relativistic-line analyses
(Fabian et al. 2002; Vaughan & Fabian 2004).

Pile-up check: the PPS source spectrum holds 1 564 447 counts over the
58.4 ks good exposure (26.8 ct/s across the whole Small-Window
extraction). With the 5.67 ms Small-Window frame time that is 0.152
photons per frame over the full region; even a 10% PSF concentration
leaves the peak pixel near 0.015 photons per frame, a per-frame
coincidence probability of order 1e-4. Pile-up is negligible at this
rate in Small Window mode.

The products below are the pre-extracted PPS PHA/ARF/RMF files served by
the XMM-Newton Science Archive (nxsa.esac.esa.int) AIO interface. The
``name`` parameter selects the product class; ``SRSPEC``/``BGSPEC``/
``SRCARF`` return a tar of every field source (the target is SRCNUM
0001), while ``SP4RMF`` (PATTERN <= 4, matching the PPS spectrum
extraction) returns the single gzipped RMF directly. SHA-256 checksums
were recorded when the URLs were verified against the live archive.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

OBS_ID = "0029740101"
TARGET = "MCG--6-30-15"
REDSHIFT = 0.00775
REVOLUTION = "0301"
OBS_DATE_UTC = "2001-07-31"
INSTRUMENT = "EPN"
EXPOSURE_ID = "S003"
MODE = "PrimeSmallWindow"
FILTER = "Medium"
PI = "Prof Andrew Fabian"
EXPOSURE_S = 58394.3498904409
SOURCE_COUNTS = 1564447
FRAME_TIME_S = 5.6718e-3
SRCNUM = "0001"

_AIO = "https://nxsa.esac.esa.int/nxsa-sl/servlet/data-action-aio"

# Product class -> (archive member filename, SHA-256 of the extracted file).
PRODUCTS = {
    "SRSPEC": (
        "P0029740101PNS003SRSPEC0001.FTZ",
        "cc4624ee584f7288764102ae72632814cb5bc82cd1b3084915dd6c46a9210375",
    ),
    "BGSPEC": (
        "P0029740101PNS003BGSPEC0001.FTZ",
        "8a8be525a2d799701161bdae2fdd20986f3bd19da6f4f28b3592e624c23a9a5e",
    ),
    "SRCARF": (
        "P0029740101PNS003SRCARF0001.FTZ",
        "d7fcc9baea5a92c9cc9ac8ffb87918e45b60878aa676d514c8c3b32cb02cb028",
    ),
    "SP4RMF": (
        "P0029740101PNS003SP4RMF0001.FTZ",
        "0bc5e9ac633490c5c0e6d188e9542e26e15dd5e84a0ac0a4156e37c779d69247",
    ),
}

# The PPS spectrum is extracted with PATTERN <= 4, so the matching
# per-observation response matrix is the SP4RMF product.
RMF_PRODUCT = "SP4RMF"


def product_url(product: str) -> str:
    """Archive AIO URL serving the given PPS product class."""
    if product not in PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    return f"{_AIO}?obsno={OBS_ID}&level=PPS&instname=PN&name={product}"


def product_filename(product: str) -> str:
    """Filename of the pinned product inside the archive response."""
    if product not in PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    return PRODUCTS[product][0]


def product_sha256(product: str) -> str:
    """Pinned SHA-256 of the extracted product file."""
    if product not in PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    return PRODUCTS[product][1]


def sha256_file(path) -> str:
    """SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_product(product: str, path) -> bool:
    """Check a downloaded product file against its pinned SHA-256."""
    return sha256_file(Path(path)) == product_sha256(product)


def metadata() -> dict:
    """Provenance record for reports and JSON summaries."""
    return {
        "obs_id": OBS_ID,
        "target": TARGET,
        "redshift": REDSHIFT,
        "revolution": REVOLUTION,
        "obs_date_utc": OBS_DATE_UTC,
        "instrument": INSTRUMENT,
        "exposure_id": EXPOSURE_ID,
        "mode": MODE,
        "filter": FILTER,
        "pi": PI,
        "exposure_s": EXPOSURE_S,
        "source_counts": SOURCE_COUNTS,
        "frame_time_s": FRAME_TIME_S,
        "srcnum": SRCNUM,
        "rmf_product": RMF_PRODUCT,
        "products": {
            name: {
                "filename": filename,
                "sha256": checksum,
                "url": product_url(name),
            }
            for name, (filename, checksum) in PRODUCTS.items()
        },
    }
