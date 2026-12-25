"""Pinned 2017 EHT M87* calibrated-visibility provenance.

The Event Horizon Telescope Collaboration released Science Release 1
network-calibrated Stokes *I* visibilities as data product ``2019-D01-01``
(EHT Collaboration et al. 2019, ApJL 875, L3). This module pins the
April 11, 2017 (MJD 57854, day of year 101) low- and high-band CSV
exports from that release.

CSV columns follow the official dump: UTC time, station pair, ``u`` and
``v`` in wavelengths, Stokes *I* amplitude in jansky, visibility phase
in degrees, and the statistical uncertainty in jansky. The low band is
centred at 227.0707 GHz and the high band at 229.0707 GHz.

SHA-256 checksums were recorded from the files served at the pinned
GitHub commit of ``eventhorizontelescope/2019-D01-01``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

DATA_PRODUCT = "2019-D01-01"
RELEASE_COMMIT = "27ae76aacb9067a83388395c3826012b97aac371"
SOURCE = "M87"
OBS_DATE_UTC = "2017-04-11"
MJD = 57854
DAY_OF_YEAR = 101
PIPELINE = "EHT-HOPS"
STAGE = "netcal"
LICENSE = "Open Data Commons Public Domain Dedication and License (PDDL)"
CITATION = (
    "The Event Horizon Telescope Collaboration et al. 2019, "
    "First M87 EHT Results: Calibrated Data, product 2019-D01-01"
)
DOI_CYVERSE = "10.25739/g85n-f134"
GITHUB_REPO = "https://github.com/eventhorizontelescope/2019-D01-01"

STATIONS = {
    "AA": "ALMA",
    "AP": "APEX",
    "AZ": "Submillimeter Telescope",
    "JC": "James Clerk Maxwell Telescope",
    "LM": "Large Millimeter Telescope",
    "PV": "IRAM 30 m",
    "SM": "Submillimeter Array",
}

# Band -> (filename, frequency GHz, SHA-256 of the CSV).
PRODUCTS = {
    "lo": (
        "SR1_M87_2017_101_lo_hops_netcal_StokesI.csv",
        227.0707,
        "6411680cdd4a0b6a651b56c8ada9069ae49659935877ff7e03acb9b173a80bb2",
    ),
    "hi": (
        "SR1_M87_2017_101_hi_hops_netcal_StokesI.csv",
        229.0707,
        "7710f9a5c830ded0749e4f52ced75438435faf8bfb0b6e11b9e3adec25489b92",
    ),
}

PRIMARY_BAND = "lo"

# One fully sampled 2017 scan used as the offline CI fixture seed.
FIXTURE_SCAN_UTC = "04.74305570"
FIXTURE_FILENAME = "april11_lo_scan.csv"
FIXTURE_SHA256 = "c3dc755895b580e1158da4afdcf36ac979a558470c7b15baba13af1e6d8183c4"


def product_filename(band: str) -> str:
    """Official CSV filename of the pinned April 11 product."""
    if band not in PRODUCTS:
        raise ValueError(f"unknown EHT band {band!r}")
    return PRODUCTS[band][0]


def product_frequency_ghz(band: str) -> float:
    """Centre frequency of the pinned band in GHz."""
    if band not in PRODUCTS:
        raise ValueError(f"unknown EHT band {band!r}")
    return PRODUCTS[band][1]


def product_sha256(band: str) -> str:
    """Pinned SHA-256 of the official CSV."""
    if band not in PRODUCTS:
        raise ValueError(f"unknown EHT band {band!r}")
    return PRODUCTS[band][2]


def product_url(band: str) -> str:
    """Commit-pinned raw GitHub URL of the official CSV."""
    return (
        "https://raw.githubusercontent.com/eventhorizontelescope/2019-D01-01/"
        f"{RELEASE_COMMIT}/csv/{product_filename(band)}"
    )


def sha256_file(path) -> str:
    """SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_product(band: str, path) -> bool:
    """Check a downloaded CSV against its pinned SHA-256."""
    return sha256_file(Path(path)) == product_sha256(band)


def metadata() -> dict:
    """Provenance record for reports and JSON summaries."""
    return {
        "data_product": DATA_PRODUCT,
        "release_commit": RELEASE_COMMIT,
        "source": SOURCE,
        "obs_date_utc": OBS_DATE_UTC,
        "mjd": MJD,
        "day_of_year": DAY_OF_YEAR,
        "pipeline": PIPELINE,
        "stage": STAGE,
        "license": LICENSE,
        "citation": CITATION,
        "doi_cyverse": DOI_CYVERSE,
        "github_repo": GITHUB_REPO,
        "stations": dict(STATIONS),
        "primary_band": PRIMARY_BAND,
        "products": {
            band: {
                "filename": filename,
                "frequency_ghz": frequency,
                "sha256": checksum,
                "url": product_url(band),
            }
            for band, (filename, frequency, checksum) in PRODUCTS.items()
        },
        "fixture": {
            "filename": FIXTURE_FILENAME,
            "scan_utc": FIXTURE_SCAN_UTC,
            "sha256": FIXTURE_SHA256,
            "source_band": PRIMARY_BAND,
        },
    }
