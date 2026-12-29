"""Pinned Harvard Dataverse GRMHD benchmark provenance.

The snapshot ``sample_dump_SANE_a+0.94_MKS_0900.h5`` is the iharm3d SANE
dump used by the EHT polarized radiative-transfer comparison
(Prather et al. 2023). It is published at ``doi:10.7910/DVN/XZECPF``
under CC0 1.0. The file is 288×128×128 zones in modified Kerr–Schild
coordinates at header spin ``a = +0.9375`` (rounded +0.94 in the
filename), taken approximately 4500 gravitational times after
a Fishbone–Moncrief start with inner edge 6 M and pressure maximum 12 M.

Harvard Dataverse publishes an MD5 checksum for the original bytes. The
fetcher verifies that MD5, file size, and the SHA-256 independently
computed from the original bytes. Raw downloads stay under git-ignored ``data/``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

DOI = "10.7910/DVN/XZECPF"
DATASET_TITLE = "GRMHD File for EHT Polarized Code Comparison"
LICENSE = "CC0 1.0"
FILENAME = "sample_dump_SANE_a+0.94_MKS_0900.h5"
FILESIZE = 302010648
# MD5 published by Harvard Dataverse for the original HDF5 bytes.
MD5 = "dc8cf9b45136cd9b28bdb8ed197cfd69"
DATAFILE_ID = 12137142
SPIN = 0.94
GRID = (288, 128, 128)
COORDINATES = "MKS"
DUMP_INDEX = 900
NOMINAL_TIME_GM_C3 = 4500.0
# Exact header value from the original, size- and MD5-verified HDF5.
TIME_GM_C3 = 4501.677840911209

# Persistent Dataverse access URL for the original HDF5 bytes.
DOWNLOAD_URL = (
    "https://dataverse.harvard.edu/api/access/datafile/"
    f"{DATAFILE_ID}?format=original"
)
DATASET_URL = f"https://doi.org/{DOI}"

# SHA-256 computed from the original archive bytes after verifying size/MD5.
SHA256 = "c2d1dfdc8c92320ec77d22953f55c2b5d71b685496f5199c73a1280f20a0d537"


def _digest_file(path, name: str) -> str:
    digest = hashlib.new(name)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path) -> str:
    """SHA-256 hex digest of a local file."""
    return _digest_file(path, "sha256")


def md5_file(path) -> str:
    """MD5 hex digest of a local file."""
    return _digest_file(path, "md5")


def verify_sample(path, *, sha256: str | None = None) -> bool:
    """Check a downloaded snapshot against the pinned size, MD5 and SHA-256.

    The original archive MD5 and the independently computed SHA-256 are
    both required. A supplied digest is an additional constraint, never
    an override of the published-byte pin.
    """
    path = Path(path)
    if not path.is_file():
        return False
    if path.stat().st_size != FILESIZE:
        return False
    if md5_file(path) != MD5:
        return False
    if sha256 is not None and sha256 != SHA256:
        return False
    return sha256_file(path) == SHA256


def metadata() -> dict:
    """Provenance record written next to the downloaded snapshot."""
    return {
        "doi": DOI,
        "dataset_title": DATASET_TITLE,
        "license": LICENSE,
        "filename": FILENAME,
        "filesize": FILESIZE,
        "md5": MD5,
        "sha256": SHA256,
        "download_url": DOWNLOAD_URL,
        "dataset_url": DATASET_URL,
        "datafile_id": DATAFILE_ID,
        "spin": SPIN,
        "grid": list(GRID),
        "coordinates": COORDINATES,
        "dump_index": DUMP_INDEX,
        "time_gm_c3": TIME_GM_C3,
        "nominal_time_gm_c3": NOMINAL_TIME_GM_C3,
    }
