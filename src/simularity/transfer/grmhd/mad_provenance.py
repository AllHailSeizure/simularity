"""Pinned Illinois KHARMA v3 MAD snapshot identity and validation."""

from __future__ import annotations

import math
from pathlib import Path

from simularity.transfer.grmhd.coords import COORD_FMKS, native_radius
from simularity.transfer.grmhd.hdf5 import read_dump, GrmhdDump
from simularity.transfer.grmhd.provenance import sha256_file

DATASET_TITLE = "Illinois KHARMA v3 GRMHD simulation library"
DATASET_URL = "https://thz.astro.illinois.edu/v3_grmhd.html"
DOI = "10.3847/1538-4365/adaea6"
CITATION = (
    "Dhruv, V., Prather, C., Wong, G. N., & Gammie, C. F. (2025), "
    "A Survey of General Relativistic Magnetohydrodynamic Models for "
    "Black Hole Accretion Systems, ApJS 277, 16. "
    "https://doi.org/10.3847/1538-4365/adaea6"
)
LICENSE = "CC BY 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
FILENAME = "torus.out0.05000.h5"
DOWNLOAD_URL = (
    "https://thz.astro.illinois.edu/v3_grmhd/MAD/a+0.94/288x128x128/"
    + FILENAME
)
FILESIZE = 151038200
# Computed from the complete original bytes (151038200 bytes); the archive
# ETag and Last-Modified matched before and after the download.
SHA256 = "e0b94f018994edd884550cb92d45a9949b3fdeac333af87c2c8c070073df9be7"
SPIN = 0.9375
GRID = (288, 128, 128)
R_OUT = 1000.0
DUMP_INDEX = 5000
TIME_GM_C3 = 25000.000153341778
COORDINATES = COORD_FMKS


def verify_sample(path) -> bool:
    """Verify the immutable file-size and SHA-256 pins; ignore sidecar claims."""
    path = Path(path)
    return (
        path.is_file()
        and path.stat().st_size == FILESIZE
        and sha256_file(path) == SHA256
    )


def metadata() -> dict:
    return {
        "dataset_title": DATASET_TITLE,
        "dataset_url": DATASET_URL,
        "doi": DOI,
        "citation": CITATION,
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "filename": FILENAME,
        "download_url": DOWNLOAD_URL,
        "filesize": FILESIZE,
        "sha256": SHA256,
        "sha256_source": "computed from complete Illinois archive download",
        "source_etag": "900a8f8-6238004a77863",
        "flow": "MAD",
        "spin_label": "+0.94",
        "spin": SPIN,
        "grid": list(GRID),
        "r_out_gm_c2": R_OUT,
        "dump_index": DUMP_INDEX,
        "coordinates": COORDINATES.upper(),
        "time_gm_c3": TIME_GM_C3,
    }


def validate_sample_grid(dump: GrmhdDump) -> None:
    """Check the decoded grid and radial coordinate map against the pinned model."""
    if (dump.n1, dump.n2, dump.n3) != GRID:
        raise ValueError("MAD snapshot grid does not match the pinned dimensions")
    if not math.isclose(dump.coords.a, SPIN, abs_tol=1e-7, rel_tol=0.0):
        raise ValueError("MAD snapshot spin does not match the pinned model")
    if dump.coords.system != COORDINATES:
        raise ValueError('MAD snapshot coordinate chart does not match the pinned model')
    if dump.time is None or not math.isclose(dump.time, TIME_GM_C3, abs_tol=1e-6, rel_tol=0.0):
        raise ValueError('MAD snapshot time does not match the pinned model')
    radial_edge = native_radius(dump.coords, dump.stopx[0])
    if not (
        math.isclose(dump.r_out, R_OUT, rel_tol=1e-6, abs_tol=1e-3)
        and math.isclose(radial_edge, R_OUT, rel_tol=1e-6, abs_tol=1e-3)
    ):
        raise ValueError("MAD snapshot outer radius does not match the pinned grid")


def read_verified_sample(path) -> GrmhdDump:
    """Load only the verified pinned object, then inspect its decoded grid."""
    if not verify_sample(path):
        raise ValueError("MAD snapshot size or SHA-256 does not match the pin")
    dump = read_dump(path)
    validate_sample_grid(dump)
    return dump
