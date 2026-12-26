"""ESA/Hipparcos and ESA/Gaia/DPAC provenance and citation metadata.

The default catalog is the ESA Hipparcos main catalogue (ESA SP-1200,
CDS I/239, ``hip_main.dat``). The optional deeper subset is Gaia DR3
from the ESA Gaia archive, processed by DPAC. Raw downloads and compact
binary caches stay under git-ignored ``data/``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

HIPPARCOS_CATALOG = "I/239"
HIPPARCOS_FILENAME = "hip_main.dat"
HIPPARCOS_RECORDS = 118218
HIPPARCOS_LRECL = 450
HIPPARCOS_SHA256 = "58ceabb104d647160d9437ce6e513a02a036bb4ad9f8879a5a22fd52943616e0"
HIPPARCOS_BYTES = 53316318
HIPPARCOS_EPOCH = "J1991.25"
HIPPARCOS_FRAME = "ICRS"
HIPPARCOS_LICENSE = "CC-BY-NC-3.0 IGO"
HIPPARCOS_URLS = (
    "https://vizier.cfa.harvard.edu/ftp/cats/I/239/hip_main.dat",
    "https://cdsarc.cds.unistra.fr/ftp/cats/I/239/hip_main.dat",
)
HIPPARCOS_CITATION = (
    "ESA 1997, The Hipparcos and Tycho Catalogues, ESA SP-1200; "
    "Perryman et al. 1997, A&A 323, L49"
)
HIPPARCOS_CREDIT = (
    "ESA Hipparcos main catalogue, CDS I/239 hip_main.dat "
    "(ESA 1997, The Hipparcos and Tycho Catalogues, ESA SP-1200)"
)

GAIA_RELEASE = "DR3"
GAIA_TABLE = "gaiadr3.gaia_source"
GAIA_HIP_XMATCH = "gaiadr3.hipparcos2_best_neighbour"
GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap"
GAIA_DEFAULT_G_MAX = 12.0
GAIA_BRIGHT_G_MIN = 3.0
GAIA_LICENSE = "CC BY-NC 3.0 IGO / ESA Gaia data credits"
GAIA_CITATION = (
    "Gaia Collaboration, Vallenari et al. 2023, A&A 674, A1; "
    "Gaia Collaboration, Prusti et al. 2016, A&A 595, A1"
)
GAIA_CREDIT = (
    "This work has made use of data from the European Space Agency (ESA) "
    "mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia "
    "Data Processing and Analysis Consortium (DPAC, "
    "https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the "
    "DPAC has been provided by national institutions, in particular the "
    "institutions participating in the Gaia Multilateral Agreement."
)
GAIA_ACKNOWLEDGEMENT = (
    "ESA/Gaia/DPAC, Gaia Data Release 3 (Gaia Collaboration et al. 2023)"
)

BINARY_CACHE_HIPPARCOS = "hipparcos.skybin"


def gaia_cache_tag(g_max: float = GAIA_DEFAULT_G_MAX) -> str:
    """Filename token for a Gaia bright-subset magnitude limit."""
    if not isinstance(g_max, (int, float)) or g_max != g_max:
        raise ValueError("g_max must be a finite number")
    text = f"{float(g_max):.4f}".rstrip("0").rstrip(".")
    return text.replace("-", "m")


def gaia_raw_csv_name(g_max: float = GAIA_DEFAULT_G_MAX) -> str:
    """Raw TAP CSV cache name for the given Gaia G limit."""
    return f"gaia_dr3_g{gaia_cache_tag(g_max)}.csv"


def gaia_binary_name(g_max: float = GAIA_DEFAULT_G_MAX) -> str:
    """Compact binary cache name for the given Gaia G limit."""
    return f"gaia_dr3_g{gaia_cache_tag(g_max)}.skybin"


def merged_binary_name(g_max: float = GAIA_DEFAULT_G_MAX) -> str:
    """Merged Hipparcos+Gaia cache name for the given Gaia G limit."""
    return f"hipparcos_gaia_g{gaia_cache_tag(g_max)}.skybin"


BINARY_CACHE_GAIA = gaia_binary_name()
BINARY_CACHE_MERGED = merged_binary_name()
RAW_GAIA_CSV = gaia_raw_csv_name()


def sha256_file(path) -> str:
    """SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hipparcos_raw(path) -> bool:
    """Check a downloaded ``hip_main.dat`` against the pinned SHA-256."""
    path = Path(path)
    return path.is_file() and sha256_file(path) == HIPPARCOS_SHA256


def hipparcos_metadata() -> dict:
    """Provenance record for the default Hipparcos catalog."""
    return {
        "catalog": "hipparcos",
        "agency": "ESA",
        "mission": "Hipparcos",
        "cds_catalog": HIPPARCOS_CATALOG,
        "filename": HIPPARCOS_FILENAME,
        "sha256": HIPPARCOS_SHA256,
        "n_records": HIPPARCOS_RECORDS,
        "epoch": HIPPARCOS_EPOCH,
        "frame": HIPPARCOS_FRAME,
        "license": HIPPARCOS_LICENSE,
        "urls": list(HIPPARCOS_URLS),
        "citation": HIPPARCOS_CITATION,
        "credit": HIPPARCOS_CREDIT,
        "photometry": "Johnson V and B-V from hip_main.dat H5/H37",
        "t_eff": "Ballesteros 2012, EPL 97, 34008",
    }


def gaia_metadata(*, g_max: float = GAIA_DEFAULT_G_MAX) -> dict:
    """Provenance record for the optional Gaia DR3 bright subset."""
    return {
        "catalog": "gaia_dr3",
        "agency": "ESA",
        "consortium": "DPAC",
        "mission": "Gaia",
        "release": GAIA_RELEASE,
        "table": GAIA_TABLE,
        "hipparcos_crossmatch": GAIA_HIP_XMATCH,
        "tap_url": GAIA_TAP_URL,
        "g_max": float(g_max),
        "bright_end_g": GAIA_BRIGHT_G_MIN,
        "license": GAIA_LICENSE,
        "citation": GAIA_CITATION,
        "credit": GAIA_CREDIT,
        "acknowledgement": GAIA_ACKNOWLEDGEMENT,
        "photometry": (
            "Johnson V from Gaia DR3 Table 5.9 G-V(BP-RP); "
            "B-V from BP-RP; T_eff from Ballesteros 2012"
        ),
    }


def merged_metadata(*, g_max: float = GAIA_DEFAULT_G_MAX) -> dict:
    """Provenance for a Hipparcos bright-end plus Gaia merge."""
    return {
        "catalog": "hipparcos_gaia",
        "default": hipparcos_metadata(),
        "optional": gaia_metadata(g_max=g_max),
        "merge": (
            "Keep Hipparcos for the saturated bright end (V < 3, the "
            "Hipparcos proxy for Gaia G < 3); add Gaia DR3 stars with "
            "G >= 3 after HIP-id and angular deduplication."
        ),
        "citation": f"{HIPPARCOS_CITATION}. {GAIA_CITATION}",
        "credit": f"{HIPPARCOS_CREDIT}. {GAIA_CREDIT}",
    }
