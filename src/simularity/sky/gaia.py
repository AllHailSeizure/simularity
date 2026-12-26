"""Optional Gaia DR3 TAP/ADQL bright-subset fetcher."""

from __future__ import annotations

import csv
import io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from simularity.sky.photometry import (
    ballesteros_teff,
    flux_from_magnitude,
    gaia_bp_rp_to_b_v,
    gaia_g_to_johnson_v,
)
from simularity.sky.provenance import (
    GAIA_DEFAULT_G_MAX,
    GAIA_HIP_XMATCH,
    GAIA_TABLE,
    GAIA_TAP_URL,
    gaia_binary_name,
    gaia_metadata,
    gaia_raw_csv_name,
)
from simularity.sky.schema import SOURCE_GAIA, StarCatalog, empty_stars

USER_AGENT = "simularity-sky/1.0"


def default_cache_dir() -> Path:
    return Path.cwd() / "data" / "sky"


def bright_subset_adql(*, g_max: float = GAIA_DEFAULT_G_MAX) -> str:
    """ADQL for the Gaia DR3 bright subset, with Hipparcos identifiers."""
    if not np.isfinite(g_max):
        raise ValueError("g_max must be finite")
    return (
        "SELECT gs.source_id, gs.ra, gs.dec, gs.phot_g_mean_mag, gs.bp_rp, "
        "hbn.original_ext_source_id AS hip_id "
        f"FROM {GAIA_TABLE} AS gs "
        f"LEFT OUTER JOIN {GAIA_HIP_XMATCH} AS hbn "
        "ON gs.source_id = hbn.source_id "
        f"WHERE gs.phot_g_mean_mag <= {float(g_max):.4f} "
        "AND gs.ra IS NOT NULL AND gs.dec IS NOT NULL "
        "AND gs.phot_g_mean_mag IS NOT NULL"
    )


def _optional_float(value) -> float:
    if value is None:
        return float("nan")
    text = str(value).strip()
    if not text or text.lower() in {"null", "nan", "none"}:
        return float("nan")
    return float(text)


def _optional_hip(value) -> int:
    number = _optional_float(value)
    if not np.isfinite(number):
        return -1
    return int(number)


def _gaia_csv_text(source) -> str:
    """Return Gaia CSV text from a filesystem path or an in-memory string."""
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    if not isinstance(source, str):
        return str(source)
    # Newlines cannot appear in a POSIX filename, so multirow CSV is text.
    if "\n" in source or "\r" in source:
        return source
    try:
        path = Path(source)
        if path.exists():
            return path.read_text(encoding="utf-8")
    except OSError:
        # Filename-too-long and similar path errors mean this is CSV text.
        pass
    return source


def parse_gaia_csv(source) -> StarCatalog:
    """Parse a Gaia TAP CSV (path or text) onto the unified schema."""
    text = _gaia_csv_text(source)
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("Gaia CSV is missing a header")
    rows = []
    for record in reader:
        ra = _optional_float(record.get("ra"))
        dec = _optional_float(record.get("dec"))
        g_mag = _optional_float(record.get("phot_g_mean_mag"))
        if not (np.isfinite(ra) and np.isfinite(dec) and np.isfinite(g_mag)):
            continue
        source_id = int(str(record.get("source_id")).strip())
        bp_rp = _optional_float(record.get("bp_rp"))
        hip_id = _optional_hip(record.get("hip_id"))
        rows.append((ra, dec, g_mag, bp_rp, source_id, hip_id))

    stars = empty_stars(len(rows))
    if rows:
        ra = np.fromiter((row[0] for row in rows), dtype=float, count=len(rows))
        dec = np.fromiter((row[1] for row in rows), dtype=float, count=len(rows))
        g_mag = np.fromiter((row[2] for row in rows), dtype=float, count=len(rows))
        bp_rp = np.fromiter((row[3] for row in rows), dtype=float, count=len(rows))
        source_id = np.fromiter((row[4] for row in rows), dtype=np.int64, count=len(rows))
        hip_id = np.fromiter((row[5] for row in rows), dtype=np.int32, count=len(rows))
        b_v = gaia_bp_rp_to_b_v(bp_rp)
        mag = gaia_g_to_johnson_v(g_mag, bp_rp)
        stars["ra_deg"] = ra
        stars["dec_deg"] = dec
        stars["mag"] = mag
        stars["g_mag"] = g_mag
        stars["b_v"] = b_v
        stars["flux"] = flux_from_magnitude(mag)
        stars["t_eff_k"] = ballesteros_teff(b_v)
        stars["source_id"] = source_id
        stars["hip_id"] = hip_id
        stars["source"] = SOURCE_GAIA
    catalog = StarCatalog(stars, gaia_metadata())
    catalog.provenance["n_stars"] = len(catalog)
    return catalog


def _tap_request(url: str, data: bytes | None = None, timeout: float = 120.0) -> tuple[bytes, str]:
    headers = {"User-Agent": USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), response.geturl()


def fetch_gaia_csv(
    cache_dir: Path | None = None,
    *,
    g_max: float = GAIA_DEFAULT_G_MAX,
    force: bool = False,
    poll_s: float = 5.0,
    timeout_s: float = 3600.0,
) -> Path:
    """Run the bright-subset ADQL query on the ESA Gaia TAP service."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / gaia_raw_csv_name(g_max)
    if target.exists() and not force:
        return target

    query = bright_subset_adql(g_max=g_max)
    payload = urllib.parse.urlencode(
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "PHASE": "run",
            "QUERY": query,
        }
    ).encode("utf-8")
    _body, job_url = _tap_request(f"{GAIA_TAP_URL}/async", data=payload, timeout=120.0)
    job_url = job_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    phase = ""
    while time.monotonic() < deadline:
        phase_bytes, _ = _tap_request(f"{job_url}/phase", timeout=60.0)
        phase = phase_bytes.decode("utf-8", errors="replace").strip()
        if phase == "COMPLETED":
            break
        if phase in {"ERROR", "ABORTED"}:
            error_bytes, _ = _tap_request(f"{job_url}/error", timeout=60.0)
            raise RuntimeError(
                f"Gaia TAP job {phase}: {error_bytes.decode('utf-8', errors='replace')}"
            )
        time.sleep(poll_s)
    else:
        raise TimeoutError(f"Gaia TAP job did not complete (last phase {phase!r})")

    result, _ = _tap_request(f"{job_url}/results/result", timeout=600.0)
    target.write_bytes(result)
    return target


def build_gaia_cache(
    cache_dir: Path | None = None,
    *,
    g_max: float = GAIA_DEFAULT_G_MAX,
    force: bool = False,
    fetch: bool = True,
) -> Path:
    """Parse the Gaia CSV cache into the compact binary catalog."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    binary = cache_dir / gaia_binary_name(g_max)
    if binary.exists() and not force:
        return binary
    csv_path = cache_dir / gaia_raw_csv_name(g_max)
    if fetch:
        csv_path = fetch_gaia_csv(cache_dir, g_max=g_max, force=force)
    elif not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} is missing")
    catalog = parse_gaia_csv(csv_path)
    catalog.provenance.update(gaia_metadata(g_max=g_max))
    catalog.save(binary)
    return binary


def load_gaia_catalog(
    cache_dir: Path | None = None,
    *,
    g_max: float = GAIA_DEFAULT_G_MAX,
    fetch: bool = False,
    force: bool = False,
) -> StarCatalog:
    """Load the optional Gaia DR3 bright subset from the binary cache."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    binary = cache_dir / gaia_binary_name(g_max)
    if force or not binary.exists():
        if not fetch and not binary.exists():
            raise FileNotFoundError(
                f"{binary} is missing; run scripts/fetch_gaia_dr3.py first"
            )
        build_gaia_cache(cache_dir, g_max=g_max, force=force, fetch=fetch or force)
    catalog = StarCatalog.load(binary, gaia_metadata(g_max=g_max))
    catalog.provenance["n_stars"] = len(catalog)
    catalog.provenance["cache"] = str(binary)
    return catalog
