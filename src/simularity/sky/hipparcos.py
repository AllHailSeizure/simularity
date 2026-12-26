"""Pinned Hipparcos main-catalog parser, cache, and default fetcher."""

from __future__ import annotations

import gzip
import io
import urllib.request
from pathlib import Path

import numpy as np

from simularity.sky.photometry import ballesteros_teff, flux_from_magnitude
from simularity.sky.provenance import (
    BINARY_CACHE_HIPPARCOS,
    HIPPARCOS_FILENAME,
    HIPPARCOS_LRECL,
    HIPPARCOS_SHA256,
    HIPPARCOS_URLS,
    hipparcos_metadata,
    sha256_file,
    verify_hipparcos_raw,
)
from simularity.sky.schema import SOURCE_HIPPARCOS, StarCatalog, empty_stars

# hip_main.dat byte ranges from the CDS I/239 ReadMe (1-indexed, inclusive).
_HIP = slice(8, 14)       # H1  HIP
_VMAG = slice(41, 46)     # H5  Vmag
_RADEG = slice(51, 63)    # H8  RAdeg
_DEDEG = slice(64, 76)    # H9  DEdeg
_BV = slice(245, 251)     # H37 B-V

USER_AGENT = "simularity-sky/1.0"


def default_cache_dir() -> Path:
    """Writable catalog cache under the current working directory."""
    return Path.cwd() / "data" / "sky"


def _decode_catalog_bytes(payload: bytes) -> str:
    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)
    return payload.decode("ascii")


def _parse_float(text: str) -> float:
    text = text.strip()
    if not text:
        return float("nan")
    return float(text)


def parse_hipparcos_lines(lines) -> StarCatalog:
    """Parse Hipparcos main-catalog records onto the unified schema.

    Records missing ICRS RA/Dec or Johnson V are skipped. Missing B-V
    leaves ``T_eff`` as NaN.
    """
    rows: list[tuple] = []
    for raw in lines:
        line = raw.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        if len(line) < HIPPARCOS_LRECL:
            line = line.ljust(HIPPARCOS_LRECL)
        hip_text = line[_HIP].strip()
        ra_text = line[_RADEG].strip()
        dec_text = line[_DEDEG].strip()
        v_text = line[_VMAG].strip()
        if not hip_text or not ra_text or not dec_text or not v_text:
            continue
        hip = int(hip_text)
        ra = float(ra_text)
        dec = float(dec_text)
        mag = float(v_text)
        b_v = _parse_float(line[_BV])
        rows.append((ra, dec, mag, b_v, hip))

    stars = empty_stars(len(rows))
    if rows:
        ra = np.fromiter((row[0] for row in rows), dtype=float, count=len(rows))
        dec = np.fromiter((row[1] for row in rows), dtype=float, count=len(rows))
        mag = np.fromiter((row[2] for row in rows), dtype=float, count=len(rows))
        b_v = np.fromiter((row[3] for row in rows), dtype=float, count=len(rows))
        hip = np.fromiter((row[4] for row in rows), dtype=np.int64, count=len(rows))
        stars["ra_deg"] = ra
        stars["dec_deg"] = dec
        stars["mag"] = mag
        stars["b_v"] = b_v
        stars["flux"] = flux_from_magnitude(mag)
        stars["t_eff_k"] = ballesteros_teff(b_v)
        stars["source_id"] = hip
        stars["hip_id"] = hip.astype(np.int32)
        stars["source"] = SOURCE_HIPPARCOS
    catalog = StarCatalog(stars, hipparcos_metadata())
    catalog.provenance["n_stars"] = len(catalog)
    return catalog


def parse_hipparcos_file(path) -> StarCatalog:
    """Parse a local ``hip_main.dat`` (plain or gzip) onto the schema."""
    path = Path(path)
    payload = path.read_bytes()
    text = _decode_catalog_bytes(payload)
    return parse_hipparcos_lines(io.StringIO(text))


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def fetch_hipparcos_raw(cache_dir: Path | None = None, *, force: bool = False) -> Path:
    """Download the pinned Hipparcos main catalog and verify SHA-256."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / HIPPARCOS_FILENAME
    if target.exists() and not force and verify_hipparcos_raw(target):
        return target
    last_error: Exception | None = None
    for url in HIPPARCOS_URLS:
        try:
            payload = _download(url)
        except Exception as exc:  # noqa: BLE001 - try the next pinned mirror
            last_error = exc
            continue
        if payload.startswith(b"\x1f\x8b"):
            payload = gzip.decompress(payload)
        target.write_bytes(payload)
        if verify_hipparcos_raw(target):
            return target
        target.unlink(missing_ok=True)
        last_error = RuntimeError(
            f"{url}: SHA-256 mismatch (expected {HIPPARCOS_SHA256}, "
            f"got {sha256_file_bytes(payload)})"
        )
    raise RuntimeError(
        "failed to fetch a SHA-256-verified Hipparcos main catalog"
    ) from last_error


def sha256_file_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def build_hipparcos_cache(
    cache_dir: Path | None = None, *, force: bool = False, fetch: bool = True
) -> Path:
    """Parse the verified raw catalog into the compact binary cache."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    binary = cache_dir / BINARY_CACHE_HIPPARCOS
    raw = cache_dir / HIPPARCOS_FILENAME
    if binary.exists() and not force:
        return binary
    if fetch:
        raw = fetch_hipparcos_raw(cache_dir, force=force)
    elif not verify_hipparcos_raw(raw):
        raise FileNotFoundError(
            f"verified {HIPPARCOS_FILENAME} not found in {cache_dir}"
        )
    catalog = parse_hipparcos_file(raw)
    catalog.save(binary)
    return binary


def load_hipparcos_catalog(
    cache_dir: Path | None = None, *, fetch: bool = False, force: bool = False
) -> StarCatalog:
    """Load the default Hipparcos catalog from the compact binary cache.

    Set ``fetch=True`` to download and verify the pinned raw catalog when
    the cache is missing. Pytest never sets that flag.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    binary = cache_dir / BINARY_CACHE_HIPPARCOS
    if force or not binary.exists():
        if not fetch and not binary.exists():
            raise FileNotFoundError(
                f"{binary} is missing; run scripts/fetch_hipparcos.py first"
            )
        build_hipparcos_cache(cache_dir, force=force, fetch=fetch or force)
    catalog = StarCatalog.load(binary, hipparcos_metadata())
    catalog.provenance["n_stars"] = len(catalog)
    catalog.provenance["cache"] = str(binary)
    return catalog
