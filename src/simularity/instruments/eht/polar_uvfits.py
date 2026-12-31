"""Strict reader for the frozen 2017 EHT circular-correlation UVFITS release.

The native four hands are preserved; this module does not infer Stokes V,
apply calibration, combine products, or interpret weights as a likelihood.
Metadata-only inspection is safe before a held-out prediction is frozen.
Astropy is optional at runtime; install ``simularity[eht]`` to decode UVFITS.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np

from simularity.instruments.eht.polar_catalog import CORRELATIONS, PolarimetricProduct, Role

_BANDWIDTH_HZ = 1_856_000_000.0
_GROUP_PARAMS = ("UU---SIN", "VV---SIN", "WW---SIN", "BASELINE", "DATE", "DATE",
                 "INTTIM", "TAU1", "TAU2")
_STATIONS = {"casa": ("AA", "AP", "AZ", "JC", "LM", "PV", "SM", "SP", "SR"),
             "hops_almarot": ("AA", "AP", "AZ", "JC", "LM", "PV", "SM"),
             "hops_selfcal": ("AA", "AP", "AZ", "LM", "PV", "SM")}


@dataclass(frozen=True)
class PolarimetricMetadata:
    product: PolarimetricProduct
    antenna_numbers: tuple[int, ...]
    antenna_names: tuple[str, ...]
    bandwidth_hz: float
    correlation_order: tuple[str, ...] = CORRELATIONS


@dataclass(frozen=True)
class CircularVisibilityTable:
    metadata: PolarimetricMetadata
    mjd: np.ndarray
    station_1: np.ndarray
    station_2: np.ndarray
    uvw_lambda: np.ndarray
    integration_s: np.ndarray
    opacity: np.ndarray
    correlations_jy: np.ndarray
    weights: np.ndarray

    @property
    def usable(self) -> np.ndarray:
        """Native positive-weight mask per hand, not an all-hands row cut."""
        return self.weights > 0

    def __len__(self) -> int:
        return len(self.mjd)


def _fits():
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise ImportError("polarimetric UVFITS requires simularity[eht]") from exc
    return fits


def _assert_equal(header, expected):
    for key, value in expected.items():
        if header.get(key) != value:
            raise ValueError(f"unsupported polarimetry header {key}: {header.get(key)!r}")


def _decode_metadata(hdus, product):
    fits = _fits()
    if not isinstance(hdus[0], fits.GroupsHDU):
        raise ValueError("polarimetry requires FITS random groups")
    h = hdus[0].header
    _assert_equal(h, {"SIMPLE": True, "GROUPS": True, "BITPIX": -32, "NAXIS": 7,
                      "NAXIS1": 0, "NAXIS2": 3, "NAXIS3": 4,
                      "NAXIS4": 1, "NAXIS5": 1, "NAXIS6": 1, "NAXIS7": 1,
                      "PCOUNT": 9, "GCOUNT": product.group_count,
                      "OBJECT": "M87", "DATE-OBS": product.date_obs, "BUNIT": "JY",
                      "CTYPE2": "COMPLEX", "CRVAL2": 1.0, "CRPIX2": 1.0, "CDELT2": 1.0,
                      "CTYPE3": "STOKES", "CRVAL3": -1.0, "CRPIX3": 1.0, "CDELT3": -1.0,
                      "CTYPE4": "FREQ", "CRVAL4": product.frequency_hz,
                      "CRPIX4": 1.0, "CDELT4": _BANDWIDTH_HZ,
                      "CTYPE6": "RA", "CTYPE7": "DEC"})
    if h.get("BSCALE", 1.0) != 1.0 or h.get("BZERO", 0.0) != 0.0:
        raise ValueError("unsupported polarimetry data scaling")
    _assert_equal(h, {f"PTYPE{i}": key for i, key in enumerate(_GROUP_PARAMS, 1)})
    scales = np.array([h.get(f"PSCAL{i}", 1.0) for i in range(1, 10)], dtype=float)
    zeros = np.array([h.get(f"PZERO{i}", 0.0) for i in range(1, 10)], dtype=float)
    if (not np.all(np.isfinite(scales)) or not np.all(np.isfinite(zeros))
            or not np.allclose(scales[:3] * product.frequency_hz, 1.0, atol=1e-12, rtol=0)
            or not np.array_equal(scales[3:], np.ones(6))
            or not np.array_equal(zeros, np.zeros(9))):
        raise ValueError("unsupported polarimetry parameter scaling")
    for name in ("AIPS AN", "AIPS FQ"):
        if sum(hdu.name == name for hdu in hdus) != 1:
            raise ValueError(f"polarimetry requires exactly one {name} table")
    an = hdus["AIPS AN"]
    if an.header.get("FREQ") != product.frequency_hz or an.header.get("FREQID") != 1:
        raise ValueError("polarimetry antenna frequency mismatch")
    try:
        names = tuple(str(n).strip(" \x00") for n in an.data["ANNAME"])
        numbers = tuple(int(n) for n in an.data["NOSTA"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid polarimetry antenna metadata") from exc
    if names != _STATIONS[product.stage] or numbers != tuple(range(1, len(names) + 1)):
        raise ValueError("polarimetry antenna map mismatch")
    fq = hdus["AIPS FQ"].data
    if fq is None or len(fq) != 1:
        raise ValueError("polarimetry requires one frequency selection")
    for key, value in (("FRQSEL", 1), ("IF FREQ", 0.0), ("CH WIDTH", _BANDWIDTH_HZ),
                       ("TOTAL BANDWIDTH", _BANDWIDTH_HZ), ("SIDEBAND", 1)):
        if key not in fq.names or np.asarray(fq[key]).size != 1 or fq[key].item() != value:
            raise ValueError(f"polarimetry frequency table mismatch: {key}")
    return PolarimetricMetadata(product, numbers, names, _BANDWIDTH_HZ), scales, zeros


def inspect_metadata(product: PolarimetricProduct, directory: str | Path) -> PolarimetricMetadata:
    """Verify exact bytes and FITS tables without decoding the visibility groups."""
    raw = product.verified_bytes(directory)
    with _fits().open(BytesIO(raw), memmap=False) as hdus:
        return _decode_metadata(hdus, product)[0]


def load_product(product: PolarimetricProduct, directory: str | Path, *,
                 expected_role: Role) -> CircularVisibilityTable:
    """Decode a single explicitly selected split, preserving all raw hand flags.

    For independent evaluation, callers must freeze predictions before selecting
    validation or held-out products. No calibration or weighting is performed.
    """
    if expected_role not in ("train", "validation", "heldout") or product.role != expected_role:
        raise ValueError("polarimetry product role mismatch")
    raw = product.verified_bytes(directory)
    with _fits().open(BytesIO(raw), memmap=False) as hdus:
        metadata, scales, zeros = _decode_metadata(hdus, product)
        offset = hdus[0].fileinfo()["datLoc"]
    # The verified fixed random-group layout has nine float32 parameters
    # followed by 4 x (real, imag, weight). Read as big-endian and convert
    # before scaling; summing the two DATE parts in float32 loses timing.
    blocks = np.frombuffer(raw, dtype=">f4", count=product.group_count * 21,
                           offset=offset).reshape(product.group_count, 21).astype(float)
    parameters = blocks[:, :9] * scales + zeros
    hands = blocks[:, 9:].reshape(-1, 4, 3)
    if not np.isfinite(parameters).all() or not np.isfinite(hands).all():
        raise ValueError("nonfinite polarimetry input")
    baseline = parameters[:, 3]
    if np.any(baseline != np.floor(baseline)) or np.any((baseline < 257) | (baseline > 65535)):
        raise ValueError("unsupported polarimetry baseline code")
    station_a, station_b = np.divmod(baseline.astype(int), 256)
    antenna_numbers = np.array(metadata.antenna_numbers)
    if (not np.isin(station_a, antenna_numbers).all() or not np.isin(station_b, antenna_numbers).all()
            or np.any(station_a == station_b)):
        raise ValueError("unknown or autocorrelation polarimetry baseline")
    names = np.array(metadata.antenna_names)
    mjd = parameters[:, 4] - 2400000.5 + parameters[:, 5]
    day = (date.fromisoformat(product.date_obs) - date(1858, 11, 17)).days
    if np.any((mjd < day) | (mjd >= day + 2)):
        raise ValueError("polarimetry timestamp outside session")
    integration = parameters[:, 6]
    if np.any(integration < 0):
        raise ValueError("negative polarimetry integration time")
    # CASA's published table has zero INTTIM; preserve it, never invent a value.
    return CircularVisibilityTable(metadata, mjd, names[station_a - 1], names[station_b - 1],
                                   parameters[:, :3] * product.frequency_hz, integration,
                                   parameters[:, 7:9], hands[:, :, 0] + 1j * hands[:, :, 1],
                                   hands[:, :, 2])
