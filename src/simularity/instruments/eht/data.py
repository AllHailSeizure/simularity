"""Readers for official EHT M87* calibrated CSV visibilities."""

from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simularity.instruments.eht.provenance import STATIONS, DATA_PRODUCT

# Stable canonical station IDs retain the original 2017 convention.
# Release-specific raw IDs are retained on each row; never guess another release.
STATION_CODES = {
    DATA_PRODUCT: {code: code for code in STATIONS},
    "2024-D01-01": {"AA": "AA", "AX": "AP", "MG": "AZ", "MM": "JC",
                    "LM": "LM", "PV": "PV", "SW": "SM", "GL": "GL"},
}
MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)


CSV_COLUMNS = (
    "time_utc",
    "station_1",
    "station_2",
    "u_lambda",
    "v_lambda",
    "amplitude_jy",
    "phase_deg",
    "sigma_jy",
)


@dataclass(frozen=True)
class VisibilityRecord:
    """One Stokes *I* visibility from the calibrated EHT CSV."""

    time_utc: str
    station_1: str
    station_2: str
    u_lambda: float
    v_lambda: float
    amplitude_jy: float
    phase_deg: float
    sigma_jy: float
    raw_station_1: str | None = None
    raw_station_2: str | None = None
    mjd_anchor: int | None = None

    @property
    def utc_datetime(self) -> datetime:
        """Absolute UTC, retaining the release's midnight anchor and rollover."""
        if self.mjd_anchor is None or self.mjd_anchor <= 0:
            raise ValueError("visibility has no valid MJD anchor")
        hours = _parse_hour(self.time_utc)
        microseconds = int((hours * Decimal(3600000000)).to_integral_value())
        return MJD_EPOCH + timedelta(days=self.mjd_anchor, microseconds=microseconds)

    @property
    def u_glambda(self) -> float:
        return self.u_lambda / 1.0e9

    @property
    def v_glambda(self) -> float:
        return self.v_lambda / 1.0e9

    @property
    def uv_glambda(self) -> float:
        return float(np.hypot(self.u_glambda, self.v_glambda))

    @property
    def visibility(self) -> complex:
        phase = np.deg2rad(self.phase_deg)
        return complex(self.amplitude_jy * np.cos(phase), self.amplitude_jy * np.sin(phase))


@dataclass(frozen=True)
class VisibilityTable:
    """A calibrated visibility table plus the CSV header metadata."""

    source: str
    mjd: int
    frequency_ghz: float
    records: tuple[VisibilityRecord, ...]
    path: str | None = None
    release: str = DATA_PRODUCT
    session: str | None = None

    def __len__(self) -> int:
        return len(self.records)

    @property
    def stations(self) -> tuple[str, ...]:
        names = {record.station_1 for record in self.records} | {
            record.station_2 for record in self.records
        }
        return tuple(sorted(names))


def _parse_header(line: str) -> tuple[str, int, float]:
    text = line.lstrip("#").strip()
    fields = {}
    for item in text.split(","):
        if ":" not in item:
            continue
        key, value = item.split(":", 1)
        fields[key.strip()] = value.strip()
    source = fields.get("SRC", "")
    mjd = int(fields.get("DATE(MJD)", "0"))
    frequency = fields.get("FREQ", "0").replace("GHz", "")
    return source, mjd, float(frequency)


def _parse_hour(raw: str) -> Decimal:
    try:
        hour = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError("invalid UTC elapsed hour") from exc
    if not hour.is_finite() or not 0 <= hour < 48:
        raise ValueError("UTC elapsed hour must be finite in [0, 48)")
    return hour


def read_visibility_csv(path, *, release: str = DATA_PRODUCT,
                        session: str | None = None) -> VisibilityTable:
    """Read official calibrated Stokes I CSV, preserving release and raw IDs.

    The historical 2017 default is retained. For 2018 pass its release ID
    explicitly. Time strings are elapsed UTC hours from the header MJD,
    not clock times; do not reduce modulo 24.
    """
    if release not in STATION_CODES:
        raise ValueError(f"unknown EHT release {release!r}")
    station_codes = STATION_CODES[release]
    path = Path(path)
    source = ""
    mjd = 0
    frequency_ghz = 0.0
    records: list[VisibilityRecord] = []
    seen = set()
    with path.open(newline="") as handle:
        first = handle.readline()
        if not first:
            raise ValueError(f"{path}: empty visibility CSV")
        if first.startswith("#SRC:"):
            source, mjd, frequency_ghz = _parse_header(first)
            if not source or mjd <= 0 or not math.isfinite(frequency_ghz) or frequency_ghz <= 0:
                raise ValueError(f"{path}: invalid visibility header")
        else:
            handle.seek(0)
        reader = csv.reader(handle)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 8:
                raise ValueError(f"{path}: expected 8 CSV columns, got {row!r}")
            time = row[0].strip()
            hour = _parse_hour(time)
            raw_1, raw_2 = row[1].strip(), row[2].strip()
            if raw_1 not in station_codes or raw_2 not in station_codes:
                raise ValueError(f"{path}: unknown station pair {raw_1}-{raw_2} for {release}")
            station_1, station_2 = station_codes[raw_1], station_codes[raw_2]
            if station_1 == station_2:
                raise ValueError(f"{path}: autocorrelation is not a visibility baseline")
            values = tuple(float(value) for value in row[3:])
            if not all(math.isfinite(value) for value in values) or values[2] < 0 or values[4] <= 0:
                raise ValueError(f"{path}: invalid amplitude, phase, coordinates or uncertainty")
            key = (hour, *sorted((station_1, station_2)))
            if key in seen:
                raise ValueError(f"{path}: duplicate unordered baseline at a timestamp")
            seen.add(key)
            records.append(VisibilityRecord(
                time_utc=time, station_1=station_1, station_2=station_2,
                u_lambda=values[0], v_lambda=values[1], amplitude_jy=values[2],
                phase_deg=values[3], sigma_jy=values[4],
                raw_station_1=raw_1, raw_station_2=raw_2, mjd_anchor=mjd or None,
            ))
    if not records:
        raise ValueError(f"{path}: no visibility records")
    return VisibilityTable(source=source, mjd=mjd, frequency_ghz=frequency_ghz,
                           records=tuple(records), path=str(path), release=release,
                           session=session)


def scan_records(table: VisibilityTable, time_utc: str) -> tuple[VisibilityRecord, ...]:
    """Return every visibility recorded at one UTC timestamp."""
    selected = tuple(record for record in table.records if record.time_utc == time_utc)
    if not selected:
        raise ValueError(f"no visibilities at UTC {time_utc}")
    return selected
