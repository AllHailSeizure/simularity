"""Readers for the official 2017 EHT M87* calibrated CSV visibilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simularity.instruments.eht.provenance import STATIONS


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


def read_visibility_csv(path) -> VisibilityTable:
    """Read an official EHT calibrated Stokes *I* CSV file."""
    path = Path(path)
    source = ""
    mjd = 0
    frequency_ghz = 0.0
    records: list[VisibilityRecord] = []
    with path.open(newline="") as handle:
        first = handle.readline()
        if not first:
            raise ValueError(f"{path}: empty visibility CSV")
        if first.startswith("#SRC:"):
            source, mjd, frequency_ghz = _parse_header(first)
            second = handle.readline()
            if not second.startswith("#"):
                handle.seek(0)
        else:
            handle.seek(0)
        reader = csv.reader(handle)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 8:
                raise ValueError(f"{path}: expected 8 CSV columns, got {row!r}")
            station_1 = row[1].strip()
            station_2 = row[2].strip()
            if station_1 not in STATIONS or station_2 not in STATIONS:
                raise ValueError(f"{path}: unknown station pair {station_1}-{station_2}")
            records.append(
                VisibilityRecord(
                    time_utc=row[0].strip(),
                    station_1=station_1,
                    station_2=station_2,
                    u_lambda=float(row[3]),
                    v_lambda=float(row[4]),
                    amplitude_jy=float(row[5]),
                    phase_deg=float(row[6]),
                    sigma_jy=float(row[7]),
                )
            )
    if not records:
        raise ValueError(f"{path}: no visibility records")
    return VisibilityTable(
        source=source,
        mjd=mjd,
        frequency_ghz=frequency_ghz,
        records=tuple(records),
        path=str(path),
    )


def scan_records(table: VisibilityTable, time_utc: str) -> tuple[VisibilityRecord, ...]:
    """Return every visibility recorded at one UTC timestamp."""
    selected = tuple(record for record in table.records if record.time_utc == time_utc)
    if not selected:
        raise ValueError(f"no visibilities at UTC {time_utc}")
    return selected
