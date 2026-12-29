"""Closure phases on closed station triangles.

The closure phase of stations ``i``, ``j`` and ``k`` is

    ψ_ijk = arg(V_ij V_jk V_ki),

wrapped to ``(−π, π]``. Station-based phase errors cancel: if
``V'_ij = V_ij exp(i (φ_i − φ_j))``, then ``ψ'_ijk = ψ_ijk``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from simularity.instruments.eht.data import VisibilityRecord, VisibilityTable


def wrap_phase(phase_rad):
    """Wrap a phase in radians to ``(−π, π]``."""
    wrapped = np.angle(np.exp(1j * np.asarray(phase_rad, dtype=float)))
    if np.isscalar(phase_rad) or np.asarray(phase_rad).ndim == 0:
        value = float(wrapped)
        if value == -math.pi:
            return math.pi
        return value
    wrapped = np.asarray(wrapped, dtype=float)
    wrapped[wrapped == -math.pi] = math.pi
    return wrapped


def closure_phase(v_ij, v_jk, v_ki) -> float | np.ndarray:
    """Return ``arg(V_ij V_jk V_ki)`` in radians, wrapped to ``(−π, π]``."""
    product = (
        np.asarray(v_ij, dtype=np.complex128)
        * np.asarray(v_jk, dtype=np.complex128)
        * np.asarray(v_ki, dtype=np.complex128)
    )
    phase = np.angle(product)
    if np.isscalar(v_ij) and np.isscalar(v_jk) and np.isscalar(v_ki):
        return float(phase)
    return phase


def apply_station_phases(visibilities: dict, station_phases: dict) -> dict:
    """Apply ``V'_ij = V_ij exp(i (φ_i − φ_j))`` to a baseline dictionary.

    Keys are ordered station pairs ``(i, j)``. Reverse baselines are
    updated consistently as the complex conjugate.
    """
    corrupted = {}
    for (station_i, station_j), visibility in visibilities.items():
        phi_i = float(station_phases.get(station_i, 0.0))
        phi_j = float(station_phases.get(station_j, 0.0))
        corrupted[(station_i, station_j)] = complex(visibility) * np.exp(1j * (phi_i - phi_j))
    return corrupted


def baseline_lookup(records) -> dict[tuple[str, str], VisibilityRecord]:
    """Index visibilities by ordered station pair, filling conjugates."""
    lookup: dict[tuple[str, str], VisibilityRecord] = {}
    for record in records:
        lookup[(record.station_1, record.station_2)] = record
        if (record.station_2, record.station_1) not in lookup:
            conjugate = VisibilityRecord(
                time_utc=record.time_utc,
                station_1=record.station_2,
                station_2=record.station_1,
                u_lambda=-record.u_lambda,
                v_lambda=-record.v_lambda,
                amplitude_jy=record.amplitude_jy,
                phase_deg=-record.phase_deg,
                sigma_jy=record.sigma_jy,
                raw_station_1=record.raw_station_2,
                raw_station_2=record.raw_station_1,
                mjd_anchor=record.mjd_anchor,
            )
            lookup[(record.station_2, record.station_1)] = conjugate
    return lookup


def triangle_closure_phases(records) -> list[dict]:
    """Closure phases of every closed triangle present in ``records``."""
    lookup = baseline_lookup(records)
    stations = sorted({station for pair in lookup for station in pair})
    rows = []
    for station_i, station_j, station_k in itertools.combinations(stations, 3):
        needed = (
            (station_i, station_j),
            (station_j, station_k),
            (station_k, station_i),
        )
        if not all(pair in lookup for pair in needed):
            continue
        v_ij = lookup[(station_i, station_j)]
        v_jk = lookup[(station_j, station_k)]
        v_ki = lookup[(station_k, station_i)]
        phase = closure_phase(v_ij.visibility, v_jk.visibility, v_ki.visibility)
        rows.append(
            {
                "stations": (station_i, station_j, station_k),
                "time_utc": v_ij.time_utc,
                "closure_phase_rad": phase,
                "closure_phase_deg": math.degrees(phase),
                "u_ij": (v_ij.u_lambda, v_ij.v_lambda),
                "u_jk": (v_jk.u_lambda, v_jk.v_lambda),
                "u_ki": (v_ki.u_lambda, v_ki.v_lambda),
            }
        )
    return rows


def scan_closure_phases(table: VisibilityTable) -> list[dict]:
    """Closure phases at exact CSV timestamps (not coherent scans) in ``table``."""
    times = []
    seen = set()
    for record in table.records:
        if record.time_utc not in seen:
            seen.add(record.time_utc)
            times.append(record.time_utc)
    rows = []
    for time_utc in times:
        scan = tuple(record for record in table.records if record.time_utc == time_utc)
        rows.extend(triangle_closure_phases(scan))
    return rows


@dataclass(frozen=True)
class ModelClosureSample:
    """Model visibilities and closure phase on one station triangle."""

    stations: tuple[str, str, str]
    time_utc: str
    visibility_ij: complex
    visibility_jk: complex
    visibility_ki: complex
    closure_phase_rad: float
