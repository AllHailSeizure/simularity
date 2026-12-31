"""Thin OGIP spectral decoder on top of ``astropy.io.fits``.

Reads standard OGIP type-I PHA, ARF and RMF products without hand-rolling
a FITS parser. Handles the real OGIP mechanics of XMM-Newton EPIC-pn PPS
products:

- RMF variable-length heap columns ``N_GRP``, ``F_CHAN``, ``N_CHAN`` and
  ``MATRIX``, including 0- vs 1-based ``F_CHAN`` indexing via ``TLMINn``.
- ``QUALITY != 0`` bad-channel masking on PHA files.
- ``BACKSCAL`` and ``AREASCAL`` stored either as FITS header keywords or
  as per-channel table columns.

``astropy`` is an optional dependency (the ``[xmm]`` extra); every public
reader raises a clear :class:`ImportError` when it is missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _fits():
    try:
        from astropy.io import fits
    except ImportError as err:
        raise ImportError(
            "OGIP FITS support requires astropy; install simularity[xmm]"
        ) from err
    return fits


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("OGIP parameters must be finite")


def _energy_edges(lo, hi):
    """Return exact shared edges only for a contiguous incident-energy grid."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    if (
        lo.ndim != 1 or lo.size == 0 or lo.shape != hi.shape
        or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi))
        or np.any(hi <= lo)
    ):
        raise ValueError("invalid incident energy bins")
    if np.any(lo[1:] < hi[:-1]):
        raise ValueError("overlapping incident energy bins")
    if np.any(lo[1:] != hi[:-1]):
        raise ValueError("disjoint incident energy bins are not supported by the edge-grid model")
    return np.concatenate([lo, hi[-1:]])


@dataclass(frozen=True)
class PhaSpectrum:
    """OGIP type-I PHA spectrum (counts space, Poisson)."""

    channel: np.ndarray
    counts: np.ndarray
    quality: np.ndarray
    grouping: np.ndarray
    backscal: np.ndarray
    areascal: np.ndarray
    exposure: float
    poisson: bool
    backfile: str | None
    ancrfile: str | None
    respfile: str | None
    path: str | None = None

    @property
    def good(self) -> np.ndarray:
        """Channels with ``QUALITY == 0``."""
        return self.quality == 0


@dataclass(frozen=True)
class Arf:
    """OGIP ancillary response (effective area in cm^2)."""

    energ_lo: np.ndarray
    energ_hi: np.ndarray
    specresp: np.ndarray
    path: str | None = None

    @property
    def energy_edges(self) -> np.ndarray:
        return _energy_edges(self.energ_lo, self.energ_hi)


@dataclass(frozen=True)
class Rmf:
    """OGIP redistribution matrix with per-row variable-length groups.

    ``f_chan``/``n_chan``/``matrix`` keep the raw per-row variable-length
    rows. ``f_chan_offset`` is the ``TLMINn``-derived base (0 or 1) that
    converts ``F_CHAN`` values to 0-based detector channel indexes.
    """

    energ_lo: np.ndarray
    energ_hi: np.ndarray
    n_grp: np.ndarray
    f_chan: np.ndarray
    n_chan: np.ndarray
    matrix: np.ndarray
    ebounds_channel: np.ndarray
    ebounds_e_min: np.ndarray
    ebounds_e_max: np.ndarray
    f_chan_offset: int
    path: str | None = None

    @property
    def energy_edges(self) -> np.ndarray:
        return _energy_edges(self.energ_lo, self.energ_hi)

    @property
    def n_channels(self) -> int:
        return int(self.ebounds_channel.size)

    def _check_channels(self):
        channels = np.asarray(self.ebounds_channel)
        if (
            channels.ndim != 1 or channels.size == 0
            or self.f_chan_offset not in (0, 1)
            or not np.array_equal(channels, np.arange(self.f_chan_offset, self.f_chan_offset + channels.size))
        ):
            raise ValueError("EBOUNDS CHANNEL identifiers must be contiguous in the declared F_CHAN origin")

    def row_slices(self, row: int) -> list[tuple[int, int, np.ndarray]]:
        """``(first_channel, n_channels, values)`` groups of one energy row.

        Channels are 0-based after applying the ``TLMINn`` offset.
        """
        groups = int(self.n_grp[row])
        f_chan = np.atleast_1d(self.f_chan[row])
        n_chan = np.atleast_1d(self.n_chan[row])
        values = np.atleast_1d(self.matrix[row])
        if groups < 0 or groups > min(f_chan.size, n_chan.size):
            raise ValueError("invalid RMF N_GRP")
        slices: list[tuple[int, int, np.ndarray]] = []
        offset = 0
        occupied = []
        for group in range(groups):
            width = int(n_chan[group])
            first = int(f_chan[group]) - self.f_chan_offset
            if (
                width != n_chan[group] or first + self.f_chan_offset != f_chan[group]
                or width <= 0 or first < 0 or first + width > self.n_channels
                or offset + width > values.size
            ):
                raise ValueError("invalid RMF channel group")
            end = first + width
            if any(first < previous_end and start < end for start, previous_end in occupied):
                raise ValueError("overlapping RMF channel groups")
            occupied.append((first, end))
            slices.append((first, width, np.asarray(values[offset : offset + width], dtype=float)))
            offset += width
        return slices

    def to_dense(self) -> np.ndarray:
        """Dense ``(n_channels, n_energies)`` redistribution matrix."""
        self._check_channels()
        dense = np.zeros((self.n_channels, self.energ_lo.size), dtype=float)
        for row in range(self.energ_lo.size):
            for first, width, values in self.row_slices(row):
                dense[first : first + width, row] += values
        return dense


def _scalar_or_column(header, data, name: str, n_rows: int, default: float) -> np.ndarray:
    """Read ``BACKSCAL``/``AREASCAL`` from a header keyword or a column."""
    if data is not None and name in data.columns.names:
        return np.asarray(data[name], dtype=float)
    value = header.get(name)
    if value is None:
        return np.full(n_rows, float(default), dtype=float)
    return np.full(n_rows, float(value), dtype=float)


def read_pha(path) -> PhaSpectrum:
    """Read an OGIP type-I PHA file (``SPECTRUM`` extension)."""
    fits = _fits()
    path = Path(path)
    with fits.open(path) as hdul:
        spectrum = None
        for ext in hdul[1:]:
            if ext.header.get("EXTNAME", "").strip().upper() == "SPECTRUM":
                spectrum = ext
                break
        if spectrum is None:
            spectrum = hdul[1]
        header, data = spectrum.header, spectrum.data
        channel = np.asarray(data["CHANNEL"], dtype=np.int64)
        names = [name.upper() for name in data.columns.names]
        if "COUNTS" in names:
            counts = np.asarray(data["COUNTS"], dtype=np.int64)
        elif "RATE" in names:
            raise ValueError("RATE PHA files are not supported; use counts-space products")
        else:
            raise ValueError("PHA SPECTRUM has no COUNTS column")
        quality = (
            np.asarray(data["QUALITY"], dtype=np.int64)
            if "QUALITY" in names
            else np.zeros(channel.size, dtype=np.int64)
        )
        grouping = (
            np.asarray(data["GROUPING"], dtype=np.int64)
            if "GROUPING" in names
            else np.zeros(channel.size, dtype=np.int64)
        )
        backscal = _scalar_or_column(header, data, "BACKSCAL", channel.size, 1.0)
        areascal = _scalar_or_column(header, data, "AREASCAL", channel.size, 1.0)
        exposure = float(header["EXPOSURE"])
        _finite(exposure)
        if exposure <= 0.0:
            raise ValueError("PHA EXPOSURE must be positive")
        poisson = bool(header.get("POISSERR", False))
        return PhaSpectrum(
            channel=channel,
            counts=counts,
            quality=quality,
            grouping=grouping,
            backscal=backscal,
            areascal=areascal,
            exposure=exposure,
            poisson=poisson,
            backfile=_header_str(header, "BACKFILE"),
            ancrfile=_header_str(header, "ANCRFILE"),
            respfile=_header_str(header, "RESPFILE"),
            path=str(path),
        )


def _header_str(header, name: str) -> str | None:
    value = header.get(name)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def read_arf(path) -> Arf:
    """Read an OGIP ARF (``SPECRESP`` extension)."""
    fits = _fits()
    path = Path(path)
    with fits.open(path) as hdul:
        ext = None
        for candidate in hdul[1:]:
            if candidate.header.get("EXTNAME", "").strip().upper() == "SPECRESP":
                ext = candidate
                break
        if ext is None:
            ext = hdul[1]
        data = ext.data
        energ_lo = np.asarray(data["ENERG_LO"], dtype=float)
        energ_hi = np.asarray(data["ENERG_HI"], dtype=float)
        specresp = np.asarray(data["SPECRESP"], dtype=float)
    if energ_lo.size == 0 or np.any(energ_hi <= energ_lo):
        raise ValueError("ARF energy bins must be non-empty and increasing")
    return Arf(energ_lo=energ_lo, energ_hi=energ_hi, specresp=specresp, path=str(path))


def read_rmf(path) -> Rmf:
    """Read an OGIP RMF (``MATRIX``/``SPECRESP MATRIX`` + ``EBOUNDS``)."""
    fits = _fits()
    path = Path(path)
    with fits.open(path) as hdul:
        matrix_ext = None
        ebounds_ext = None
        for ext in hdul[1:]:
            name = ext.header.get("EXTNAME", "").strip().upper()
            if name in ("MATRIX", "SPECRESP MATRIX"):
                matrix_ext = ext
            elif name == "EBOUNDS":
                ebounds_ext = ext
        if matrix_ext is None or ebounds_ext is None:
            raise ValueError("RMF requires MATRIX and EBOUNDS extensions")
        header, data = matrix_ext.header, matrix_ext.data
        energ_lo = np.asarray(data["ENERG_LO"], dtype=float)
        energ_hi = np.asarray(data["ENERG_HI"], dtype=float)
        n_grp = np.asarray(data["N_GRP"])
        if n_grp.ndim != 1 or n_grp.dtype.kind not in "iu":
            raise ValueError("RMF N_GRP must be an integer scalar per row")
        f_chan = np.asarray(data["F_CHAN"])
        n_chan = np.asarray(data["N_CHAN"])
        matrix = np.asarray(data["MATRIX"])
        # OGIP defines TLMINn by the actual one-based position of F_CHAN.
        column_number = [name.upper() for name in data.columns.names].index("F_CHAN") + 1
        keyword = f"TLMIN{column_number}"
        ebounds = ebounds_ext.data
        e_channel = np.asarray(ebounds["CHANNEL"])
        if e_channel.dtype.kind not in "iu":
            raise ValueError("EBOUNDS CHANNEL must contain integer identifiers")
        # Older files may omit the card; use explicit EBOUNDS identifiers,
        # never an assumed one-based origin.
        offset = header.get(keyword, e_channel[0] if e_channel.size else None)
        if offset not in (0, 1) or isinstance(offset, (bool, np.bool_)):
            raise ValueError(f"{keyword} must be 0 or 1")
        offset = int(offset)
        for ext in (matrix_ext, ebounds_ext):
            count = ext.header.get("DETCHANS")
            if count is not None and count != e_channel.size:
                raise ValueError("DETCHANS differs from EBOUNDS channel count")
        channel_number = [name.upper() for name in ebounds.columns.names].index("CHANNEL") + 1
        ebounds_origin = ebounds_ext.header.get(f"TLMIN{channel_number}", offset)
        if ebounds_origin != offset:
            raise ValueError("EBOUNDS TLMIN differs from F_CHAN origin")
        e_min = np.asarray(ebounds["E_MIN"], dtype=float)
        e_max = np.asarray(ebounds["E_MAX"], dtype=float)
    rmf = Rmf(
        energ_lo=energ_lo,
        energ_hi=energ_hi,
        n_grp=n_grp,
        f_chan=f_chan,
        n_chan=n_chan,
        matrix=matrix,
        ebounds_channel=e_channel,
        ebounds_e_min=e_min,
        ebounds_e_max=e_max,
        f_chan_offset=offset,
        path=str(path),
    )
    rmf._check_channels()
    for row in range(rmf.energ_lo.size):
        slices = rmf.row_slices(row)
        groups = int(rmf.n_grp[row])
        # Variable-length vectors have no padding; fixed-width vectors may
        # contain unused values beyond N_GRP or the actual response length.
        for column, length in ((f_chan, groups), (n_chan, groups), (matrix, sum(width for _, width, _ in slices))):
            if column.ndim == 1 and column.dtype.kind == "O" and np.atleast_1d(column[row]).size != length:
                raise ValueError("RMF variable-length vector disagrees with its group metadata")
    return rmf
