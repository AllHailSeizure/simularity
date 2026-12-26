"""Compact binary star-catalog schema.

Each catalog is a fixed header plus a packed structured array with
columns ``(ra, dec, flux, T_eff, B-V)`` and the identifiers needed to
merge Hipparcos with Gaia. Files use the ``.skybin`` suffix and are
written under git-ignored ``data/``; they are not NumPy ``.npz`` archives.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"SIMSKY01"
SCHEMA_VERSION = 1
HEADER_STRUCT = struct.Struct("<8sIIII")
HEADER_SIZE = HEADER_STRUCT.size

SOURCE_HIPPARCOS = 0
SOURCE_GAIA = 1
SOURCE_NAMES = {
    SOURCE_HIPPARCOS: "hipparcos",
    SOURCE_GAIA: "gaia",
}

STAR_DTYPE = np.dtype(
    [
        ("ra_deg", "<f8"),
        ("dec_deg", "<f8"),
        ("flux", "<f8"),
        ("t_eff_k", "<f8"),
        ("b_v", "<f4"),
        ("mag", "<f4"),
        ("g_mag", "<f4"),
        ("source_id", "<i8"),
        ("hip_id", "<i4"),
        ("source", "u1"),
        ("pad", "u1", (3,)),
    ],
    align=False,
)


def empty_stars(n: int = 0) -> np.ndarray:
    """Allocate a zeroed star table of length ``n``."""
    stars = np.zeros(int(n), dtype=STAR_DTYPE)
    stars["hip_id"] = -1
    stars["b_v"] = np.nan
    stars["t_eff_k"] = np.nan
    stars["g_mag"] = np.nan
    return stars


def unit_vectors(ra_deg, dec_deg) -> np.ndarray:
    """Right-handed ICRS unit vectors from RA/Dec in degrees."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


@dataclass
class StarCatalog:
    """In-memory star catalog on the unified binary schema."""

    stars: np.ndarray
    provenance: dict = field(default_factory=dict)
    _index: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        stars = np.asarray(self.stars)
        if stars.dtype != STAR_DTYPE:
            stars = stars.astype(STAR_DTYPE, copy=False)
        if stars.ndim != 1:
            raise ValueError("catalog stars must be a 1-D structured array")
        self.stars = np.ascontiguousarray(stars)
        self._index = None

    def __len__(self) -> int:
        return int(self.stars.shape[0])

    @property
    def ra_deg(self) -> np.ndarray:
        return self.stars["ra_deg"]

    @property
    def dec_deg(self) -> np.ndarray:
        return self.stars["dec_deg"]

    @property
    def flux(self) -> np.ndarray:
        return self.stars["flux"]

    @property
    def t_eff_k(self) -> np.ndarray:
        return self.stars["t_eff_k"]

    @property
    def b_v(self) -> np.ndarray:
        return self.stars["b_v"]

    @property
    def mag(self) -> np.ndarray:
        return self.stars["mag"]

    @property
    def g_mag(self) -> np.ndarray:
        return self.stars["g_mag"]

    def copy(self) -> "StarCatalog":
        return StarCatalog(self.stars.copy(), dict(self.provenance))

    def subset(self, mask) -> "StarCatalog":
        return StarCatalog(self.stars[np.asarray(mask)], dict(self.provenance))

    def index(self):
        """Spatial index on the unit sphere, built on first use."""
        from simularity.sky.index import CatalogIndex

        if self._index is None:
            self._index = CatalogIndex(self)
        return self._index

    def cone_search(self, ra_deg: float, dec_deg: float, radius_deg: float) -> np.ndarray:
        return self.index().cone_search(ra_deg, dec_deg, radius_deg)

    def box_search(
        self, ra_min_deg: float, ra_max_deg: float, dec_min_deg: float, dec_max_deg: float
    ) -> np.ndarray:
        return self.index().box_search(ra_min_deg, ra_max_deg, dec_min_deg, dec_max_deg)

    def nearest(self, ra_deg: float, dec_deg: float) -> tuple[int, float]:
        return self.index().nearest(ra_deg, dec_deg)

    def save(self, path) -> Path:
        """Write the compact binary catalog."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = HEADER_STRUCT.pack(
            MAGIC, SCHEMA_VERSION, len(self), STAR_DTYPE.itemsize, 0
        )
        payload = header + self.stars.tobytes(order="C")
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path, provenance: dict | None = None) -> "StarCatalog":
        """Read a compact binary catalog written by :meth:`save`."""
        path = Path(path)
        data = path.read_bytes()
        if len(data) < HEADER_SIZE:
            raise ValueError(f"{path}: truncated catalog header")
        magic, version, n_stars, record_size, _flags = HEADER_STRUCT.unpack_from(data)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a SIMSKY catalog")
        if version != SCHEMA_VERSION:
            raise ValueError(f"{path}: unsupported schema version {version}")
        if record_size != STAR_DTYPE.itemsize:
            raise ValueError(f"{path}: unexpected record size {record_size}")
        expected = HEADER_SIZE + n_stars * record_size
        if len(data) != expected:
            raise ValueError(f"{path}: truncated catalog payload")
        stars = np.frombuffer(data, dtype=STAR_DTYPE, offset=HEADER_SIZE, count=n_stars)
        return cls(stars.copy(), dict(provenance or {}))


def concatenate_catalogs(catalogs: list[StarCatalog], provenance: dict | None = None) -> StarCatalog:
    """Stack catalogs that already share the unified schema."""
    if not catalogs:
        return StarCatalog(empty_stars(0), dict(provenance or {}))
    stars = np.concatenate([catalog.stars for catalog in catalogs])
    merged = dict(catalogs[0].provenance)
    if provenance:
        merged.update(provenance)
    return StarCatalog(stars, merged)
