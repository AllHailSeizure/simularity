"""iharm3d / KHARMA HDF5 dump reader.

Reads primitive fields ``RHO``, ``UU``, ``U1..U3``, ``B1..B3`` either as
named datasets or from the packed ``prims`` array, together with the
MKS/FMKS grid metadata. ``h5py`` is optional; install ``simularity[grmhd]``.
KHARMA dumps are supported after conversion to the iharm3d HDF5 layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simularity.transfer.grmhd.coords import COORD_FMKS, COORD_MKS, CoordinateMap

PRIMITIVE_NAMES = ("RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3")
_NAMED_ALIASES = {
    "RHO": ("RHO", "rho", "KRHO"),
    "UU": ("UU", "uu", "U"),
    "U1": ("U1", "u1"),
    "U2": ("U2", "u2"),
    "U3": ("U3", "u3"),
    "B1": ("B1", "b1"),
    "B2": ("B2", "b2"),
    "B3": ("B3", "b3"),
}


def _h5py():
    try:
        import h5py
    except ImportError as err:
        raise ImportError(
            "GRMHD HDF5 support requires h5py; install simularity[grmhd]"
        ) from err
    return h5py


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return _decode(value[()])
    if isinstance(value, np.generic):
        return _decode(value.item())
    return value


def _dataset(handle, path: str):
    if path in handle:
        return _decode(handle[path][()])
    return None


def _first(handle, paths: tuple[str, ...]):
    for path in paths:
        value = _dataset(handle, path)
        if value is not None:
            return value
    return None


def _as_float(value, name: str) -> float:
    if value is None:
        raise KeyError(f"dump is missing {name}")
    return float(np.asarray(value).reshape(-1)[0])


def _as_int(value, name: str) -> int:
    return int(_as_float(value, name))


def _metric_name(raw) -> str:
    text = str(_decode(raw)).strip().lower()
    if text in {"mks", "modified kerr-schild"}:
        return COORD_MKS
    if text in {"fmks", "mmks", "funky modified kerr-schild"}:
        return COORD_FMKS
    raise ValueError(f"unsupported dump metric {raw!r}")


def _geom_group(handle, system: str):
    candidates = []
    if system == COORD_MKS:
        candidates = ("header/geom/mks", "header/geom/MKS")
    else:
        candidates = (
            "header/geom/fmks",
            "header/geom/mmks",
            "header/geom/FMKS",
            "header/geom/MMKS",
        )
    for path in candidates:
        if path in handle:
            return handle[path]
    raise KeyError(f"dump is missing geometry group for {system}")


def _group_float(group, names: tuple[str, ...], default: float | None = None) -> float:
    for name in names:
        if name in group:
            return float(np.asarray(group[name][()]).reshape(-1)[0])
    if default is None:
        raise KeyError(f"geometry group is missing {names[0]}")
    return default


def _reshape_primitive(array: np.ndarray, n1: int, n2: int, n3: int) -> np.ndarray:
    data = np.asarray(array, dtype=float)
    if data.shape == (n1, n2, n3):
        return data
    if data.shape == (n3, n2, n1):
        return np.transpose(data, (2, 1, 0))
    if data.size == n1 * n2 * n3:
        return data.reshape(n1, n2, n3)
    raise ValueError(f"primitive shape {data.shape} does not match grid {(n1, n2, n3)}")


def _read_named_primitives(handle, n1: int, n2: int, n3: int) -> np.ndarray | None:
    fields = []
    for name in PRIMITIVE_NAMES:
        found = None
        for alias in _NAMED_ALIASES[name]:
            if alias in handle:
                found = handle[alias][()]
                break
        if found is None:
            return None
        fields.append(_reshape_primitive(found, n1, n2, n3))
    return np.stack(fields, axis=-1)


def _read_prims_array(handle, n1: int, n2: int, n3: int) -> np.ndarray:
    if "prims" not in handle:
        raise KeyError("dump has neither named primitives nor a prims array")
    prims = np.asarray(handle["prims"][()], dtype=float)
    if prims.ndim != 4:
        raise ValueError("prims must be a 4-D array")
    if prims.shape[:3] == (n1, n2, n3) and prims.shape[-1] >= 8:
        return prims[..., :8]
    if prims.shape[1:] == (n1, n2, n3) and prims.shape[0] >= 8:
        return np.moveaxis(prims[:8], 0, -1)
    raise ValueError(f"prims shape {prims.shape} does not match grid {(n1, n2, n3)}")


@dataclass(frozen=True)
class GrmhdDump:
    """In-memory iharm3d/KHARMA snapshot on the native MKS/FMKS grid."""

    primitives: np.ndarray
    coords: CoordinateMap
    n1: int
    n2: int
    n3: int
    startx: tuple[float, float, float]
    dx: tuple[float, float, float]
    r_in: float
    r_out: float
    gamma: float
    time: float | None = None
    path: str | None = None

    @property
    def stopx(self) -> tuple[float, float, float]:
        return (
            self.startx[0] + self.n1 * self.dx[0],
            self.startx[1] + self.n2 * self.dx[1],
            self.startx[2] + self.n3 * self.dx[2],
        )

    def contains_native(self, x1: float, x2: float, x3: float) -> bool:
        stop = self.stopx
        if not (self.startx[0] <= x1 <= stop[0] and self.startx[1] <= x2 <= stop[1]):
            return False
        # Azimuth is periodic, so any finite φ is inside the dump.
        del x3
        return True


def read_dump(path) -> GrmhdDump:
    """Read an iharm3d or converted KHARMA HDF5 dump."""
    h5py = _h5py()
    path = Path(path)
    with h5py.File(path, "r") as handle:
        n1 = _as_int(_first(handle, ("header/n1", "n1")), "n1")
        n2 = _as_int(_first(handle, ("header/n2", "n2")), "n2")
        n3 = _as_int(_first(handle, ("header/n3", "n3")), "n3")
        gamma = float(_first(handle, ("header/gam", "header/gamma", "gam")) or 4.0 / 3.0)
        metric_raw = _first(handle, ("header/metric", "metric"))
        if metric_raw is None:
            if "header/geom/mks" in handle:
                system = COORD_MKS
            elif "header/geom/fmks" in handle or "header/geom/mmks" in handle:
                system = COORD_FMKS
            else:
                raise KeyError("dump is missing the coordinate metric name")
        else:
            system = _metric_name(metric_raw)
        startx = (
            _as_float(_first(handle, ("header/geom/startx1", "header/startx1")), "startx1"),
            _as_float(_first(handle, ("header/geom/startx2", "header/startx2")), "startx2"),
            _as_float(_first(handle, ("header/geom/startx3", "header/startx3")), "startx3"),
        )
        dx = (
            _as_float(_first(handle, ("header/geom/dx1", "header/dx1")), "dx1"),
            _as_float(_first(handle, ("header/geom/dx2", "header/dx2")), "dx2"),
            _as_float(_first(handle, ("header/geom/dx3", "header/dx3")), "dx3"),
        )
        geom = _geom_group(handle, system)
        spin = _group_float(geom, ("a",))
        hslope = _group_float(geom, ("hslope",), 0.3)
        r_in = _group_float(geom, ("r_in", "Rin"))
        r_out = _group_float(geom, ("r_out", "Rout"))
        r0 = _group_float(geom, ("R0", "r0"), 0.0)
        poly_xt = _group_float(geom, ("poly_xt",), 0.82)
        poly_alpha = _group_float(geom, ("poly_alpha",), 14.0)
        mks_smooth = _group_float(geom, ("mks_smooth",), 0.5)
        primitives = _read_named_primitives(handle, n1, n2, n3)
        if primitives is None:
            primitives = _read_prims_array(handle, n1, n2, n3)
        time = _first(handle, ("t", "header/t"))
        time_f = None if time is None else float(np.asarray(time).reshape(-1)[0])
    coords = CoordinateMap(
        system=system,
        a=spin,
        hslope=hslope,
        r0=r0,
        startx1=startx[0],
        poly_xt=poly_xt,
        poly_alpha=poly_alpha,
        mks_smooth=mks_smooth,
        mass=1.0,
    )
    return GrmhdDump(
        primitives=np.asarray(primitives, dtype=float),
        coords=coords,
        n1=n1,
        n2=n2,
        n3=n3,
        startx=startx,
        dx=dx,
        r_in=r_in,
        r_out=r_out,
        gamma=gamma,
        time=time_f,
        path=str(path),
    )
