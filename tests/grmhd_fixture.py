"""Synthetic HDF5 source fixture shared by observatory/sequence tests."""
import math
from pathlib import Path
import numpy as np
import pytest
h5py = pytest.importorskip("h5py")
from simularity.transfer.grmhd.coords import COORD_MKS, CoordinateMap

SPIN = 0.94
HSLOPE = 0.3
N1, N2, N3 = 8, 8, 8
R_IN = 1.5
R_OUT = 20.0
GAMMA = 4.0 / 3.0

def _mks_map(**kwargs) -> CoordinateMap:
    params = dict(system=COORD_MKS, a=SPIN, hslope=HSLOPE, r0=0.0, startx1=math.log(R_IN))
    params.update(kwargs)
    return CoordinateMap(**params)


def _grid_bounds(coords: CoordinateMap):
    startx = (math.log(R_IN - coords.r0), 0.0, 0.0)
    stopx = (math.log(R_OUT - coords.r0), 1.0, 2.0 * math.pi)
    dx = (
        (stopx[0] - startx[0]) / N1,
        (stopx[1] - startx[1]) / N2,
        (stopx[2] - startx[2]) / N3,
    )
    return startx, dx


def _write_dump(path: Path, coords: CoordinateMap, primitives: np.ndarray) -> Path:
    startx, dx = _grid_bounds(coords)
    with h5py.File(path, "w") as handle:
        header = handle.create_group("header")
        header["n1"] = N1
        header["n2"] = N2
        header["n3"] = N3
        header["gam"] = GAMMA
        header["metric"] = np.bytes_(coords.system.upper())
        geom = header.create_group("geom")
        geom["startx1"] = startx[0]
        geom["startx2"] = startx[1]
        geom["startx3"] = startx[2]
        geom["dx1"] = dx[0]
        geom["dx2"] = dx[1]
        geom["dx3"] = dx[2]
        group = geom.create_group("mks")
        group["a"] = coords.a
        group["hslope"] = coords.hslope
        group["r_in"] = R_IN
        group["r_out"] = R_OUT
        group["R0"] = coords.r0
        names = ("RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3")
        for index, name in enumerate(names):
            handle[name] = primitives[..., index]
        handle["t"] = 0.0
    return path


def _constant_primitives(rho=1.0, uu=0.1, u=(0.01, 0.0, 0.02), b=(0.05, 0.0, 0.01)):
    prims = np.zeros((N1, N2, N3, 8), dtype=float)
    prims[..., 0] = rho
    prims[..., 1] = uu
    prims[..., 2] = u[0]
    prims[..., 3] = u[1]
    prims[..., 4] = u[2]
    prims[..., 5] = b[0]
    prims[..., 6] = b[1]
    prims[..., 7] = b[2]
    return prims
