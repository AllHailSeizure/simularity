"""iharm3d / KHARMA GRMHD dump ingestion for volumetric transfer.

The reader maps native MKS/FMKS primitives onto Simularity's Cartesian
Kerr–Schild :class:`~simularity.transfer.fluid.FluidState`. The
unpolarized integrator never inspects the dump layout.
"""

from simularity.transfer.grmhd.coords import (
    COORD_FMKS,
    COORD_MKS,
    CoordinateMap,
    cartesian_to_ks_spherical,
    cartesian_to_native,
    ks_spherical_to_cartesian,
    ks_to_native,
    native_to_cartesian,
    native_to_ks,
)
from simularity.transfer.grmhd.hdf5 import GrmhdDump, read_dump
from simularity.transfer.grmhd.interp import interpolate_primitives
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma, grmhd_medium
from simularity.transfer.grmhd.plasma import (
    DEFAULT_R_HIGH,
    DEFAULT_R_LOW,
    DEFAULT_SIGMA_CUT,
    CodeUnits,
)
from simularity.transfer.grmhd import provenance

__all__ = [
    "COORD_FMKS",
    "COORD_MKS",
    "DEFAULT_R_HIGH",
    "DEFAULT_R_LOW",
    "DEFAULT_SIGMA_CUT",
    "CodeUnits",
    "CoordinateMap",
    "GrmhdDump",
    "GrmhdMedium",
    "GrmhdPlasma",
    "cartesian_to_ks_spherical",
    "cartesian_to_native",
    "grmhd_medium",
    "interpolate_primitives",
    "ks_spherical_to_cartesian",
    "ks_to_native",
    "native_to_cartesian",
    "native_to_ks",
    "provenance",
    "read_dump",
]
