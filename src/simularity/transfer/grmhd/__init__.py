"""iharm3d / KHARMA GRMHD dump ingestion for volumetric transfer.

The reader maps native MKS/FMKS primitives onto Simularity's Cartesian
Kerr–Schild :class:`~simularity.transfer.fluid.FluidState`. The
unpolarized integrator never inspects the dump layout. Electron
emissivity stays behind a pluggable distribution protocol so a later
non-thermal model can reuse the same fluid samples.
"""

from simularity.transfer.grmhd.benchmark import (
    IpoleSampleDumpBenchmark,
    fov_gravitational_radii,
    render_grmhd_230ghz,
    sample_dump_mks_benchmark,
)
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
from simularity.transfer.grmhd.emission import (
    CallableElectronDistribution,
    ElectronDistribution,
    bind_electron_distribution,
    kappa_synchrotron_distribution,
    thermal_synchrotron_distribution,
)
from simularity.transfer.grmhd.hdf5 import GrmhdDump, read_dump
from simularity.transfer.grmhd.interp import interpolate_primitives
from simularity.transfer.grmhd.manifest import (
    grmhd_source_record,
    manifest_json,
    volumetric_synchrotron_manifest,
    volumetric_field_arrays,
)
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma, grmhd_medium
from simularity.transfer.grmhd.mad import MadJetSheathMedium, MadJetSheathPlasma, mad_jet_sheath_medium
from simularity.transfer.grmhd.pitch import (
    fluid_frame_frequency_ratio,
    fluid_pitch_angle_sine,
    grmhd_pitch_angle_sine,
    magnetic_norm_squared,
    pitch_angle_cosine,
)
from simularity.transfer.grmhd.plasma import (
    DEFAULT_R_HIGH,
    DEFAULT_R_LOW,
    DEFAULT_SIGMA_CUT,
    CodeUnits,
)
from simularity.transfer.backend import resolve_grmhd_backend
from simularity.transfer.grmhd import provenance

__all__ = [
    "COORD_FMKS",
    "COORD_MKS",
    "DEFAULT_R_HIGH",
    "DEFAULT_R_LOW",
    "DEFAULT_SIGMA_CUT",
    "CallableElectronDistribution",
    "CodeUnits",
    "CoordinateMap",
    "ElectronDistribution",
    "GrmhdDump",
    "GrmhdMedium",
    "GrmhdPlasma",
    "IpoleSampleDumpBenchmark",
    "MadJetSheathMedium",
    "MadJetSheathPlasma",
    "bind_electron_distribution",
    "cartesian_to_ks_spherical",
    "cartesian_to_native",
    "fluid_frame_frequency_ratio",
    "fluid_pitch_angle_sine",
    "fov_gravitational_radii",
    "grmhd_medium",
    "grmhd_pitch_angle_sine",
    "grmhd_source_record",
    "interpolate_primitives",
    "ks_spherical_to_cartesian",
    "ks_to_native",
    "magnetic_norm_squared",
    "manifest_json",
    "mad_jet_sheath_medium",
    "native_to_cartesian",
    "native_to_ks",
    "pitch_angle_cosine",
    "provenance",
    "read_dump",
    "render_grmhd_230ghz",
    "resolve_grmhd_backend",
    "sample_dump_mks_benchmark",
    "kappa_synchrotron_distribution",
    "thermal_synchrotron_distribution",
    "volumetric_synchrotron_manifest",
    "volumetric_field_arrays",
]
