"""ipole ``sample_dump_mks.par`` / Prather et al. (2023) benchmark helper.

The published GRMHD snapshot test images thermal synchrotron emission at
230 GHz from ``sample_dump_SANE_a+0.94_MKS_0900.h5``. Camera, mass,
distance, frequency, mass unit, electron-temperature ratios and
magnetization cut follow Prather et al. (2023, ApJ 950, 35) §3.3 and the
AFD-Illinois/ipole ``sample_dump_mks.par`` configuration.

Scalar / unpolarized transfer is the matching equation for this helper:
§3.3 quotes a ~0.50 Jy anchor for totally unpolarized transport, while
Table 3 reports polarized Stokes I (~0.48 Jy for ipole-IL). ``M_unit``
is frozen at ``1.672×10²⁶ g`` and is never retuned to force equality
with those polarized table values. A strict code-to-code comparison
belongs with ``ipole -unpol`` on the same dump.

Image coordinate convention
---------------------------
The reference convention of Gold et al. (2020) / Prather et al. (2023)
§3.2.1 specifies a central geodesic with ``k_φ = 0``. Simularity instead
uses a static Boyer–Lindquist observer as a finite-radius approximation;
its central ray generally has nonzero axial angular momentum in Kerr.
This difference precludes assuming strict camera parity. ``θ_cam`` is
measured from the black-hole angular-momentum axis.
Pixels sit at cell centres on a square field of view with equal extent
West–East and North–South. Simularity stores Stokes I with array row 0
at image ``+y`` and column 0 at image ``−x``. Image ``+x`` follows the
camera ``+e_φ`` axis and image ``+y`` follows ``−e_θ``, so at
``φ_cam = 0`` the ``+y`` axis points toward the projected spin axis
(North) and ``+x`` points West. The paper spin is ``a_* = 0.9375``; the
dump filename and header round that value to ``0.94``. Geometry loaded
from a dump uses the header spin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simularity.ks.camera import pinhole_view
from simularity.ks.geometry import Geometry
from simularity.transfer.camera import (
    far_field_observer,
    render_medium_image,
)
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.grmhd import provenance
from simularity.transfer.integrator import DEFAULT_ATOL, DEFAULT_RTOL, DEFAULT_TAU_CUT
from simularity.transfer.units import (
    PARSEC_CM,
    gravitational_radius_cm_from_msun,
)

# IAU arcsecond: 1 rad = 648000/π arcsec.
_ARCSEC_PER_RAD = 648000.0 / math.pi
_UAS_PER_ARCSEC = 1.0e6

IPOLE_RCAM_M = 1.0e4
IPOLE_THETACAM_DEG = 163.0
IPOLE_PHICAM_DEG = 0.0
IPOLE_FOV_UAS = 160.0
IPOLE_FREQ_HZ = 230.0e9
IPOLE_MASS_MSUN = 6.2e9
IPOLE_DISTANCE_MPC = 16.9
IPOLE_M_UNIT_G = 1.672e26
IPOLE_R_HIGH = 3.0
IPOLE_R_LOW = 3.0
# Prather et al. (2023), Eq. 11: Θe = (2/15)(mp/me)(UU/RHO).
IPOLE_GAMMA_PROTON = 5.0 / 3.0
IPOLE_GAMMA_ELECTRON = 4.0 / 3.0
IPOLE_SIGMA_CUT = 1.0
IPOLE_SPIN = 0.9375
IPOLE_DUMP_SPIN = 0.94
IPOLE_NX = 160
IPOLE_NY = 160
IPOLE_SCALAR_FLUX_ANCHOR_JY = 0.50
IPOLE_TRANSFER = "unpolarized"
IPOLE_DX_RG = 44.17


def fov_gravitational_radii(
    fov_uas: float, mass_msun: float, distance_pc: float
) -> float:
    """Convert a sky field of view in μas into gravitational radii."""
    if fov_uas <= 0.0 or mass_msun <= 0.0 or distance_pc <= 0.0:
        raise ValueError("field of view, mass and distance must be positive")
    fov_rad = (fov_uas / _UAS_PER_ARCSEC) / _ARCSEC_PER_RAD
    r_g_cm = gravitational_radius_cm_from_msun(mass_msun)
    distance_cm = distance_pc * PARSEC_CM
    return fov_rad * distance_cm / r_g_cm


@dataclass(frozen=True)
class IpoleSampleDumpBenchmark:
    """Frozen ipole / Prather et al. (2023) GRMHD snapshot configuration."""

    rcam_m: float = IPOLE_RCAM_M
    thetacam_deg: float = IPOLE_THETACAM_DEG
    phicam_deg: float = IPOLE_PHICAM_DEG
    fov_uas: float = IPOLE_FOV_UAS
    freq_hz: float = IPOLE_FREQ_HZ
    mass_msun: float = IPOLE_MASS_MSUN
    distance_mpc: float = IPOLE_DISTANCE_MPC
    m_unit_g: float = IPOLE_M_UNIT_G
    r_high: float = IPOLE_R_HIGH
    r_low: float = IPOLE_R_LOW
    sigma_cut: float = IPOLE_SIGMA_CUT
    spin: float = IPOLE_SPIN
    dump_spin: float = IPOLE_DUMP_SPIN
    nx: int = IPOLE_NX
    ny: int = IPOLE_NY
    transfer: str = IPOLE_TRANSFER
    scalar_flux_anchor_jy: float = IPOLE_SCALAR_FLUX_ANCHOR_JY
    dump_filename: str = provenance.FILENAME
    dx_rg: float = IPOLE_DX_RG

    @property
    def distance_pc(self) -> float:
        return self.distance_mpc * 1.0e6

    @property
    def distance_cm(self) -> float:
        return self.distance_pc * PARSEC_CM

    @property
    def r_g_cm(self) -> float:
        return gravitational_radius_cm_from_msun(self.mass_msun)

    def fov_m(self) -> float:
        """Square field of view in gravitational radii."""
        return fov_gravitational_radii(self.fov_uas, self.mass_msun, self.distance_pc)

    def geometry(self, *, spin: float | None = None, mass: float = 1.0) -> Geometry:
        """Kerr geometry. ``spin`` defaults to the paper value ``0.9375``."""
        return Geometry(mass, (self.spin if spin is None else spin) * mass, 0.0)

    def plasma_kwargs(self) -> dict:
        """``GrmhdPlasma`` keywords for the frozen mass unit and temperatures."""
        return {
            "mass_msun": self.mass_msun,
            "m_unit_g": self.m_unit_g,
            "r_high": self.r_high,
            "r_low": self.r_low,
            "gamma_proton": IPOLE_GAMMA_PROTON,
            "gamma_electron": IPOLE_GAMMA_ELECTRON,
            "sigma_cut": self.sigma_cut,
        }

    def camera_observer(self, geometry: Geometry):
        """Static BL camera used by the actual finite-radius renderer."""
        return far_field_observer(
            geometry,
            self.rcam_m * geometry.M,
            self.thetacam_deg,
            phi=math.radians(self.phicam_deg),
            model="static",
        )

    def image_coordinate_convention(self) -> str:
        """Human-readable image-axis convention and camera approximation."""
        geometry = self.geometry(spin=self.dump_spin)
        central_lz = self.camera_observer(geometry).launch(pinhole_view(0., 0.)).Lz
        return (
            "The reference camera convention (Gold et al. 2020; Prather et al. "
            "2023 §3.2.1) specifies k_φ = 0 for the central geodesic. "
            "Simularity uses a static Boyer–Lindquist camera as a finite-radius "
            f"approximation: k_φ/M = {central_lz / geometry.M:.9e} for its continuous "
            "central direction (unit local photon energy, configured dump spin). "
            "The frames are not strictly identical. θ_cam is measured from "
            "the black-hole spin axis. Pixels are cell-centred on a square FOV "
            "with equal West–East and North–South extent. Simularity stores "
            "Stokes I with row 0 at image +y and column 0 at image −x; image +x "
            "follows camera +e_φ (West at φ_cam = 0) and image +y follows −e_θ "
            "(North). Scalar/unpolarized transfer matches the §3.3 ~0.50 Jy "
            "anchor and ipole -unpol; M_unit stays frozen at 1.672e26 g."
        )

    def as_dict(self) -> dict:
        """Plain mapping of the frozen benchmark values."""
        return {
            "rcam_m": self.rcam_m,
            "thetacam_deg": self.thetacam_deg,
            "phicam_deg": self.phicam_deg,
            "fov_uas": self.fov_uas,
            "fov_m": self.fov_m(),
            "freq_hz": self.freq_hz,
            "mass_msun": self.mass_msun,
            "distance_mpc": self.distance_mpc,
            "distance_pc": self.distance_pc,
            "m_unit_g": self.m_unit_g,
            "r_high": self.r_high,
            "r_low": self.r_low,
            "gamma_proton": IPOLE_GAMMA_PROTON,
            "gamma_electron": IPOLE_GAMMA_ELECTRON,
            "sigma_cut": self.sigma_cut,
            "spin": self.spin,
            "dump_spin": self.dump_spin,
            "nx": self.nx,
            "ny": self.ny,
            "transfer": self.transfer,
            "scalar_flux_anchor_jy": self.scalar_flux_anchor_jy,
            "dump_filename": self.dump_filename,
            "dx_rg": self.dx_rg,
            "image_coordinate_convention": self.image_coordinate_convention(),
        }


def sample_dump_mks_benchmark() -> IpoleSampleDumpBenchmark:
    """Return the frozen ipole ``sample_dump_mks.par`` / Prather configuration."""
    return IpoleSampleDumpBenchmark()


def render_grmhd_230ghz(
    path,
    *,
    size: int,
    benchmark: IpoleSampleDumpBenchmark | None = None,
    emission=None,
    tau_cut: float = DEFAULT_TAU_CUT,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    workers: int | None = None,
    backend: str | None = None,
):
    """Render a GRMHD 230 GHz Stokes I map.

    ``size`` is required. This renderer has no silent thumbnail default.
    Offline CI tests pass an explicit small grid. Production verification
    of the published snapshot is a separate run, not part of this helper's
    unit tests.

    ``backend`` may be ``"auto"``, ``"native"`` or ``"cpp"``. All select the
    bundled GRITE volumetric integrator; missing native support is an error.
    Custom Python electron distributions are supported as callbacks through
    the generic native medium, not as a separate reference solver.
    """
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("image size must be a positive integer")
    spec = sample_dump_mks_benchmark() if benchmark is None else benchmark
    plasma = GrmhdPlasma.from_file(path, **spec.plasma_kwargs())
    geometry = plasma.geometry
    medium = GrmhdMedium(plasma, emission=emission)
    observer = spec.camera_observer(geometry)
    from simularity.transfer.backend import resolve_grmhd_backend

    return render_medium_image(
        observer,
        medium,
        size=size,
        fov_m=spec.fov_m(),
        r_g_cm=plasma.units.r_g_cm,
        distance_cm=spec.distance_cm,
        nu_obs_hz=spec.freq_hz,
        tau_cut=tau_cut,
        rtol=rtol,
        atol=atol,
        workers=workers,
        backend=resolve_grmhd_backend(backend, medium),
    )
