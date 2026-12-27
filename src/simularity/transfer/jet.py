"""Analytic, floor-free paraboloidal radio jet in a Kerr background.

The prescribed exterior magnetosphere follows the parabolic (nu=1) flux
function and rotating, helical field of Takahashi et al. (2018, ApJ 868, 82,
doi:10.3847/1538-4357/aae832), equations (1)-(5), (A10)-(A19), following
Broderick & Loeb (2009, ApJ 697, 1164). The flat-space force-free field and
drift are lifted into local metric-orthonormal static frames in ingoing
Cartesian Kerr-Schild coordinates. This is an approximate BZ-inspired
postprocessing model, not a global solution of the Kerr force-free
Grad-Shafranov equation or a self-consistent GRMHD jet. We mask the launching
and stagnation region instead of extrapolating that approximation to the
horizon.

The electron population is independently prescribed on a smooth hollow
sheath of magnetic surfaces, with no numerical density or pressure floors.
The kappa synchrotron evaluator supplies both emissivity and self-absorption.
All lengths in the input model are units of GM/c^2; fields are in cgs.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from simularity.bl.geodesic.render_identity import package_version, source_commit
from simularity.ks.geometry import Geometry, inverse_metric, kerr_radius, metric
from simularity.manifest import build_manifest, dumps_manifest
from simularity.transfer.backend import require_backend
from simularity.transfer.camera import (
    CalibratedTransferImage,
    calibrate_transfer_image,
    far_field_observer,
    render_medium_image,
)
from simularity.transfer.fluid import FluidState, TransferCoefficients
from simularity.transfer.integrator import DEFAULT_ATOL, DEFAULT_RTOL, DEFAULT_TAU_CUT
from simularity.transfer.synchrotron import KappaSynchrotronEmission
from simularity.transfer.units import (
    M87_INCLINATION_DEG,
    M87_MASS_MSUN,
    M87_DISTANCE_CM,
    PARSEC_CM,
    gravitational_radius_cm_from_msun,
)

RADIO_FREQUENCIES_HZ = (43e9, 86e9, 230e9)
JET_MODEL = "parabolic_bz_approximate"


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("jet parameters must be finite")


def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _project(seed: np.ndarray, observer: np.ndarray, g: np.ndarray) -> np.ndarray:
    return seed + float(seed @ g @ observer) * observer


def _normalise(spatial: np.ndarray, g: np.ndarray) -> np.ndarray:
    return spatial / math.sqrt(float(spatial @ g @ spatial))


def _static_jet_frame(
    g: np.ndarray, x: float, y: float, z: float, cylindrical_r: float, psi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local static observer, outward poloidal tangent, and azimuthal unit vector."""
    static = np.array([1.0 / math.sqrt(-float(g[0, 0])), 0.0, 0.0, 0.0])
    slope = psi / cylindrical_r  # dR/d|z| on a surface of constant psi
    poloidal_seed = np.array([
        0.0, slope * x / cylindrical_r, slope * y / cylindrical_r, math.copysign(1.0, z),
    ])
    poloidal = _normalise(_project(poloidal_seed, static, g), g)
    toroidal_seed = np.array([0.0, -y / cylindrical_r, x / cylindrical_r, 0.0])
    toroidal_seed = _project(toroidal_seed, static, g)
    toroidal_seed -= float(toroidal_seed @ g @ poloidal) * poloidal
    toroidal = _normalise(toroidal_seed, g)
    return static, poloidal, toroidal


@dataclass(frozen=True)
class ParabolicJetPlasma:
    """Axisymmetric, bipolar analytic field plus an emitting electron sheath.

    The dimensionless flux label is psi = hypot(R,z)-|z| in mass units.
    A given label has R**2 = psi**2 + 2*psi*|z|. The outer surface is
    anchored by the paraboloidal continuation of the horizon's equator
    (psi_edge=r_+/M); only an explicitly exterior portion emits.

    b0 is the poloidal static-frame field in gauss on the axis at r_ref.
    n_e0 is the peak sheath density scale in cm^-3 at r_ref, theta_e0 the
    dimensionless kappa width there. The field angular speed is a fraction
    of the signed horizon angular velocity. An optional outward parallel
    boost in the drift frame provides a prescribed injection speed: the
    force-free approximation does not fix motion parallel to B.
    """

    geometry: Geometry
    r_max: float = 300.0
    z_min: float = 6.0
    r_ref: float = 10.0
    n_e0: float = 1.0e3
    n_index: float = 1.5
    theta_e0: float = 20.0
    theta_index: float = 0.5
    b0: float = 30.0
    field_rotation_fraction: float = 0.5
    parallel_beta: float = 0.4
    sheath_inner_flux: float = 0.45

    def __post_init__(self) -> None:
        if self.geometry.flat or self.geometry.charge != 0.0:
            raise ValueError("parabolic jet requires an uncharged Kerr spacetime")
        if self.geometry.extremal():
            raise ValueError("parabolic jet requires |a/M| < 1")
        _finite(
            self.r_max, self.z_min, self.r_ref, self.n_e0, self.n_index,
            self.theta_e0, self.theta_index, self.b0, self.field_rotation_fraction,
            self.parallel_beta, self.sheath_inner_flux,
        )
        if not 2.0 < self.z_min < self.r_max:
            raise ValueError("jet exterior requires 2 < z_min < r_max in mass units")
        if self.r_ref <= 0.0 or min(self.n_e0, self.b0) < 0.0 or self.theta_e0 <= 0.0:
            raise ValueError("jet reference length and temperature must be positive; density and B non-negative")
        if min(self.n_index, self.theta_index) < 0.0:
            raise ValueError("jet density and temperature power indices must be non-negative")
        if not 0.0 < self.field_rotation_fraction < 1.0:
            raise ValueError("field rotation fraction must be strictly between zero and one")
        if not 0.0 <= self.parallel_beta < 1.0:
            raise ValueError("parallel injection beta must be in [0,1)")
        if not 0.0 < self.sheath_inner_flux < 1.0:
            raise ValueError("inner sheath flux fraction must be strictly between zero and one")

    @property
    def psi_edge(self) -> float:
        return self.geometry.outer_horizon() / self.geometry.M

    @property
    def omega_f_m(self) -> float:
        """Signed field-line angular velocity in inverse mass units, times M."""
        return self.field_rotation_fraction * self.geometry.a / (2.0 * self.geometry.outer_horizon())

    def jet_radius(self, z_m: float) -> float:
        """Cylindrical extent of the outer flux surface at signed height z/M."""
        _finite(z_m)
        return math.sqrt(self.psi_edge**2 + 2.0 * self.psi_edge * abs(z_m))

    def flux_label(self, cylindrical_r_m: float, z_m: float) -> float:
        """Evaluate the parabolic label without subtracting nearly equal radii."""
        _finite(cylindrical_r_m, z_m)
        if cylindrical_r_m < 0.0:
            raise ValueError("cylindrical radius must be non-negative")
        denom = math.hypot(cylindrical_r_m, z_m) + abs(z_m)
        return cylindrical_r_m**2 / denom if denom else 0.0

    def electron_density(self, x: float, y: float, z: float) -> float:
        """Prescribed, compact smooth sheath density, including exact vacuum."""
        _finite(x, y, z)
        mass = self.geometry.M
        rho_m = math.hypot(x, y) / mass
        height_m = abs(z) / mass
        if height_m <= self.z_min or rho_m == 0.0 or self.n_e0 == 0.0:
            return 0.0
        radius_m = kerr_radius(x, y, z, self.geometry.a) / mass
        if radius_m >= self.r_max:
            return 0.0
        flux_fraction = self.flux_label(rho_m, height_m) / self.psi_edge
        if not self.sheath_inner_flux < flux_fraction < 1.0:
            return 0.0
        t = (flux_fraction - self.sheath_inner_flux) / (1.0 - self.sheath_inner_flux)
        shell = math.sin(math.pi * t)**2
        inner_taper = _smoothstep((height_m - self.z_min) / min(0.2 * self.z_min, 0.2 * (self.r_max - self.z_min)))
        outer_taper = _smoothstep((self.r_max - radius_m) / min(0.1 * self.r_max, 0.2 * (self.r_max - self.z_min)))
        radius_flat_m = math.hypot(rho_m, height_m)
        return self.n_e0 * (radius_flat_m / self.r_ref)**(-self.n_index) * shell * inner_taper * outer_taper

    def _vacuum(self, x: float, y: float, z: float) -> FluidState:
        # Non-emitting samples use the spacelike-slice normal, which remains
        # timelike inside the ergosphere; no artificial density is inserted.
        g_inv = inverse_metric(self.geometry, x, y, z)
        lapse = 1.0 / math.sqrt(-float(g_inv[0, 0]))
        return FluidState(x, y, z, -lapse * g_inv[:, 0])

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        n_e = self.electron_density(x, y, z)
        if n_e == 0.0:
            return self._vacuum(x, y, z)
        mass = self.geometry.M
        cylindrical_r = math.hypot(x, y)
        rho_m = cylindrical_r / mass
        height_m = abs(z) / mass
        radius_flat_m = math.hypot(rho_m, height_m)
        psi = self.flux_label(rho_m, height_m)
        g = metric(self.geometry, x, y, z)
        static, poloidal, toroidal = _static_jet_frame(
            g, x, y, z, cylindrical_r, psi * mass
        )

        # The flat-space prescription for nu=1 uses g_theta^2=(1+|z|/r)/2,
        # Bp = B_scale*g_theta and Bphi = -B_scale*q, q=R*Omega_F.
        # E = -q e_phi x Bp; use its cross-field drift and a field-parallel
        # boost. The positive invariant B^2-E^2 keeps the flow subluminal.
        q = rho_m * self.omega_f_m
        gtheta = math.sqrt(0.5 * (1.0 + height_m / radius_flat_m))
        one_minus_g2 = psi / (2.0 * radius_flat_m)
        denom = math.hypot(gtheta, q)
        unit_bp = gtheta / denom
        unit_bphi = -q / denom
        drift_p = -q * unit_bphi * unit_bp
        drift_phi = q * unit_bp**2
        drift_inv_gamma = math.sqrt(gtheta**2 + q*q * one_minus_g2) / denom
        parallel = self.parallel_beta * drift_inv_gamma
        v_p = drift_p + parallel * unit_bp
        v_phi = drift_phi + parallel * unit_bphi
        gamma = 1.0 / (drift_inv_gamma * math.sqrt(1.0 - self.parallel_beta**2))
        u = gamma * (static + v_p * poloidal + v_phi * toroidal)
        field_scale = 2.0 * self.b0 * self.r_ref / (radius_flat_m + height_m)
        B = math.copysign(1.0, z) * field_scale * (gtheta * poloidal - q * toroidal)
        # Rest-frame magnetic four-vector from the measured static-frame B.
        b = (B + float(u @ g @ B) * u) / gamma
        theta_e = self.theta_e0 * (radius_flat_m / self.r_ref)**(-self.theta_index)
        return FluidState(x, y, z, u, n_e=n_e, theta_e=theta_e, b_up=b)


@dataclass(frozen=True)
class ParabolicJetMedium:
    """Kappa-synchrotron adapter for the analytic jet's fluid samples."""

    plasma: ParabolicJetPlasma
    kappa: float = 3.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.kappa) or self.kappa <= 3.0:
            raise ValueError("non-thermal jet kappa must be finite and greater than 3")
        object.__setattr__(self, "_emission", KappaSynchrotronEmission(self.plasma.geometry, self.kappa))

    @property
    def r_max(self) -> float:
        return self.plasma.r_max

    def fluid_state(self, x: float, y: float, z: float) -> FluidState:
        return self.plasma.fluid_state(x, y, z)

    def coefficients(self, fluid: FluidState, k_cov: np.ndarray, nu_hz: float) -> TransferCoefficients:
        return self._emission.coefficients(fluid, k_cov, nu_hz)


@dataclass(frozen=True)
class JetRenderConfig:
    """Wide-field radio transfer setup with required resolution and frequency."""

    size: int
    freq_hz: float
    plasma: ParabolicJetPlasma
    kappa: float = 3.5
    fov_m: float = 200.0
    camera_radius: float = 2000.0
    inclination_deg: float = M87_INCLINATION_DEG
    mass_msun: float = M87_MASS_MSUN
    distance_pc: float = M87_DISTANCE_CM / PARSEC_CM
    tau_cut: float = DEFAULT_TAU_CUT
    rtol: float = DEFAULT_RTOL
    atol: float = DEFAULT_ATOL
    n_sub: int = 4
    workers: int = 1
    backend: str | None = None

    def __post_init__(self) -> None:
        for value, name in ((self.size, "size"), (self.n_sub, "n_sub"), (self.workers, "workers")):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        _finite(self.freq_hz, self.fov_m, self.camera_radius, self.inclination_deg,
                self.mass_msun, self.distance_pc, self.tau_cut, self.rtol, self.atol, self.kappa)
        if min(self.freq_hz, self.fov_m, self.mass_msun, self.distance_pc, self.tau_cut,
               self.rtol, self.atol) <= 0.0:
            raise ValueError("radio frequency, FOV, physical scale and tolerances must be positive")
        if self.kappa <= 3.0:
            raise ValueError("non-thermal jet kappa must be greater than 3")
        if self.camera_radius < 100.0 or self.camera_radius <= self.plasma.r_max:
            raise ValueError("jet camera must be in the far field outside the emitting volume")
        if not 0.0 < self.inclination_deg < 180.0:
            raise ValueError("jet inclination must be strictly between 0 and 180 degrees")
        object.__setattr__(self, "backend", require_backend(self.backend))

    def config_record(self) -> dict:
        geometry = self.plasma.geometry
        plasma_values = asdict(self.plasma)
        plasma_values.pop("geometry")
        return {
            "schema_version": 1,
            "scene": JET_MODEL,
            "spin": geometry.a / geometry.M,
            "charge": 0.0,
            "r": self.camera_radius,
            "theta": self.inclination_deg,
            "phi": 0.0,
            "observer": "static",
            "size": self.size,
            # The general viewer uses the camera's angular FOV in degrees.
            "fov": math.degrees(2.0 * math.atan(self.fov_m / (2.0 * self.camera_radius))),
            "backend": self.backend,
            "workers": self.workers,
            "rtol": self.rtol,
            "atol": self.atol,
            "provenance": {"package": "simularity", "version": package_version(), "commit": source_commit()},
            "jet": {
                **plasma_values,
                "kappa": self.kappa,
                "fov_m": self.fov_m,
                "n_sub": self.n_sub,
                "tau_cut": self.tau_cut,
                "freq_hz": self.freq_hz,
                "mass_msun": self.mass_msun,
                "distance_pc": self.distance_pc,
                "geometric_mass": geometry.M,
            },
        }


def render_parabolic_jet(config: JetRenderConfig) -> CalibratedTransferImage:
    """Render an actual frequency-dependent, self-absorbing relativistic jet."""
    geometry = config.plasma.geometry
    medium = ParabolicJetMedium(config.plasma, config.kappa)
    observer = far_field_observer(
        geometry, config.camera_radius * geometry.M, config.inclination_deg, model="static",
    )
    r_g_cm = gravitational_radius_cm_from_msun(config.mass_msun)
    distance_cm = config.distance_pc * PARSEC_CM
    image = render_medium_image(
        observer,
        medium,
        size=config.size,
        fov_m=config.fov_m * geometry.M,
        r_g_cm=r_g_cm,
        distance_cm=distance_cm,
        nu_obs_hz=config.freq_hz,
        tau_cut=config.tau_cut,
        rtol=config.rtol,
        atol=config.atol,
        n_sub=config.n_sub,
        workers=config.workers,
        backend=config.backend,
    )
    return calibrate_transfer_image(
        image, r_g_cm=r_g_cm, distance_cm=distance_cm,
        geometric_mass=geometry.M, mass_msun=config.mass_msun,
    )


def save_jet_archive(config: JetRenderConfig, output: str | Path) -> CalibratedTransferImage:
    """Render then atomically write one self-contained NPZ with physical scales.

    Only actual volumetric fields are declared; there is no separate ray map
    or artificial geodesic capability. Repeated frequencies should use
    separate output paths.
    """
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("jet output path must end in .npz")
    if output.exists():
        raise FileExistsError(f"jet archive already exists: {output}")
    if any((output.parent / name).exists() for name in ("config.json", "run_status.json")):
        raise ValueError("standalone jet archives need a directory without a separate run sidecar")
    result = render_parabolic_jet(config)
    fields = {
        "specific_intensity_cgs": result.image.intensity_nu,
        "optical_depth": result.image.optical_depth,
    }
    if any(
        field.shape != (config.size, config.size)
        or not np.all(np.isfinite(field)) or np.any(field < 0.0)
        for field in fields.values()
    ):
        raise ValueError("jet render returned invalid intensity or optical-depth fields")
    manifest = build_manifest(
        fields,
        capabilities=["volumetric_synchrotron"],
        physical_scale={
            "M_solar": config.mass_msun,
            "distance_pc": config.distance_pc,
            "freq_hz": config.freq_hz,
        },
    )
    config_json = json.dumps(config.config_record(), indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        pending = Path(staging) / "fields.npz"
        np.savez_compressed(
            pending, **fields, manifest_json=dumps_manifest(manifest), config_json=config_json,
        )
        # Publish only once: the staging directory is on the same filesystem,
        # and creating the final hard link fails if another writer won the race.
        os.link(pending, output)
    return result
