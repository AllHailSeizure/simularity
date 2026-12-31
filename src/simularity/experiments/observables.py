"""Typed physical inputs and imported GRITE scalar products; no engine execution."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .grite import (
    ENGINE_VERSION,
    HEX,
    REV,
    fields,
    read_json_bytes,
    read_run_file,
    validate_parameters,
)

INTENSITY_UNIT = "erg s^-1 cm^-2 Hz^-1 sr^-1"
PIXEL_ORDER = "row-major; beta decreasing, alpha increasing"
PHOTON_DENSITY = "photon s^-1 cm^-2 keV^-1"
PHOTON_BIN = "photon s^-1 cm^-2 bin^-1"


def _numeric(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (positive and value <= 0):
        raise ValueError(f"invalid {name}")
    return float(value)


def _array(raw, shape, name):
    arr = np.asarray(raw)
    if arr.shape != shape or arr.dtype.kind not in "iuf":
        raise ValueError(f"invalid {name} shape or type")
    # bools must not pass silently in a mixed JSON array.
    if isinstance(raw, list) and any(type(x) not in (int, float) for x in raw):
        raise ValueError(f"{name} must contain real numbers")
    arr = np.array(arr, dtype=float, copy=True)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class IncidentSpectrum:
    """Observer-frame incident photon flux on explicitly defined energy bins."""

    edges_kev: np.ndarray
    values: np.ndarray
    unit: str
    producer: str
    source_sha256: str
    frame: str = "observer"
    sampling: str = "bin_integrated"

    def __post_init__(self):
        e = np.asarray(self.edges_kev)
        if e.ndim != 1 or e.size < 2:
            raise ValueError("energy edges must be one dimensional")
        e = _array(self.edges_kev, e.shape, "energy edges")
        if e[0] <= 0 or not np.all(np.diff(e) > 0):
            raise ValueError("energy edges must be positive and strictly increasing")
        v = _array(self.values, (e.size - 1,), "photon flux")
        if (self.unit, self.sampling) not in (
            (PHOTON_DENSITY, "bin_average_density"),
            (PHOTON_BIN, "bin_integrated"),
        ):
            raise ValueError("ambiguous photon quantity, unit or sampling")
        if (
            self.frame != "observer"
            or not isinstance(self.producer, str)
            or not self.producer
        ):
            raise ValueError("observer frame and producer required")
        if not isinstance(self.source_sha256, str) or not HEX.fullmatch(
            self.source_sha256
        ):
            raise ValueError("source SHA-256 required")
        object.__setattr__(self, "edges_kev", e)
        object.__setattr__(self, "values", v)

    def fold(
        self,
        arf,
        response_matrix,
        exposure,
        *,
        response_axes=("channel", "energy"),
        areascal=None,
    ):
        from simularity.xmm.response import fold_counts

        if response_axes != ("channel", "energy"):
            raise ValueError("response axes must be channel x energy")
        if not (
            np.array_equal(arf.energ_lo, self.edges_kev[:-1])
            and np.array_equal(arf.energ_hi, self.edges_kev[1:])
        ):
            raise ValueError("photon spectrum not on declared detector energy bins")
        mat = np.asarray(response_matrix)
        if (
            mat.ndim != 2
            or mat.shape[1] != self.values.size
            or not np.all(np.isfinite(mat))
            or np.any(mat < 0)
        ):
            raise ValueError("invalid channel x energy redistribution matrix")
        flux = (
            self.values * np.diff(self.edges_kev)
            if self.sampling == "bin_average_density"
            else self.values
        )
        return fold_counts(flux, arf, mat, exposure, areascal)


@dataclass(frozen=True)
class SpectralImage:
    """Unpolarized, camera-frame physical image with explicitly calibrated axis metadata."""

    intensity_nu: np.ndarray
    optical_depth: np.ndarray
    stop: tuple[str, ...]
    frequency_hz: float
    radius_m: float
    fov_m: float
    mass_geom: float
    r_g_cm: float
    distance_cm: float | None
    engine_revision: str
    engine_version: str
    command: str
    run_sha256: str
    result_sha256: str
    matched_run: bool
    native_input_json: str
    run_provenance_json: str

    def __post_init__(self):
        shape = np.asarray(self.intensity_nu).shape
        if len(shape) != 2 or shape[0] != shape[1] or not 1 <= shape[0] <= 2048:
            raise ValueError("invalid physical image shape")
        for name in ("intensity_nu", "optical_depth"):
            object.__setattr__(self, name, _array(getattr(self, name), shape, name))
        stop = tuple(self.stop)
        if len(stop) != math.prod(shape) or any(
            s not in ("capture", "escape", "tau_cut") for s in stop
        ):
            raise ValueError("invalid image ray termination")
        object.__setattr__(self, "stop", stop)
        for name in ("frequency_hz", "radius_m", "fov_m", "mass_geom", "r_g_cm"):
            _numeric(getattr(self, name), name, positive=True)
        if self.distance_cm is not None:
            _numeric(self.distance_cm, "distance_cm", positive=True)
        if self.engine_version != ENGINE_VERSION or not REV.fullmatch(
            self.engine_revision
        ):
            raise ValueError("invalid executing engine provenance")
        fields(self.command)
        for digest in (self.run_sha256, self.result_sha256):
            if not isinstance(digest, str) or not HEX.fullmatch(digest):
                raise ValueError("image requires source digests")
        if type(self.matched_run) is not bool:
            raise ValueError("image match status must be boolean")

    @property
    def shape(self):
        return self.intensity_nu.shape

    def eht_grid(self):
        """Use existing far-field small-angle calibration; never invent observer distance."""
        from simularity.transfer.camera import (
            impact_parameter_grid,
            TransferImage,
            calibrate_transfer_image,
        )
        from simularity.transfer.units import C_CM_S, G_CGS, M_SUN_G
        from simularity.instruments.eht.visibility import sky_coords_from_calibrated

        if self.distance_cm is None:
            raise ValueError("distance_cm is required for EHT calibration")
        if self.radius_m / self.mass_geom < 100:
            raise ValueError("far-field calibration requires camera radius >=100 M")
        _, _, omega, _, _ = impact_parameter_grid(
            self.shape[0], self.fov_m, self.radius_m
        )
        # Construct existing calibrated data type using exact physical metadata.
        image = TransferImage(
            self.intensity_nu,
            self.optical_depth,
            omega,
            float(np.sum(self.intensity_nu * omega)),
            float(np.sum(self.intensity_nu * omega)) / 1e-23,
            self.radius_m,
            self.fov_m,
            self.frequency_hz,
        )
        calibrated = calibrate_transfer_image(
            image,
            r_g_cm=self.r_g_cm,
            distance_cm=self.distance_cm,
            geometric_mass=self.mass_geom,
            mass_msun=self.r_g_cm * C_CM_S**2 / G_CGS / M_SUN_G,
        )
        if not np.all(np.isfinite(calibrated.jy_per_pixel)):
            raise ValueError("invalid angular flux calibration")
        return sky_coords_from_calibrated(calibrated)

    def project(self, view_id="imported_intensity", *, exposure=1.0):
        from simularity.viewer.registry import ProjectionResult

        exp = _numeric(exposure, "exposure")
        if exp < 0:
            raise ValueError("exposure must be nonnegative")
        if view_id == "imported_intensity":
            result = self.intensity_nu * exp
            units = INTENSITY_UNIT
        elif view_id == "imported_eht":
            if self.frequency_hz != 2.3e11:
                raise ValueError("nominal EHT display requires 230 GHz input")
            from simularity.instruments.eht.beam import (
                convolve_circular_gaussian,
                uas_to_radians,
                NOMINAL_BEAM_FWHM_UAS,
            )

            grid = self.eht_grid()
            result = (
                convolve_circular_gaussian(
                    self.intensity_nu,
                    fwhm_rad=uas_to_radians(NOMINAL_BEAM_FWHM_UAS),
                    pixel_rad=grid.pixel_rad,
                )
                * exp
            )
            units = INTENSITY_UNIT
        else:
            raise ValueError("unsupported imported image projection")
        if not np.all(np.isfinite(result)):
            raise ValueError("nonfinite display exposure")
        return ProjectionResult(
            view_id,
            True,
            result,
            units,
            {"frequency_hz": self.frequency_hz, "result_sha256": self.result_sha256},
        )


def _native_parameters(command, actual):
    mapping = {
        "camera-radius-m": "camera_radius_m",
        "nu-hz": "nu_obs_hz",
        "a": "a_geom",
    }
    model = actual.get("model", {})
    if not isinstance(model, dict):
        raise ValueError("invalid native model metadata")
    params = {}
    for f in fields(command):
        k = f.name
        dest = mapping.get(k, k.replace("-", "_"))
        if k == "horizon-gap" and command == "grmhd":
            spin = _numeric(actual.get("a_geom"), "spin")
            if not -1 < spin < 1:
                raise ValueError("invalid GRMHD spin")
            params[k] = _numeric(actual.get("r_stop"), "r_stop") - (
                1 + math.sqrt(1 - spin**2)
            )
        else:
            params[k] = actual.get(dest, model.get(dest))
    return validate_parameters(command, params)


def _check_native_input(command, p, actual):
    candidate = _native_parameters(command, actual)
    for f in fields(command):
        k = f.name
        if k == "horizon-gap" and command == "grmhd":
            expected = 1 + math.sqrt(1 - actual["a_geom"] ** 2) + p[k]
            if not math.isclose(actual["r_stop"], expected, rel_tol=1e-14, abs_tol=0):
                raise ValueError("result horizon gap differs from run")
        elif candidate[k] != p[k]:
            raise ValueError(f"result parameter {k} differs from run")


def import_grite_result(path, *, run_file=None, experiment=None, distance_cm=None):
    """Import a scalar result; a bare run file pairs input JSON only.

    A complete experiment additionally verifies local asset bytes and snapshot
    mass. Neither form authenticates external execution.
    """
    snapshot_mass = None
    if experiment is not None:
        if run_file is not None:
            raise ValueError("choose either experiment metadata or a native run file")
        from .grite import _load_experiment

        run_file, stored_distance, snapshot_mass = _load_experiment(experiment)
        if (
            distance_cm is not None
            and stored_distance is not None
            and distance_cm != stored_distance
        ):
            raise ValueError("explicit distance disagrees with experiment metadata")
        if distance_cm is None:
            distance_cm = stored_distance
    payload = Path(path).read_bytes()
    doc = read_json_bytes(payload)
    expected = {
        "schema_version",
        "engine",
        "engine_version",
        "engine_revision",
        "command",
        "input",
        "shape",
        "pixel_order",
        "intensity_unit",
        "intensity_nu",
        "optical_depth",
        "stop",
        "run_file",
    }
    if not isinstance(doc, dict) or set(doc) != expected:
        raise ValueError("unrecognized native result fields")
    if (
        type(doc["schema_version"]) is not int
        or doc["schema_version"] != 1
        or doc["engine"] != "GRITE"
    ):
        raise ValueError("incompatible result schema or engine")
    command = doc["command"]
    fields(command)
    rev = doc["engine_revision"]
    if (
        doc["engine_version"] != ENGINE_VERSION
        or not isinstance(rev, str)
        or not REV.fullmatch(rev)
    ):
        raise ValueError(
            "result must identify compatible engine version and exact source revision"
        )
    if doc["pixel_order"] != PIXEL_ORDER or doc["intensity_unit"] != INTENSITY_UNIT:
        raise ValueError("unsupported physical quantity or pixel convention")
    run = doc["run_file"]
    if (
        not isinstance(run, dict)
        or set(run) != {"schema_version", "sha256", "assets"}
        or type(run["schema_version"]) is not int
        or run["schema_version"] != 1
    ):
        raise ValueError("invalid native run-file provenance")
    if not isinstance(run["sha256"], str) or not HEX.fullmatch(run["sha256"]):
        raise ValueError("invalid native run digest")
    # Reuse asset contract even without original input; no path access here.
    from .grite import portable_path

    assets = run["assets"]
    if not isinstance(assets, dict) or set(assets) != (
        {"snapshot"} if command == "grmhd" else set()
    ):
        raise ValueError("missing or incompatible result assets")
    for entry in assets.values():
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError("invalid result asset")
        portable_path(entry["path"])
        if not isinstance(entry["sha256"], str) or not HEX.fullmatch(entry["sha256"]):
            raise ValueError("invalid result asset hash")
    actual = doc["input"]
    if not isinstance(actual, dict) or actual.get("observer") != "static":
        raise ValueError("unsupported camera metadata")
    params = _native_parameters(command, actual)
    r_g_cm = _numeric(actual.get("r_g_cm"), "gravitational radius", positive=True)
    if command == "grmhd":
        from simularity.transfer.units import gravitational_radius_cm_from_msun

        model_mass = _numeric(
            actual.get("model", {}).get("mass_msun"), "snapshot mass", positive=True
        )
        expected_radius = gravitational_radius_cm_from_msun(model_mass)
        # GRITE and Simularity use the same CGS constants. Permit only
        # roundoff in the decimal/native double conversion.
        if not math.isclose(r_g_cm, expected_radius, rel_tol=1e-14, abs_tol=0):
            raise ValueError("result gravitational radius differs from snapshot mass")
        if snapshot_mass is not None and model_mass != snapshot_mass:
            raise ValueError("result mass differs from verified snapshot header")
    for f in ("r_stop", "r_emit", "r_escape", "lam_max"):
        _numeric(actual.get(f), f, positive=True)
    spin = _numeric(actual.get("a_geom"), "a_geom")
    charge = _numeric(actual.get("charge_geom"), "charge_geom")
    angle = _numeric(
        actual.get("inclination_deg" if command == "gold" else "theta_deg"),
        "inclination",
    )
    _numeric(actual.get("phi_deg"), "phi")
    if abs(spin) >= 1 or charge != 0 or not 0 <= angle <= 180:
        raise ValueError("unsupported camera geometry")
    if command == "gold":
        if (
            spin != (0.0 if params["test"] == 2 else 0.9)
            or angle != 60
            or actual["nu_obs_hz"] != 2.3e11
            or actual["r_g_cm"] != 6e11
        ):
            raise ValueError("Gold fixed physical metadata differs")
    if (
        not actual["camera_radius_m"] >= actual["r_emit"] > actual["r_stop"]
        or actual["r_escape"] != actual["camera_radius_m"]
    ):
        raise ValueError("invalid emitting region or escape radius")
    if run_file is not None:
        raw, manifest = read_run_file(run_file)
        if (
            hashlib.sha256(raw).hexdigest() != run["sha256"]
            or manifest["command"] != command
            or manifest["engine_version"] != doc["engine_version"]
            or manifest["assets"] != assets
            or (
                manifest["engine_revision"] is not None
                and manifest["engine_revision"] != rev
            )
        ):
            raise ValueError("native result does not match experiment file")
        _check_native_input(command, manifest["parameters"], actual)
    shape = doc["shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(x) is not int for x in shape)
        or shape[0] != shape[1]
        or not 1 <= shape[0] <= 2048
        or actual.get("size") != shape[0]
    ):
        raise ValueError("invalid native image dimensions")
    n = shape[0]
    intensity = _array(doc["intensity_nu"], (n * n,), "intensity").reshape(n, n)
    tau = _array(doc["optical_depth"], (n * n,), "optical depth").reshape(n, n)
    stop = doc["stop"]
    if (
        not isinstance(stop, list)
        or len(stop) != n * n
        or any(s not in ("capture", "escape", "tau_cut") for s in stop)
    ):
        raise ValueError("result contains unresolved or invalid rays")
    if distance_cm is not None:
        distance_cm = _numeric(distance_cm, "distance", positive=True)
    mass = _numeric(actual.get("mass_geom"), "geometric mass", positive=True)
    if mass != 1:
        raise ValueError("unsupported nonunit geometric mass")
    return SpectralImage(
        intensity,
        tau,
        tuple(stop),
        _numeric(actual.get("nu_obs_hz"), "frequency", positive=True),
        _numeric(actual.get("camera_radius_m"), "camera radius", positive=True),
        _numeric(actual.get("fov_m"), "fov", positive=True),
        mass,
        r_g_cm,
        distance_cm,
        rev,
        doc["engine_version"],
        command,
        run["sha256"],
        hashlib.sha256(payload).hexdigest(),
        run_file is not None,
        json.dumps(actual, sort_keys=True, allow_nan=False),
        json.dumps(run, sort_keys=True, allow_nan=False),
    )
