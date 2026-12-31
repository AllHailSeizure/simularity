"""Read SKIRT's native observer products into physical, axis-aware observables."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path
import re

import numpy as np

from .skirt import load_experiment
from simularity.viewer.registry import ProjectionResult

BUNIT = "W/m2/micron/arcsec2"
SED_UNIT = "W/m2/micron"
FITS_LIMIT = 96 * 1024**2
SED_LIMIT = 1 * 1024**2
ARCSEC_PER_RAD = 180 * 3600 / math.pi


def _payload(path, size_limit):
    with Path(path).open("rb") as stream:
        data = stream.read(size_limit + 1)
    if not data or len(data) > size_limit:
        raise ValueError("empty or oversized SKIRT product")
    return data


def _real_array(value, shape, label, *, positive=False):
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"invalid {label} array")
    if positive and np.any(array <= 0):
        raise ValueError(f"{label} must be positive")
    array.flags.writeable = False
    return array


def _header_number(header, key):
    value = header.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid SKIRT FITS {key}")
    return float(value)


def _reject_axis_matrices(header):
    # Native SKIRT uses independent CDELT/CRPIX/CRVAL axes and reports the
    # spectral coordinates separately. PC/CD matrices introduce a second
    # coordinate convention, even when explicitly identity. Reject their
    # presence rather than applying or silently ignoring a WCS transform.
    # Include alternate WCS suffixes and the legacy six-digit form.
    if any(re.fullmatch(r"(?:PC|CD)(?:[0-9]+_[0-9]+[A-Z]?|[0-9]{6})", key)
           for key in header):
        raise ValueError("unsupported SKIRT FITS PC/CD axis matrix")


def _axis(header, i, n):
    if header.get(f"CUNIT{i}") != "arcsec" or str(header.get(f"CTYPE{i}", "")).strip():
        raise ValueError("expected linear projected SKIRT angular axes, not celestial WCS")
    increment = _header_number(header, f"CDELT{i}")
    center = _header_number(header, f"CRVAL{i}")
    refpix = _header_number(header, f"CRPIX{i}")
    if increment <= 0 or abs(refpix - (n + 1) / 2) > 1e-9:
        raise ValueError("unexpected SKIRT axis orientation or reference pixel")
    axis = center + (np.arange(n, dtype=float) + 1 - refpix) * increment
    return _real_array(axis, (n,), "angular pixel centers"), increment


def _sed(raw, wavelength, inclination, distance):
    try:
        text = raw.decode("ascii")
    except UnicodeError as exc:
        raise ValueError("SKIRT SED is not ASCII") from exc
    comments = [line.strip() for line in text.splitlines() if line.lstrip().startswith("#")]
    camera = re.fullmatch(
        r"# SED at inclination ([^ ]+) deg, azimuth ([^ ]+) deg, distance ([^ ]+) Mpc",
        comments[0] if comments else "",
    )
    if camera is None:
        raise ValueError("missing native SED observer metadata")
    try:
        inc, az, dist = map(float, camera.groups())
    except ValueError as exc:
        raise ValueError("invalid native SED observer metadata") from exc
    # SKIRT's human-readable SED header uses fewer digits than FITS metadata.
    if not (math.isclose(inc, inclination, rel_tol=5e-5, abs_tol=1e-8)
            and az == 0 and math.isclose(dist, distance, rel_tol=5e-5)):
        raise ValueError("SED observer differs from FITS observer")
    columns = [line for line in comments if re.match(r"#\s*column\s+\d+:", line)]
    if (len(columns) != 2 or not re.fullmatch(r"#\s*column 1: wavelength; lambda \(micron\)", columns[0])
            or not re.fullmatch(r"#\s*column 2: total flux; F_lambda \(W/m2/micron\)", columns[1])):
        raise ValueError("expected native total-only wavelength flux-density SED")
    try:
        array = np.loadtxt(io.StringIO(text), ndmin=2)
    except ValueError as exc:
        raise ValueError("malformed native SED") from exc
    array = _real_array(array, (wavelength.size, 2), "SED")
    if np.any(array[:, 1] < 0) or not np.allclose(array[:, 0], wavelength, rtol=2e-8, atol=0):
        raise ValueError("negative total flux or spectral axis differs between cube and SED")
    return array[:, 1]


@dataclass(frozen=True)
class SkirtCube:
    """Native wavelength-density cube ordered wavelength/y/x, increasing x and y.

    The output has no trusted input hash. Even geometrically compatible supplied
    draft metadata never authenticates execution of that exact draft.
    """

    surface_brightness: np.ndarray
    wavelength_micron: np.ndarray
    x_arcsec: np.ndarray
    y_arcsec: np.ndarray
    pixel_width_arcsec: float
    pixel_height_arcsec: float
    inclination_deg: float
    distance_mpc: float
    total_flux_density: np.ndarray | None
    fits_sha256: str
    sed_sha256: str | None
    compatible_input_sha256: str | None
    declared_revision: str | None
    wavelength_edges_micron: np.ndarray | None

    @property
    def pixel_area_arcsec2(self):
        return self.pixel_width_arcsec * self.pixel_height_arcsec

    @property
    def aperture_flux_density(self):
        return self.surface_brightness.sum(axis=(1, 2)) * self.pixel_area_arcsec2

    @property
    def aperture_energy_flux(self):
        """Band integrated W/m2, only when matching log-bin metadata is supplied."""
        if self.wavelength_edges_micron is None:
            raise ValueError("wavelength bin edges are unverified without an authored log-grid manifest")
        return float(np.dot(self.aperture_flux_density, np.diff(self.wavelength_edges_micron)))

    def project(self, plane, exposure=1.0):
        if type(plane) is not int or not 0 <= plane < len(self.wavelength_micron):
            raise ValueError("wavelength plane out of range")
        if type(exposure) not in (int, float) or not math.isfinite(exposure) or exposure < 0:
            raise ValueError("invalid display exposure")
        # Native FITS row zero is the lowest projected y. RGB row zero is the
        # top of the display; do not alter the preserved physical cube.
        data = self.surface_brightness[plane, ::-1, :] * exposure
        if not np.isfinite(data).all():
            raise ValueError("nonfinite display data")
        return ProjectionResult("skirt_surface_brightness", True, data, BUNIT, {
            "wavelength_micron": float(self.wavelength_micron[plane]),
            "fits_sha256": self.fits_sha256,
        })


def import_cube(path, *, sed=None, experiment=None):
    """Import actual native SKIRT FITS (and optional flux-density table).

    Accept only the documented scalar wavelength/arcsec convention written by
    the bounded adapter. Pixel-space flux is calibrated without normalization.
    """
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise RuntimeError("SKIRT FITS import requires simularity[skirt]") from exc
    raw = _payload(path, FITS_LIMIT)
    with fits.open(io.BytesIO(raw), memmap=False, do_not_scale_image_data=True) as hdus:
        if len(hdus) != 2 or not isinstance(hdus[0], fits.PrimaryHDU) or not isinstance(hdus[1], fits.TableHDU):
            raise ValueError("expected SKIRT primary image and ASCII spectral grid")
        header = hdus[0].header
        _reject_axis_matrices(header)
        if (header.get("ORIGIN") != "SKIRT simulation" or header.get("BUNIT") != BUNIT
                or header.get("NAXIS") != 3 or header.get("BITPIX") != -32
                or header.get("CUNIT3") != "micron"
                or header.get("BSCALE", 1) != 1 or header.get("BZERO", 0) != 0):
            raise ValueError("unsupported SKIRT FITS origin, dimensions or physical units")
        nz, ny, nx = (header.get(f"NAXIS{i}") for i in (3, 2, 1))
        if (any(type(n) is not int or n < 2 for n in (nx, ny, nz))
                or max(nx, ny) > 2048 or nz > 128 or nx * ny * nz > 16_000_000):
            raise ValueError("unsafe SKIRT cube dimensions")
        grid = hdus[1]
        if (grid.header.get("EXTNAME") != "Z-axis coordinate values"
                or grid.header.get("NAXIS2") != nz or list(grid.columns.names) != ["GRID_POINTS"]
                or str(grid.columns[0].unit) != "micron"):
            raise ValueError("invalid native SKIRT spectral grid")
        wave = _real_array(grid.data["GRID_POINTS"], (nz,), "wavelength grid", positive=True)
        if not np.all(np.diff(wave) > 0):
            raise ValueError("wavelength grid must be strictly increasing")
        inclination = _header_number(header, "CROTA1")
        distance = _header_number(header, "DISTLUMI")
        if (header.get("DISTUNIT") != "Mpc" or distance <= 0
                or _header_number(header, "DISTANGD") != distance
                or _header_number(header, "REDSHIFT") != 0
                or not 0 <= inclination <= 90
                or _header_number(header, "CROTA2") != 0
                or _header_number(header, "CROTA3") != 0):
            raise ValueError("unsupported native distance, redshift or observer orientation")
        x, dx = _axis(header, 1, nx)
        y, dy = _axis(header, 2, ny)
        if not math.isfinite(dx * dy) or dx * dy <= 0:
            raise ValueError("invalid projected pixel area")
        cube = _real_array(hdus[0].data, (nz, ny, nx), "surface brightness")
        if np.any(cube < 0):
            raise ValueError("negative SKIRT surface brightness")
    integrated = cube.sum(axis=(1, 2)) * dx * dy
    if not np.isfinite(integrated).all():
        raise ValueError("nonfinite aperture flux density")
    total = sed_hash = None
    if sed is not None:
        sed_raw = _payload(sed, SED_LIMIT)
        total = _sed(sed_raw, wave, inclination, distance)
        sed_hash = hashlib.sha256(sed_raw).hexdigest()
        # SKIRT's same photon peel-offs contribute to its global SED and its
        # in-frame pixels. A clipped field may legitimately contain much less.
        # Float32 FITS and ASCII-rounding tolerance, not Monte Carlo accuracy.
        if np.any(integrated > total * (1 + 5e-6)):
            raise ValueError("aperture flux exceeds native total SED")
    sha = revision = edges = None
    if experiment is not None:
        manifest = load_experiment(experiment)
        p = manifest["parameters"]
        expected_wave = np.geomspace(p["wavelength_min"], p["wavelength_max"], p["wavelength_count"])
        if (cube.shape != (p["wavelength_count"], p["pixels_y"], p["pixels_x"])
                or not np.allclose(wave, expected_wave, rtol=2e-8, atol=0)):
            raise ValueError("cube dimensions/wavelength grid differ from authored input")
        def increment(fov, n):
            return 2 * math.atan(p[fov] / p["distance"] / 1e6 / p[n] / 2) * ARCSEC_PER_RAD
        if (not math.isclose(inclination, p["inclination"], rel_tol=2e-8, abs_tol=1e-9)
                or not math.isclose(distance, p["distance"], rel_tol=2e-8)
                or not math.isclose(dx, increment("fov_x", "pixels_x"), rel_tol=2e-8)
                or not math.isclose(dy, increment("fov_y", "pixels_y"), rel_tol=2e-8)
                or abs(x[0] + x[-1]) > dx * 1e-8 or abs(y[0] + y[-1]) > dy * 1e-8):
            raise ValueError("projected axes differ from authored input")
        sha, revision = manifest["sha256"], manifest["engine_revision"]
        # Derive geometric midpoints for the explicitly declared LogWavelengthGrid
        # only; do not infer widths from arbitrary unpaired output coordinates.
        ratio = (expected_wave[-1] / expected_wave[0]) ** (0.5 / (nz - 1))
        edges = np.concatenate((expected_wave / ratio, [expected_wave[-1] * ratio]))
        edges.flags.writeable = False
    return SkirtCube(cube, wave, x, y, dx, dy, inclination, distance, total, hashlib.sha256(raw).hexdigest(),
                     sed_hash, sha, revision, edges)
