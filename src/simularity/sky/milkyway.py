"""Linear star-subtracted Milky Way background map.

The default panorama is the NASA/GSFC Scientific Visualization Studio
Deep Star Maps 2020 Milky Way background: a linear half-float OpenEXR
in celestial coordinates that omits the bright Hipparcos and Tycho
stars. The file is downloaded on demand into the writable sky cache
and is never committed. Offline tests use in-memory equirectangular
maps.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from simularity.sky.exr import read_exr_rgb
from simularity.sky.frames import (
    equatorial_unit_vectors,
    icrs_to_galactic_matrix,
    radec_from_unit_vectors,
)
from simularity.sky.license import require_allowed_sky_map_license
from simularity.sky.provenance import sha256_file

USER_AGENT = "simularity-sky/1.0"

MILKYWAY_FILENAME = "milkyway_2020_4k.exr"
MILKYWAY_URL = "https://svs.gsfc.nasa.gov/vis/a000000/a004800/a004851/milkyway_2020_4k.exr"
MILKYWAY_SHA256 = "2eb802d6e68d170b410f766c7fec07f7518619f6b6708fdc81e9302d93e74fdb"
MILKYWAY_BYTES = 36436668
MILKYWAY_WIDTH = 4096
MILKYWAY_HEIGHT = 2048
MILKYWAY_LICENSE = (
    "Public Domain (NASA media; generally not subject to copyright in the United States)"
)
MILKYWAY_CREDIT = (
    "NASA/Goddard Space Flight Center Scientific Visualization Studio. "
    "Deep Star Maps 2020, Ernie Wright. Gaia DR2: ESA/Gaia/DPAC."
)
MILKYWAY_CITATION = (
    "NASA/GSFC SVS Deep Star Maps 2020, visualization 4851; "
    "Gaia DR2: Gaia Collaboration et al. 2018, A&A 616, A1"
)
# Scene-linear Rec.709 RGB to CIE 1931 XYZ (D65).
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=float,
)
# NASA EXR values are linear visualization radiance. The pinned scale
# maps the map median CIE Y onto a dark-sky luminance of ~1e-4 cd m^-2.
MILKYWAY_LUMINANCE_SCALE_CD_M2 = 7.5e-3


def default_cache_dir() -> Path:
    """Writable sky cache under the current working directory."""
    return Path.cwd() / "data" / "sky"


def milkyway_metadata() -> dict:
    """Provenance, license, frame, and radiometric metadata for the pinned map."""
    require_allowed_sky_map_license(MILKYWAY_LICENSE)
    return {
        "map": "nasa_svs_deep_star_maps_2020_milkyway",
        "filename": MILKYWAY_FILENAME,
        "url": MILKYWAY_URL,
        "sha256": MILKYWAY_SHA256,
        "bytes": MILKYWAY_BYTES,
        "width": MILKYWAY_WIDTH,
        "height": MILKYWAY_HEIGHT,
        "license": MILKYWAY_LICENSE,
        "credit": MILKYWAY_CREDIT,
        "citation": MILKYWAY_CITATION,
        "star_subtracted": True,
        "omitted_stars": "Hipparcos and Tycho bright stars",
        "colorspace": "scene-linear Rec.709 RGB",
        "frame": "ICRS",
        "projection": "plate carree",
        "ra_increases": "left",
        "center_ra_deg": 0.0,
        "dec_top_deg": 90.0,
        "icrs_to_galactic": icrs_to_galactic_matrix().tolist(),
        "radiometry": {
            "source_units": "relative linear radiance",
            "xyz_units": "cd m^-2",
            "color_space": "CIE_1931_XYZ",
            "luminance_scale_cd_m2": MILKYWAY_LUMINANCE_SCALE_CD_M2,
            "note": (
                "NASA SVS EXR pixels are scene-linear RGB, not SI. "
                "Linear Rec.709 RGB is converted to CIE 1931 XYZ and "
                "multiplied by luminance_scale_cd_m2 so Y is photopic "
                "luminance in cd m^-2."
            ),
        },
    }


def verify_milkyway_raw(path) -> bool:
    """Check a downloaded Milky Way EXR against the pinned SHA-256."""
    path = Path(path)
    return (
        path.is_file()
        and path.stat().st_size == MILKYWAY_BYTES
        and sha256_file(path) == MILKYWAY_SHA256
    )


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def fetch_milkyway_raw(cache_dir: Path | None = None, *, force: bool = False) -> Path:
    """Download the pinned Milky Way EXR and verify SHA-256."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / MILKYWAY_FILENAME
    if target.exists() and not force and verify_milkyway_raw(target):
        return target
    payload = _download(MILKYWAY_URL)
    target.write_bytes(payload)
    if not verify_milkyway_raw(target):
        target.unlink(missing_ok=True)
        raise RuntimeError(
            f"{MILKYWAY_URL}: SHA-256 mismatch (expected {MILKYWAY_SHA256})"
        )
    return target


def linear_rgb_to_xyz(rgb, *, luminance_scale_cd_m2: float = 1.0) -> np.ndarray:
    """Convert scene-linear Rec.709 RGB to CIE 1931 XYZ."""
    rgb = np.asarray(rgb, dtype=float)
    xyz = rgb @ _RGB_TO_XYZ.T
    return xyz * float(luminance_scale_cd_m2)


def _pixel_coordinates(
    ra_deg, dec_deg, width: int, height: int, *, ra_increases_left: bool
) -> tuple[np.ndarray, np.ndarray]:
    ra = np.mod(np.asarray(ra_deg, dtype=float), 360.0)
    dec = np.clip(np.asarray(dec_deg, dtype=float), -90.0, 90.0)
    if ra_increases_left:
        x = (0.5 - ra / 360.0) * width - 0.5
    else:
        x = (ra / 360.0) * width - 0.5
    y = ((90.0 - dec) / 180.0) * height - 0.5
    return x, y


def _bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x = np.mod(x, width)
    # A tiny negative x may wrap to exactly width through rounding.
    x = np.where(x >= width, 0.0, x)
    y = np.clip(y, 0.0, height - 1.0)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = (x0 + 1) % width
    y1 = np.minimum(y0 + 1, height - 1)
    wx = x - x0
    wy = y - y0
    ia = image[y0, x0]
    ib = image[y0, x1]
    ic = image[y1, x0]
    id_ = image[y1, x1]
    top = ia * (1.0 - wx)[..., None] + ib * wx[..., None]
    bot = ic * (1.0 - wx)[..., None] + id_ * wx[..., None]
    return top * (1.0 - wy)[..., None] + bot * wy[..., None]


@dataclass
class SkyMap:
    """Equirectangular linear sky map in CIE XYZ or RGB."""

    pixels: np.ndarray
    provenance: dict = field(default_factory=dict)
    color_space: str = "CIE_1931_XYZ"
    ra_increases_left: bool = True

    def __post_init__(self) -> None:
        pixels = np.asarray(self.pixels, dtype=float)
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("sky map pixels must have shape (H, W, 3)")
        if pixels.shape[0] < 2 or pixels.shape[1] < 2:
            raise ValueError("sky map must be at least 2 x 2")
        self.pixels = np.ascontiguousarray(pixels)
        license_text = self.provenance.get("license")
        if license_text is not None:
            require_allowed_sky_map_license(str(license_text))

    @property
    def height(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        return int(self.pixels.shape[1])

    def sample_xyz(self, ra_deg, dec_deg, *, backend: str | None = None, workers: int | None = None) -> np.ndarray:
        """Bilinear CIE XYZ sample at ICRS RA/Dec in degrees."""
        from simularity.sky.backend import BACKEND_CPP, default_workers, require_backend

        ra = np.asarray(ra_deg, dtype=float)
        dec = np.asarray(dec_deg, dtype=float)
        ra, dec = np.broadcast_arrays(ra, dec)
        if not np.all(np.isfinite(ra)) or not np.all(np.isfinite(dec)):
            raise ValueError("sky RA and Dec must be finite")
        backend = require_backend(backend)
        if backend == BACKEND_CPP:
            from simularity.ks.backend import native_module

            sampled = native_module().sample_sky_xyz(
                self.pixels,
                np.ascontiguousarray(ra.reshape(-1), dtype=float),
                np.ascontiguousarray(dec.reshape(-1), dtype=float),
                ra_increases_left=self.ra_increases_left,
                workers=default_workers(workers),
            )
            sampled = np.asarray(sampled, dtype=float).reshape(ra.shape + (3,))
        else:
            x, y = _pixel_coordinates(
                ra,
                dec,
                self.width,
                self.height,
                ra_increases_left=self.ra_increases_left,
            )
            sampled = _bilinear_sample(self.pixels, np.asarray(x), np.asarray(y))
        if ra.shape == ():
            sampled = np.asarray(sampled, dtype=float).reshape(3)
        if self.color_space == "CIE_1931_XYZ":
            return sampled
        if self.color_space == "linear_rgb":
            scale = float(
                self.provenance.get("radiometry", {}).get("luminance_scale_cd_m2", 1.0)
            )
            return linear_rgb_to_xyz(sampled, luminance_scale_cd_m2=scale)
        raise ValueError(f"unsupported sky map color space {self.color_space!r}")

    def sample_xyz_vectors(self, vectors, *, backend: str | None = None, workers: int | None = None) -> np.ndarray:
        """Bilinear CIE XYZ sample at ICRS unit vectors."""
        from simularity.sky.backend import BACKEND_CPP, default_workers, require_backend

        vectors = np.asarray(vectors, dtype=float)
        backend = require_backend(backend)
        if backend == BACKEND_CPP:
            from simularity.ks.backend import native_module

            leading = vectors.shape[:-1]
            sampled = native_module().sample_sky_vectors(
                self.pixels,
                np.ascontiguousarray(vectors.reshape(-1, 3), dtype=float),
                ra_increases_left=self.ra_increases_left,
                workers=default_workers(workers),
            )
            sampled = np.asarray(sampled, dtype=float).reshape(leading + (3,))
            if self.color_space == "CIE_1931_XYZ":
                return sampled if leading != () else sampled.reshape(3)
            if self.color_space == "linear_rgb":
                scale = float(
                    self.provenance.get("radiometry", {}).get("luminance_scale_cd_m2", 1.0)
                )
                return linear_rgb_to_xyz(sampled, luminance_scale_cd_m2=scale)
            raise ValueError(f"unsupported sky map color space {self.color_space!r}")
        ra, dec = radec_from_unit_vectors(vectors)
        return self.sample_xyz(ra, dec, backend=backend, workers=workers)

    def total_flux_xyz(self) -> np.ndarray:
        """Integrate the equirectangular map over the sphere."""
        height, width = self.height, self.width
        dec = 90.0 - (np.arange(height) + 0.5) * (180.0 / height)
        weight = np.cos(np.deg2rad(dec))
        pixel_omega = (2.0 * np.pi / width) * (np.pi / height)
        xyz = self.pixels
        if self.color_space != "CIE_1931_XYZ":
            scale = float(
                self.provenance.get("radiometry", {}).get("luminance_scale_cd_m2", 1.0)
            )
            xyz = linear_rgb_to_xyz(self.pixels, luminance_scale_cd_m2=scale)
        return np.sum(xyz * weight[:, None, None], axis=(0, 1)) * pixel_omega


def sky_map_from_array(
    pixels,
    *,
    provenance: dict | None = None,
    color_space: str = "CIE_1931_XYZ",
    ra_increases_left: bool = True,
) -> SkyMap:
    """Wrap an in-memory equirectangular linear map for offline use."""
    meta = dict(provenance or {})
    meta.setdefault("license", "Public Domain")
    meta.setdefault("frame", "ICRS")
    meta.setdefault("synthetic", True)
    return SkyMap(
        pixels,
        provenance=meta,
        color_space=color_space,
        ra_increases_left=ra_increases_left,
    )


def _local_exr_metadata(path, rgb, provenance: dict | None = None) -> dict:
    """Provenance for a caller-supplied EXR that is not the pinned NASA file."""
    path = Path(path)
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    meta = {
        "map": "local_exr",
        "filename": path.name,
        "source": str(path),
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
        "width": width,
        "height": height,
        "star_subtracted": False,
        "colorspace": "scene-linear Rec.709 RGB",
        "frame": "ICRS",
        "projection": "plate carree",
        "ra_increases": "left",
        "center_ra_deg": 0.0,
        "dec_top_deg": 90.0,
        "radiometry": {
            "source_units": "relative linear radiance",
            "xyz_units": "cd m^-2",
            "color_space": "CIE_1931_XYZ",
            "luminance_scale_cd_m2": MILKYWAY_LUMINANCE_SCALE_CD_M2,
            "note": (
                "Local EXR pixels are treated as scene-linear RGB. "
                "Linear Rec.709 RGB is converted to CIE 1931 XYZ and "
                "multiplied by luminance_scale_cd_m2 so Y is photopic "
                "luminance in cd m^-2."
            ),
        },
    }
    if provenance:
        meta.update(provenance)
    # Measured file identity always wins over caller-supplied claims.
    meta["filename"] = path.name
    meta["source"] = str(path)
    meta["sha256"] = sha256_file(path)
    meta["bytes"] = int(path.stat().st_size)
    meta["width"] = width
    meta["height"] = height
    if meta.get("sha256") == MILKYWAY_SHA256:
        raise RuntimeError("local EXR metadata helper received the pinned NASA checksum")
    return meta


def load_milkyway_map(
    cache_dir: Path | None = None,
    *,
    fetch: bool = False,
    force: bool = False,
    pixels=None,
    path=None,
    provenance: dict | None = None,
) -> SkyMap:
    """Load the pinned Milky Way map, a local EXR, or an in-memory array.

    Pytest never sets ``fetch=True``. Synthetic arrays stay in CIE XYZ
    unless the caller overrides ``color_space``. A local ``path`` keeps
    the pinned NASA metadata only when its SHA-256 matches the pinned
    panorama; otherwise the loaded file's checksum and dimensions are
    recorded, with optional caller-supplied provenance.
    """
    if pixels is not None:
        return sky_map_from_array(pixels, provenance=provenance)
    if path is not None:
        path = Path(path)
        rgb = read_exr_rgb(path)
        xyz = linear_rgb_to_xyz(rgb, luminance_scale_cd_m2=MILKYWAY_LUMINANCE_SCALE_CD_M2)
        if sha256_file(path) == MILKYWAY_SHA256:
            meta = milkyway_metadata()
            meta["source"] = str(path)
            if rgb.shape != (MILKYWAY_HEIGHT, MILKYWAY_WIDTH, 3):
                raise ValueError(
                    f"{path}: pinned NASA EXR decoded as {rgb.shape}, "
                    f"expected {(MILKYWAY_HEIGHT, MILKYWAY_WIDTH, 3)}"
                )
        else:
            meta = _local_exr_metadata(path, rgb, provenance)
        return SkyMap(xyz, provenance=meta, color_space="CIE_1931_XYZ")
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    target = cache_dir / MILKYWAY_FILENAME
    if force or not verify_milkyway_raw(target):
        if not fetch and not force:
            raise FileNotFoundError(
                f"{target} is missing; run scripts/fetch_milkyway.py first"
            )
        target = fetch_milkyway_raw(cache_dir, force=force or fetch)
    rgb = read_exr_rgb(target)
    if rgb.shape != (MILKYWAY_HEIGHT, MILKYWAY_WIDTH, 3):
        raise ValueError(
            f"{target}: expected {MILKYWAY_HEIGHT}x{MILKYWAY_WIDTH} RGB, got {rgb.shape}"
        )
    xyz = linear_rgb_to_xyz(rgb, luminance_scale_cd_m2=MILKYWAY_LUMINANCE_SCALE_CD_M2)
    meta = milkyway_metadata()
    meta["cache"] = str(target)
    return SkyMap(xyz, provenance=meta, color_space="CIE_1931_XYZ")


def synthetic_marker_map(
    ra_deg: float,
    dec_deg: float,
    *,
    width: int = 64,
    height: int = 32,
    background: float = 0.0,
    peak: float = 1.0,
) -> SkyMap:
    """Small equirectangular XYZ map with a compact marker at one sky position."""
    # Plate carrée with RA increasing to the left, matching the NASA map.
    ra = (0.5 - (np.arange(width) + 0.5) / width) * 360.0 % 360.0
    dec = 90.0 - (np.arange(height) + 0.5) * (180.0 / height)
    ra_grid, dec_grid = np.meshgrid(ra, dec)
    vectors = equatorial_unit_vectors(ra_grid, dec_grid)
    marker = equatorial_unit_vectors([ra_deg], [dec_deg])[0]
    sep = np.arccos(np.clip(vectors @ marker, -1.0, 1.0))
    blob = peak * np.exp(-0.5 * (sep / np.deg2rad(8.0)) ** 2)
    pixels = np.full((height, width, 3), background, dtype=float)
    pixels[..., 1] += blob
    pixels[..., 0] += 0.3 * blob
    pixels[..., 2] += 0.2 * blob
    return sky_map_from_array(pixels)
