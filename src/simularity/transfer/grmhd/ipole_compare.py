"""Run a pinned scalar ipole/GRMHD comparison outside the test suite.

Build AFD-Illinois/ipole at 7f7a482cf91125aeeeb9c431485bba680e8941d7
(MODEL=iharm, fast light), then
run this module with the verified Prather et al. (2023) sample. Use
--prepare-only to verify the snapshot and print the reference invocation
without tracing. The output directory must not already exist. For convergence,
run in fresh directories with explicit resolutions and tighter tolerances.

The reference uses the documented HDF5 output format and the pinned source's
camera centering convention, not a fitted or image-dependent registration.
The current Simularity benchmark camera is a static BL observer; ipole uses
a KS normal observer. The finite-camera differences are recorded and must be
assessed before interpreting the comparison as strict physical parity.
No threshold is chosen here: this helper measures differences, not a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import time

import numpy as np

from simularity.transfer.camera import calibrate_transfer_image
from simularity.transfer.grmhd import provenance
from simularity.transfer.grmhd.benchmark import (
    render_grmhd_230ghz, sample_dump_mks_benchmark,
)
from simularity.transfer.grmhd.hdf5 import read_dump
from simularity.transfer.integrator import DEFAULT_ATOL, DEFAULT_RTOL, DEFAULT_TAU_CUT

IPOLE_REVISION = "7f7a482cf91125aeeeb9c431485bba680e8941d7"
# Constants in the pinned ipole src/constants.h (not Simularity's constants).
_IPOLE_G = 6.6742e-8
_IPOLE_MSUN = 1.989e33
_IPOLE_C = 2.99792458e10
_IPOLE_PC = 3.085678e18
_IPOLE_UAS_PER_RAD = 2.06265e11


def _positive(value, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _require_size(size: int) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")


def verify_snapshot(path) -> dict:
    """Accept the exact pinned bytes, then independently inspect the header."""
    path = Path(path)
    if not provenance.verify_sample(path):
        raise ValueError("GRMHD snapshot does not match pinned archive size/checksum")
    dump = read_dump(path)
    grid = (dump.n1, dump.n2, dump.n3)
    if grid != provenance.GRID or dump.coords.system.lower() != "mks":
        raise ValueError("GRMHD snapshot grid or metric does not match benchmark")
    if dump.time is None or not math.isclose(
        dump.time, provenance.TIME_GM_C3, abs_tol=1e-7, rel_tol=0
    ):
        raise ValueError("GRMHD snapshot time does not match benchmark")
    spec = sample_dump_mks_benchmark()
    # The paper gives 0.9375; provenance/filename give its rounded 0.94.
    # Verify and record the actual HDF5 header instead of assuming the name.
    if not any(math.isclose(dump.coords.a, spin, abs_tol=1e-7, rel_tol=0)
               for spin in (spec.spin, spec.dump_spin)):
        raise ValueError("GRMHD snapshot spin does not match benchmark")
    return {
        "doi": provenance.DOI,
        "filename": provenance.FILENAME,
        "bytes": path.stat().st_size,
        "md5": provenance.MD5,
        "sha256": provenance.sha256_file(path),
        "grid": list(grid),
        "metric": dump.coords.system,
        "time": dump.time,
        "spin": dump.coords.a,
        "r_in": dump.r_in,
        "r_out": dump.r_out,
        "gamma": dump.gamma,
        "hslope": dump.coords.hslope,
        "startx": list(dump.startx),
        "dx": list(dump.dx),
    }


def ipole_command(executable, dump, output, *, size: int, eps: float) -> list[str]:
    """Explicit fast-light scalar benchmark parameters for the pinned source."""
    _require_size(size)
    eps = _positive(eps, "ipole eps")
    spec = sample_dump_mks_benchmark()
    settings = {
        "dump": str(Path(dump).resolve()), "outfile": str(Path(output).resolve()),
        "nx": size, "ny": size, "nx_min": size, "ny_min": size,
        "rcam": spec.rcam_m, "thetacam": spec.thetacam_deg,
        "phicam": spec.phicam_deg, "fovx_dsource": spec.fov_uas,
        "fovy_dsource": spec.fov_uas, "dsource": spec.distance_pc,
        "freqcgs": spec.freq_hz, "MBH": spec.mass_msun, "M_unit": spec.m_unit_g,
        "trat_small": spec.r_low, "trat_large": spec.r_high,
        "sigma_cut": spec.sigma_cut, "sigma_cut_high": -1, "eps": eps,
        "maxnstep": 50000,
        "emission_type": 4, "old_centering": 0, "rotcam": 0,
        # The pinned init_XK subtracts 0.01 from the horizontal pixel index.
        # Compensate only this known offset, never fit a registration.
        "xoff": 0.01, "yoff": 0, "counterjet": 0,
    }
    return [str(Path(executable).resolve()), "-unpol",
            *[f"--{key}={value}" for key, value in settings.items()]]


def _scalar(handle, name: str) -> float:
    return float(np.asarray(handle[name][()]).item())


def _check_scalar(handle, name: str, expected: float, *, rtol=1e-7, atol=0.0) -> float:
    value = _scalar(handle, name)
    if not math.isclose(value, expected, rel_tol=rtol, abs_tol=atol):
        raise ValueError(f"ipole {name}={value} does not match {expected}")
    return value


def read_ipole_reference(path, *, size: int, snapshot: dict) -> tuple[np.ndarray, dict]:
    """Read calibrated scalar Jy/pixel, with fixed row-major image orientation."""
    import h5py

    _require_size(size)
    spec = sample_dump_mks_benchmark()
    l_unit = _IPOLE_G * _IPOLE_MSUN * spec.mass_msun / _IPOLE_C**2
    distance = _IPOLE_PC * spec.distance_pc
    with h5py.File(path, "r") as handle:
        if "pol" in handle:
            raise ValueError("ipole reference must be generated with -unpol")
        version = np.asarray(handle["header/githash"][()]).item()
        if isinstance(version, bytes):
            version = version.decode("ascii").strip("\x00")
        # git describe may emit a plain abbreviated hash, or a tag followed
        # by -gHASH. Require a clean prefix of the pinned commit.
        match = re.search(r"(?:^|-g)([0-9a-f]{7,40})$", str(version))
        if match is None or not IPOLE_REVISION.startswith(match.group(1)):
            raise ValueError("ipole reference revision does not match pinned source")
        for name, expected in {
            "header/freqcgs": spec.freq_hz,
            "header/dsource": distance,
            "header/units/L_unit": l_unit,
            "header/units/M_unit": spec.m_unit_g,
            "header/t": snapshot["time"],
            "header/sigma_cut": spec.sigma_cut,
            "header/camera/rcam": spec.rcam_m,
            "header/camera/thetacam": spec.thetacam_deg,
            "header/camera/phicam": spec.phicam_deg,
            "header/camera/fovx_dsource": spec.fov_uas,
            "header/camera/fovy_dsource": spec.fov_uas,
            "header/camera/rotcam": 0.0,
            "header/camera/xoff": 0.01,
            "header/camera/yoff": 0.0,
        }.items():
            _check_scalar(handle, name, expected)
        electron_type = _scalar(handle, "header/electrons/type")
        if electron_type == 2:
            _check_scalar(handle, "header/electrons/rlow", spec.r_low)
            _check_scalar(handle, "header/electrons/rhigh", spec.r_high)
        elif electron_type == 0:
            _check_scalar(handle, "header/electrons/tp_over_te", spec.r_low)
        else:
            raise ValueError("ipole reference must use the fixed temperature ratio")
        for i, n in enumerate(snapshot["grid"], 1):
            _check_scalar(handle, f"fluid_header/n{i}", n, rtol=0.0)
        metric_name = np.asarray(handle["fluid_header/metric"][()]).item()
        if isinstance(metric_name, bytes):
            metric_name = metric_name.decode("ascii").strip("\x00")
        if str(metric_name).lower() != str(snapshot["metric"]).lower():
            raise ValueError("ipole fluid metric does not match verified dump")
        spin_key = next((key for key in (
            "fluid_header/geom/mks/a", "fluid_header/geom/MKS/a"
        ) if key in handle), None)
        if spin_key is None:
            raise ValueError("ipole reference missing fluid spin")
        _check_scalar(handle, spin_key, snapshot["spin"])

        intensity = np.asarray(handle["unpol"], dtype=float)
        if intensity.shape != (size, size):
            raise ValueError("ipole reference resolution does not match requested size")
        if not np.all(np.isfinite(intensity)) or np.any(intensity < 0):
            raise ValueError("ipole reference intensity must be finite and non-negative")
        # Flat angular-pixel calibration used by the pinned ipole implementation.
        expected_scale = (spec.fov_uas / (size * _IPOLE_UAS_PER_RAD))**2 / 1e-23
        scale = _check_scalar(handle, "header/scale", expected_scale)
        total = _positive(_scalar(handle, "Ftot_unpol"), "ipole total flux")
        if not math.isclose(float(intensity.sum()) * scale, total, rel_tol=1e-9):
            raise ValueError("ipole total flux disagrees with calibrated pixel sum")
    # Raw array first axis horizontal, second increasing upward.
    # Simularity's first axis is image row, descending from +y.
    jy = np.ascontiguousarray(intensity.T[::-1, :] * scale)
    return jy, {
        "revision": str(version), "pinned_revision": IPOLE_REVISION,
        "sha256": provenance.sha256_file(path), "flux_jy": total,
        "jy_per_cgs_intensity_pixel": scale,
        "r_g_cm": l_unit, "distance_cm": distance,
        "orientation": "transpose raw unpol and reverse rows",
    }


def compare_images(simularity_jy, ipole_jy, *, fov_uas: float) -> dict:
    """Raw flux and morphology comparison; normalized morphology kept separate."""
    fov_uas = _positive(fov_uas, "field of view")
    sim = np.asarray(simularity_jy, dtype=float)
    ref = np.asarray(ipole_jy, dtype=float)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1] or sim.shape != ref.shape:
        raise ValueError("images must have the same square shape")
    for name, array in (("Simularity", sim), ("ipole", ref)):
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError(f"{name} intensities must be finite and non-negative")
    sr = _positive(sim.sum(), "Simularity total flux")
    rr = _positive(ref.sum(), "ipole total flux")
    peak = float(np.max(ref))
    # Normalize only for the separately reported morphology diagnostic.
    a, b = sim/sr, ref/rr

    def radial_peak_diameter(image):
        size = image.shape[0]
        coord = np.arange(size) + 0.5 - size / 2
        radial = np.hypot(coord[:, None], coord[None, :]).astype(int)
        count = np.bincount(radial.ravel())
        mean = np.divide(
            np.bincount(radial.ravel(), weights=image.ravel()), count,
            out=np.zeros_like(count, dtype=float), where=count > 0,
        )
        # Restrict to complete annuli within the square.
        index = int(np.argmax(mean[:max(1, size//2)]))
        return 2.0 * (index + 0.5) * fov_uas / size

    return {
        "simularity_flux_jy": sr, "ipole_flux_jy": rr,
        "relative_flux_error": (sr-rr)/rr,
        "raw_nmse": float(np.sum((sim-ref)**2)/np.sum(ref**2)),
        "peak_relative_max_pixel_error": float(np.max(np.abs(sim-ref))/peak),
        "flux_normalized_morphology_nmse": float(np.sum((a-b)**2)/np.sum(b**2)),
        "simularity_radial_peak_diameter_proxy_uas": radial_peak_diameter(sim),
        "ipole_radial_peak_diameter_proxy_uas": radial_peak_diameter(ref),
    }


def _simularity_source_provenance(backend: str, *, include_native: bool) -> dict:
    # A package version alone does not identify an untagged branch build.
    # Fingerprint the actual imported Python source and, when used, the
    # native extension binary. Generated caches are deliberately excluded.
    import simularity

    root = Path(simularity.__file__).parent
    digest = hashlib.sha256()
    sources = sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix())
    for source in sources:
        digest.update(source.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(provenance.sha256_file(source)))
    result = {
        "version": simularity.__version__,
        "python_source_sha256": digest.hexdigest(),
        "python_source_files": len(sources),
    }
    if backend == "native" and include_native:
        from simularity.ks.backend import native_module

        result["native_extension_sha256"] = provenance.sha256_file(native_module().__file__)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--ipole", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--ipole-eps", required=True, type=float)
    parser.add_argument("--backend", choices=("native", "python"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--tau-cut", type=float, default=DEFAULT_TAU_CUT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    _require_size(args.size)
    for name in ("rtol", "atol", "tau_cut"):
        _positive(getattr(args, name), name)
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.output_dir.exists():
        parser.error("output directory must not already exist")

    snapshot = verify_snapshot(args.dump)
    spec = sample_dump_mks_benchmark()
    output_dir = args.output_dir.resolve()
    reference_path = output_dir / "ipole.h5"
    command = ipole_command(args.ipole, args.dump, reference_path,
                            size=args.size, eps=args.ipole_eps)
    report = {
        "status": "preflight_only",
        "snapshot": snapshot, "benchmark": spec.as_dict(),
        "size": args.size, "ipole_command": command,
        "ipole_pinned_revision": IPOLE_REVISION,
        "simularity_backend": args.backend, "workers": args.workers,
        "simularity_source": _simularity_source_provenance(
            args.backend, include_native=False
        ),
        "rtol": args.rtol, "atol": args.atol, "tau_cut": args.tau_cut,
        "camera_caveat": (
            "ipole uses a KS normal camera; Simularity uses a static BL "
            "camera, with small finite-radius/tetrad/azimuth/calibration "
            "differences. This report does not certify strict parity."
        ),
        "diameter_caveat": (
            "BH-centered annular mean peak is a diagnostic proxy, "
            "not the published EHT ring-fitting algorithm."
        ),
    }
    if args.prepare_only:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0

    if args.backend == "native":
        from simularity.transfer.backend import native_grmhd_available
        if not native_grmhd_available():
            parser.error("requested native GRMHD backend is unavailable")
        report["simularity_source"] = _simularity_source_provenance(
            args.backend, include_native=True
        )
    if not args.ipole.is_file():
        parser.error("ipole executable does not exist")
    report["ipole_binary_sha256"] = provenance.sha256_file(args.ipole)
    output_dir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.workers))
    t0 = time.perf_counter()
    with (output_dir / "ipole.log").open("wb") as log:
        subprocess.run(command, cwd=output_dir, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    report["ipole_wall_s"] = time.perf_counter() - t0
    if provenance.sha256_file(args.dump) != snapshot["sha256"]:
        raise ValueError("snapshot changed during ipole run")
    reference, metadata = read_ipole_reference(
        reference_path, size=args.size, snapshot=snapshot
    )
    report["ipole_reference"] = metadata

    t0 = time.perf_counter()
    image = render_grmhd_230ghz(
        args.dump, size=args.size, benchmark=spec, backend=args.backend,
        workers=args.workers, rtol=args.rtol, atol=args.atol, tau_cut=args.tau_cut,
    )
    report["simularity_wall_s"] = time.perf_counter()-t0
    if provenance.sha256_file(args.dump) != snapshot["sha256"]:
        raise ValueError("snapshot changed during Simularity run")
    calibrated = calibrate_transfer_image(
        image, r_g_cm=spec.r_g_cm, distance_cm=spec.distance_cm,
        geometric_mass=1.0, mass_msun=spec.mass_msun,
    )
    report["simularity_calibration"] = {
        "r_g_cm": spec.r_g_cm, "distance_cm": spec.distance_cm,
        "flux_jy_from_renderer": image.flux_jy,
    }
    report["comparison"] = compare_images(
        calibrated.jy_per_pixel, reference, fov_uas=spec.fov_uas
    )
    np.savez_compressed(
        output_dir / "fields.npz", specific_intensity_cgs=image.intensity_nu,
        optical_depth=image.optical_depth, simularity_jy=calibrated.jy_per_pixel,
        ipole_jy=reference,
    )
    report["status"] = "measured_not_validated"
    (output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
