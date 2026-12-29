"""Run bounded, training-only EHT research jobs outside pull-request CI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

EXPERIMENTS = (
    "riaf-south-toroidal", "riaf-north-toroidal", "riaf-south-vertical",
    "riaf-south-helical", "MAD-094", "SANE-094", "MAD-05", "SANE-05",
    "geometry", "corrected-baseline",
)


def command_plan(experiment, directory, revision, workers):
    """Return bounded argument vectors; never evaluate validation or heldout data."""
    if experiment not in EXPERIMENTS or workers < 1 or workers > 8:
        raise ValueError("unknown experiment or worker count outside 1–8")
    root = Path(directory)
    training = root / "training"
    output = root / "results"
    commands = []
    if experiment == "geometry":
        for gains, label in (("0", "fixed"), (".1", "gain")):
            commands.append(["fit_eht_geometry.py", "--directory", str(training),
                             "--output", str(output / f"geometry-{label}.json"),
                             "--fractional-systematic", ".02", "--log-gain-sigma", gains,
                             "--starts-deg", "0", "90", "180", "-90"])
        return commands
    if experiment == "corrected-baseline":
        return commands
    if experiment.startswith("riaf-"):
        _, pole, field = experiment.split("-")
        script = "fit_eht_riaf.py"
        options = ["--pole", pole, "--magnetic-geometry", field]
        design = ["--samples", "32", "--pa-count", "8"]
    else:
        family, spin = experiment.split("-")
        script = "fit_eht_grmhd.py"
        options = ["--family", family, "--spin-label", {"094": "+0.94", "05": "+0.5"}[spin],
                   "--pole", "south", "--snapshots", str(root / "snapshots")]
        design = ["--pa-count", "8"]
    common = [script, "--directory", str(training), "--cache", str(output / "cache"),
              "--model-revision", revision, "--fov-m", "24", "--rtol", "1e-8",
              "--atol", "1e-10", "--workers", str(workers), "--fractional-systematic",
              ".02", "--log-gain-sigma", ".1", "--seed", "20261229", *options]
    coarse = output / "coarse.json"
    commands.append([*common, "--stage", "coarse", "--size", "64", "--output", str(coarse),
                     *design, "--resume"])
    for gain_mode in ("unity", "gain"):
        commands.append([*common, "--stage", "refine", "--size", "128", "--previous", str(coarse),
                         "--output", str(output / f"refine-{gain_mode}.json"), "--finalists", "3",
                         "--max-evaluations", "120" if gain_mode == "unity" else "300",
                         *(["--free-gains"] if gain_mode == "gain" else [])])
    return commands


def _fetch_snapshot(snapshot, root):
    from simularity.transfer.grmhd.provenance import sha256_file
    path = root / snapshot.relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size != snapshot.size or sha256_file(path) != snapshot.sha256:
            raise ValueError(f"existing snapshot checksum mismatch: {path}")
        return
    temporary = path.with_suffix(".part")
    with urlopen(snapshot.url, timeout=600) as response, temporary.open("wb") as handle:
        remaining = snapshot.size
        while remaining:
            data = response.read(min(1024 * 1024, remaining))
            if not data:
                raise ValueError("truncated snapshot")
            handle.write(data)
            remaining -= len(data)
        if response.read(1):
            raise ValueError("snapshot exceeds pinned size")
    if sha256_file(temporary) != snapshot.sha256:
        raise ValueError("snapshot checksum mismatch")
    temporary.replace(path)


def _baseline(output, workers):
    import numpy as np
    from simularity.transfer.camera import render_riaf_230ghz
    from simularity.instruments.eht.visibility import sky_coords_from_calibrated
    from simularity.ks.backend import native_engine_provenance
    from simularity.instruments.eht.catalog import products
    cfg = dict(size=512, camera_radius=1000., fov_m=24., spin=.94, inclination_deg=163.,
               mass_msun=6.5e9, distance_cm=5.183938336905497e25, nu_obs_hz=230e9,
               tau_cut=25., rtol=1e-8, atol=1e-10, workers=workers,
               plasma_kwargs=dict(n_e0=3e5, theta_e0=25., b0=40., scale_height=.45,
                                  kappa_k=.85, kappa_ff=.25, b_geometry="toroidal"),
               backend="cpp")
    image = render_riaf_230ghz(**cfg)
    grid = sky_coords_from_calibrated(image)
    if not np.all(np.isfinite(grid.flux_jy)) or np.any(grid.flux_jy <= 0):
        raise ValueError("baseline has invalid pixels")
    np.testing.assert_allclose(grid.total_flux_jy, .38392016603740986, rtol=1e-8, atol=0)
    np.savez_compressed(output / "fields.npz", raw_jy=grid.flux_jy,
                        x_rad=grid.x_rad, y_rad=grid.y_rad,
                        intensity=image.image.intensity_nu, optical_depth=image.image.optical_depth)
    report = dict(config=cfg, data_sha256=next(p.sha256 for p in products(role="train")
                  if p.session == "101"), raw_jy=grid.total_flux_jy,
                  scale=.5 / grid.total_flux_jy, pixel_rad=grid.pixel_rad,
                  fov_rad=grid.fov_rad, engine=native_engine_provenance())
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args(argv)
    from simularity.ks.backend import native_engine_provenance
    from simularity.bl.geodesic.render_identity import code_identity
    from simularity.transfer.grmhd.ensemble_provenance import ensemble
    root = args.directory.resolve()
    output = root / "results"
    output.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    actual_revision = subprocess.check_output(["git", "-C", str(scripts.parent),
                                               "rev-parse", "HEAD"], text=True).strip()
    if actual_revision != args.model_revision:
        raise ValueError("checkout revision does not match requested model revision")
    commands = command_plan(args.experiment, root, actual_revision, args.workers)
    manifest = dict(experiment=args.experiment, revision=actual_revision,
                    native=native_engine_provenance(),
                    code_digest=code_identity(domains=("transfer", "ks", "instruments")),
                    commands=commands)
    (output / "job-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.experiment == "corrected-baseline":
        _baseline(output, args.workers)
        return 0
    with (output / "training-inventory.json").open("w", encoding="utf-8") as f:
        subprocess.run([sys.executable, str(scripts / "fetch_eht_fitting.py"),
                        "--role", "train", "--directory", str(root / "training")],
                       stdout=f, check=True)
    if args.experiment.startswith(("MAD-", "SANE-")):
        family, spin = args.experiment.split("-")
        for snap in ensemble(family, {"094": "+0.94", "05": "+0.5"}[spin]):
            _fetch_snapshot(snap, root / "snapshots")
    for command in commands:
        subprocess.run([sys.executable, str(scripts / command[0]), *command[1:]], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
