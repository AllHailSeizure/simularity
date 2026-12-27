"""Command-line access to the Cartesian ray tracing engine."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from simularity.bl.geodesic.metric import check_exterior
from simularity.bl.geodesic.render_identity import package_version, source_commit
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.observer.observer import Event
from simularity.ks.backend import BACKENDS
from simularity.ks.camera import MODELS, CartesianObserver
from simularity.ks.render import render
from simularity.launcher import (
    finalize_tracked_run,
    mark_run_failed,
    mark_run_running,
    notify_commit,
)
from simularity.manifest import build_manifest, dumps_manifest

SCHEMA_VERSION = 1
DEFAULTS = {
    "spin": 0.0, "charge": 0.0,
    "r": 10.0, "theta": 90.0, "phi": 0.0, "observer": "zamo", "beta": None,
    "size": 32, "fov": 60.0, "yaw": 0.0,
    "disc": False, "disc_r_out": 20.0,
    "backend": "cpp", "rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL, "workers": 1,
}
REAL_FIELDS = tuple(key for key, value in DEFAULTS.items() if type(value) is float)


def _parser():
    parser = argparse.ArgumentParser(prog="simularity")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="trace a frame and save its physical fields")
    run.add_argument("--config", type=Path, help="load a schema-versioned JSON configuration")
    run.add_argument("--output-dir", type=Path, help="output directory (default: working directory)")
    physics = run.add_argument_group("simulation settings")
    physics.argument_default = argparse.SUPPRESS
    settings = (
        ("spin", float, "signed spin a/M", {}),
        ("charge", float, "signed charge Q/M", {}),
        ("r", float, "observer radius in M", {}),
        ("theta", float, "observer polar angle in degrees", {}),
        ("phi", float, "observer azimuth in degrees", {}),
        ("observer", str, "observer model", {"choices": MODELS}),
        ("beta", float, "boost velocity in the local ZAMO frame", {"nargs": 3, "metavar": ("BR", "BTHETA", "BPHI")}),
        ("size", int, "square frame width in pixels", {}),
        ("fov", float, "horizontal field of view in degrees", {}),
        ("yaw", float, "turn from inward toward +e_phi in degrees", {}),
        ("disc_r_out", float, "thin-disc outer radius in M", {}),
        ("backend", str, "integration backend", {"choices": BACKENDS}),
        ("rtol", float, "relative solver tolerance", {}),
        ("atol", float, "absolute solver tolerance", {}),
        ("workers", int, "native worker count", {}),
    )
    for key, value_type, help_text, options in settings:
        physics.add_argument(
            "--" + key.replace("_", "-"), type=value_type, **options,
            help=f"{help_text} (default: {DEFAULTS[key]})",
        )
    physics.add_argument(
        "--disc", action=argparse.BooleanOptionalAction, help="enable thin-disc tracing (default: off)"
    )
    sequence = commands.add_parser(
        "sequence", help="trace a Kerr-Schild sequence and save per-frame archives"
    )
    sequence.add_argument(
        "--config", type=Path, required=True, help="pure Kerr-Schild sequence JSON document"
    )
    sequence.add_argument(
        "--output-dir", type=Path, help="sequence output directory (default: working directory)"
    )
    sequence_settings = sequence.add_argument_group("render settings")
    sequence_settings.argument_default = argparse.SUPPRESS
    sequence_settings.add_argument(
        "--size", type=int, required=True, help="square frame width in pixels (required)"
    )
    sequence_defaults = {
        "fov": 60.0, "yaw": 0.0, "backend": "cpp",
        "rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL, "workers": 1,
    }
    for key, value_type, help_text, options in (
        ("fov", float, "horizontal field of view in degrees", {}),
        ("yaw", float, "turn from inward toward +e_phi in degrees", {}),
        ("backend", str, "integration backend", {"choices": BACKENDS}),
        ("rtol", float, "relative solver tolerance", {}),
        ("atol", float, "absolute solver tolerance", {}),
        ("workers", int, "native worker count", {}),
    ):
        sequence_settings.add_argument(
            "--" + key.replace("_", "-"),
            type=value_type,
            **options,
            help=f"{help_text} (default: {sequence_defaults[key]})",
        )
    assemble = commands.add_parser("assemble", help="export a completed sequence as PNG frames")
    assemble.add_argument("--sequence-dir", type=Path, required=True, help="completed sequence directory")
    assemble.add_argument("--output-dir", type=Path, default=Path.cwd() / "sequence_frames",
                          help="new PNG output directory")
    assemble.add_argument("--view", required=True, help="instrument or diagnostic view ID")
    assemble.add_argument("--nd", type=float, default=0.0, help="fixed neutral density for all frames")
    assemble.add_argument("--exposure", type=float, default=1.0, help="fixed eye exposure for all frames")
    assemble.add_argument("--video", type=Path, help="optional new .mp4 or .webm via ffmpeg")
    assemble.add_argument("--fps", type=float, default=24.0, help="video frames per second")
    view = commands.add_parser("view", help="open the desktop viewer")
    view.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="finished .npz archive or run/sequence output directory",
    )
    return parser


def _resolve(path, overrides):
    config = DEFAULTS.copy()
    if path is not None:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("config must be a JSON object")
        version = data.pop("schema_version", None)
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ValueError(f"config schema_version must be {SCHEMA_VERSION}")
        data.pop("provenance", None)
        unknown = data.keys() - DEFAULTS.keys()
        if unknown:
            raise ValueError(f"unknown config fields: {', '.join(sorted(unknown))}")
        config.update(data)
    config.update(overrides)
    return config


def _is_finite_real(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate(config):
    """Normalize the config and build its validated camera and disc."""
    for key in REAL_FIELDS:
        if not _is_finite_real(config[key]):
            raise ValueError(f"{key} must be a finite number")
        config[key] = float(config[key])
    for key in ("size", "workers"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["disc"]) is not bool:
        raise ValueError("disc must be a boolean")
    for key, choices in (("observer", MODELS), ("backend", BACKENDS)):
        if config[key] not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}")
    if abs(config["spin"]) >= 1:
        raise ValueError("spin must satisfy |a/M| < 1")
    if not 0 <= config["theta"] <= 180:
        raise ValueError("theta must be between 0 and 180 degrees")
    if not 0 < config["fov"] < 180:
        raise ValueError("fov must be strictly between 0 and 180 degrees")
    if min(config["rtol"], config["atol"]) <= 0:
        raise ValueError("rtol and atol must be positive")
    if config["disc_r_out"] <= 0:
        raise ValueError("disc_r_out must be positive")
    beta = config["beta"]
    if config["observer"] == "boost":
        if not isinstance(beta, list) or len(beta) != 3 or not all(map(_is_finite_real, beta)):
            raise ValueError("boost observer requires three finite beta components")
        if math.hypot(*beta) >= 1:
            raise ValueError("beta must be subluminal")
        config["beta"] = [float(component) for component in beta]
    elif beta is not None:
        raise ValueError("beta requires the boost observer")
    check_exterior(1.0, config["spin"], config["r"], config["charge"])
    disc = None
    if config["disc"]:
        from simularity.disc.disc import ThinDisc
        disc = ThinDisc(1.0, config["spin"], config["disc_r_out"], charge=config["charge"])

    event = Event(
        1.0, config["spin"], config["r"], math.radians(config["theta"]),
        math.radians(config["phi"]), config["charge"],
    )
    camera = CartesianObserver.from_bl(event, config["observer"], config["beta"])
    return camera, disc


def _run(config, directory):
    camera, disc = _validate(config)
    size = config["size"]
    fov = math.radians(config["fov"])
    options = {key: config[key] for key in ("backend", "rtol", "atol", "workers")}
    options["yaw"] = math.radians(config["yaw"])
    resolved = {
        "schema_version": SCHEMA_VERSION,
        **config,
        "provenance": {"package": "simularity", "version": package_version(), "commit": source_commit()},
    }
    config_json = json.dumps(resolved, indent=2, allow_nan=False) + "\n"

    directory.mkdir(parents=True, exist_ok=True)
    mark_run_running(directory)
    with TemporaryDirectory(dir=directory) as staging:
        pending = Path(staging)
        if disc is None:
            fields = render(camera, size, fov, **options)
            capabilities = ["geodesic"]
        else:
            from simularity.disc.observables import trace_disc_image
            fields = asdict(trace_disc_image(camera, disc, size, size, fov, **options))
            capabilities = ["thin_disc"]
        manifest_json = dumps_manifest(build_manifest(fields, capabilities=capabilities))
        np.savez_compressed(
            pending / "fields.npz",
            config_json=config_json,
            manifest_json=manifest_json,
            **fields,
        )
        (pending / "config.json").write_text(config_json, encoding="utf-8", newline="\n")
        (pending / "fields.npz").replace(directory / "fields.npz")
        notify_commit("after_fields")
        (pending / "config.json").replace(directory / "config.json")
        notify_commit("after_config")
    finalize_tracked_run(directory)


def _sequence(config_path, directory, overrides):
    from simularity.sequence.runner import run_sequence
    from simularity.sequence.schema import SequenceError

    if config_path is None:
        raise SequenceError("sequence --config is required")
    run_sequence(config_path, directory, render_settings=overrides)


def main(argv=None):
    parser = _parser()
    parsed = parser.parse_args(argv)
    command = parsed.command
    if command == "assemble":
        from simularity.viewer.sequence import assemble_sequence
        try:
            paths = assemble_sequence(
                parsed.sequence_dir, parsed.output_dir, view_id=parsed.view,
                nd=parsed.nd, exposure=parsed.exposure, video=parsed.video, fps=parsed.fps,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
        print(f"Exported {len(paths)} PNG frames to {paths[0].parent}")
        return 0
    if parsed.command == "view":
        try:
            from simularity.viewer.qt import run_view
            return int(run_view(parsed.path) or 0)
        except ImportError as exc:
            parser.error(str(exc))
    args = vars(parsed)
    args.pop("command")
    config_path = args.pop("config")
    directory = args.pop("output_dir")
    output = directory if directory is not None else Path.cwd()
    try:
        if command == "sequence":
            _sequence(config_path, output, args)
        else:
            _run(_resolve(config_path, args), output)
    except (ValueError, OSError, ImportError, RuntimeError, OverflowError) as exc:
        if command == "run":
            mark_run_failed(output, str(exc))
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
