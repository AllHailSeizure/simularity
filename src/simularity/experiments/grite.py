"""Minimal declarative authoring for the independently executable GRITE v1 contract.

This module never loads or invokes an engine. The adapter deliberately supports
only native scalar image commands; native validation remains authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any

ENGINE_VERSION = "0.1.0"
# Independently reviewed standalone run-file command, not the bundled solver.
SUPPORTED_RUNFILE_REVISION = "0f7491c77728a85e8c15fe89577a50feff47e806"
HEX = re.compile(r"[0-9a-f]{64}\Z")
REV = re.compile(r"[0-9a-f]{40}\Z")
INT_LIMIT = 2**31 - 1
ASSET_LIMIT = 2**31
RUN_FILE_LIMIT = 65_536


@dataclass(frozen=True)
class Field:
    name: str
    default: int | float | str | None
    unit: str = "dimensionless"
    minimum: float | None = None
    maximum: float | None = None
    strictly_positive: bool = False
    integer: bool = False
    choices: tuple[str, ...] = ()

    def check(self, value: Any):
        if self.choices:
            if not isinstance(value, str) or value not in self.choices:
                raise ValueError(f"{self.name}: choose {', '.join(self.choices)}")
            return value
        if type(value) not in (int, float) or (self.integer and type(value) is not int):
            raise ValueError(
                f"{self.name}: expected {'integer' if self.integer else 'number'}"
            )
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{self.name}: value must be finite")
        if self.integer and abs(value) > INT_LIMIT:
            raise ValueError(f"{self.name}: integer outside native range")
        if (
            (self.strictly_positive and value <= 0)
            or (self.minimum is not None and value < self.minimum)
            or (self.maximum is not None and value > self.maximum)
        ):
            raise ValueError(f"{self.name}: value outside supported range")
        return value


def F(name, default, unit="dimensionless", **kw):
    return Field(name, default, unit, **kw)


BASE = (
    F("size", None, "pixels per side", integer=True, minimum=1, maximum=2048),
    F("camera-radius-m", 1000.0, "M", strictly_positive=True),
    F("fov-m", 30.0, "M", strictly_positive=True),
    F("workers", 1, "threads", integer=True, minimum=1, maximum=256),
    F("tau-cut", 25.0, strictly_positive=True),
    F("rtol", 1e-8, strictly_positive=True),
    F("atol", 1e-10, strictly_positive=True),
    F("n-sub", 1, integer=True, minimum=1),
)
IMAGE = BASE + (
    F("theta-deg", 90.0, "deg", minimum=0, maximum=180),
    F("phi-deg", 0.0, "deg"),
    F("nu-hz", None, "Hz", strictly_positive=True),
    F("lam-max", 20000.0, "M scale", strictly_positive=True),
    F("horizon-gap", 1e-4, "M", strictly_positive=True),
)
FIELDS = {
    "gold": (F("test", 1, integer=True, minimum=1, maximum=5),) + BASE,
    "riaf": IMAGE
    + (
        F("a", 0.0, minimum=-1, maximum=1),
        F("r-g-cm", None, "cm", strictly_positive=True),
        F("r-max", 40.0, "M", strictly_positive=True),
        F("r-ref", 1.0, "M", strictly_positive=True),
        F("n-e0", 1e5, "cm^-3", minimum=0),
        F("n-index", 1.5),
        F("theta-e0", 20.0, minimum=0),
        F("theta-index", 0.84),
        F("scale-height", 0.5, strictly_positive=True),
        F("kappa-k", 0.7),
        F("kappa-ff", 0.3),
        F("b-geometry", "toroidal", choices=("toroidal", "helical", "vertical")),
        F("b-norm", "direct", choices=("direct", "beta")),
        F("b0", 30.0, "gauss", minimum=0),
        F("b-index", 1.0),
        F("plasma-beta", 1.0),
        F("ion-temperature-ratio", 3.0, minimum=0),
        F("helical-pitch", 0.5),
    ),
    "grmhd": IMAGE
    + (
        F("r-high", 10.0, strictly_positive=True),
        F("r-low", 1.0, strictly_positive=True),
        F("sigma-cut", 1.0, strictly_positive=True),
        F("gamma-electron", 4 / 3, minimum=1),
        F("gamma-proton", 5 / 3, minimum=1),
    ),
}


def fields(command):
    try:
        return FIELDS[command]
    except (KeyError, TypeError) as exc:
        raise ValueError("unsupported GRITE scalar image command") from exc


def defaults(command):
    return {f.name: f.default for f in fields(command)}


def validate_parameters(command: str, params: dict) -> dict:
    schema = fields(command)
    if not isinstance(params, dict) or set(params) != {f.name for f in schema}:
        raise ValueError(
            "parameters must specify every supported field and no unknown fields"
        )
    p = {f.name: f.check(params[f.name]) for f in schema}
    if command == "gold":
        if p["camera-radius-m"] < 100:
            raise ValueError("Gold camera radius must be at least 100 M")
    else:
        if p["lam-max"] < 4 * p["camera-radius-m"]:
            raise ValueError("lam-max must be at least four times camera-radius-m")
        if command == "grmhd" and (p["gamma-electron"] <= 1 or p["gamma-proton"] <= 1):
            raise ValueError("species gamma must exceed one")
    if command == "riaf":
        if not -1 < p["a"] < 1:
            raise ValueError("RIAF spin must be strictly between -1 and 1")
        if (
            not p["camera-radius-m"]
            > p["r-max"]
            > 1 + math.sqrt(1 - p["a"] ** 2) + p["horizon-gap"]
        ):
            raise ValueError(
                "camera must be outside emitting region with valid horizon gap"
            )
        if p["b-norm"] == "beta" and p["plasma-beta"] <= 0:
            raise ValueError("plasma beta must be positive for beta normalisation")
    return p


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("missing or unknown object fields")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def read_json_bytes(payload: bytes):
    def reject(value):
        raise ValueError(f"nonfinite JSON constant: {value}")

    return json.loads(
        payload.decode("utf-8"), object_pairs_hook=_unique, parse_constant=reject
    )


def json_bytes(doc):
    return (
        json.dumps(doc, allow_nan=False, sort_keys=True, indent=2, ensure_ascii=True)
        + "\n"
    ).encode("ascii")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def portable_path(value):
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise ValueError("asset path must be relative")
    for part in value.split("/"):
        if (
            not re.fullmatch(r"[A-Za-z0-9_. -]+", part)
            or part in (".", "..")
            or part[-1] in " ."
            or part[0] == " "
            or re.fullmatch(
                r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", part.split(".")[0], re.I
            )
        ):
            raise ValueError("unsafe or nonportable asset path")
    return value


def _bundle_asset(base, relative):
    root = Path(base).resolve(strict=True)
    path = root
    for part in portable_path(relative).split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError("portable bundle may not contain symlinks")
    if not path.is_file() or not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("missing or escaping portable asset")
    if path.stat().st_size > ASSET_LIMIT:
        raise ValueError("portable asset exceeds 2 GiB")
    return path


def read_run_file(path):
    raw = Path(path).read_bytes()
    if len(raw) > RUN_FILE_LIMIT or not raw.isascii():
        raise ValueError("native run file must be ASCII JSON <=65,536 bytes")
    return raw, validate_run_file(read_json_bytes(raw))


def validate_run_file(doc: dict, base: Path | None = None) -> dict:
    _keys(
        doc,
        (
            "schema_version",
            "engine",
            "engine_version",
            "engine_revision",
            "command",
            "parameters",
            "assets",
        ),
    )
    if type(doc["schema_version"]) is not int or doc["schema_version"] != 1:
        raise ValueError("unsupported run-file schema")
    if doc["engine"] != "GRITE" or doc["engine_version"] != ENGINE_VERSION:
        raise ValueError("incompatible engine version")
    rev = doc["engine_revision"]
    if rev is not None and (not isinstance(rev, str) or not REV.fullmatch(rev)):
        raise ValueError("engine revision must be null or a full lowercase Git SHA")
    command = doc["command"]
    validate_parameters(command, doc["parameters"])
    assets = doc["assets"]
    _keys(assets, ("snapshot",) if command == "grmhd" else ())
    for info in assets.values():
        _keys(info, ("path", "sha256"))
        rel = portable_path(info["path"])
        if not isinstance(info["sha256"], str) or not HEX.fullmatch(info["sha256"]):
            raise ValueError("asset hash must be lowercase SHA-256")
        if base is not None:
            asset = _bundle_asset(base, rel)
            if digest(asset) != info["sha256"]:
                raise ValueError("asset hash differs")
    return doc


def make_run_file(
    command, params, *, revision=SUPPORTED_RUNFILE_REVISION, snapshot_hash=None
):
    assets = (
        {"snapshot": {"path": "assets/snapshot.txt", "sha256": snapshot_hash}}
        if command == "grmhd"
        else {}
    )
    return validate_run_file(
        {
            "schema_version": 1,
            "engine": "GRITE",
            "engine_version": ENGINE_VERSION,
            "engine_revision": revision,
            "command": command,
            "parameters": validate_parameters(command, params),
            "assets": assets,
        }
    )


def make_draft(command, params, *, revision=None, snapshot=None, distance_cm=None):
    # Drafts may be incomplete; export is the strict validation boundary.
    fields(command)
    return {
        "schema_version": 1,
        "adapter": "GRITE",
        "command": command,
        "parameters": dict(params),
        "engine_revision": revision,
        "snapshot": str(snapshot) if snapshot else None,
        "distance_cm": distance_cm,
    }


def read_draft(path):
    d = read_json_bytes(Path(path).read_bytes())
    _keys(
        d,
        (
            "schema_version",
            "adapter",
            "command",
            "parameters",
            "engine_revision",
            "snapshot",
            "distance_cm",
        ),
    )
    if (
        d["schema_version"] != 1
        or type(d["schema_version"]) is not int
        or d["adapter"] != "GRITE"
    ):
        raise ValueError("unsupported experiment draft")
    expected = {f.name for f in fields(d["command"])}
    if not isinstance(d["parameters"], dict) or set(d["parameters"]) != expected:
        raise ValueError("invalid draft parameters")
    if d["engine_revision"] is not None and not isinstance(d["engine_revision"], str):
        raise ValueError("draft revision must be text")
    if d["snapshot"] is not None and not isinstance(d["snapshot"], str):
        raise ValueError("snapshot path must be text")
    return d


def export_experiment(
    command,
    params,
    directory,
    *,
    revision=SUPPORTED_RUNFILE_REVISION,
    snapshot=None,
    distance_cm=None,
):
    p = validate_parameters(command, params)
    if distance_cm is not None:
        F("distance", None, "cm", strictly_positive=True).check(distance_cm)
    if command == "grmhd":
        if snapshot is None:
            raise ValueError("GRMHD requires a portable GRITE snapshot asset")
        source = Path(snapshot)
        if not source.is_file():
            raise ValueError("snapshot asset is missing")
        if source.stat().st_size > ASSET_LIMIT:
            raise ValueError("snapshot asset exceeds native 2 GiB limit")
        with source.open("rb") as stream:
            header = stream.read(4096).split()
        if (
            len(header) < 22
            or header[0] != b"GRITE-SNAPSHOT-1"
            or header[1] not in (b"mks", b"fmks")
        ):
            raise ValueError("missing native GRITE snapshot header")
        try:
            dimension = tuple(int(v) for v in header[10:13])
            header_spin = float(header[2])
            r_in, r_out, gamma = (float(v) for v in header[19:22])
        except ValueError as exc:
            raise ValueError("malformed native snapshot header") from exc
        if (
            any(v < 1 for v in dimension)
            or math.prod(dimension) * 8 > 50000000
            or not math.isfinite(header_spin)
            or abs(header_spin) >= 1
            or not all(math.isfinite(v) for v in (r_in, r_out, gamma))
            or gamma <= 1
            or not 0 < r_in < r_out < p["camera-radius-m"]
            or 1 + math.sqrt(1 - header_spin**2) + p["horizon-gap"] >= r_out
        ):
            raise ValueError(
                "invalid snapshot dimensions, emitting radius or camera geometry"
            )
        source_hash = digest(source)
    else:
        if snapshot is not None:
            raise ValueError("analytic model takes no snapshot")
        source_hash = None
    doc = make_run_file(command, p, revision=revision, snapshot_hash=source_hash)
    root = Path(directory)
    if root.exists():
        raise ValueError("export directory must not exist")
    root.mkdir(parents=True, exist_ok=False)
    if source_hash:
        target = root / "assets/snapshot.txt"
        target.parent.mkdir()
        shutil.copyfile(source, target)
        if digest(target) != source_hash:
            raise ValueError("snapshot changed during copy")
    validate_run_file(doc, root)
    run_path = root / "run.json"
    payload = json_bytes(doc)
    if len(payload) > RUN_FILE_LIMIT:
        raise ValueError("native run file exceeds 65,536 bytes")
    run_path.write_bytes(payload)
    # Independent observatory metadata; not passed to the native solver.
    (root / "experiment.json").write_bytes(
        json_bytes(
            {
                "schema_version": 1,
                "engine": "GRITE",
                "run_path": "run.json",
                "run_sha256": hashlib.sha256(payload).hexdigest(),
                "distance_cm": distance_cm,
            }
        )
    )
    return run_path


def _verified_snapshot_mass(path, expected_hash):
    """Read the header mass and verify the digest from the same byte stream."""
    tokens = []
    pending = b""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        # The mass is the ninth whitespace-separated token. Keep only that
        # prefix, not the potentially multi-gigabyte grid.
        while len(tokens) < 9:
            block = stream.read(4096)
            if not block:
                break
            hasher.update(block)
            data = pending + block
            parts = data.split()
            pending = parts.pop() if parts and not data[-1:].isspace() else b""
            if len(pending) > 4096:
                raise ValueError("oversized native snapshot header token")
            tokens.extend(parts[: 9 - len(tokens)])
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    if hasher.hexdigest() != expected_hash:
        raise ValueError("asset hash differs")
    if len(tokens) != 9 or tokens[0] != b"GRITE-SNAPSHOT-1":
        raise ValueError("invalid native snapshot header")
    try:
        mass = float(tokens[8])
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid native snapshot mass") from exc
    return F("snapshot mass", None, "solar masses", strictly_positive=True).check(mass)


def _load_experiment(path):
    """Return the verified bundle's native run, distance and optional snapshot mass."""
    metadata_path = Path(path)
    doc = read_json_bytes(metadata_path.read_bytes())
    _keys(doc, ("schema_version", "engine", "run_path", "run_sha256", "distance_cm"))
    if (
        type(doc["schema_version"]) is not int
        or doc["schema_version"] != 1
        or doc["engine"] != "GRITE"
    ):
        raise ValueError("unsupported experiment metadata")
    root = metadata_path.parent.resolve()
    run = _bundle_asset(root, doc["run_path"])
    if (
        not run.is_relative_to(root)
        or not run.is_file()
        or doc["run_sha256"] != digest(run)
    ):
        raise ValueError("experiment native input file hash differs")
    _, run_doc = read_run_file(run)
    snapshot_mass = None
    if run_doc["command"] == "grmhd":
        snapshot = run_doc["assets"]["snapshot"]
        asset = _bundle_asset(run.parent, snapshot["path"])
        snapshot_mass = _verified_snapshot_mass(asset, snapshot["sha256"])
    if doc["distance_cm"] is not None:
        F("distance", None, "cm", strictly_positive=True).check(doc["distance_cm"])
    return run, doc["distance_cm"], snapshot_mass


def load_experiment(path):
    """Load relocatable observatory metadata and verify native run/asset hashes."""
    run, distance, _ = _load_experiment(path)
    return run, distance
