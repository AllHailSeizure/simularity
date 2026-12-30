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
HEX = re.compile(r"[0-9a-f]{64}\Z")
REV = re.compile(r"[0-9a-f]{40}\Z")
INT_LIMIT = 2**31 - 1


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
            raise ValueError(f"{self.name}: expected {'integer' if self.integer else 'number'}")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{self.name}: value must be finite")
        if self.integer and abs(value) > INT_LIMIT:
            raise ValueError(f"{self.name}: integer outside native range")
        if ((self.strictly_positive and value <= 0) or
                (self.minimum is not None and value < self.minimum) or
                (self.maximum is not None and value > self.maximum)):
            raise ValueError(f"{self.name}: value outside supported range")
        return value


def F(name, default, unit="dimensionless", **kw):
    return Field(name, default, unit, **kw)


BASE = (
    F("size", None, "pixels per side", integer=True, minimum=1, maximum=2048),
    F("camera-radius-m", 1000., "M", strictly_positive=True),
    F("fov-m", 30., "M", strictly_positive=True),
    F("workers", 1, "threads", integer=True, minimum=1, maximum=256),
    F("tau-cut", 25., strictly_positive=True), F("rtol", 1e-8, strictly_positive=True),
    F("atol", 1e-10, strictly_positive=True), F("n-sub", 1, integer=True, minimum=1),
)
IMAGE = BASE + (
    F("theta-deg", 90., "deg", minimum=0, maximum=180), F("phi-deg", 0., "deg"),
    F("nu-hz", None, "Hz", strictly_positive=True),
    F("lam-max", 20000., "M scale", strictly_positive=True),
    F("horizon-gap", 1e-4, "M", strictly_positive=True),
)
FIELDS = {
    "gold": (F("test", 1, integer=True, minimum=1, maximum=5),) + BASE,
    "riaf": IMAGE + (
        F("a", 0., minimum=-1, maximum=1), F("r-g-cm", None, "cm", strictly_positive=True),
        F("r-max", 40., "M", strictly_positive=True), F("r-ref", 1., "M", strictly_positive=True),
        F("n-e0", 1e5, "cm^-3", minimum=0), F("n-index", 1.5),
        F("theta-e0", 20., minimum=0), F("theta-index", .84),
        F("scale-height", .5, strictly_positive=True), F("kappa-k", .7), F("kappa-ff", .3),
        F("b-geometry", "toroidal", choices=("toroidal", "helical", "vertical")),
        F("b-norm", "direct", choices=("direct", "beta")), F("b0", 30., "gauss", minimum=0),
        F("b-index", 1.), F("plasma-beta", 1.), F("ion-temperature-ratio", 3., minimum=0),
        F("helical-pitch", .5),
    ),
    "grmhd": IMAGE + (
        F("r-high", 10., strictly_positive=True), F("r-low", 1., strictly_positive=True),
        F("sigma-cut", 1., strictly_positive=True), F("gamma-electron", 4/3, minimum=1),
        F("gamma-proton", 5/3, minimum=1),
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
        raise ValueError("parameters must specify every supported field and no unknown fields")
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
        if not p["camera-radius-m"] > p["r-max"] > 1 + math.sqrt(1 - p["a"]**2) + p["horizon-gap"]:
            raise ValueError("camera must be outside emitting region with valid horizon gap")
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
    return json.loads(payload.decode("utf-8"), object_pairs_hook=_unique, parse_constant=reject)


def json_bytes(doc):
    return (json.dumps(doc, allow_nan=False, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("ascii")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def portable_path(value):
    if not isinstance(value, str) or not value:
        raise ValueError("asset path must be relative")
    for part in value.split("/"):
        if (not re.fullmatch(r"[A-Za-z0-9_. -]+", part)
                or part in (".", "..") or part[-1] in " ."
                or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", part.split(".")[0], re.I)):
            raise ValueError("unsafe or nonportable asset path")
    return value


def validate_run_file(doc: dict, base: Path | None = None) -> dict:
    _keys(doc, ("schema_version","engine","engine_version","engine_revision","command","parameters","assets"))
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
        _keys(info, ("path","sha256"))
        rel = portable_path(info["path"])
        if not isinstance(info["sha256"], str) or not HEX.fullmatch(info["sha256"]):
            raise ValueError("asset hash must be lowercase SHA-256")
        if base is not None:
            root = base.resolve()
            asset = (root / rel).resolve(strict=True)
            if not asset.is_relative_to(root) or not asset.is_file() or digest(asset) != info["sha256"]:
                raise ValueError("asset is outside bundle, missing, or hash differs")
    return doc


def make_run_file(command, params, *, revision=None, snapshot_hash=None):
    assets = {"snapshot":{"path":"assets/snapshot.txt","sha256":snapshot_hash}} if command == "grmhd" else {}
    return validate_run_file({"schema_version":1,"engine":"GRITE","engine_version":ENGINE_VERSION,
        "engine_revision":revision,"command":command,"parameters":validate_parameters(command,params),
        "assets":assets})


def make_draft(command, params, *, revision=None, snapshot=None, distance_cm=None):
    # Drafts may be incomplete; export is the strict validation boundary.
    fields(command)
    return {"schema_version":1,"adapter":"GRITE","command":command,"parameters":dict(params),
            "engine_revision":revision,"snapshot":str(snapshot) if snapshot else None,
            "distance_cm":distance_cm}


def read_draft(path):
    d = read_json_bytes(Path(path).read_bytes())
    _keys(d, ("schema_version","adapter","command","parameters","engine_revision","snapshot","distance_cm"))
    if d["schema_version"] != 1 or type(d["schema_version"]) is not int or d["adapter"] != "GRITE":
        raise ValueError("unsupported experiment draft")
    expected = {f.name for f in fields(d["command"])}
    if not isinstance(d["parameters"],dict) or set(d["parameters"]) != expected:
        raise ValueError("invalid draft parameters")
    if d["engine_revision"] is not None and not isinstance(d["engine_revision"],str):
        raise ValueError("draft revision must be text")
    if d["snapshot"] is not None and not isinstance(d["snapshot"], str):
        raise ValueError("snapshot path must be text")
    return d


def export_experiment(command, params, directory, *, revision=None, snapshot=None, distance_cm=None):
    p = validate_parameters(command, params)
    if distance_cm is not None:
        F("distance",None,"cm",strictly_positive=True).check(distance_cm)
    if command == "grmhd":
        if snapshot is None:
            raise ValueError("GRMHD requires a portable GRITE snapshot asset")
        source = Path(snapshot)
        if not source.is_file():
            raise ValueError("snapshot asset is missing")
        with source.open("rb") as stream:
            if stream.read(17).split()[:1] != [b"GRITE-SNAPSHOT-1"]:
                raise ValueError("snapshot must have the GRITE-SNAPSHOT-1 format")
        source_hash = digest(source)
    else:
        if snapshot is not None:
            raise ValueError("analytic model takes no snapshot")
        source_hash = None
    doc = make_run_file(command,p,revision=revision,snapshot_hash=source_hash)
    root = Path(directory)
    if root.exists():
        raise ValueError("export directory must not exist")
    root.mkdir(parents=True,exist_ok=False)
    if source_hash:
        target = root / "assets/snapshot.txt"
        target.parent.mkdir()
        shutil.copyfile(source,target)
        if digest(target) != source_hash:
            raise ValueError("snapshot changed during copy")
    validate_run_file(doc,root)
    run_path = root / "run.json"
    payload = json_bytes(doc)
    run_path.write_bytes(payload)
    # Independent observatory metadata; not passed to the native solver.
    (root / "experiment.json").write_bytes(json_bytes({"schema_version":1,"engine":"GRITE",
        "run_path":"run.json","run_sha256":hashlib.sha256(payload).hexdigest(),
        "distance_cm":distance_cm}))
    return run_path

