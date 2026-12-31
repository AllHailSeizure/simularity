"""Import or verify an immutable GRITE source snapshot; never fetch at build time."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

UPSTREAM = "https://github.com/AllHailSeizure/grite"
ROOTS = ("src", "include", "cmake", "bindings", "cli", "tests", "licenses")
FILES = ("CMakeLists.txt", "LICENSE", "SOURCE_PROVENANCE.md")
REQUIRED = {*FILES, "src/thermal_table_data.hpp", "include/simularity/trace.hpp",
            "cmake/GRITEConfig.cmake.in", "cmake/version.hpp.in", "bindings/native.cpp"}
PIN = "PIN.json"
SHA = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
REMOTES = {UPSTREAM.lower(), UPSTREAM.lower() + ".git",
           "git@github.com:allhailseizure/grite.git",
           "ssh://git@github.com/allhailseizure/grite.git"}


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def allowed(name: str) -> bool:
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", name):
        return False
    p = PurePosixPath(name)
    return (not p.is_absolute() and str(p) == name
            and not any(x in {".", ".."} or x.casefold() == ".git" for x in p.parts)
            and (name in FILES or (len(p.parts) > 1 and p.parts[0] in ROOTS)))


def hash_data(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def check_names(names: set[str]) -> None:
    if not REQUIRED <= names or not all(allowed(n) for n in names):
        raise ValueError("GRITE snapshot has missing or unexpected source files")
    # GRITE includes BSD-licensed Chandrasekhar table data in polarized_disc.cpp.
    if "src/polarized_disc.cpp" in names and "licenses/ipole-ch24-LICENSE" not in names:
        raise ValueError("GRITE polarized disc data require the upstream license notice")
    if len({n.casefold() for n in names}) != len(names):
        raise ValueError("GRITE snapshot contains case-colliding paths")


def read_tracked_files(repo: Path, commit: str) -> dict[str, bytes]:
    """Verify exact tracked blobs; include native CI tests; exclude optional Python verification."""
    if not SHA.fullmatch(commit):
        raise ValueError("provide a full lowercase 40-digit Git commit SHA, not a tag or branch")
    if git(repo, "remote", "get-url", "origin").decode().strip().rstrip("/").casefold() not in REMOTES:
        raise ValueError("source origin is not the canonical AllHailSeizure/grite repository")
    if git(repo, "rev-parse", "--verify", commit + "^{commit}").decode().strip() != commit:
        raise ValueError("source revision is not the requested commit")
    paths = (*FILES, *ROOTS)
    tracked: dict[str, str] = {}
    for entry in git(repo, "ls-tree", "-r", "-z", commit, "--", *paths).split(b"\0"):
        if not entry:
            continue
        meta, raw = entry.split(b"\t", 1)
        mode, kind, obj = meta.decode("ascii").split(" ")
        name = raw.decode("utf-8")
        if kind != "blob" or mode not in {"100644", "100755"} or not allowed(name) or name in tracked:
            raise ValueError("GRITE source contains a nonregular or unexpected tracked path")
        tracked[name] = obj
    check_names(set(tracked))
    # cat-file --batch returns raw Git blobs, bypassing export-subst,
    # export-ignore, working-tree filters and Windows EOL conversion.
    ordered = sorted(tracked.items())
    request = "".join(oid + "\n" for _, oid in ordered).encode("ascii")
    raw = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"],
                         input=request, check=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE).stdout
    stream = io.BytesIO(raw)
    out: dict[str, bytes] = {}
    for name, oid in ordered:
        fields = stream.readline().decode("ascii").split()
        if len(fields) != 3 or fields[0] != oid or fields[1] != "blob":
            raise ValueError(f"unexpected Git blob response for {name}")
        size = int(fields[2])
        data = stream.read(size)
        if len(data) != size or stream.read(1) != b"\n" or blob_id(data) != oid:
            raise ValueError(f"GRITE blob failed exact-byte verification: {name}")
        out[name] = data
    if stream.read():
        raise ValueError("unexpected trailing Git blob response")

    return out


def linked(path: Path) -> bool:
    # Windows junctions are directory links, too (is_junction is Python 3.12+).
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def verify_snapshot(target: Path) -> str:
    if linked(target) or not target.is_dir():
        raise ValueError("GRITE snapshot must be a real directory")
    manifest = target / PIN
    if linked(manifest) or not manifest.is_file():
        raise ValueError("GRITE snapshot is missing regular PIN.json")
    pin = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(pin, dict) or set(pin) != {"schema_version", "upstream", "commit", "files"}
            or pin["schema_version"] != 1 or pin["upstream"] != UPSTREAM):
        raise ValueError("invalid GRITE pin manifest")
    commit, expected = pin["commit"], pin["files"]
    if not isinstance(commit, str) or not SHA.fullmatch(commit):
        raise ValueError("GRITE pin is not an immutable commit")
    if not isinstance(expected, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and SHA256.fullmatch(v)
        for k, v in expected.items()
    ):
        raise ValueError("invalid GRITE pin file checksums")
    check_names(set(expected))
    actual = {}
    for p in target.rglob("*"):
        if linked(p):
            raise ValueError("GRITE snapshot contains a symlink")
        if p.is_dir():
            continue
        name = p.relative_to(target).as_posix()
        if name == PIN:
            continue
        if not p.is_file() or not allowed(name):
            raise ValueError(f"unexpected path in GRITE snapshot: {name}")
        actual[name] = hash_data(p.read_bytes())
    if actual != expected:
        raise ValueError("GRITE pin verification failed: "
                         f"missing={sorted(set(expected)-set(actual))}, "
                         f"extra={sorted(set(actual)-set(expected))}, "
                         f"changed={sorted(n for n in set(actual)&set(expected) if actual[n]!=expected[n])}")
    return commit


def import_snapshot(repo: Path, commit: str, target: Path) -> str:
    files = read_tracked_files(repo, commit)
    if linked(target) or linked(target.parent):
        raise ValueError("refusing to write a linked GRITE target")
    if target.exists():
        verify_snapshot(target)  # Do not discard local edits or untracked files.
    target.parent.mkdir(parents=True, exist_ok=True)
    pin = {"schema_version": 1, "upstream": UPSTREAM, "commit": commit,
           "files": {n: hash_data(data) for n, data in sorted(files.items())}}
    tmp = Path(tempfile.mkdtemp(prefix=".grite-import-", dir=target.parent))
    backup = tmp / "previous"
    try:
        staging = tmp / "new"
        staging.mkdir()
        for name, data in sorted(files.items()):
            p = staging.joinpath(*PurePosixPath(name).parts)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        (staging / PIN).write_bytes((json.dumps(pin, sort_keys=True, indent=2) + "\n").encode())
        verify_snapshot(staging)
        if target.exists():
            verify_snapshot(target)
            target.rename(backup)
        try:
            staging.rename(target)
        except Exception:
            if backup.exists() and not target.exists():
                backup.rename(target)
            raise
        verify_snapshot(target)
    finally:
        # If replacing or restoring failed and the old verified snapshot is
        # still in backup, retain it instead of deleting recoverable files.
        if not backup.exists() or (
            target.exists() and not linked(target) and target.is_dir()
            and _valid_installed_pin(target, commit)
        ):
            shutil.rmtree(tmp)
    return verify_snapshot(target)


def _valid_installed_pin(target: Path, commit: str) -> bool:
    try:
        return verify_snapshot(target) == commit
    except (OSError, ValueError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--source", type=Path, help="local canonical GRITE Git checkout")
    parser.add_argument("--commit", help="exact full reviewed GRITE commit SHA")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = root / "vendor" / "grite"
    if not target.resolve().is_relative_to(root) or linked(target.parent):
        parser.error("GRITE vendor destination is outside the source checkout")
    if args.verify:
        if args.source or args.commit:
            parser.error("--verify cannot be combined with an import")
        commit = verify_snapshot(target)
    else:
        if not args.source or not args.commit:
            parser.error("an import needs --source and --commit")
        commit = import_snapshot(args.source.resolve(), args.commit, target)
    print(f"GRITE source pin verified: {commit}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"GRITE source pin error: {exc}") from exc
