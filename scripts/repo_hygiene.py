"""Mechanical repo hygiene gates (fast, stdlib-only; run by the Hygiene CI job).

Fails on:

1. Any top-level ``m[0-9]+/`` milestone directory in the checkout.
2. Any tracked ``*.npz`` file in git (archives stay local; see ``.gitignore``).
3. Any tracked ``renders/**/*.png`` below production resolution: square
   renders must be at least ``512 x 512``; non-square composite/plot
   figures must have at least ``512^2`` pixels of area. The legacy
   ``renders/m5/`` set is allowlisted explicitly below.

Usage: ``python3 scripts/repo_hygiene.py [--root PATH]`` (exit 1 on violations).
"""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
import sys
from pathlib import Path

MIN_SQUARE_PX = 512
MIN_AREA_PX = 512 * 512

# TODO: re-render the legacy renders/m5/ set at >= 512 x 512 and drop this
# allowlist. Every pattern combination below exists on master today, so no
# future file can slip in under these names.
_LEGACY_M5_SPINS = ("a0", "a0.7", "a0.998", "am0.9")
_LEGACY_M5_VIEWS = ("edge_on", "face_on", "moderate")
_LEGACY_M5_PRODUCTS = ("feka", "flux", "g", "order", "rgb", "rgb_physical")
LEGACY_RENDER_ALLOWLIST = frozenset(
    {
        f"renders/m5/{spin}_{view}_{product}.png"
        for spin in _LEGACY_M5_SPINS
        for view in _LEGACY_M5_VIEWS
        for product in _LEGACY_M5_PRODUCTS
    }
    | {f"renders/m5/matrix_{product}.png" for product in _LEGACY_M5_PRODUCTS[:5]}
)

_MILESTONE_DIR = re.compile(r"m[0-9]+")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _tracked_files(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    return [path for path in result.stdout.decode().split("\0") if path]


def find_milestone_dirs(root: Path) -> list[str]:
    """Top-level directories named exactly ``m[0-9]+`` (filesystem check)."""
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and _MILESTONE_DIR.fullmatch(entry.name)
    )


def find_tracked_npz(tracked: list[str]) -> list[str]:
    return sorted(path for path in tracked if path.endswith(".npz"))


def png_size(path: Path) -> tuple[int, int]:
    """``(width, height)`` from the PNG IHDR header (no dependencies)."""
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError(f"{path}: not a readable PNG header")
    return struct.unpack(">II", header[16:24])


def find_undersized_renders(root: Path, tracked: list[str]) -> list[str]:
    violations = []
    renders = sorted(
        path for path in tracked if path.startswith("renders/") and path.endswith(".png")
    )
    for rel in renders:
        if rel in LEGACY_RENDER_ALLOWLIST:
            continue
        width, height = png_size(root / rel)
        if width == height:
            ok = width >= MIN_SQUARE_PX
        else:
            ok = width * height >= MIN_AREA_PX
        if not ok:
            violations.append(f"{rel} ({width}x{height})")
    return violations


def run_checks(root: Path) -> list[str]:
    """All hygiene violations under ``root`` as human-readable strings."""
    root = Path(root)
    problems = [f"top-level milestone directory: {name}/" for name in find_milestone_dirs(root)]
    tracked = _tracked_files(root)
    problems += [f"tracked .npz archive: {rel}" for rel in find_tracked_npz(tracked)]
    problems += [f"render below 512x512: {rel}" for rel in find_undersized_renders(root, tracked)]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    problems = run_checks(args.root)
    if problems:
        for problem in problems:
            print(f"repo hygiene: {problem}", file=sys.stderr)
        return 1
    print("repo hygiene: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
