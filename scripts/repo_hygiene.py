"""Mechanical repo hygiene gates (fast, stdlib-only; run by the Hygiene CI job).

Fails on:

1. Any top-level ``m[0-9]+/`` milestone directory in the checkout.
2. Any tracked ``*.npz`` file in git (archives stay local; see ``.gitignore``).
3. Any tracked ``renders/**/*.png`` below production resolution: square
   renders must be at least ``512 x 512``; non-square composite/plot
   figures must have at least ``512^2`` pixels of area. The legacy
   ``renders/m5/`` set is allowlisted explicitly below.

With ``--diff-base <sha>`` (PR CI), one more governance gate applies to
the files changed between the merge base and ``HEAD``:

4. A change set that edits a top-level ``*.md`` file (``README.md``,
   ``AGENTS.md``, ...) must edit only top-level ``*.md`` files —
   documentation governance edits never ride along with code changes.

Usage: ``python3 scripts/repo_hygiene.py [--root PATH] [--diff-base SHA]``
(exit 1 on violations).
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


def is_top_level_md(rel: str) -> bool:
    """A Markdown file at the repository root (no directory component)."""
    return "/" not in rel and rel.lower().endswith(".md")


def _changed_files(root: Path, diff_base: str) -> list[str]:
    """Files changed between the merge base of ``diff_base`` and ``HEAD``."""
    merge_base = subprocess.run(
        ["git", "-C", str(root), "merge-base", diff_base, "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", "-z", merge_base, "HEAD"],
        check=True,
        capture_output=True,
    )
    return [path for path in result.stdout.decode().split("\0") if path]


def find_governance_violations(root: Path, diff_base: str) -> list[str]:
    """Top-level ``*.md`` edits mixed with any non-top-level-markdown edit."""
    changed = _changed_files(root, diff_base)
    top_md = sorted(path for path in changed if is_top_level_md(path))
    if not top_md:
        return []
    mixed = sorted(path for path in changed if not is_top_level_md(path))
    if not mixed:
        return []
    return [
        f"top-level markdown edited alongside other files: {', '.join(top_md)} "
        f"must ship alone (also changed: {', '.join(mixed)})"
    ]


def run_checks(root: Path, diff_base: str | None = None) -> list[str]:
    """All hygiene violations under ``root`` as human-readable strings."""
    root = Path(root)
    problems = [f"top-level milestone directory: {name}/" for name in find_milestone_dirs(root)]
    tracked = _tracked_files(root)
    problems += [f"tracked .npz archive: {rel}" for rel in find_tracked_npz(tracked)]
    problems += [f"render below 512x512: {rel}" for rel in find_undersized_renders(root, tracked)]
    if diff_base is not None:
        problems += find_governance_violations(root, diff_base)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--diff-base",
        default=None,
        help="base commit SHA of a pull request; enables the top-level "
        "markdown governance check on the merge-base diff",
    )
    args = parser.parse_args(argv)
    problems = run_checks(args.root, diff_base=args.diff_base)
    if problems:
        for problem in problems:
            print(f"repo hygiene: {problem}", file=sys.stderr)
        return 1
    print("repo hygiene: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
