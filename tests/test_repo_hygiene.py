"""Repo hygiene gate tests: synthetic violations are caught, master is clean."""

import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.repo_hygiene import (  # noqa: E402
    _tracked_files,
    find_governance_violations,
    find_milestone_dirs,
    find_tracked_npz,
    find_undersized_renders,
    run_checks,
)


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)


def _add(path: Path, rel: str) -> None:
    subprocess.run(["git", "add", rel], cwd=path, check=True)


def _write_png(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height)).save(path)


def test_catches_top_level_milestone_dir(tmp_path):
    _init_repo(tmp_path)  # run_checks reads the git index
    (tmp_path / "m9").mkdir()
    (tmp_path / "m12").mkdir()
    (tmp_path / "am3").mkdir()  # not a bare m[0-9]+ name
    (tmp_path / "m5x").mkdir()  # suffix keeps it out of the pattern
    (tmp_path / "renders").mkdir()
    assert find_milestone_dirs(tmp_path) == ["m12", "m9"]
    problems = run_checks(tmp_path)
    assert any("m9/" in problem for problem in problems)
    assert any("m12/" in problem for problem in problems)


def test_catches_tracked_npz(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "fields.npz").write_bytes(b"not really an archive")
    assert find_tracked_npz(_tracked_files(tmp_path)) == []  # untracked is fine
    _add(tmp_path, "fields.npz")
    assert find_tracked_npz(_tracked_files(tmp_path)) == ["fields.npz"]
    assert any("fields.npz" in problem for problem in run_checks(tmp_path))


def test_catches_undersized_render(tmp_path):
    _init_repo(tmp_path)
    _write_png(tmp_path / "renders" / "m9" / "tiny.png", 64, 64)
    _add(tmp_path, "renders/m9/tiny.png")
    violations = find_undersized_renders(tmp_path, _tracked_files(tmp_path))
    assert violations == ["renders/m9/tiny.png (64x64)"]
    assert any("tiny.png" in problem for problem in run_checks(tmp_path))


def test_render_size_rules(tmp_path):
    _init_repo(tmp_path)
    cases = {
        "renders/new/ok_square.png": (512, 512),
        "renders/new/ok_wide_plot.png": (960, 540),  # non-square, area >= 512^2
        "renders/new/bad_square.png": (511, 511),
        "renders/new/bad_matrix.png": (200, 266),  # non-square below area
    }
    for rel, (width, height) in cases.items():
        _write_png(tmp_path / rel, width, height)
        _add(tmp_path, rel)
    violations = find_undersized_renders(tmp_path, _tracked_files(tmp_path))
    assert violations == ["renders/new/bad_matrix.png (200x266)", "renders/new/bad_square.png (511x511)"]


def test_legacy_allowlist_exempts_exact_legacy_paths(tmp_path):
    _init_repo(tmp_path)
    _write_png(tmp_path / "renders" / "m5" / "a0_edge_on_flux.png", 64, 64)
    _write_png(tmp_path / "renders" / "m5" / "matrix_g.png", 200, 266)
    # Same size but NOT an allowlisted name: still gated.
    _write_png(tmp_path / "renders" / "m5" / "a0_edge_on_halpha.png", 64, 64)
    for rel in ("a0_edge_on_flux.png", "matrix_g.png", "a0_edge_on_halpha.png"):
        _add(tmp_path, f"renders/m5/{rel}")
    violations = find_undersized_renders(tmp_path, _tracked_files(tmp_path))
    assert violations == ["renders/m5/a0_edge_on_halpha.png (64x64)"]


def test_current_repo_is_clean():
    assert run_checks(REPO_ROOT) == []


def _commit(path: Path, message: str) -> str:
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", message],
        cwd=path,
        check=True,
    )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, check=True, capture_output=True, text=True
    ).stdout.strip()


def _repo_on_feature_branch(tmp_path: Path) -> str:
    """A repo with one base commit and a checked-out feature branch."""
    _init_repo(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "code.py").write_text("x = 1\n")
    _add(tmp_path, "src/code.py")
    base = _commit(tmp_path, "base")
    subprocess.run(["git", "checkout", "-q", "-b", "feature"], cwd=tmp_path, check=True)
    return base


def _write_and_commit(path: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        _add(path, rel)
    _commit(path, "change")


def test_governance_allows_top_level_md_only_change(tmp_path):
    base = _repo_on_feature_branch(tmp_path)
    _write_and_commit(tmp_path, {"README.md": "# docs\n", "AGENTS.md": "# rules\n"})
    assert find_governance_violations(tmp_path, base) == []
    assert run_checks(tmp_path, diff_base=base) == []


def test_governance_allows_code_only_change(tmp_path):
    base = _repo_on_feature_branch(tmp_path)
    _write_and_commit(tmp_path, {"src/code.py": "x = 2\n", "docs/notes.md": "nested\n"})
    assert find_governance_violations(tmp_path, base) == []


def test_governance_rejects_md_mixed_with_code(tmp_path):
    base = _repo_on_feature_branch(tmp_path)
    _write_and_commit(tmp_path, {"AGENTS.md": "# rules v2\n", "src/code.py": "x = 2\n"})
    violations = find_governance_violations(tmp_path, base)
    assert len(violations) == 1
    assert "AGENTS.md" in violations[0]
    assert "src/code.py" in violations[0]
    assert run_checks(tmp_path, diff_base=base) == violations
