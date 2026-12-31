"""Vendor source pin tests, using an offline fixture Git repository."""
import importlib.util
import subprocess
from pathlib import Path
import pytest

SPEC = importlib.util.spec_from_file_location("vendor_grite", Path(__file__).resolve().parents[1] / "scripts/vendor_grite.py")
vendor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vendor)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()


@pytest.fixture
def upstream(tmp_path):
    repo = tmp_path / "upstream"
    repo.mkdir()
    git(repo, "init", "-b", "master")
    git(repo, "config", "user.name", "Fixture")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "core.autocrlf", "false")
    git(repo, "remote", "add", "origin", vendor.UPSTREAM + ".git")
    for name in vendor.REQUIRED | {"src/example.cpp", "tests/test_core.cpp", "cli/main.cpp", "validation/ignored.py"}:
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((name+"\n").encode())
    git(repo, "add", ".")
    git(repo, "commit", "-m", "fixture")
    return repo, git(repo, "rev-parse", "HEAD")


def test_exact_import_verify_and_exclusions(tmp_path, upstream):
    repo, commit = upstream
    dest = tmp_path / "vendor/grite"
    assert vendor.import_snapshot(repo, commit, dest) == commit
    assert vendor.verify_snapshot(dest) == commit
    assert (dest / "src/example.cpp").read_bytes() == b"src/example.cpp\n"
    assert (dest / "tests/test_core.cpp").read_bytes() == b"tests/test_core.cpp\n"
    assert (dest / "cli/main.cpp").read_bytes() == b"cli/main.cpp\n"
    assert not (dest / "validation").exists()


def test_version_change_must_be_explicit(tmp_path, upstream):
    repo, first = upstream
    dest = tmp_path / "vendor/grite"
    vendor.import_snapshot(repo, first, dest)
    (repo / "src/example.cpp").write_bytes(b"changed upstream\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "second")
    second = git(repo, "rev-parse", "HEAD")
    assert vendor.verify_snapshot(dest) == first
    assert vendor.import_snapshot(repo, second, dest) == second
    assert (dest / "src/example.cpp").read_bytes() == b"changed upstream\n"


def test_modified_or_extra_file_refuses_import(tmp_path, upstream):
    repo, commit = upstream
    dest = tmp_path / "vendor/grite"
    vendor.import_snapshot(repo, commit, dest)
    path = dest / "src/example.cpp"
    path.write_bytes(b"local edits\n")
    with pytest.raises(ValueError, match="pin verification failed"):
        vendor.import_snapshot(repo, commit, dest)
    assert path.read_bytes() == b"local edits\n"
    path.write_bytes(b"src/example.cpp\n")
    (dest / "src/untracked.cpp").write_bytes(b"do not discard\n")
    with pytest.raises(ValueError, match="pin verification failed"):
        vendor.import_snapshot(repo, commit, dest)
    assert (dest / "src/untracked.cpp").read_bytes() == b"do not discard\n"


def test_unpinned_ref_or_wrong_source_rejected(tmp_path, upstream):
    repo, commit = upstream
    dest = tmp_path / "vendor/grite"
    with pytest.raises(ValueError, match="full lowercase"):
        vendor.import_snapshot(repo, "master", dest)
    git(repo, "remote", "set-url", "origin", "https://github.com/example/other.git")
    with pytest.raises(ValueError, match="canonical"):
        vendor.import_snapshot(repo, commit, dest)
    assert not dest.exists()


def test_git_export_and_checkout_filters_cannot_modify_snapshot(upstream):
    repo, _ = upstream
    (repo / ".gitattributes").write_bytes(b"src/example.cpp export-subst text eol=crlf\n")
    (repo / "src/example.cpp").write_bytes(b"$Format:%H$\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "export substitution")
    git(repo, "config", "core.autocrlf", "true")
    files = vendor.read_tracked_files(repo, git(repo, "rev-parse", "HEAD"))
    assert files["src/example.cpp"] == b"$Format:%H$\n"


def test_polarized_disc_license_required_and_preserved(tmp_path,upstream):
    repo,_=upstream
    (repo/"src/polarized_disc.cpp").write_bytes(b"fixture table data\n")
    git(repo,"add",".");git(repo,"commit","-m","add table without notice")
    with pytest.raises(ValueError,match="license notice"):
        vendor.read_tracked_files(repo,git(repo,"rev-parse","HEAD"))
    notice=repo/"licenses/ipole-ch24-LICENSE";notice.parent.mkdir()
    notice.write_bytes(b"fixture notice\n")
    git(repo,"add",".");git(repo,"commit","-m","include notice")
    revision=git(repo,"rev-parse","HEAD");dest=tmp_path/"vendor/grite"
    vendor.import_snapshot(repo,revision,dest)
    assert vendor.verify_snapshot(dest)==revision
    assert (dest/"licenses/ipole-ch24-LICENSE").read_bytes()==b"fixture notice\n"
