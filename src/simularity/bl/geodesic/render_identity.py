"""Identity a cached render must match before either resume path reuses it.

The 512² suite resume and the 1024² final-render resume both call these
helpers, so an uncommitted renderer edit or a camera change invalidates a
cached frame even when HEAD is unchanged.

``source_commit()`` reports a Git revision only when ``root`` is itself a
checkout. An installed wheel sitting under an unrelated parent repository
must not inherit that parent's HEAD. When no checkout revision is available,
resume still works from the package version and the source digest.
"""

from __future__ import annotations

import hashlib
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from simularity.bl.geodesic.configs import CONFIGS
from simularity.bl.geodesic.integrator import SCIPY_VERSION


PACKAGE_DIR = Path(__file__).resolve().parents[2]


def repository_root() -> Path:
    """Return the checkout root or the directory containing the installed package."""
    parent = PACKAGE_DIR.parent
    if parent.name == "src" and (parent.parent / "pyproject.toml").is_file():
        return parent.parent
    return parent


def package_version() -> str:
    """Installed distribution version, or the project version when metadata is absent."""
    try:
        return version("simularity")
    except PackageNotFoundError:
        project = repository_root() / "pyproject.toml"
        if project.is_file():
            for line in project.read_text().splitlines():
                stripped = line.strip()
                if stripped.startswith("version"):
                    return stripped.split("=", 1)[1].strip().strip('"').strip("'")
        return "unknown"


def source_commit(root: Path | None = None) -> str | None:
    """Git commit of this checkout, or None when ``root`` is not its own repository.

    ``git -C <dir> rev-parse HEAD`` walks up to a parent repository. That would
    misattribute an unrelated project's HEAD to an installed wheel, so the
    resolved toplevel must equal ``root``.
    """
    root = repository_root() if root is None else Path(root)
    root = root.resolve()
    if not (root / ".git").exists():
        return None
    try:
        toplevel = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if Path(toplevel).resolve() != root:
            return None
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit or None


def code_identity(root: Path | None = None, *, domains: tuple[str, ...] = ("bl",)) -> str:
    """Hash of the renderer sources. An uncommitted edit changes this digest."""
    if root is None or root == repository_root():
        package = PACKAGE_DIR
    else:
        package = root / "src" / "simularity"
    digest = hashlib.sha256()
    for path in sorted(path for domain in domains for path in (package / domain).rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def cache_provenance(root: Path | None = None) -> dict:
    """Build identity used by field-export resume.

    ``commit`` is the checkout revision when ``root`` is a Git checkout, else
    ``None``. ``version`` and ``code`` remain defined for an installed wheel,
    so two identical exports can reuse a cached archive without a Git HEAD.
    """
    root = repository_root() if root is None else root
    return {
        "commit": source_commit(root),
        "version": package_version(),
        "code": code_identity(root),
    }


def configuration_parameters(name: str) -> dict:
    """Camera parameters that define one named configuration."""
    cfg = CONFIGS[name]
    return {
        "M": cfg.M,
        "a": cfg.a,
        "charge": cfg.charge,
        "r_o": cfg.r_o,
        "theta": cfg.theta_o,
        "phi": cfg.phi_o,
        "fov": cfg.fov,
        "flat": cfg.flat,
    }


def render_identity(name: str, width: int, height: int, tolerances: dict, root: Path | None = None) -> dict | None:
    """Fields a cached frame or final-render pair must match before reuse."""
    provenance = cache_provenance(root)
    if not provenance["code"]:
        return None
    return {
        "commit": provenance["commit"],
        "version": provenance["version"],
        "code": provenance["code"],
        "config": name,
        "configuration": configuration_parameters(name),
        "resolution": [width, height],
        "tolerances": tolerances,
        "scipy": SCIPY_VERSION,
    }


def identity_matches(record, identity: dict | None) -> bool:
    """True only when every identity field is present and equal."""
    if identity is None or not isinstance(record, dict):
        return False
    return all(key in record and record[key] == value for key, value in identity.items())
