"""Identity a cached render must match before either resume path reuses it.

The 512² suite resume and the 1024² final-render resume both call these
helpers, so an uncommitted renderer edit or a camera change invalidates a
cached frame even when HEAD is unchanged.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from m1.configs import CONFIGS
from m1.integrator import SCIPY_VERSION


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def source_commit(root: Path | None = None) -> str | None:
    """Git commit of the renderer checkout, or None when it cannot be read."""
    root = repository_root() if root is None else root
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit or None


def code_identity(root: Path | None = None) -> str:
    """Hash of the renderer sources. An uncommitted edit changes this digest."""
    root = repository_root() if root is None else root
    digest = hashlib.sha256()
    for path in sorted(root.glob("m[12]/**/*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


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
    commit = source_commit(root)
    if commit is None:
        return None
    return {
        "commit": commit,
        "code": code_identity(root),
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
