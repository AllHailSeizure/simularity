"Application runtime and hardware provenance; no solver verification dependency."

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from numpy import __version__ as NUMPY_VERSION
from scipy import __version__ as SCIPY_VERSION
from simularity.bl.geodesic.render_identity import source_commit

def core_hours(core_seconds: float) -> float:
    return float(core_seconds) / 3600.0


def _git_rev(name: str) -> str | None:
    try:
        value = subprocess.check_output(
            ["git", "rev-parse", name],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return value or None


def logical_cpu_count() -> int:
    return os.cpu_count() or 1


def physical_cpu_count() -> int:
    """Best-effort physical core count. Falls back to the logical count."""
    logical = logical_cpu_count()
    try:
        cores: set[tuple[str, str]] = set()
        physical_id = core_id = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            lowered = line.lower()
            if lowered.startswith("physical id"):
                physical_id = line.split(":", 1)[1].strip()
            elif lowered.startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
            elif not line.strip():
                if physical_id is not None and core_id is not None:
                    cores.add((physical_id, core_id))
                physical_id = core_id = None
        if physical_id is not None and core_id is not None:
            cores.add((physical_id, core_id))
        if cores:
            return len(cores)
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            value = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if value:
                return max(int(value), 1)
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass
    if sys.platform == "win32":
        try:
            value = subprocess.check_output(
                ["wmic", "cpu", "get", "NumberOfCores"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            counts = [int(part) for part in value.split() if part.isdigit()]
            if counts:
                return max(sum(counts), 1)
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass
    return logical


def compiler_record() -> dict:
    """Record the C++ compiler used for the native engine, when available."""
    candidates: list[str] = []
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        candidates.append(env_cxx)
    candidates.extend(["g++", "clang++", "c++", "cl"])
    seen: set[str] = set()
    for command in candidates:
        if command in seen:
            continue
        seen.add(command)
        version_args = [command] if command == "cl" or command.endswith("\\cl.exe") else [command, "--version"]
        try:
            output = subprocess.check_output(
                version_args,
                text=True,
                stderr=subprocess.STDOUT,
            )
        except (OSError, subprocess.CalledProcessError):
            continue
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if not lines:
            continue
        return {
            "command": command,
            "version": lines[0],
            "detail": "\n".join(lines[:4]),
        }
    return {"command": None, "version": None, "detail": None}


def hardware_record(workers: int, cache_state: str) -> dict:
    cpu_model = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    logical = logical_cpu_count()
    physical = physical_cpu_count()
    compiler = compiler_record()
    return {
        "cpu_model": cpu_model,
        "cpu_count": logical,
        "logical_cores": logical,
        "physical_cores": physical,
        "workers": workers,
        "platform": platform.platform(),
        "os": platform.system(),
        "os_release": platform.release(),
        "python": sys.version.split()[0],
        "numpy": NUMPY_VERSION,
        "scipy": SCIPY_VERSION,
        "compiler": compiler,
        "git_revision": source_commit(),
        "master_commit": _git_rev("origin/master") or _git_rev("master"),
        "cache_state": cache_state,
        "hostname": platform.node(),
    }


def speedup_factor(baseline: float | None, candidate: float | None) -> float | None:
    """Return baseline/candidate, or None when either timing is missing."""
    if baseline is None or candidate is None:
        return None
    if candidate <= 0.0:
        return None
    return float(baseline) / float(candidate)
