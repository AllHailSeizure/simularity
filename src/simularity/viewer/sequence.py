"""Read verified sequence archives and project them at one display scale.

The downstream renderer reads the runner's on-disk contract without importing
the executor or modifying scene metadata. A playback snapshot contains only
the completed indices recorded at open time. Numeric views use one range over
that snapshot, while eye RGB, angles and categorical maps use fixed mappings.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from simularity.instruments.eye.nd import resolve_nd
from simularity.launcher import _read_text_with_retry
from simularity.manifest import (
    CONFIG_SIDECAR_NAME, FIELDS_ARCHIVE_NAME, LoadedArchive, ManifestError, load_archive,
)
from simularity.sequence.schema import FRAME_KEYS, resolve_scene_paths
from simularity.viewer.display import projection_bounds, projection_kind, projection_rgb8
from simularity.viewer.registry import ProjectionResult, ViewInfo, list_views, render_view

SEQUENCE_STATUS_NAME = "sequence_status.json"
SEQUENCE_CONFIG_NAME = "sequence.json"
SEQUENCE_LOG_NAME = "sequence.log"
_STATUS_STATES = {"queued", "running", "completed", "failed"}

# Reuse the desktop's live physical thin-disc scaling. This is a caller-side
# choice, not a mutation of the archived physical model.
_LIVE_EYE_SCALE = {"M_solar": 1.0e6, "mdot_eddington": 0.1}


def live_eye_params(archive: LoadedArchive) -> dict[str, float]:
    names = set(archive.arrays)
    if {"T_eff", "surface_radiance_xyz"} & names:
        return {}
    if "thin_disc" in archive.capabilities:
        return dict(_LIVE_EYE_SCALE)
    return {}


class SequencePlaybackError(ValueError):
    """The sequence or the selected projection cannot be played or exported."""


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(_read_text_with_retry(path))
    except (OSError, ValueError) as exc:
        raise SequencePlaybackError(f"cannot read sequence metadata: {path.name}") from exc
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise SequencePlaybackError(f"{path.name} must be a version-1 JSON object")
    return payload


def _signature(directory: Path) -> tuple[tuple[int, int, int], ...]:
    try:
        stats = [(directory / name).stat() for name in (FIELDS_ARCHIVE_NAME, CONFIG_SIDECAR_NAME)]
    except OSError as exc:
        raise SequencePlaybackError(f"missing frame archive or sidecar: {directory.name}") from exc
    return tuple((stat.st_ino, stat.st_size, stat.st_mtime_ns) for stat in stats)


@dataclass(frozen=True)
class SequenceFrame:
    index: int
    directory: Path
    state: dict[str, Any]
    signature: tuple[tuple[int, int, int], ...]

    def check_unchanged(self) -> None:
        if _signature(self.directory) != self.signature:
            raise SequencePlaybackError(f"frame {self.index} changed; reopen the sequence")

    def load(self) -> LoadedArchive:
        self.check_unchanged()
        try:
            archive = load_archive(self.directory, require_complete=True)
        except (ManifestError, OSError, ValueError, BadZipFile, EOFError, TypeError) as exc:
            raise SequencePlaybackError(f"invalid sequence frame {self.index}: {exc}") from exc
        self.check_unchanged()
        if archive.legacy or archive.sidecar_config != archive.config:
            raise SequencePlaybackError(f"frame {self.index} requires matching embedded metadata and sidecar")
        if (type(archive.config.get("schema_version")) is not int or archive.config["schema_version"] != 1
                or type(archive.config.get("frame_index")) is not int or archive.config["frame_index"] != self.index
                or not self._matches_document(archive.config)):
            raise SequencePlaybackError(f"frame {self.index} does not match the sequence document")
        return archive

    def _matches_document(self, config: dict) -> bool:
        if any(config.get(key) != self.state[key] for key in FRAME_KEYS if key != "scene"):
            return False
        scene = self.state["scene"]
        if config.get("scene") == scene:
            return True
        # A sequence already at its output path is preserved by the runner.
        # Compare relative GRMHD/catalog/map paths after resolving against it,
        # without requiring the original assets to still exist for playback.
        if not isinstance(scene, dict):
            return False
        return config.get("scene") == resolve_scene_paths(scene, base=self.directory.parent)


@dataclass(frozen=True)
class SequenceDirectory:
    """Snapshot of a sequence's verified completed frames in index order."""

    directory: Path
    status: dict[str, Any]
    frames: tuple[SequenceFrame, ...]
    views: tuple[ViewInfo, ...]

    @property
    def complete(self) -> bool:
        return self.status["state"] == "completed"

    @classmethod
    def open(cls, directory: str | Path) -> SequenceDirectory:
        directory = Path(directory).resolve()
        status = _read_json(directory / SEQUENCE_STATUS_NAME)
        document = _read_json(directory / SEQUENCE_CONFIG_NAME)
        states = document.get("frames")
        count = status.get("n_frames")
        indices = status.get("completed_frames")
        if (type(status.get("state")) is not str or status["state"] not in _STATUS_STATES
                or type(count) is not int or count < 1
                or not isinstance(states, list) or len(states) != count):
            raise SequencePlaybackError("sequence status does not match the frame document")
        if (not isinstance(indices, list)
                or any(type(index) is not int or not 0 <= index < count for index in indices)
                or len(set(indices)) != len(indices)):
            raise SequencePlaybackError("invalid completed frame indices")
        if status["state"] == "completed" and len(indices) != count:
            raise SequencePlaybackError("completed sequence is missing frame indices")

        frames: list[SequenceFrame] = []
        infos: dict[str, ViewInfo] = {}
        for index in sorted(indices):
            state = states[index]
            if not isinstance(state, dict) or not set(FRAME_KEYS) <= set(state):
                raise SequencePlaybackError(f"invalid sequence frame document {index}")
            frame_dir = directory / f"frame_{index:05d}"
            frame = SequenceFrame(index, frame_dir, state, _signature(frame_dir))
            archive = frame.load()
            for view in list_views(archive):
                if view.view_id not in infos or (infos[view.view_id].compatible and not view.compatible):
                    infos[view.view_id] = view if view.compatible else ViewInfo(
                        view.view_id, view.title, view.kind, False, f"frame {index}: {view.reason}",
                    )
            frames.append(frame)
        return cls(directory, status, tuple(frames), tuple(infos.values()))


@dataclass(frozen=True)
class ProjectionPlan:
    kind: str
    units: str | None
    shape: tuple[int, ...]
    bounds: tuple[float, float] | None

    def check(self, result: ProjectionResult) -> None:
        image = result.rgb if result.rgb is not None else result.image
        if (projection_kind(result) != self.kind or result.units != self.units
                or np.asarray(image).shape != self.shape):
            raise SequencePlaybackError("sequence projection changes its mapping, units or shape")


class SequencePlayback:
    """Headless seek/render controller; retains only the selected frame's arrays."""

    def __init__(self, sequence: SequenceDirectory):
        self.sequence = sequence
        self.position = 0
        self._current: LoadedArchive | None = None
        self._plans: dict[str, ProjectionPlan] = {}

    @property
    def frame_index(self) -> int:
        return self.sequence.frames[self.position].index

    def seek(self, position: int) -> LoadedArchive:
        if type(position) is not int or not 0 <= position < len(self.sequence.frames):
            raise SequencePlaybackError("sequence timeline position is out of range")
        frame = self.sequence.frames[position]
        frame.check_unchanged()
        if position != self.position or self._current is None:
            self._current = frame.load()
            self.position = position
        return self._current

    @staticmethod
    def _project(view_id: str, archive: LoadedArchive, *, nd: float, exposure: float) -> ProjectionResult:
        params = {"nd": nd, "exposure": exposure}
        if view_id == "human_eye":
            params.update(live_eye_params(archive))
        result = render_view(view_id, archive, **params)
        if not result.compatible:
            raise SequencePlaybackError(result.reason or "sequence projection is incompatible")
        return result

    def plan(self, view_id: str) -> ProjectionPlan:
        if view_id in self._plans:
            # A changed frame would invalidate a previously scanned intensity range.
            for frame in self.sequence.frames:
                frame.check_unchanged()
            return self._plans[view_id]
        view = next((item for item in self.sequence.views if item.view_id == view_id), None)
        if view is None or not view.compatible:
            raise SequencePlaybackError(view.reason if view is not None else f"unavailable sequence view: {view_id}")
        plan = None
        lo, hi = math.inf, -math.inf
        for frame in self.sequence.frames:
            archive = frame.load()
            try:
                result = self._project(view_id, archive, nd=0.0, exposure=1.0)
                kind = projection_kind(result)
                shape = np.asarray(result.rgb if result.rgb is not None else result.image).shape
                if plan is None:
                    plan = ProjectionPlan(kind, result.units, shape, None)
                plan.check(result)
                bounds = projection_bounds(result)
                if bounds is not None:
                    lo, hi = min(lo, bounds[0]), max(hi, bounds[1])
            except (ValueError, RuntimeError, OSError) as exc:
                raise SequencePlaybackError(f"frame {frame.index}: {exc}") from exc
        if plan is None:
            raise SequencePlaybackError("no completed frames")
        # Even an entirely non-finite numeric sequence uses a fixed range.
        bounds = None if plan.kind != "numeric" else (lo, hi) if lo <= hi else (0.0, 1.0)
        plan = ProjectionPlan(plan.kind, plan.units, plan.shape, bounds)
        for frame in self.sequence.frames:
            frame.check_unchanged()
        self._plans[view_id] = plan
        return plan

    def render(self, view_id: str, *, nd=0.0, exposure=1.0) -> np.ndarray:
        density = resolve_nd(nd)
        exposure = float(exposure)
        if not math.isfinite(exposure) or exposure < 0.0:
            raise SequencePlaybackError("exposure must be finite and non-negative")
        plan = self.plan(view_id)
        archive = self.seek(self.position)
        result = self._project(view_id, archive, nd=density, exposure=exposure)
        plan.check(result)
        return projection_rgb8(result, bounds=plan.bounds)


def _video_encoder(video: str | Path | None) -> tuple[str, Path, str] | None:
    if video is None:
        return None
    target = Path(video).resolve()
    codecs = {".mp4": "libx264", ".webm": "libvpx-vp9"}
    codec = codecs.get(target.suffix.lower())
    if codec is None:
        raise SequencePlaybackError("video output must end in .mp4 or .webm")
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise SequencePlaybackError("video export requires ffmpeg on PATH")
    if target.exists():
        raise SequencePlaybackError(f"video output already exists: {target}")
    return executable, target, codec


def assemble_sequence(
    directory: str | Path,
    output_dir: str | Path,
    *,
    view_id: str,
    nd=0.0,
    exposure=1.0,
    video: str | Path | None = None,
    fps: float = 24.0,
) -> tuple[Path, ...]:
    """Export a complete sequence to fresh PNGs and optionally MP4/WebM.

    Exposure/ND are caller-side fixed controls. One shared intensity range is
    computed before the first PNG. Source archives are never rewritten.
    """
    sequence = SequenceDirectory.open(directory)
    if not sequence.complete:
        raise SequencePlaybackError("PNG/video assembly requires a completed sequence")
    playback = SequencePlayback(sequence)
    return assemble_playback(playback, sequence.frames, output_dir,
        view_id=view_id, nd=nd, exposure=exposure, video=video, fps=fps)


def assemble_playback(playback, frames, output_dir, *, view_id, nd=0.,
                      exposure=1., video=None, fps=24.):
    """Shared renderer/encoder for native archives and validated physical imports."""
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0.0:
        raise SequencePlaybackError("fps must be finite and positive")
    encoder = _video_encoder(video)
    playback.plan(view_id)
    # Validate the mapping and controls before creating output directories.
    playback.seek(0)
    playback.render(view_id, nd=nd, exposure=exposure)
    output = Path(output_dir).resolve()
    if output.exists():
        raise SequencePlaybackError(f"PNG output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    paths: list[Path] = []
    for position, frame in enumerate(frames):
        playback.seek(position)
        rgb = playback.render(view_id, nd=nd, exposure=exposure)
        path = output / f"frame_{frame.index:05d}.png"
        Image.fromarray(rgb).save(path, format="PNG")
        paths.append(path)
    if encoder is not None:
        executable, target, codec = encoder
        target.parent.mkdir(parents=True, exist_ok=True)
        command = [
            executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
            "-framerate", f"{fps:g}", "-start_number", "0",
            "-i", str(output / "frame_%05d.png"), "-c:v", codec,
            # Chroma 4:2:0 requires even video dimensions; PNGs stay untouched.
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", str(target),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise SequencePlaybackError(f"ffmpeg encoding failed: {exc.stderr or exc.returncode}") from exc
    return tuple(paths)
