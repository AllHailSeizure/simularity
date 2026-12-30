"""Imported frame collections, independent of simulation/execution state."""

from __future__ import annotations

from dataclasses import dataclass
import math


from .observables import SpectralImage
from simularity.viewer.display import projection_rgb8


@dataclass(frozen=True)
class ImportedFrame:
    image: SpectralImage
    index: int
    time_s: float | None = None


class ImportedPlayback:
    """The same projection and PNG/video assembly path used by native playback.

    Ordering is explicit and independent of filename. A camera sweep is labelled
    as such; physical simulation timestamps are never fabricated from frame index.
    """

    def __init__(self, frames, *, timeline="camera_sweep"):
        items = tuple(frames)
        if not items or timeline not in ("camera_sweep", "physical_time"):
            raise ValueError("nonempty frame collection and timeline kind required")
        if any(type(f.index) is not int for f in items) or [
            f.index for f in items
        ] != list(range(len(items))):
            raise ValueError("frame indices must be consecutive in declared order")
        if timeline == "physical_time":
            times = [f.time_s for f in items]
            if any(
                type(t) not in (float, int) or not math.isfinite(t) or t < 0
                for t in times
            ):
                raise ValueError(
                    "physical sequence needs explicit finite timestamps in seconds"
                )
            if any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError("physical timestamps must be strictly increasing")
        elif any(f.time_s is not None for f in items):
            raise ValueError("camera sweep must not be labelled as physical time")
        reference = items[0].image

        def signature(i):
            return (
                i.shape,
                i.frequency_hz,
                i.fov_m,
                i.radius_m,
                i.r_g_cm,
                i.mass_geom,
                i.distance_cm,
            )

        if any(signature(f.image) != signature(reference) for f in items):
            raise ValueError(
                "imported frames change image geometry, calibration, or frequency"
            )
        self.frames = items
        self.timeline = timeline
        self.position = 0
        self._bounds = {}

    @property
    def frame_index(self):
        return self.frames[self.position].index

    def seek(self, position):
        if type(position) is not int or not 0 <= position < len(self.frames):
            raise ValueError("invalid sequence position")
        self.position = position
        return self.frames[position].image

    def plan(self, view_id="imported_intensity"):
        if view_id in self._bounds:
            return self._bounds[view_id]
        lo, hi = math.inf, -math.inf
        for frame in self.frames:
            result = frame.image.project(view_id).image
            lo = min(lo, float(result.min()))
            hi = max(hi, float(result.max()))
        self._bounds[view_id] = (lo, hi)
        return self._bounds[view_id]

    def render(self, view_id="imported_intensity", *, nd=0.0, exposure=1.0):
        # The incoming image is a physical radio intensity; no claim of human-eye response.
        if nd != 0:
            raise ValueError(
                "neutral-density/eye filter not supported for imported radio intensity"
            )
        lo, hi = self.plan(view_id)
        return projection_rgb8(
            self.frames[self.position].image.project(view_id, exposure=exposure),
            bounds=(lo, hi),
        )


def assemble_imported(
    playback,
    output_dir,
    *,
    view_id="imported_intensity",
    exposure=1.0,
    video=None,
    fps=24.0,
):
    """Use existing deterministic PNG/ffmpeg assembly without fake native archives."""
    from simularity.viewer.sequence import assemble_playback

    return assemble_playback(
        playback,
        playback.frames,
        output_dir,
        view_id=view_id,
        exposure=exposure,
        video=video,
        fps=fps,
    )
