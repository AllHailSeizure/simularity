"""Small on-disk sequence snapshots, using the actual archive writer."""

import json
from pathlib import Path

from simularity.manifest import write_archive
from simularity.sequence.generate import frame_from_bl


def write_sequence(directory, frames, *, state="completed", completed=None):
    directory = Path(directory)
    directory.mkdir()
    states = [frame_from_bl(phi=0.1 * index) for index in range(len(frames))]
    for index, ((fields, capabilities), frame) in enumerate(zip(frames, states)):
        target = directory / f"frame_{index:05d}"
        target.mkdir()
        config = {
            "schema_version": 1, "frame_index": index, **frame,
            "size": 2, "fov": 60.0, "yaw": 0.0, "backend": "python",
            "rtol": 1e-10, "atol": 1e-12, "workers": 1,
            "provenance": {"package": "simularity", "version": "0.3.0", "commit": "fixture"},
        }
        write_archive(target / "fields.npz", fields, config, capabilities=capabilities)
        (target / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "sequence.json").write_text(
        json.dumps({"schema_version": 1, "frames": states}), encoding="utf-8",
    )
    (directory / "sequence_status.json").write_text(json.dumps({
        "schema_version": 1, "state": state, "n_frames": len(frames),
        "completed_frames": list(range(len(frames))) if completed is None else completed,
    }), encoding="utf-8")
    return directory
