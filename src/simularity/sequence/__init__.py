"""Pure ingoing Kerr-Schild multi-frame sequence states and generators.

Each stored frame is locked as
``(T, x, y, z, u_ks, e1_ks, e2_ks, e3_ks, scene)``. Boyer-Lindquist
kinematic sweeps convert exterior cameras into that KS state. Fast-light
movies attach a time-ordered GRMHD dump path to each frame scene.
"""

from simularity.schemas import load_sequence_schema, sequence_schema_text
from simularity.sequence.generate import (
    azimuth_samples,
    azimuth_sweep,
    frame_from_bl,
    frame_from_observer,
    grmhd_fast_light_sequence,
    inclination_samples,
    inclination_sweep,
    orbit_pan,
    spin_sweep,
)
from simularity.sequence.schema import (
    FRAME_KEYS,
    SEQUENCE_SCHEMA_VERSION,
    SequenceError,
    dumps_sequence,
    parse_sequence_json,
    validate_frame,
    validate_scene,
    validate_sequence,
)
from simularity.sequence.state import (
    TETRAD_ATOL,
    check_sequence_tetrads,
    check_tetrad_orthonormal,
    scene_geometry,
    tetrad_gram,
    tetrad_residual,
)

__all__ = [
    "FRAME_KEYS",
    "SEQUENCE_SCHEMA_VERSION",
    "SequenceError",
    "TETRAD_ATOL",
    "azimuth_samples",
    "azimuth_sweep",
    "check_sequence_tetrads",
    "check_tetrad_orthonormal",
    "dumps_sequence",
    "frame_from_bl",
    "frame_from_observer",
    "grmhd_fast_light_sequence",
    "inclination_samples",
    "inclination_sweep",
    "load_sequence_schema",
    "orbit_pan",
    "parse_sequence_json",
    "scene_geometry",
    "sequence_schema_text",
    "spin_sweep",
    "tetrad_gram",
    "tetrad_residual",
    "validate_frame",
    "validate_scene",
    "validate_sequence",
]
