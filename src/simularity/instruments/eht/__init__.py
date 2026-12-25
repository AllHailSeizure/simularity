"""230 GHz VLBI instrument layer: visibilities, closure phases and beams.

Complex visibilities are direct Fourier samples of a calibrated Stokes
*I* image. A 20 μas circular Gaussian preview is provided only as a
visual companion to the visibility-amplitude and closure-phase
comparison.
"""

from simularity.instruments.eht.beam import (
    NOMINAL_BEAM_FWHM_UAS,
    convolve_circular_gaussian,
    gaussian_beam_sigma_pixels,
    uas_to_radians,
)
from simularity.instruments.eht.closure import (
    apply_station_phases,
    closure_phase,
    scan_closure_phases,
    triangle_closure_phases,
    wrap_phase,
)
from simularity.instruments.eht.data import (
    VisibilityRecord,
    VisibilityTable,
    read_visibility_csv,
    scan_records,
)
from simularity.instruments.eht import provenance
from simularity.instruments.eht.visibility import (
    ImageGrid,
    analytic_ring_visibility,
    image_grid_from_arrays,
    ring_null_baselines_lambda,
    rotate_sky,
    sample_visibility,
    sample_visibility_glambda,
    sky_coords_from_calibrated,
    visibility_amplitudes,
)

__all__ = [
    "ImageGrid",
    "NOMINAL_BEAM_FWHM_UAS",
    "VisibilityRecord",
    "VisibilityTable",
    "analytic_ring_visibility",
    "apply_station_phases",
    "closure_phase",
    "convolve_circular_gaussian",
    "gaussian_beam_sigma_pixels",
    "image_grid_from_arrays",
    "provenance",
    "read_visibility_csv",
    "ring_null_baselines_lambda",
    "rotate_sky",
    "sample_visibility",
    "sample_visibility_glambda",
    "scan_closure_phases",
    "scan_records",
    "sky_coords_from_calibrated",
    "triangle_closure_phases",
    "uas_to_radians",
    "visibility_amplitudes",
    "wrap_phase",
]
