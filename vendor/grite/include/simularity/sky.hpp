#pragma once

namespace simularity {

// Equirectangular bilinear CIE XYZ (or stored linear RGB) lookup.
// pixels is row-major (height, width, 3). ra_deg/dec_deg and out_xyz have
// length n and 3n respectively.
void sample_equirectangular_xyz(
    const double* pixels,
    int height,
    int width,
    bool ra_increases_left,
    const double* ra_deg,
    const double* dec_deg,
    int n,
    double* out_xyz,
    int workers = 1
);

void sample_equirectangular_vectors(
    const double* pixels,
    int height,
    int width,
    bool ra_increases_left,
    const double* vectors,
    int n,
    double* out_xyz,
    int workers = 1
);

// Liouville / Planck CIE shift of linear XYZ radiance.
// background_teff_k may be null, in which case T_eff is inferred from chromaticity.
void scale_sky_xyz_batch(
    const double* xyz,
    const double* g,
    int n,
    const double* background_teff_k,
    double* out_xyz,
    int workers = 1
);

void shifted_blackbody_xyz(double temperature_k, double g, double out_xyz[3]);

void star_observed_xyz(
    double temperature_k, double g, double flux, double delta_omega_sr, double out_xyz[3]
);

double spherical_triangle_area(const double a[3], const double b[3], const double c[3]);
double spherical_quad_area(const double corners[4][3]);
void quad_solid_angle_grid(
    const double* corner_sky, int height, int width, double* omega, int workers = 1,
    const double* valid_pixels = nullptr
);

// Flux-conserving star deposition onto source-quad pixels.
// corner_sky is (height+1, width+1, 3); intensity is (height, width).
void project_stars_quads(
    const double* star_vectors,
    const double* star_flux,
    int n_stars,
    const double* corner_sky,
    int height,
    int width,
    double* intensity,
    int workers = 1,
    const double* valid_pixels = nullptr
);

}  // namespace simularity
