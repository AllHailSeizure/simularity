#include "simularity/sky.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& message) {
    if (!cond) {
        ++g_failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

void check_near(double got, double expected, double tol, const std::string& message) {
    if (!(std::fabs(got - expected) <= tol)) {
        ++g_failures;
        std::cerr << "FAIL: " << message << " got " << got << " expected " << expected << "\n";
    }
}

}  // namespace

int main() {
    using namespace simularity;

    std::vector<double> pixels(4 * 8 * 3, 0.0);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 8; ++x) {
            pixels[(static_cast<size_t>(y) * 8 + x) * 3 + 1] = static_cast<double>(x + 8 * y);
        }
    }
    const double ra = 0.0;
    const double dec = 90.0;
    double sampled[3] = {0.0, 0.0, 0.0};
    sample_equirectangular_xyz(pixels.data(), 4, 8, true, &ra, &dec, 1, sampled, 1);
    check(std::isfinite(sampled[1]), "polar sample is finite");

    const double seam_ra = std::nextafter(157.5, std::numeric_limits<double>::infinity());
    const double south_pole = -90.0;
    sample_equirectangular_xyz(pixels.data(), 4, 8, true, &seam_ra, &south_pole, 1, sampled, 1);
    check_near(sampled[1], 24.0, 1e-12, "rounded wrap at final row samples column zero");

    for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
        for (bool invalid_ra : {true, false}) {
            for (int workers : {1, 2}) {
                const double ra_bad[2] = {0.0, invalid_ra ? invalid : 0.0};
                const double dec_bad[2] = {0.0, invalid_ra ? 0.0 : invalid};
                double bad_out[6] = {};
                bool threw = false;
                try {
                    sample_equirectangular_xyz(
                        pixels.data(), 4, 8, true, ra_bad, dec_bad, 2, bad_out, workers
                    );
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                check(threw, "non-finite sky coordinate throws");
            }
        }
    }

    double xyz[3] = {0.2, 0.5, 0.3};
    double g = 1.0;
    double shifted[3] = {0.0, 0.0, 0.0};
    scale_sky_xyz_batch(xyz, &g, 1, nullptr, shifted, 1);
    check_near(shifted[0], xyz[0], 0.0, "g=1 preserves X");
    check_near(shifted[1], xyz[1], 0.0, "g=1 preserves Y");
    check_near(shifted[2], xyz[2], 0.0, "g=1 preserves Z");

    double bb1[3];
    double bb2[3];
    shifted_blackbody_xyz(3000.0, 1.0, bb1);
    shifted_blackbody_xyz(3000.0, 2.0, bb2);
    check(bb1[1] > 0.0, "unshifted blackbody Y is positive");
    check(bb2[1] / bb1[1] > 16.0, "Liouville Y ratio exceeds naive g^4");

    const double corners[4][3] = {
        {0.995, -0.07, -0.07},
        {0.995, 0.07, -0.07},
        {0.995, 0.07, 0.07},
        {0.995, -0.07, 0.07},
    };
    check(spherical_quad_area(corners) > 0.0, "compact sky quad has positive area");

    // 1x1 camera looking at +x with a star on the optical axis.
    const double corner_sky[12] = {
        1.0, -0.1, -0.1,
        1.0, 0.1, -0.1,
        1.0, -0.1, 0.1,
        1.0, 0.1, 0.1,
    };
    double normed[12];
    for (int i = 0; i < 4; ++i) {
        const double n = std::sqrt(
            corner_sky[3 * i] * corner_sky[3 * i] + corner_sky[3 * i + 1] * corner_sky[3 * i + 1]
            + corner_sky[3 * i + 2] * corner_sky[3 * i + 2]
        );
        normed[3 * i] = corner_sky[3 * i] / n;
        normed[3 * i + 1] = corner_sky[3 * i + 1] / n;
        normed[3 * i + 2] = corner_sky[3 * i + 2] / n;
    }
    const double star[3] = {1.0, 0.0, 0.0};
    const double flux[1] = {2.5};
    double intensity[1] = {0.0};
    project_stars_quads(star, flux, 1, normed, 1, 1, intensity, 1);
    double quad[4][3];
    for (int i = 0; i < 4; ++i) {
        quad[i][0] = normed[3 * i];
        quad[i][1] = normed[3 * i + 1];
        quad[i][2] = normed[3 * i + 2];
    }
    const double area = spherical_quad_area(quad);
    check_near(intensity[0] * area, 2.5, 1e-12, "on-axis star recovers catalog flux");

    bool sample_threw = false;
    try {
        const double bad_vectors[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double bad_out[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        sample_equirectangular_vectors(pixels.data(), 4, 8, true, bad_vectors, 2, bad_out, 2);
    } catch (const std::invalid_argument&) {
        sample_threw = true;
    }
    check(sample_threw, "zero vector sampling with two workers throws");

    bool project_threw = false;
    try {
        const double bad_star[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double bad_flux[2] = {1.0, 1.0};
        double bad_intensity[1] = {0.0};
        project_stars_quads(bad_star, bad_flux, 2, normed, 1, 1, bad_intensity, 2);
    } catch (const std::invalid_argument&) {
        project_threw = true;
    }
    check(project_threw, "zero star direction with workers throws");

    if (g_failures != 0) {
        std::cerr << g_failures << " sky checks failed\n";
        return 1;
    }
    return 0;
}
