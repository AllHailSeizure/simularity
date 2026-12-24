#include "simularity/transfer_units.hpp"

#include <cmath>
#include <stdexcept>

namespace simularity {
namespace {

void require_finite(double value, const char* message) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(message);
    }
}

}  // namespace

double gravitational_radius_cm(double mass_g) {
    require_finite(mass_g, "unit-conversion parameters must be finite");
    if (mass_g <= 0.0) {
        throw std::invalid_argument("mass must be positive");
    }
    return kGCgs * mass_g / (kCCmS * kCCmS);
}

double gravitational_radius_cm_from_msun(double mass_msun) {
    require_finite(mass_msun, "unit-conversion parameters must be finite");
    if (mass_msun <= 0.0) {
        throw std::invalid_argument("mass must be positive");
    }
    return gravitational_radius_cm(mass_msun * kMSunG);
}

double length_unit_cm(double r_g_cm, double geometric_mass) {
    require_finite(r_g_cm, "unit-conversion parameters must be finite");
    require_finite(geometric_mass, "unit-conversion parameters must be finite");
    if (r_g_cm <= 0.0) {
        throw std::invalid_argument("gravitational radius must be positive");
    }
    if (geometric_mass <= 0.0) {
        throw std::invalid_argument("geometric mass must be positive");
    }
    return r_g_cm / geometric_mass;
}

double affine_step_cgs(
    double dlam_geom, double r_g_cm, double geometric_mass, double nu_unit_hz
) {
    require_finite(dlam_geom, "unit-conversion parameters must be finite");
    require_finite(r_g_cm, "unit-conversion parameters must be finite");
    require_finite(geometric_mass, "unit-conversion parameters must be finite");
    require_finite(nu_unit_hz, "unit-conversion parameters must be finite");
    if (dlam_geom < 0.0) {
        throw std::invalid_argument("affine step must be non-negative");
    }
    if (nu_unit_hz <= 0.0) {
        throw std::invalid_argument("frequency unit must be positive");
    }
    return length_unit_cm(r_g_cm, geometric_mass) * dlam_geom / nu_unit_hz;
}

double jansky_from_cgs(double flux_cgs) {
    require_finite(flux_cgs, "unit-conversion parameters must be finite");
    return flux_cgs / kJyCgs;
}

}  // namespace simularity
