#include "simularity/disc.hpp"

#include <algorithm>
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

void require_uncharged_kerr(double charge) {
    require_finite(charge, "disc parameters must be finite");
    if (charge != 0.0) {
        throw std::invalid_argument("thin disc requires charge == 0");
    }
}

void require_spin(double a_star) {
    require_finite(a_star, "disc parameters must be finite");
    if (std::fabs(a_star) >= 1.0) {
        throw std::invalid_argument("a_star must lie in (-1, 1)");
    }
}

double r_isco(double M, double a_star) {
    require_finite(M, "disc parameters must be finite");
    require_spin(a_star);
    if (M <= 0.0) {
        throw std::invalid_argument("ISCO requires positive mass");
    }
    double z1 = 1.0
        + std::cbrt(1.0 - a_star * a_star) * (std::cbrt(1.0 + a_star) + std::cbrt(1.0 - a_star));
    // Cube-root roundoff can push z1 a few ulps above the Schwarzschild value 3.
    z1 = std::min(z1, 3.0);
    const double z2 = std::sqrt(3.0 * a_star * a_star + z1 * z1);
    const double offset = std::sqrt(std::max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)));
    if (a_star >= 0.0) {
        return M * (3.0 + z2 - offset);
    }
    return M * (3.0 + z2 + offset);
}

CircularVelocity circular_equatorial_velocity(double M, double a, double r) {
    require_finite(M, "circular disc orbits require finite parameters");
    require_finite(a, "circular disc orbits require finite parameters");
    require_finite(r, "circular disc orbits require finite parameters");
    if (M <= 0.0) {
        throw std::invalid_argument("circular disc orbits require positive mass");
    }
    if (r <= 0.0) {
        throw std::invalid_argument("circular disc orbits require positive radius");
    }
    const double sqrt_m = std::sqrt(M);
    const double sqrt_r = std::sqrt(r);
    const double r32 = r * sqrt_r;
    const double radicand = r32 - 3.0 * M * sqrt_r + 2.0 * a * sqrt_m;
    if (radicand <= 0.0) {
        throw std::invalid_argument("circular equatorial orbit does not exist at this radius");
    }
    const double root = std::sqrt(radicand);
    const double r34 = std::sqrt(r32);
    CircularVelocity velocity;
    velocity.u_t = (r32 + a * sqrt_m) / (r34 * root);
    velocity.u_phi = sqrt_m / (r34 * root);
    return velocity;
}

Vec4 ks_disc_four_velocity(const Geometry& geometry, double x, double y) {
    require_uncharged_kerr(geometry.charge);
    if (geometry.flat()) {
        throw std::invalid_argument("thin disc requires a black hole");
    }
    const double r = kerr_radius(x, y, 0.0, geometry.a);
    const CircularVelocity velocity = circular_equatorial_velocity(geometry.M, geometry.a, r);
    return Vec4{velocity.u_t, -y * velocity.u_phi, x * velocity.u_phi, 0.0};
}

ThinDisc::ThinDisc(double M_, double a_star_, double r_out_, double charge_)
    : M(M_), a_star(a_star_), r_out(r_out_), charge(charge_) {
    require_finite(M, "disc parameters must be finite");
    require_finite(a_star, "disc parameters must be finite");
    require_finite(r_out, "disc parameters must be finite");
    require_finite(charge, "disc parameters must be finite");
    require_uncharged_kerr(charge);
    require_spin(a_star);
    if (M <= 0.0) {
        throw std::invalid_argument("thin disc requires positive mass");
    }
    if (r_out <= r_isco()) {
        throw std::invalid_argument("r_out must lie outside the ISCO");
    }
}

}  // namespace simularity
