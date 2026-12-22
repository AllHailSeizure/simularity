#include "simularity/constants.hpp"

#include "simularity/charts.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace simularity {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool exact_axis(double x, double y) { return x == 0.0 && y == 0.0; }

Vec3 radius_gradient(const Geometry& geometry, double x, double y, double z, double r) {
    if (geometry.a == 0.0) {
        return Vec3{x / r, y / r, z / r};
    }
    const double tmp = x * x + y * y + z * z - geometry.a * geometry.a;
    const double scale = std::hypot(tmp, 2.0 * geometry.a * z);
    return Vec3{
        x * r / scale,
        y * r / scale,
        z * (scale + x * x + y * y + z * z + geometry.a * geometry.a) / (2.0 * r * scale),
    };
}

std::pair<double, double> carter_from_state(
    double a, double E, double L, double p_theta, double sin_theta
) {
    if (sin_theta == 0.0) {
        if (L != 0.0) {
            throw std::invalid_argument("nonzero L at the pole");
        }
        sin_theta = 1e-300;
    }
    const double term = L / sin_theta - a * E * sin_theta;
    const double K = p_theta * p_theta + term * term;
    const double Q = K - (L - a * E) * (L - a * E);
    return {Q, K};
}

}  // namespace

BLColatitude bl_colatitude(const Geometry& geometry, double x, double y, double z) {
    const double r = kerr_radius(x, y, z, geometry.a);
    if (r == 0.0) {
        throw std::invalid_argument("colatitude is undefined at the Kerr ring r = 0");
    }
    if (exact_axis(x, y)) {
        return BLColatitude{r, z >= 0.0 ? 0.0 : kPi, 0.0};
    }
    const double sin_th = std::sqrt((x * x + y * y) / (r * r + geometry.a * geometry.a));
    const double cos_th = std::max(-1.0, std::min(1.0, z / r));
    const double theta = std::atan2(sin_th, cos_th);
    return BLColatitude{r, theta, sin_th};
}

CartesianConstants constants_from_ks(
    const Geometry& geometry, double x, double y, double z, const Vec4& p_cov
) {
    const BLColatitude bl = bl_colatitude(geometry, x, y, z);
    CartesianConstants out{};
    out.r = bl.r;
    out.theta = bl.theta;
    out.E = killing_energy(p_cov);
    out.L = axial_angular_momentum(p_cov, x, y);
    const Mat4 ginv = inverse_metric(geometry, x, y, z);
    const Vec4 velocity = matvec(ginv, p_cov);
    out.null_residual = dot4(p_cov, velocity);
    if (bl.r == 0.0) {
        throw std::invalid_argument("constants are undefined at the Kerr ring r = 0");
    }
    if (geometry.flat() && bl.r == 0.0) {
        throw std::invalid_argument("flat-space constants need a nonzero radius");
    }
    const Vec3 dr = radius_gradient(geometry, x, y, z, bl.r);
    const double dr_dlam = dr[0] * velocity[1] + dr[1] * velocity[2] + dr[2] * velocity[3];
    const bool on_axis = exact_axis(x, y);
    const double cos_th = !on_axis ? std::cos(bl.theta) : (z >= 0.0 ? 1.0 : -1.0);
    const double sigma = bl.r * bl.r + geometry.a * geometry.a * cos_th * cos_th;
    if (geometry.flat()) {
        out.p_r = dr_dlam;
    } else {
        const double delta = geometry.delta(bl.r);
        if (delta == 0.0) {
            throw std::invalid_argument("radial momentum is singular on a horizon");
        }
        out.p_r = sigma * dr_dlam / delta;
    }
    out.on_axis = on_axis;
    if (on_axis) {
        const double transverse = std::hypot(velocity[1], velocity[2]);
        const double dtheta = transverse / std::sqrt(bl.r * bl.r + geometry.a * geometry.a);
        out.p_theta = sigma * dtheta;
        out.phi = std::nullopt;
        if (out.L != 0.0 && std::fabs(out.L) > 1e-12 * std::max(1.0, std::fabs(out.E))) {
            throw std::invalid_argument("nonzero axial momentum on the spin axis");
        }
        out.L = 0.0;
    } else {
        const double psi = std::atan2(bl.r * y - geometry.a * x, bl.r * x + geometry.a * y);
        const double cos_psi = std::cos(psi);
        const double sin_psi = std::sin(psi);
        const double dx_dth = (bl.r * cos_psi - geometry.a * sin_psi) * cos_th;
        const double dy_dth = (bl.r * sin_psi + geometry.a * cos_psi) * cos_th;
        const double dz_dth = -bl.r * bl.sin_theta;
        out.p_theta = p_cov[1] * dx_dth + p_cov[2] * dy_dth + p_cov[3] * dz_dth;
        out.phi = psi + (geometry.flat() ? 0.0 : delta_phi(geometry, bl.r));
    }
    const double sine = (on_axis || bl.sin_theta == 0.0) ? 1e-300 : bl.sin_theta;
    const auto [Q, K] = carter_from_state(geometry.a, out.E, out.L, out.p_theta, sine);
    out.Q = Q;
    out.K = K;
    return out;
}

}  // namespace simularity
