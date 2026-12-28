#include "simularity/charts.hpp"

#include <cmath>
#include <stdexcept>

namespace simularity {
namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

bool exact_pole(double theta) { return theta <= 0.0 || theta >= kPi; }

BLEmbedding bl_embedding(const Geometry& geometry, double r, double theta, double phi) {
    const double psi = geometry.flat() ? phi : phi - delta_phi(geometry, r);
    if (exact_pole(theta)) {
        return BLEmbedding{0.0, 0.0, theta <= 0.0 ? r : -r, psi};
    }
    const double sin_th = std::sin(theta);
    const double cos_th = std::cos(theta);
    const double cos_psi = std::cos(psi);
    const double sin_psi = std::sin(psi);
    return BLEmbedding{
        (r * cos_psi - geometry.a * sin_psi) * sin_th,
        (r * sin_psi + geometry.a * cos_psi) * sin_th,
        r * cos_th,
        psi,
    };
}

KSEvent bl_to_ks(const Geometry& geometry, const BLEvent& event) {
    if (!geometry.flat()) {
        check_exterior(geometry.M, geometry.a, event.r, geometry.charge);
    } else if (event.r <= 0.0) {
        throw std::invalid_argument("flat-space radius must be positive");
    }
    if (!(event.theta >= 0.0 && event.theta <= kPi)) {
        throw std::invalid_argument("colatitude must lie in [0, π]");
    }
    const BLEmbedding emb = bl_embedding(geometry, event.r, event.theta, event.phi);
    return KSEvent{event.t + time_shift(geometry, event.r), emb.x, emb.y, emb.z};
}

BLEvent ks_to_bl(const Geometry& geometry, const KSEvent& event) {
    const double r = kerr_radius(event.x, event.y, event.z, geometry.a);
    if (!geometry.flat()) {
        check_exterior(geometry.M, geometry.a, r, geometry.charge);
    } else if (r <= 0.0) {
        throw std::invalid_argument("flat-space radius must be positive");
    }
    if (event.x == 0.0 && event.y == 0.0) {
        throw std::invalid_argument("Boyer-Lindquist azimuth is undefined on the spin axis");
    }
    const double sin_th =
        std::sqrt((event.x * event.x + event.y * event.y) / (r * r + geometry.a * geometry.a));
    const double cos_th = std::max(-1.0, std::min(1.0, event.z / r));
    const double theta = std::atan2(sin_th, cos_th);
    const double psi = std::atan2(r * event.y - geometry.a * event.x, r * event.x + geometry.a * event.y);
    const double phi = psi + (geometry.flat() ? 0.0 : delta_phi(geometry, r));
    const double t = event.T - time_shift(geometry, r);
    return BLEvent{t, r, theta, phi};
}

Mat4 jacobian_bl_to_ks(const Geometry& geometry, double r, double theta, double phi) {
    double psi = phi;
    double dpsi_dr = 0.0;
    double dT_dr = 0.0;
    if (geometry.flat()) {
        psi = phi;
    } else {
        check_exterior(geometry.M, geometry.a, r, geometry.charge);
        psi = phi - delta_phi(geometry, r);
        dpsi_dr = geometry.a / geometry.delta(r);
        dT_dr = time_shift_derivative(geometry, r);
    }
    if (exact_pole(theta)) {
        throw std::invalid_argument("Boyer-Lindquist Jacobian is singular on the spin axis");
    }
    const double sin_th = std::sin(theta);
    const double cos_th = std::cos(theta);
    const double cos_psi = std::cos(psi);
    const double sin_psi = std::sin(psi);
    const double x = (r * cos_psi - geometry.a * sin_psi) * sin_th;
    const double y = (r * sin_psi + geometry.a * cos_psi) * sin_th;
    Mat4 jac{};
    jac[0][0] = 1.0;
    jac[0][1] = dT_dr;
    jac[1][1] = sin_th * cos_psi - y * dpsi_dr;
    jac[1][2] = (r * cos_psi - geometry.a * sin_psi) * cos_th;
    jac[1][3] = -y;
    jac[2][1] = sin_th * sin_psi + x * dpsi_dr;
    jac[2][2] = (r * sin_psi + geometry.a * cos_psi) * cos_th;
    jac[2][3] = x;
    jac[3][1] = cos_th;
    jac[3][2] = -r * sin_th;
    return jac;
}

Mat4 jacobian_ks_to_bl(const Geometry& geometry, const KSEvent& event) {
    const BLEvent bl = ks_to_bl(geometry, event);
    return invert4(jacobian_bl_to_ks(geometry, bl.r, bl.theta, bl.phi));
}

Vec4 transform_vector_bl_to_ks(const Mat4& jacobian, const Vec4& vector) {
    return matvec(jacobian, vector);
}

Vec4 transform_vector_ks_to_bl(const Mat4& jacobian, const Vec4& vector) {
    return solve4(jacobian, vector);
}

Vec4 transform_covector_bl_to_ks(const Mat4& jacobian, const Vec4& covector) {
    return solve4(transpose(jacobian), covector);
}

Vec4 transform_covector_ks_to_bl(const Mat4& jacobian, const Vec4& covector) {
    return matvec(transpose(jacobian), covector);
}

bool chart_is_ill_conditioned(const Geometry& geometry, double r, double theta) {
    if (exact_pole(theta) || std::fabs(std::sin(theta)) < POLE_SIN_LIMIT) {
        return true;
    }
    if (geometry.flat()) {
        return false;
    }
    return (r - geometry.outer_horizon()) < HORIZON_GAP_LIMIT * std::max(geometry.M, 1.0);
}

}  // namespace simularity
