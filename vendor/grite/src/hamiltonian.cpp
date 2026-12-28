#include "simularity/hamiltonian.hpp"

#include <cmath>
#include <stdexcept>

namespace simularity {

void hamiltonian_rhs_metric(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& p_cov,
    Vec4& dx,
    Vec4& dp
) {
    Mat4 ginv{};
    Tensor3 dginv{};
    inverse_metric_and_derivatives(geometry, x, y, z, ginv, dginv);
    dx = matvec(ginv, p_cov);
    for (int mu = 0; mu < 4; ++mu) {
        const Vec4 tmp = matvec(dginv[mu], p_cov);
        dp[mu] = -0.5 * dot4(p_cov, tmp);
    }
}

HamiltonianRhs hamiltonian_rhs(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    double p_t,
    double p_x,
    double p_y,
    double p_z
) {
    if (geometry.flat()) {
        return HamiltonianRhs{-p_t, p_x, p_y, p_z, 0.0, 0.0, 0.0, 0.0};
    }
    const double r = kerr_radius(x, y, z, geometry.a);
    if (r == 0.0) {
        throw std::invalid_argument("Cartesian Kerr-Schild metric is singular at the Kerr ring r = 0");
    }
    const double M = geometry.M;
    const double a = geometry.a;
    const double q2 = geometry.charge * geometry.charge;
    double drx;
    double dry;
    double drz;
    if (a == 0.0) {
        drx = x / r;
        dry = y / r;
        drz = z / r;
    } else {
        const double tmp = x * x + y * y + z * z - a * a;
        const double scale = std::hypot(tmp, 2.0 * a * z);
        drx = x * r / scale;
        dry = y * r / scale;
        drz = z * (scale + x * x + y * y + z * z + a * a) / (2.0 * r * scale);
    }
    const double polar = r * r * r * r + a * a * z * z;
    const double numer = (2.0 * M * r - q2) * r * r;
    const double two_h = numer / polar;
    const double denom = r * r + a * a;
    const double ell_x = (r * x + a * y) / denom;
    const double ell_y = (r * y - a * x) / denom;
    const double ell_z = z / r;
    const double ell_dot_p = -p_t + ell_x * p_x + ell_y * p_y + ell_z * p_z;
    const double two_h_ell_p = two_h * ell_dot_p;
    HamiltonianRhs out{};
    out.dT = -p_t + two_h_ell_p;
    out.dx = p_x - two_h_ell_p * ell_x;
    out.dy = p_y - two_h_ell_p * ell_y;
    out.dz = p_z - two_h_ell_p * ell_z;
    const double d_numer_dr = 6.0 * M * r * r - 2.0 * q2 * r;
    const double d_polar_dr = 4.0 * r * r * r;
    const double d_two_h_dr = (d_numer_dr * polar - numer * d_polar_dr) / (polar * polar);
    const double d_two_h_dz = -numer * (2.0 * a * a * z) / (polar * polar);
    const double dH[3] = {
        0.5 * d_two_h_dr * drx,
        0.5 * d_two_h_dr * dry,
        0.5 * (d_two_h_dr * drz + d_two_h_dz),
    };
    const double dr[3] = {drx, dry, drz};
    double dp_spatial[3];
    for (int i = 0; i < 3; ++i) {
        const double d_denom = 2.0 * r * dr[i];
        const double d_ell_x =
            ((dr[i] * x + (i == 0 ? r : 0.0) + (i == 1 ? a : 0.0)) * denom - (r * x + a * y) * d_denom)
            / (denom * denom);
        const double d_ell_y =
            ((dr[i] * y + (i == 1 ? r : 0.0) - (i == 0 ? a : 0.0)) * denom - (r * y - a * x) * d_denom)
            / (denom * denom);
        const double d_ell_z = (((i == 2) ? r : 0.0) - z * dr[i]) / (r * r);
        const double dell_dot_p = d_ell_x * p_x + d_ell_y * p_y + d_ell_z * p_z;
        dp_spatial[i] = dH[i] * ell_dot_p * ell_dot_p + two_h * ell_dot_p * dell_dot_p;
    }
    out.dp_T = 0.0;
    out.dp_x = dp_spatial[0];
    out.dp_y = dp_spatial[1];
    out.dp_z = dp_spatial[2];
    return out;
}

HamiltonianState pack_state(double T, double x, double y, double z, const Vec4& p_cov) {
    return HamiltonianState{T, x, y, z, p_cov[0], p_cov[1], p_cov[2], p_cov[3]};
}

double kerr_radius_of(const Geometry& geometry, const HamiltonianState& state) {
    return kerr_radius(state.x, state.y, state.z, geometry.a);
}

EventSpec radius_event(const Geometry& geometry, double radius, double direction, std::string name) {
    EventSpec event;
    event.direction = direction;
    event.terminal = true;
    event.name = std::move(name);
    event.fn = [geometry, radius](double, const double* state) {
        return kerr_radius(state[1], state[2], state[3], geometry.a) - radius;
    };
    return event;
}

template IntegrationResult integrate_hamiltonian<NullObserver>(
    const Geometry&,
    const HamiltonianState&,
    const IntegrateOptions&,
    const std::vector<EventSpec>&,
    NullObserver&
);

}  // namespace simularity
