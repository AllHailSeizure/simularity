#include "simularity/jet.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace simularity {
namespace {
constexpr double kPi = 3.14159265358979323846;

double smoothstep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

Vec4 project(Vec4 v, const Vec4& observer, const Mat4& g) {
    const double coefficient = dot4(v, matvec(g, observer));
    for (int i = 0; i < 4; ++i) {
        v[i] += coefficient * observer[i];
    }
    return v;
}

Vec4 normalize(Vec4 v, const Mat4& g) {
    const double norm = std::sqrt(dot4(v, matvec(g, v)));
    for (double& value : v) {
        value /= norm;
    }
    return v;
}
}  // namespace

void ParabolicJetPlasma::validate() const {
    if (geometry.flat() || geometry.charge != 0.0 || geometry.extremal()) {
        throw std::invalid_argument("parabolic jet requires uncharged nonextremal Kerr spacetime");
    }
    require_finite({r_max, z_min, r_ref, n_e0, n_index, theta_e0, theta_index, b0,
                    field_rotation_fraction, parallel_beta, sheath_inner_flux});
    if (!(2.0 < z_min && z_min < r_max) || r_ref <= 0.0 || n_e0 < 0.0 || b0 < 0.0
        || theta_e0 <= 0.0 || n_index < 0.0 || theta_index < 0.0
        || !(0.0 < field_rotation_fraction && field_rotation_fraction < 1.0)
        || !(0.0 <= parallel_beta && parallel_beta < 1.0)
        || !(0.0 < sheath_inner_flux && sheath_inner_flux < 1.0)) {
        throw std::invalid_argument("invalid parabolic jet plasma parameters");
    }
}

double ParabolicJetPlasma::psi_edge() const {
    return geometry.outer_horizon() / geometry.M;
}

double ParabolicJetPlasma::omega_f_m() const {
    return field_rotation_fraction * geometry.a / (2.0 * geometry.outer_horizon());
}

double ParabolicJetPlasma::flux_label(double cylindrical_r_m, double z_m) const {
    require_finite({cylindrical_r_m, z_m});
    if (cylindrical_r_m < 0.0) {
        throw std::invalid_argument("cylindrical radius must be nonnegative");
    }
    const double denom = std::hypot(cylindrical_r_m, z_m) + std::fabs(z_m);
    return denom == 0.0 ? 0.0 : cylindrical_r_m * cylindrical_r_m / denom;
}

double ParabolicJetPlasma::electron_density(double x, double y, double z) const {
    require_finite({x, y, z});
    const double rho_m = std::hypot(x, y) / geometry.M;
    const double height_m = std::fabs(z) / geometry.M;
    if (height_m <= z_min || rho_m == 0.0 || n_e0 == 0.0) {
        return 0.0;
    }
    const double radius_m = kerr_radius(x, y, z, geometry.a) / geometry.M;
    if (radius_m >= r_max) {
        return 0.0;
    }
    const double fraction = flux_label(rho_m, height_m) / psi_edge();
    if (!(sheath_inner_flux < fraction && fraction < 1.0)) {
        return 0.0;
    }
    const double t = (fraction - sheath_inner_flux) / (1.0 - sheath_inner_flux);
    const double sine = std::sin(kPi * t);
    const double shell = sine * sine;
    const double inner = smoothstep((height_m - z_min) / std::min(0.2 * z_min, 0.2 * (r_max - z_min)));
    const double outer = smoothstep((r_max - radius_m) / std::min(0.1 * r_max, 0.2 * (r_max - z_min)));
    const double radius_flat_m = std::hypot(rho_m, height_m);
    return n_e0 * std::pow(radius_flat_m / r_ref, -n_index) * shell * inner * outer;
}

FluidState ParabolicJetPlasma::fluid_state(double x, double y, double z) const {
    FluidState fluid;
    fluid.x = x;
    fluid.y = y;
    fluid.z = z;
    fluid.n_e = electron_density(x, y, z);
    if (fluid.n_e == 0.0) {
        // Slice normal is timelike even in the non-emitting ergosphere.
        const Mat4 inv = inverse_metric(geometry, x, y, z);
        const double lapse = 1.0 / std::sqrt(-inv[0][0]);
        for (int i = 0; i < 4; ++i) {
            fluid.u_up[i] = -lapse * inv[i][0];
        }
        return fluid;
    }
    const double cylindrical_r = std::hypot(x, y);
    const double rho_m = cylindrical_r / geometry.M;
    const double height_m = std::fabs(z) / geometry.M;
    const double radius_flat_m = std::hypot(rho_m, height_m);
    const double psi = flux_label(rho_m, height_m);
    const Mat4 g = metric(geometry, x, y, z);
    const Vec4 observer{1.0 / std::sqrt(-g[0][0]), 0.0, 0.0, 0.0};
    const double slope = psi * geometry.M / cylindrical_r;
    const Vec4 poloidal = normalize(project(Vec4{0.0, slope * x / cylindrical_r,
        slope * y / cylindrical_r, std::copysign(1.0, z)}, observer, g), g);
    Vec4 toroidal = project(Vec4{0.0, -y / cylindrical_r, x / cylindrical_r, 0.0}, observer, g);
    const double poloidal_projection = dot4(toroidal, matvec(g, poloidal));
    for (int i = 0; i < 4; ++i) {
        toroidal[i] -= poloidal_projection * poloidal[i];
    }
    toroidal = normalize(toroidal, g);

    const double q = rho_m * omega_f_m();
    const double gtheta = std::sqrt(0.5 * (1.0 + height_m / radius_flat_m));
    const double one_minus_g2 = psi / (2.0 * radius_flat_m);
    const double denom = std::hypot(gtheta, q);
    const double unit_bp = gtheta / denom;
    const double unit_bphi = -q / denom;
    const double drift_p = -q * unit_bphi * unit_bp;
    const double drift_phi = q * (unit_bp * unit_bp);
    const double drift_inv_gamma = std::sqrt(gtheta*gtheta + q*q * one_minus_g2) / denom;
    const double parallel = parallel_beta * drift_inv_gamma;
    const double v_p = drift_p + parallel * unit_bp;
    const double v_phi = drift_phi + parallel * unit_bphi;
    const double gamma = 1.0 / (drift_inv_gamma * std::sqrt(1.0 - parallel_beta*parallel_beta));
    const double field_scale = std::copysign(1.0, z) * (2.0 * b0 * r_ref / (radius_flat_m + height_m));
    Vec4 B{};
    for (int i = 0; i < 4; ++i) {
        fluid.u_up[i] = gamma * (observer[i] + v_p * poloidal[i] + v_phi * toroidal[i]);
        B[i] = field_scale * (gtheta * poloidal[i] - q * toroidal[i]);
    }
    const double contraction = dot4(fluid.u_up, matvec(g, B));
    for (int i = 0; i < 4; ++i) {
        fluid.b_up[i] = (B[i] + contraction * fluid.u_up[i]) / gamma;
    }
    fluid.theta_e = theta_e0 * std::pow(radius_flat_m / r_ref, -theta_index);
    return fluid;
}

ParabolicJetMedium::ParabolicJetMedium(ParabolicJetPlasma plasma, double kappa)
    : plasma_(std::move(plasma)), emission_(plasma_.geometry, kappa) {
    plasma_.validate();
    if (!std::isfinite(kappa) || kappa <= 3.0) {
        throw std::invalid_argument("non-thermal jet kappa must be finite and greater than 3");
    }
}

FluidState ParabolicJetMedium::fluid_state(double x, double y, double z) const {
    return plasma_.fluid_state(x, y, z);
}

TransferCoefficients ParabolicJetMedium::coefficients(
    const FluidState& fluid, const Vec4& k_cov, double nu_hz
) const {
    return emission_.coefficients(fluid, k_cov, nu_hz);
}

}  // namespace simularity
