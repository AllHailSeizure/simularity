#include "simularity/riaf.hpp"

#include "simularity/charts.hpp"
#include "simularity/constants.hpp"
#include "simularity/disc.hpp"
#include "simularity/transfer_units.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace simularity {
namespace {

constexpr double kAxisSin = 1.0e-12;
constexpr double kSeedFloor = 1.0e-30;
constexpr double kHorizonTransformGapM = 0.05;
constexpr double kPi = 3.14159265358979323846;

void require_finite(double value, const char* message) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(message);
    }
}

double omega_quadratic(const BLMetric& metric_state, double omega) {
    return metric_state.g_tt + 2.0 * omega * metric_state.g_tphi
        + omega * omega * metric_state.g_phph;
}

std::pair<double, double> allowed_omega_interval(const BLMetric& metric_state) {
    const double a = metric_state.g_phph;
    const double b = 2.0 * metric_state.g_tphi;
    const double c = metric_state.g_tt;
    if (a <= 0.0) {
        throw std::invalid_argument("azimuthal metric component must be positive");
    }
    const double disc = b * b - 4.0 * a * c;
    if (disc <= 0.0) {
        throw std::invalid_argument("no timelike stationary orbit at this event");
    }
    const double root = std::sqrt(disc);
    double omega_lo = (-b - root) / (2.0 * a);
    double omega_hi = (-b + root) / (2.0 * a);
    if (omega_lo > omega_hi) {
        std::swap(omega_lo, omega_hi);
    }
    return {omega_lo, omega_hi};
}

double zamo_omega(const BLMetric& metric_state) {
    return -metric_state.g_tphi / metric_state.g_phph;
}

double clamp_omega(const BLMetric& metric_state, double omega) {
    const auto [omega_lo, omega_hi] = allowed_omega_interval(metric_state);
    const double span = omega_hi - omega_lo;
    const double margin = std::max(1.0e-12, 1.0e-6 * span);
    return std::min(std::max(omega, omega_lo + margin), omega_hi - margin);
}

double subkeplerian_omega(const BLMetric& metric_state, double omega_k, double kappa_k) {
    const double omega = zamo_omega(metric_state) + kappa_k * (omega_k - zamo_omega(metric_state));
    return clamp_omega(metric_state, omega);
}

std::pair<double, double> circular_ut_uphi(const BLMetric& metric_state, double omega) {
    omega = clamp_omega(metric_state, omega);
    const double quadratic = omega_quadratic(metric_state, omega);
    if (quadratic >= 0.0) {
        throw std::invalid_argument("circular orbit is not timelike");
    }
    const double u_t = 1.0 / std::sqrt(-quadratic);
    return {u_t, omega * u_t};
}

std::pair<double, double> conserved_from_velocity(
    const BLMetric& metric_state, double u_t, double u_phi
) {
    const double energy = -(metric_state.g_tt * u_t + metric_state.g_tphi * u_phi);
    const double angular = metric_state.g_tphi * u_t + metric_state.g_phph * u_phi;
    return {energy, angular};
}

std::pair<double, double> ut_uphi_from_el(
    const BLMetric& metric_state, double energy, double angular
) {
    const double det =
        metric_state.g_tt * metric_state.g_phph - metric_state.g_tphi * metric_state.g_tphi;
    if (det == 0.0) {
        throw std::invalid_argument("stationary metric block is singular");
    }
    const double u_t = (metric_state.g_phph * (-energy) - metric_state.g_tphi * angular) / det;
    const double u_phi = (-metric_state.g_tphi * (-energy) + metric_state.g_tt * angular) / det;
    return {u_t, u_phi};
}

double ur_infall(
    const BLMetric& metric_state, double u_t, double u_phi, double energy, double angular
) {
    double radicand = -1.0 + energy * u_t - angular * u_phi;
    if (radicand < 0.0) {
        if (radicand > -1.0e-12) {
            radicand = 0.0;
        } else {
            throw std::invalid_argument("radial geodesic is not allowed at this event");
        }
    }
    return -std::sqrt(radicand / metric_state.g_rr);
}

BLMetric metric_state_at(const Geometry& geometry, double r, double theta) {
    double sin_th = std::sin(theta);
    const double cos_th = std::cos(theta);
    if (std::fabs(sin_th) < kAxisSin) {
        sin_th = kAxisSin;
    }
    return metric_at(geometry.M, geometry.a, r, sin_th, cos_th, geometry.charge);
}

std::pair<double, double> keplerian_branch(const Geometry& geometry, double r, double kappa_k) {
    const double risco = r_isco(geometry.M, geometry.a / geometry.M);
    if (r >= risco) {
        const BLMetric state = metric_at(geometry.M, geometry.a, r, 1.0, 0.0, geometry.charge);
        const double omega_k = keplerian_angular_velocity(geometry.M, geometry.a, r);
        return {0.0, subkeplerian_omega(state, omega_k, kappa_k)};
    }
    const BLMetric state_isco = metric_at(geometry.M, geometry.a, risco, 1.0, 0.0, geometry.charge);
    const double omega_isco = subkeplerian_omega(
        state_isco, keplerian_angular_velocity(geometry.M, geometry.a, risco), kappa_k
    );
    const auto [u_t_isco, u_phi_isco] = circular_ut_uphi(state_isco, omega_isco);
    const auto [energy, angular] = conserved_from_velocity(state_isco, u_t_isco, u_phi_isco);
    const BLMetric state = metric_at(geometry.M, geometry.a, r, 1.0, 0.0, geometry.charge);
    const auto [u_t, u_phi] = ut_uphi_from_el(state, energy, angular);
    const double u_r = ur_infall(state, u_t, u_phi, energy, angular);
    const double omega = (u_t == 0.0) ? 0.0 : u_phi / u_t;
    return {u_r, omega};
}

std::pair<double, double> freefall_branch(const Geometry& geometry, double r, double theta) {
    const BLMetric state = metric_state_at(geometry, r, theta);
    const auto [u_t, u_phi] = ut_uphi_from_el(state, 1.0, 0.0);
    const double u_r = ur_infall(state, u_t, u_phi, 1.0, 0.0);
    const double omega = (u_t == 0.0) ? 0.0 : u_phi / u_t;
    return {u_r, omega};
}

Vec4 riaf_four_velocity_bl(
    const Geometry& geometry, double r, double theta, double kappa_k, double kappa_ff
) {
    const auto [u_r_k, omega_k] = keplerian_branch(geometry, r, kappa_k);
    const auto [u_r_ff, omega_ff] = freefall_branch(geometry, r, theta);
    double u_r = u_r_k + kappa_ff * (u_r_ff - u_r_k);
    double omega = omega_k + (1.0 - kappa_k) * (omega_ff - omega_k);
    const BLMetric state = metric_state_at(geometry, r, theta);
    omega = clamp_omega(state, omega);
    const double angular_block = omega_quadratic(state, omega);
    double rhs = -1.0 - state.g_rr * u_r * u_r;
    if (rhs >= 0.0) {
        const double max_ur2 = std::max(0.0, -0.05 / state.g_rr);
        u_r = (u_r < 0.0) ? -std::sqrt(max_ur2) : std::sqrt(max_ur2);
        rhs = -1.0 - state.g_rr * u_r * u_r;
    }
    if (angular_block >= 0.0 || rhs >= 0.0) {
        throw std::invalid_argument("RIAF four-velocity is not timelike");
    }
    const double u_t = std::sqrt(rhs / angular_block);
    return Vec4{u_t, u_r, 0.0, omega * u_t};
}

double phi_of(const Geometry& geometry, double x, double y, double r) {
    const double psi = std::atan2(r * y - geometry.a * x, r * x + geometry.a * y);
    if (geometry.flat() || geometry.a == 0.0) {
        return psi;
    }
    return psi + delta_phi(geometry, r);
}

bool near_horizon(const Geometry& geometry, double r) {
    return (r - geometry.outer_horizon()) < kHorizonTransformGapM * geometry.M;
}

Vec4 normalize_timelike(
    const Geometry& geometry, double x, double y, double z, const Vec4& u_up
) {
    const Mat4 g = metric(geometry, x, y, z);
    const Vec4 u_cov = matvec(g, u_up);
    const double norm = dot4(u_up, u_cov);
    if (!std::isfinite(norm) || norm >= 0.0) {
        throw std::invalid_argument("four-velocity is not timelike");
    }
    const double scale = 1.0 / std::sqrt(-norm);
    return Vec4{u_up[0] * scale, u_up[1] * scale, u_up[2] * scale, u_up[3] * scale};
}

template <typename T>
struct MpMetric {
    T g_tt, g_tphi, g_rr, g_phph, delta, sigma;
};

template <typename T>
MpMetric<T> mp_metric(const Geometry& geometry, T r, T theta) {
    const T mass = static_cast<T>(geometry.M);
    const T spin = static_cast<T>(geometry.a);
    const T charge = static_cast<T>(geometry.charge);
    T sin_th = std::sin(theta);
    const T cos_th = std::cos(theta);
    if (sin_th == T(0)) {
        sin_th = static_cast<T>(kAxisSin);
    }
    const T sin2 = sin_th * sin_th;
    const T sigma = r * r + spin * spin * cos_th * cos_th;
    const T delta = r * r - T(2) * mass * r + spin * spin + charge * charge;
    const T a2 = spin * spin;
    const T r2 = r * r;
    const T big_a = (r2 + a2) * (r2 + a2) - delta * a2 * sin2;
    MpMetric<T> g{};
    g.g_tt = (a2 * sin2 - delta) / sigma;
    const T drag = T(2) * mass * spin * r - spin * charge * charge;
    g.g_tphi = -drag * sin2 / sigma;
    g.g_rr = sigma / delta;
    g.g_phph = big_a * sin2 / sigma;
    g.delta = delta;
    g.sigma = sigma;
    return g;
}

template <typename T>
T mp_clamp_omega(T omega, T g_tt, T g_tphi, T g_phph) {
    const T disc = T(4) * g_tphi * g_tphi - T(4) * g_phph * g_tt;
    const T root = std::sqrt(disc);
    T omega_lo = (-T(2) * g_tphi - root) / (T(2) * g_phph);
    T omega_hi = (-T(2) * g_tphi + root) / (T(2) * g_phph);
    if (omega_lo > omega_hi) {
        std::swap(omega_lo, omega_hi);
    }
    const T span = omega_hi - omega_lo;
    const T margin = (span > T(1e-6)) ? T(1e-12) : span * T(1e-6);
    if (omega < omega_lo + margin) {
        return omega_lo + margin;
    }
    if (omega > omega_hi - margin) {
        return omega_hi - margin;
    }
    return omega;
}

template <typename T>
std::array<T, 4> mp_riaf_velocity_bl(
    const Geometry& geometry, T r, T theta, T kappa_k, T kappa_ff
) {
    const T mass = static_cast<T>(geometry.M);
    const T spin = static_cast<T>(geometry.a);
    const T risco = static_cast<T>(r_isco(geometry.M, geometry.a / geometry.M));
    T u_r_k = T(0);
    T omega_k = T(0);
    if (r >= risco) {
        const MpMetric<T> g = mp_metric(geometry, r, static_cast<T>(kPi / 2.0));
        const T omega_zamo = -g.g_tphi / g.g_phph;
        const T omega_kep = std::sqrt(mass) / (r * std::sqrt(r) + spin * std::sqrt(mass));
        omega_k = mp_clamp_omega(
            omega_zamo + kappa_k * (omega_kep - omega_zamo), g.g_tt, g.g_tphi, g.g_phph
        );
    } else {
        const MpMetric<T> g_isco = mp_metric(geometry, risco, static_cast<T>(kPi / 2.0));
        const T omega_zamo = -g_isco.g_tphi / g_isco.g_phph;
        const T omega_kep =
            std::sqrt(mass) / (risco * std::sqrt(risco) + spin * std::sqrt(mass));
        const T omega_isco = mp_clamp_omega(
            omega_zamo + kappa_k * (omega_kep - omega_zamo),
            g_isco.g_tt,
            g_isco.g_tphi,
            g_isco.g_phph
        );
        const T quad = g_isco.g_tt + T(2) * omega_isco * g_isco.g_tphi
            + omega_isco * omega_isco * g_isco.g_phph;
        const T u_t_isco = T(1) / std::sqrt(-quad);
        const T u_phi_isco = omega_isco * u_t_isco;
        const T energy = -(g_isco.g_tt * u_t_isco + g_isco.g_tphi * u_phi_isco);
        const T angular = g_isco.g_tphi * u_t_isco + g_isco.g_phph * u_phi_isco;
        const MpMetric<T> g = mp_metric(geometry, r, static_cast<T>(kPi / 2.0));
        const T det = g.g_tt * g.g_phph - g.g_tphi * g.g_tphi;
        const T u_t = (g.g_phph * (-energy) - g.g_tphi * angular) / det;
        const T u_phi = (-g.g_tphi * (-energy) + g.g_tt * angular) / det;
        T radicand = -T(1) + energy * u_t - angular * u_phi;
        if (radicand < T(0)) {
            radicand = T(0);
        }
        u_r_k = -std::sqrt(radicand / g.g_rr);
        omega_k = u_phi / u_t;
    }
    const MpMetric<T> g = mp_metric(geometry, r, theta);
    const T det = g.g_tt * g.g_phph - g.g_tphi * g.g_tphi;
    const T u_t_ff = (g.g_phph * (-T(1)) - g.g_tphi * T(0)) / det;
    const T u_phi_ff = (-g.g_tphi * (-T(1)) + g.g_tt * T(0)) / det;
    T radicand_ff = -T(1) + T(1) * u_t_ff - T(0) * u_phi_ff;
    if (radicand_ff < T(0)) {
        radicand_ff = T(0);
    }
    const T u_r_ff = -std::sqrt(radicand_ff / g.g_rr);
    const T omega_ff = u_phi_ff / u_t_ff;
    T u_r = u_r_k + kappa_ff * (u_r_ff - u_r_k);
    T omega = omega_k + (T(1) - kappa_k) * (omega_ff - omega_k);
    omega = mp_clamp_omega(omega, g.g_tt, g.g_tphi, g.g_phph);
    const T angular_block = g.g_tt + T(2) * omega * g.g_tphi + omega * omega * g.g_phph;
    T rhs = -T(1) - g.g_rr * u_r * u_r;
    if (rhs >= T(0)) {
        const T max_ur2 = T(0.05) / g.g_rr;
        u_r = (u_r < T(0)) ? -std::sqrt(max_ur2) : std::sqrt(max_ur2);
        rhs = -T(1) - g.g_rr * u_r * u_r;
    }
    if (angular_block >= T(0) || rhs >= T(0)) {
        throw std::invalid_argument("RIAF four-velocity is not timelike");
    }
    const T u_t = std::sqrt(rhs / angular_block);
    return {u_t, u_r, T(0), omega * u_t};
}

template <typename T>
T mp_delta_phi(const Geometry& geometry, T r) {
    if (geometry.a == 0.0) {
        return T(0);
    }
    const auto horizons = geometry.horizons();
    const T r_plus = static_cast<T>(horizons.first);
    const T r_minus = static_cast<T>(horizons.second);
    const T gap = r_plus - r_minus;
    if (gap == T(0)) {
        return static_cast<T>(geometry.a) / (r - static_cast<T>(geometry.M));
    }
    return static_cast<T>(geometry.a) / gap * std::log1p(gap / (r - r_plus));
}

Vec4 riaf_four_velocity_ks_near_horizon(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    double r,
    double theta,
    double kappa_k,
    double kappa_ff
) {
    using T = long double;
    const T rr = static_cast<T>(r);
    const T th = static_cast<T>(theta);
    const auto u_bl = mp_riaf_velocity_bl(
        geometry, rr, th, static_cast<T>(kappa_k), static_cast<T>(kappa_ff)
    );
    if (x == 0.0 && y == 0.0) {
        const T mass = static_cast<T>(geometry.M);
        const T spin = static_cast<T>(geometry.a);
        const T charge = static_cast<T>(geometry.charge);
        const T delta = rr * rr - T(2) * mass * rr + spin * spin + charge * charge;
        const T d_t_dr = (T(2) * mass * rr - charge * charge) / delta;
        const T u_t_ks = u_bl[0] + d_t_dr * u_bl[1];
        const T u_z = (z >= 0.0) ? u_bl[1] : -u_bl[1];
        return Vec4{static_cast<double>(u_t_ks), 0.0, 0.0, static_cast<double>(u_z)};
    }
    const T phi = static_cast<T>(phi_of(geometry, x, y, r));
    const T mass = static_cast<T>(geometry.M);
    const T spin = static_cast<T>(geometry.a);
    const T charge = static_cast<T>(geometry.charge);
    const T delta = rr * rr - T(2) * mass * rr + spin * spin + charge * charge;
    const T d_t_dr = (T(2) * mass * rr - charge * charge) / delta;
    const T dpsi_dr = spin / delta;
    const T psi = phi - mp_delta_phi(geometry, rr);
    const T sin_th = std::sin(th);
    const T cos_th = std::cos(th);
    const T cos_psi = std::cos(psi);
    const T sin_psi = std::sin(psi);
    const T xx = (rr * cos_psi - spin * sin_psi) * sin_th;
    const T yy = (rr * sin_psi + spin * cos_psi) * sin_th;
    T jac[4][4] = {};
    jac[0][0] = T(1);
    jac[0][1] = d_t_dr;
    jac[1][1] = sin_th * cos_psi - yy * dpsi_dr;
    jac[1][2] = (rr * cos_psi - spin * sin_psi) * cos_th;
    jac[1][3] = -yy;
    jac[2][1] = sin_th * sin_psi + xx * dpsi_dr;
    jac[2][2] = (rr * sin_psi + spin * cos_psi) * cos_th;
    jac[2][3] = xx;
    jac[3][1] = cos_th;
    jac[3][2] = -rr * sin_th;
    Vec4 pushed{};
    for (int i = 0; i < 4; ++i) {
        T acc = T(0);
        for (int j = 0; j < 4; ++j) {
            acc += jac[i][j] * u_bl[static_cast<size_t>(j)];
        }
        pushed[static_cast<size_t>(i)] = static_cast<double>(acc);
    }
    return pushed;
}

Vec4 project_orthogonal(
    const Geometry& geometry, double x, double y, double z, const Vec4& seed, const Vec4& u_up
) {
    const Mat4 g = metric(geometry, x, y, z);
    const Vec4 u_cov = matvec(g, u_up);
    const double seed_dot_u = dot4(seed, u_cov);
    return Vec4{
        seed[0] + seed_dot_u * u_up[0],
        seed[1] + seed_dot_u * u_up[1],
        seed[2] + seed_dot_u * u_up[2],
        seed[3] + seed_dot_u * u_up[3],
    };
}

bool valid_b_geometry(const std::string& name) {
    return name == kBFieldToroidal || name == kBFieldHelical || name == kBFieldVertical;
}

bool valid_b_norm(const std::string& name) {
    return name == kBNormDirect || name == kBNormBeta;
}

FluidState vacuum_state(double x, double y, double z) {
    FluidState fluid;
    fluid.x = x;
    fluid.y = y;
    fluid.z = z;
    return fluid;
}

}  // namespace

double keplerian_angular_velocity(double M, double a, double r) {
    require_finite(M, "RIAF parameters must be finite");
    require_finite(a, "RIAF parameters must be finite");
    require_finite(r, "RIAF parameters must be finite");
    if (M <= 0.0 || r <= 0.0) {
        throw std::invalid_argument("Keplerian angular velocity requires positive mass and radius");
    }
    return std::sqrt(M) / (r * std::sqrt(r) + a * std::sqrt(M));
}

Vec4 riaf_four_velocity_ks(
    const Geometry& geometry, double x, double y, double z, double kappa_k, double kappa_ff
) {
    const BLColatitude bl = bl_colatitude(geometry, x, y, z);
    if (near_horizon(geometry, bl.r)) {
        const Vec4 u_ks = riaf_four_velocity_ks_near_horizon(
            geometry, x, y, z, bl.r, bl.theta, kappa_k, kappa_ff
        );
        return normalize_timelike(geometry, x, y, z, u_ks);
    }
    const Vec4 u_bl = riaf_four_velocity_bl(geometry, bl.r, bl.theta, kappa_k, kappa_ff);
    Vec4 u_ks{};
    if (x == 0.0 && y == 0.0) {
        const double d_t_dr = geometry.flat() ? 0.0 : time_shift_derivative(geometry, bl.r);
        const double u_t_ks = u_bl[0] + d_t_dr * u_bl[1];
        const double u_z = (z >= 0.0) ? u_bl[1] : -u_bl[1];
        u_ks = Vec4{u_t_ks, 0.0, 0.0, u_z};
    } else {
        const double phi = phi_of(geometry, x, y, bl.r);
        const Mat4 jacobian = jacobian_bl_to_ks(geometry, bl.r, bl.theta, phi);
        u_ks = transform_vector_bl_to_ks(jacobian, u_bl);
    }
    return normalize_timelike(geometry, x, y, z, u_ks);
}

Vec4 magnetic_four_vector_ks(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& u_up,
    double b_gauss,
    const std::string& geometry_name,
    double helical_pitch
) {
    if (b_gauss <= 0.0) {
        return Vec4{0.0, 0.0, 0.0, 0.0};
    }
    if (!valid_b_geometry(geometry_name)) {
        throw std::invalid_argument("magnetic geometry must be toroidal, helical or vertical");
    }
    const Vec4 toroidal{0.0, -y, x, 0.0};
    const Vec4 vertical{0.0, 0.0, 0.0, 1.0};
    Vec4 seed = toroidal;
    if (geometry_name == kBFieldVertical) {
        seed = vertical;
    } else if (geometry_name == kBFieldHelical) {
        seed = Vec4{
            toroidal[0] + helical_pitch * vertical[0],
            toroidal[1] + helical_pitch * vertical[1],
            toroidal[2] + helical_pitch * vertical[2],
            toroidal[3] + helical_pitch * vertical[3],
        };
    }
    Vec4 projected = project_orthogonal(geometry, x, y, z, seed, u_up);
    projected = project_orthogonal(geometry, x, y, z, projected, u_up);
    const Mat4 g = metric(geometry, x, y, z);
    const Vec4 b_cov = matvec(g, projected);
    const double norm2 = dot4(projected, b_cov);
    if (!std::isfinite(norm2) || norm2 <= kSeedFloor) {
        return Vec4{0.0, 0.0, 0.0, 0.0};
    }
    const double scale = b_gauss / std::sqrt(norm2);
    return Vec4{
        projected[0] * scale, projected[1] * scale, projected[2] * scale, projected[3] * scale
    };
}

RiafPlasma::RiafPlasma(Geometry geometry_) : geometry(std::move(geometry_)) {
    validate();
}

void RiafPlasma::validate() const {
    if (geometry.flat()) {
        throw std::invalid_argument("RIAF plasma requires a black-hole spacetime");
    }
    if (geometry.charge != 0.0) {
        throw std::invalid_argument("RIAF plasma requires uncharged Kerr");
    }
    require_finite(n_e0, "RIAF parameters must be finite");
    require_finite(n_index, "RIAF parameters must be finite");
    require_finite(theta_e0, "RIAF parameters must be finite");
    require_finite(theta_index, "RIAF parameters must be finite");
    require_finite(scale_height, "RIAF parameters must be finite");
    require_finite(r_ref, "RIAF parameters must be finite");
    require_finite(r_max, "RIAF parameters must be finite");
    require_finite(kappa_k, "RIAF parameters must be finite");
    require_finite(kappa_ff, "RIAF parameters must be finite");
    require_finite(b0, "RIAF parameters must be finite");
    require_finite(b_index, "RIAF parameters must be finite");
    require_finite(plasma_beta, "RIAF parameters must be finite");
    require_finite(ion_temperature_ratio, "RIAF parameters must be finite");
    require_finite(helical_pitch, "RIAF parameters must be finite");
    require_finite(horizon_gap, "RIAF parameters must be finite");
    if (n_e0 < 0.0 || theta_e0 < 0.0) {
        throw std::invalid_argument("density and temperature scales must be non-negative");
    }
    if (scale_height <= 0.0 || r_ref <= 0.0 || r_max <= 0.0) {
        throw std::invalid_argument("scale height, reference radius and outer radius must be positive");
    }
    if (!valid_b_geometry(b_geometry)) {
        throw std::invalid_argument("magnetic geometry must be toroidal, helical or vertical");
    }
    if (!valid_b_norm(b_norm)) {
        throw std::invalid_argument("magnetic normalisation must be direct or beta");
    }
    if (b_norm == kBNormBeta && plasma_beta <= 0.0) {
        throw std::invalid_argument("plasma beta must be positive");
    }
    if (horizon_gap <= 0.0) {
        throw std::invalid_argument("horizon gap must be positive");
    }
    const double a_star = geometry.a / geometry.M;
    if (std::fabs(a_star) >= 1.0) {
        throw std::invalid_argument("RIAF ISCO requires |a_star| < 1");
    }
}

double RiafPlasma::r_stop() const {
    return geometry.outer_horizon() + horizon_gap * geometry.M;
}

double RiafPlasma::r_isco() const {
    return simularity::r_isco(geometry.M, geometry.a / geometry.M);
}

bool RiafPlasma::in_domain(double r) const {
    return r_stop() < r && r < r_max * geometry.M;
}

double RiafPlasma::electron_density(double r, double theta) const {
    if (!in_domain(r)) {
        return 0.0;
    }
    const double radial = std::pow(r / (r_ref * geometry.M), -n_index);
    const double cyl = r * std::sin(theta);
    double vertical = 0.0;
    if (cyl <= 0.0) {
        vertical = std::isinf(scale_height) ? 1.0 : 0.0;
    } else {
        const double height = (r * std::cos(theta)) / (scale_height * cyl);
        vertical = std::exp(-0.5 * height * height);
    }
    return n_e0 * radial * vertical;
}

double RiafPlasma::theta_e(double r, double) const {
    if (r <= 0.0) {
        return 0.0;
    }
    return theta_e0 * std::pow(r / (r_ref * geometry.M), -theta_index);
}

double RiafPlasma::magnetic_strength(double r, double theta, double n_e) const {
    if (!in_domain(r)) {
        return 0.0;
    }
    if (b_norm == kBNormBeta && n_e <= 0.0) {
        return 0.0;
    }
    if (b_norm == kBNormDirect) {
        return b0 * std::pow(r / (r_ref * geometry.M), -b_index);
    }
    const double theta_p = ion_temperature_ratio * theta_e(r, theta);
    const double pressure = n_e * kMProtonG * kCCmS * kCCmS * theta_p;
    return std::sqrt(std::max(0.0, 8.0 * kPi * pressure / plasma_beta));
}

FluidState RiafPlasma::fluid_state(double x, double y, double z) const {
    const BLColatitude bl = bl_colatitude(geometry, x, y, z);
    if (!in_domain(bl.r)) {
        return vacuum_state(x, y, z);
    }
    FluidState fluid;
    fluid.x = x;
    fluid.y = y;
    fluid.z = z;
    fluid.n_e = electron_density(bl.r, bl.theta);
    fluid.theta_e = theta_e(bl.r, bl.theta);
    fluid.u_up = riaf_four_velocity_ks(geometry, x, y, z, kappa_k, kappa_ff);
    fluid.b_up = magnetic_four_vector_ks(
        geometry,
        x,
        y,
        z,
        fluid.u_up,
        magnetic_strength(bl.r, bl.theta, fluid.n_e),
        b_geometry,
        helical_pitch
    );
    return fluid;
}

RiafMedium::RiafMedium(RiafPlasma plasma_)
    : plasma(std::move(plasma_)), emission(plasma.geometry) {}

RiafMedium::RiafMedium(RiafPlasma plasma_, KappaSynchrotronEmission kappa_emission_)
    : plasma(std::move(plasma_)),
      emission(plasma.geometry),
      kappa_emission(std::move(kappa_emission_)) {}

FluidState RiafMedium::fluid_state(double x, double y, double z) const {
    return plasma.fluid_state(x, y, z);
}

TransferCoefficients RiafMedium::coefficients(
    const FluidState& fluid, const Vec4& k_cov, double nu_hz
) const {
    if (kappa_emission.has_value()) {
        return kappa_emission->coefficients(fluid, k_cov, nu_hz);
    }
    return emission.coefficients(fluid, k_cov, nu_hz);
}

}  // namespace simularity
