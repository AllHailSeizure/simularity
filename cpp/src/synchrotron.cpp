#include "simularity/synchrotron.hpp"

#include "simularity/transfer_units.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace simularity {
namespace {

constexpr double kLeungMidCoeff = 1.88774862536338699328;  // 2^{11/12}
constexpr double kExpCutoff = 700.0;
constexpr double kPlanckRjSwitch = 1.0e-5;

double leung_prefactor() {
    return std::sqrt(2.0) * 3.14159265358979323846 * kEEsu * kEEsu / (3.0 * kCCmS);
}

void require_finite_values(std::initializer_list<double> values, const char* message) {
    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(message);
        }
    }
}

double asymptotic_scaled_k2(double x) {
    // e^x K_2(x) ~ sqrt(pi/(2x)) * [1 + 15/(8x) + 105/(128 x^2) + ...]
    const double mu = 16.0;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k <= 24; ++k) {
        const double odd = 2.0 * static_cast<double>(k) - 1.0;
        term *= (mu - odd * odd) / (8.0 * static_cast<double>(k) * x);
        sum += term;
        if (std::fabs(term) < 1.0e-18 * std::fabs(sum)) {
            break;
        }
        if (term < 0.0 && k > 8) {
            break;
        }
    }
    return std::sqrt(3.14159265358979323846 / (2.0 * x)) * sum;
}

double log_bessel_k2_inverse(double theta_e) {
    if (theta_e <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    const double arg = 1.0 / theta_e;
    if (!std::isfinite(arg)) {
        return std::numeric_limits<double>::infinity();
    }
    const double scaled = scaled_bessel_k2(arg);
    if (scaled <= 0.0 || !std::isfinite(scaled)) {
        return -std::numeric_limits<double>::infinity();
    }
    return arg - std::log(scaled);
}

double log_leung_shape(double log_x) {
    const double log_sixth = log_x / 6.0;
    if (log_x / 3.0 > kExpCutoff) {
        return std::numeric_limits<double>::infinity();
    }
    const double inner = std::exp(log_x / 3.0) + kLeungMidCoeff;
    if (inner <= 0.0 || !std::isfinite(inner)) {
        return -std::numeric_limits<double>::infinity();
    }
    return log_sixth + std::log(inner);
}

}  // namespace

double scaled_bessel_k2(double x) {
    if (!(x > 0.0) || !std::isfinite(x)) {
        throw std::invalid_argument("Bessel argument must be positive and finite");
    }
    if (x < 600.0) {
        const double k2 = std::cyl_bessel_k(2.0, x);
        if (k2 > 0.0 && std::isfinite(k2)) {
            const double scaled = k2 * std::exp(x);
            if (std::isfinite(scaled) && scaled > 0.0) {
                return scaled;
            }
        }
    }
    return asymptotic_scaled_k2(x);
}

double cyclotron_frequency_hz(double b_gauss) {
    if (!std::isfinite(b_gauss)) {
        throw std::invalid_argument("magnetic field must be finite");
    }
    if (b_gauss <= 0.0) {
        return 0.0;
    }
    return kEEsu * b_gauss / (2.0 * 3.14159265358979323846 * kMElectronG * kCCmS);
}

double electron_temperature_k(double theta_e) {
    if (!std::isfinite(theta_e) || theta_e < 0.0) {
        throw std::invalid_argument("dimensionless temperature must be finite and non-negative");
    }
    return theta_e * kMElectronG * kCCmS * kCCmS / kBoltzmann;
}

double planck_nu(double nu_hz, double temperature_k) {
    if (!std::isfinite(nu_hz) || !std::isfinite(temperature_k)) {
        throw std::invalid_argument("frequency and temperature must be finite");
    }
    if (nu_hz <= 0.0 || temperature_k <= 0.0) {
        return 0.0;
    }
    const double x = kPlanck * nu_hz / (kBoltzmann * temperature_k);
    const double pref = 2.0 * kPlanck * nu_hz * nu_hz * nu_hz / (kCCmS * kCCmS);
    if (x < kPlanckRjSwitch) {
        return (2.0 * nu_hz * nu_hz * kBoltzmann * temperature_k / (kCCmS * kCCmS))
            * (1.0 - 0.5 * x + (x * x) / 12.0);
    }
    if (x > kExpCutoff) {
        return pref * std::exp(-x);
    }
    return pref / std::expm1(x);
}

double magnetic_field_gauss(
    const Geometry& geometry, double x, double y, double z, const Vec4& b_up
) {
    const Mat4 g = metric(geometry, x, y, z);
    const Vec4 b_cov = matvec(g, b_up);
    const double b2 = dot4(b_up, b_cov);
    if (!std::isfinite(b2) || b2 <= 0.0) {
        return 0.0;
    }
    return std::sqrt(b2);
}

double pitch_angle_sine(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& k_cov,
    const Vec4& u_up,
    const Vec4& b_up
) {
    const double b_gauss = magnetic_field_gauss(geometry, x, y, z, b_up);
    if (b_gauss <= 0.0) {
        return 0.0;
    }
    const double nu_ratio = -dot4(k_cov, u_up);
    if (nu_ratio <= 0.0 || !std::isfinite(nu_ratio)) {
        return 0.0;
    }
    double cosine = dot4(k_cov, b_up) / (nu_ratio * b_gauss);
    if (!std::isfinite(cosine)) {
        return 0.0;
    }
    cosine = std::max(-1.0, std::min(1.0, cosine));
    const double sine = std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
    return std::max(0.0, std::min(1.0, sine));
}

double thermal_synchrotron_emissivity(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
) {
    require_finite_values({nu_hz, n_e, theta_e, b_gauss, sin_theta_b}, "synchrotron parameters must be finite");
    if (nu_hz <= 0.0 || n_e <= 0.0 || theta_e <= 0.0 || b_gauss <= 0.0) {
        return 0.0;
    }
    const double sine = std::max(0.0, std::min(1.0, sin_theta_b));
    if (sine <= 0.0) {
        return 0.0;
    }
    const double log_inv_k2 = log_bessel_k2_inverse(theta_e);
    if (!std::isfinite(log_inv_k2)) {
        return 0.0;
    }
    const double nu_c = cyclotron_frequency_hz(b_gauss);
    const double nu_s = (2.0 / 9.0) * nu_c * theta_e * theta_e * sine;
    if (nu_s <= 0.0 || !std::isfinite(nu_s)) {
        return 0.0;
    }
    const double x_ratio = nu_hz / nu_s;
    if (x_ratio <= 0.0 || !std::isfinite(x_ratio)) {
        return 0.0;
    }
    const double log_x = std::log(x_ratio);
    const double x_cbrt = (log_x < 3.0 * kExpCutoff) ? std::exp(log_x / 3.0)
                                                     : std::numeric_limits<double>::infinity();
    const double log_shape = log_leung_shape(log_x);
    if (!std::isfinite(log_shape)) {
        return 0.0;
    }
    const double log_j = std::log(n_e) + std::log(leung_prefactor()) + std::log(nu_s) + log_inv_k2
        + 2.0 * log_shape - x_cbrt;
    if (log_j == -std::numeric_limits<double>::infinity() || log_j < -kExpCutoff) {
        return 0.0;
    }
    if (!std::isfinite(log_j)) {
        return 0.0;
    }
    const double j_nu = std::exp(log_j);
    if (!std::isfinite(j_nu)) {
        throw std::overflow_error("thermal synchrotron emissivity overflowed float64");
    }
    if (j_nu < 0.0) {
        return 0.0;
    }
    return j_nu;
}

double thermal_synchrotron_absorptivity(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
) {
    const double j_nu = thermal_synchrotron_emissivity(nu_hz, n_e, theta_e, b_gauss, sin_theta_b);
    if (j_nu <= 0.0) {
        return 0.0;
    }
    const double brightness = planck_nu(nu_hz, electron_temperature_k(theta_e));
    if (brightness <= 0.0) {
        return 0.0;
    }
    const double alpha = j_nu / brightness;
    if (!std::isfinite(alpha) || alpha < 0.0) {
        return 0.0;
    }
    return alpha;
}

ThermalSynchrotronEmission::ThermalSynchrotronEmission(Geometry geometry_)
    : geometry(std::move(geometry_)) {}

TransferCoefficients ThermalSynchrotronEmission::coefficients(
    const FluidState& fluid, const Vec4& k_cov, double nu_hz
) const {
    if (fluid.n_e <= 0.0 || fluid.theta_e <= 0.0 || nu_hz <= 0.0) {
        return TransferCoefficients{0.0, 0.0};
    }
    const double b_gauss = magnetic_field_gauss(geometry, fluid.x, fluid.y, fluid.z, fluid.b_up);
    const double sine = pitch_angle_sine(
        geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, fluid.b_up
    );
    const double j_nu = thermal_synchrotron_emissivity(
        nu_hz, fluid.n_e, fluid.theta_e, b_gauss, sine
    );
    if (j_nu <= 0.0) {
        return TransferCoefficients{0.0, 0.0};
    }
    const double brightness = planck_nu(nu_hz, electron_temperature_k(fluid.theta_e));
    if (brightness <= 0.0) {
        return TransferCoefficients{j_nu, 0.0};
    }
    const double alpha_nu = j_nu / brightness;
    if (!std::isfinite(alpha_nu) || alpha_nu < 0.0) {
        return TransferCoefficients{j_nu, 0.0};
    }
    return TransferCoefficients{j_nu, alpha_nu};
}

}  // namespace simularity
