#include "simularity/synchrotron.hpp"

#include "simularity/transfer_units.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace simularity {
namespace {

constexpr double kLeungMidCoeff = 1.88774862536338699328;  // 2^{11/12}
constexpr double kExpCutoff = 700.0;
constexpr double kPlanckRjSwitch = 1.0e-5;
constexpr double kEulerGamma = 0.57721566490153286060651209;
constexpr double kPi = 3.14159265358979323846;
constexpr int kBesselQuadOrder = 48;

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
    return std::sqrt(kPi / (2.0 * x)) * sum;
}

double bessel_i0(double x) {
    const double y = 0.25 * x * x;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k <= 80; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < 1.0e-18 * sum) {
            break;
        }
    }
    return sum;
}

double bessel_i1(double x) {
    const double y = 0.25 * x * x;
    double term = 0.5 * x;
    double sum = term;
    for (int k = 1; k <= 80; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k + 1));
        sum += term;
        if (std::fabs(term) < 1.0e-18 * std::fabs(sum)) {
            break;
        }
    }
    return sum;
}

double bessel_k0_series(double x) {
    const double y = 0.25 * x * x;
    double term = 1.0;
    double harmonic = 0.0;
    double sum = 0.0;
    for (int k = 1; k <= 80; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k));
        harmonic += 1.0 / static_cast<double>(k);
        const double piece = harmonic * term;
        sum += piece;
        if (std::fabs(piece) < 1.0e-18) {
            break;
        }
    }
    return -(std::log(0.5 * x) + kEulerGamma) * bessel_i0(x) + sum;
}

double bessel_k1_series(double x) {
    const double y = 0.25 * x * x;
    double term = 1.0;
    double sum = (1.0 - 2.0 * kEulerGamma) * term;
    double harmonic = 0.0;
    for (int k = 1; k <= 80; ++k) {
        term *= y / (static_cast<double>(k) * static_cast<double>(k + 1));
        harmonic += 1.0 / static_cast<double>(k);
        const double harmonic_next = harmonic + 1.0 / static_cast<double>(k + 1);
        sum += (-2.0 * kEulerGamma + harmonic + harmonic_next) * term;
        if (std::fabs(term) < 1.0e-18) {
            break;
        }
    }
    return 1.0 / x + std::log(0.5 * x) * bessel_i1(x) - 0.25 * x * sum;
}

double scaled_bessel_k2_series(double x) {
    const double k0 = bessel_k0_series(x);
    const double k1 = bessel_k1_series(x);
    return std::exp(x) * (k0 + 2.0 * k1 / x);
}

struct GaussLegendre {
    std::array<double, kBesselQuadOrder> nodes{};
    std::array<double, kBesselQuadOrder> weights{};
};

const GaussLegendre& bessel_quadrature_rule() {
    static const GaussLegendre rule = [] {
        GaussLegendre table;
        constexpr int n = kBesselQuadOrder;
        for (int i = 0; i < n; ++i) {
            double z = std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
            double pp = 0.0;
            for (int iter = 0; iter < 20; ++iter) {
                double p1 = 1.0;
                double p2 = 0.0;
                for (int j = 1; j <= n; ++j) {
                    const double p3 = p2;
                    p2 = p1;
                    p1 = ((2.0 * static_cast<double>(j) - 1.0) * z * p2
                          - (static_cast<double>(j) - 1.0) * p3)
                        / static_cast<double>(j);
                }
                pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
                const double z_prev = z;
                z = z_prev - p1 / pp;
                if (std::fabs(z - z_prev) < 1.0e-15) {
                    break;
                }
            }
            table.nodes[static_cast<std::size_t>(i)] = z;
            table.weights[static_cast<std::size_t>(i)] = 2.0 / ((1.0 - z * z) * pp * pp);
        }
        return table;
    }();
    return rule;
}

double scaled_bessel_k2_quadrature(double x) {
    // e^x K_2(x) = \int_0^\infty exp(-x (cosh t - 1)) cosh(2t) dt
    const double tmax = std::acosh(1.0 + 45.0 / x) + 1.0;
    const double half = 0.5 * tmax;
    const GaussLegendre& rule = bessel_quadrature_rule();
    double sum = 0.0;
    for (int i = 0; i < kBesselQuadOrder; ++i) {
        const double t = half * (rule.nodes[static_cast<std::size_t>(i)] + 1.0);
        sum += rule.weights[static_cast<std::size_t>(i)] * std::exp(-x * (std::cosh(t) - 1.0))
            * std::cosh(2.0 * t);
    }
    return sum * half;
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
    // libc++ on AppleClang does not provide std::cyl_bessel_k, so the scaled
    // K_2 path stays portable: series for small x, quadrature at moderate x,
    // and the asymptotic expansion in the cold tail.
    if (x < 2.0) {
        return scaled_bessel_k2_series(x);
    }
    if (x < 40.0) {
        return scaled_bessel_k2_quadrature(x);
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

namespace {

void require_kappa(double kappa) {
    if (std::isinf(kappa) && kappa > 0.0) {
        return;
    }
    if (!std::isfinite(kappa) || kappa <= 3.0) {
        throw std::invalid_argument("kappa must be greater than 3");
    }
}

double resolved_kappa_width(double theta_e, double kappa_width) {
    const double width = std::isnan(kappa_width) ? theta_e : kappa_width;
    if (!std::isnan(kappa_width) && !std::isfinite(kappa_width)) {
        throw std::invalid_argument("kappa width must be finite");
    }
    if (width < 0.0) {
        throw std::invalid_argument("kappa width must be non-negative");
    }
    return width;
}

double positive_hypergeometric_series(double a, double b, double c, double z) {
    double term = 1.0;
    double sum = 1.0;
    for (int n = 0; n < 100000; ++n) {
        term *= (a + static_cast<double>(n)) * (b + static_cast<double>(n))
            / ((c + static_cast<double>(n)) * static_cast<double>(n + 1)) * z;
        sum += term;
        if (term <= 1.0e-18 * sum) {
            break;
        }
    }
    return sum;
}

double pfaff_hypergeometric_near_one(double kappa, double w) {
    const double c = kappa + 2.0 / 3.0;
    const double one_minus_w = 1.0 - w;
    const double series = positive_hypergeometric_series(1.0, kappa + 1.0, 7.0 / 3.0, one_minus_w);
    // Gamma(-4/3) > 0 and Gamma(-1/3) < 0, so the first connection term is negative.
    const double log_abs_term1 = std::lgamma(c) + std::lgamma(-4.0 / 3.0)
        - std::lgamma(kappa - 1.0 / 3.0) - std::lgamma(-1.0 / 3.0) + std::log(series);
    const double log_term2 = std::lgamma(c) + std::lgamma(4.0 / 3.0) - std::lgamma(kappa + 1.0)
        - (4.0 / 3.0) * std::log(one_minus_w) - (kappa - 1.0 / 3.0) * std::log(w);
    return std::exp(log_term2) - std::exp(log_abs_term1);
}

double kappa_log_hypergeometric(double kappa, double width) {
    // log 2F1(kappa - 1/3, kappa + 1; kappa + 2/3; -kappa * width).
    // z = -kappa * width is never positive. The Pfaff map sends z to
    // w = z/(z-1) in [0, 1), where the transformed series has non-negative
    // terms and does not cancel. The logarithm is kept so the compensating
    // absorption power can restore a representable coefficient.
    const double z = -kappa * width;
    if (z == 0.0) {
        return 0.0;
    }
    if (z > 0.0 || !std::isfinite(z)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double w = z / (z - 1.0);
    const double transformed = (w <= 0.9)
        ? positive_hypergeometric_series(1.0, kappa + 1.0, kappa + 2.0 / 3.0, w)
        : pfaff_hypergeometric_near_one(kappa, w);
    if (!std::isfinite(transformed) || transformed <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double log_value = -(kappa + 1.0) * std::log1p(-z) + std::log(transformed);
    if (!std::isfinite(log_value)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return log_value;
}

double bridge_coefficients(double low, double high, double exponent) {
    if (exponent <= 0.0 || !std::isfinite(exponent)) {
        return 0.0;
    }
    if (low <= 0.0 || high <= 0.0 || !std::isfinite(low) || !std::isfinite(high)) {
        return 0.0;
    }
    const double scaled_low = -exponent * std::log(low);
    const double scaled_high = -exponent * std::log(high);
    const double peak = std::max(scaled_low, scaled_high);
    const double total = std::exp(scaled_low - peak) + std::exp(scaled_high - peak);
    const double log_bridged = -(peak + std::log(total)) / exponent;
    if (log_bridged < -kExpCutoff) {
        return 0.0;
    }
    if (!std::isfinite(log_bridged)) {
        return 0.0;
    }
    const double value = std::exp(log_bridged);
    if (!std::isfinite(value)) {
        throw std::overflow_error("kappa synchrotron bridge overflowed float64");
    }
    if (value < 0.0) {
        return 0.0;
    }
    return value;
}

double kappa_dimensionless_emissivity(double x_kappa, double sine, double kappa) {
    const double n_low = 4.0 * kPi * std::tgamma(kappa - 4.0 / 3.0)
        / (std::pow(3.0, 7.0 / 3.0) * std::tgamma(kappa - 2.0));
    const double n_high = std::pow(3.0, (kappa - 1.0) / 2.0) * (kappa - 2.0) * (kappa - 1.0) / 4.0
        * std::tgamma(kappa / 4.0 - 1.0 / 3.0) * std::tgamma(kappa / 4.0 + 4.0 / 3.0);
    const double j_low = std::pow(x_kappa, 1.0 / 3.0) * sine * n_low;
    const double j_high = std::pow(x_kappa, -(kappa - 2.0) / 2.0) * sine * n_high;
    return bridge_coefficients(j_low, j_high, 3.0 * std::pow(kappa, -1.5));
}

double kappa_dimensionless_absorptivity(double x_kappa, double kappa, double width) {
    const double log_hyp = kappa_log_hypergeometric(kappa, width);
    if (!std::isfinite(log_hyp)) {
        return 0.0;
    }
    // Keep the hypergeometric factor in log space through the compensating
    // power (w kappa)^{kappa - 10/3}. Exponentiating first underflows for large kappa * width.
    const double log_a_low = (-2.0 / 3.0) * std::log(x_kappa) + (1.0 / 6.0) * std::log(3.0)
        + std::log(10.0 / 41.0) + std::log(2.0 * kPi)
        + (kappa - 10.0 / 3.0) * (std::log(width) + std::log(kappa))
        + std::log(kappa - 2.0) + std::log(kappa - 1.0) + std::log(kappa)
        - std::log(3.0 * kappa - 1.0) + std::lgamma(5.0 / 3.0) + log_hyp;
    if (!std::isfinite(log_a_low) || log_a_low < -kExpCutoff) {
        return 0.0;
    }
    const double a_low = std::exp(log_a_low);
    if (!std::isfinite(a_low)) {
        throw std::overflow_error("kappa synchrotron absorptivity overflowed float64");
    }
    const double a_high = std::pow(x_kappa, -(1.0 + kappa) / 2.0) * std::pow(kPi, 1.5) / 3.0
        * (kappa - 2.0) * (kappa - 1.0) * kappa / std::pow(width * kappa, 3.0)
        * (2.0 * std::tgamma(2.0 + kappa / 2.0) / (2.0 + kappa) - 1.0)
        * (std::pow(3.0 / kappa, 19.0 / 4.0) + 3.0 / 5.0);
    const double exponent = std::pow(-7.0 / 4.0 + 8.0 / 5.0 * kappa, -43.0 / 50.0);
    return bridge_coefficients(a_low, a_high, exponent);
}

bool kappa_frequency_ratio(
    double nu_hz,
    double b_gauss,
    double sine,
    double kappa,
    double width,
    double& nu_c,
    double& x_kappa
) {
    nu_c = cyclotron_frequency_hz(b_gauss);
    const double nu_kappa = nu_c * (width * kappa) * (width * kappa) * sine;
    if (nu_c <= 0.0 || nu_kappa <= 0.0 || !std::isfinite(nu_kappa)) {
        return false;
    }
    x_kappa = nu_hz / nu_kappa;
    return x_kappa > 0.0 && std::isfinite(x_kappa);
}

}  // namespace

double kappa_synchrotron_emissivity(
    double nu_hz,
    double n_e,
    double theta_e,
    double b_gauss,
    double sin_theta_b,
    double kappa,
    double kappa_width
) {
    require_kappa(kappa);
    if (std::isinf(kappa)) {
        return thermal_synchrotron_emissivity(nu_hz, n_e, theta_e, b_gauss, sin_theta_b);
    }
    require_finite_values({nu_hz, n_e, theta_e, b_gauss, sin_theta_b}, "synchrotron parameters must be finite");
    const double width = resolved_kappa_width(theta_e, kappa_width);
    if (nu_hz <= 0.0 || n_e <= 0.0 || width <= 0.0 || b_gauss <= 0.0) {
        return 0.0;
    }
    const double sine = std::max(0.0, std::min(1.0, sin_theta_b));
    if (sine <= 0.0) {
        return 0.0;
    }
    double nu_c = 0.0;
    double x_kappa = 0.0;
    if (!kappa_frequency_ratio(nu_hz, b_gauss, sine, kappa, width, nu_c, x_kappa)) {
        return 0.0;
    }
    const double j_s = kappa_dimensionless_emissivity(x_kappa, sine, kappa);
    if (j_s <= 0.0) {
        return 0.0;
    }
    const double j_nu = n_e * kEEsu * kEEsu * nu_c / kCCmS * j_s;
    if (!std::isfinite(j_nu) || j_nu < 0.0) {
        return 0.0;
    }
    return j_nu;
}

double kappa_synchrotron_absorptivity(
    double nu_hz,
    double n_e,
    double theta_e,
    double b_gauss,
    double sin_theta_b,
    double kappa,
    double kappa_width
) {
    require_kappa(kappa);
    if (std::isinf(kappa)) {
        return thermal_synchrotron_absorptivity(nu_hz, n_e, theta_e, b_gauss, sin_theta_b);
    }
    require_finite_values({nu_hz, n_e, theta_e, b_gauss, sin_theta_b}, "synchrotron parameters must be finite");
    const double width = resolved_kappa_width(theta_e, kappa_width);
    if (nu_hz <= 0.0 || n_e <= 0.0 || width <= 0.0 || b_gauss <= 0.0) {
        return 0.0;
    }
    const double sine = std::max(0.0, std::min(1.0, sin_theta_b));
    if (sine <= 0.0) {
        return 0.0;
    }
    double nu_c = 0.0;
    double x_kappa = 0.0;
    if (!kappa_frequency_ratio(nu_hz, b_gauss, sine, kappa, width, nu_c, x_kappa)) {
        return 0.0;
    }
    const double a_s = kappa_dimensionless_absorptivity(x_kappa, kappa, width);
    if (a_s <= 0.0) {
        return 0.0;
    }
    const double alpha = n_e * kEEsu * kEEsu / (nu_hz * kMElectronG * kCCmS) * a_s;
    if (!std::isfinite(alpha) || alpha < 0.0) {
        return 0.0;
    }
    return alpha;
}

KappaSynchrotronEmission::KappaSynchrotronEmission(
    Geometry geometry_, double kappa_, double kappa_width_
)
    : geometry(std::move(geometry_)), kappa(kappa_), kappa_width(kappa_width_) {
    require_kappa(kappa);
    if (!std::isnan(kappa_width) && (!std::isfinite(kappa_width) || kappa_width < 0.0)) {
        throw std::invalid_argument("kappa width must be finite and non-negative");
    }
}

TransferCoefficients KappaSynchrotronEmission::coefficients(
    const FluidState& fluid, const Vec4& k_cov, double nu_hz
) const {
    if (fluid.n_e <= 0.0 || nu_hz <= 0.0) {
        return TransferCoefficients{0.0, 0.0};
    }
    const double width = std::isnan(kappa_width) ? fluid.theta_e : kappa_width;
    if (!std::isinf(kappa) && width <= 0.0) {
        return TransferCoefficients{0.0, 0.0};
    }
    if (std::isinf(kappa) && fluid.theta_e <= 0.0) {
        return TransferCoefficients{0.0, 0.0};
    }
    const double b_gauss = magnetic_field_gauss(geometry, fluid.x, fluid.y, fluid.z, fluid.b_up);
    const double sine = pitch_angle_sine(
        geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, fluid.b_up
    );
    const double j_nu = kappa_synchrotron_emissivity(
        nu_hz, fluid.n_e, fluid.theta_e, b_gauss, sine, kappa, kappa_width
    );
    const double alpha_nu = kappa_synchrotron_absorptivity(
        nu_hz, fluid.n_e, fluid.theta_e, b_gauss, sine, kappa, kappa_width
    );
    if (j_nu <= 0.0 && alpha_nu <= 0.0) {
        return TransferCoefficients{0.0, 0.0};
    }
    return TransferCoefficients{std::max(j_nu, 0.0), std::max(alpha_nu, 0.0)};
}

}  // namespace simularity
