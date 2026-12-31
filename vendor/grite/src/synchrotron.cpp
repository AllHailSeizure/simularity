#include "simularity/synchrotron.hpp"

#include "simularity/transfer_units.hpp"
#include "simularity/thermal_table.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <iomanip>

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

double leung_thermal_fit_emissivity(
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

double leung_thermal_fit_absorptivity(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
) {
    const double j_nu = leung_thermal_fit_emissivity(nu_hz, n_e, theta_e, b_gauss, sin_theta_b);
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

std::pair<double, double> thermal_synchrotron_coefficients(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
) {
    require_finite_values({nu_hz, n_e, theta_e, b_gauss, sin_theta_b}, "synchrotron parameters must be finite");
    if (nu_hz <= 0 || n_e <= 0 || theta_e <= 0 || b_gauss <= 0) return {0., 0.};
    const double sine = std::clamp(sin_theta_b, 0., 1.);
    if (sine == 0.) return {0., 0.};
    const double ratio = nu_hz / cyclotron_frequency_hz(b_gauss);
    const auto status = thermal_fit_status(theta_e, ratio, sine);
    if (status == "table") return thermal_table_coefficients(nu_hz, n_e, theta_e, b_gauss, sine);
    if (status == "cold_risk") {
        std::ostringstream diagnostic;
        diagnostic << std::setprecision(17)
                   << "unsupported cold thermal synchrotron regime: theta_e=" << theta_e
                   << ", nu/nu_c=" << ratio << ", folded pitch=" << std::asin(sine)*180./kPi
                   << " deg, nu_hz=" << nu_hz << ", n_e_cm3=" << n_e
                   << ", B_gauss=" << b_gauss
                   << "; outside validated table, Leung fit risks order-unity error";
        throw std::invalid_argument(diagnostic.str());
    }
    const double j_nu = leung_thermal_fit_emissivity(nu_hz, n_e, theta_e, b_gauss, sine);
    if (j_nu <= 0.) return {0., 0.};
    const double brightness = planck_nu(nu_hz, electron_temperature_k(theta_e));
    const double alpha = brightness > 0. ? j_nu / brightness : 0.;
    return {j_nu, std::isfinite(alpha) && alpha >= 0. ? alpha : 0.};
}

double thermal_synchrotron_emissivity(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
) {
    return thermal_synchrotron_coefficients(nu_hz, n_e, theta_e, b_gauss, sin_theta_b).first;
}

double thermal_synchrotron_absorptivity(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
) {
    return thermal_synchrotron_coefficients(nu_hz, n_e, theta_e, b_gauss, sin_theta_b).second;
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
    const auto [j_nu, alpha_nu] = thermal_synchrotron_coefficients(
        nu_hz, fluid.n_e, fluid.theta_e, b_gauss, sine
    );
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

double beta_continued_fraction(double a, double b, double x, double y) {
    const auto floor = [](double value) {
        return std::copysign(std::max(std::abs(value), 1.0e-300), value);
    };
    double c = 1.0;
    double d = 1.0 / floor((1.0 - b + (a + b) * y) / (a + 1.0));
    double result = d;
    for (int m = 1; m <= 10000; ++m) {
        const double m2 = 2.0 * m;
        double term = (m / (a + m2)) * ((b - m) / (a - 1.0 + m2)) * x;
        d = 1.0 / floor(1.0 + term * d);
        c = floor(1.0 + term / c);
        result *= d * c;
        term = -((a + m) / (a + m2)) * ((a + b + m) / (a + 1.0 + m2)) * x;
        d = 1.0 / floor(1.0 + term * d);
        c = floor(1.0 + term / c);
        const double change = d * c;
        result *= change;
        if (std::abs(change - 1.0) <= 1.0e-15) {
            return result;
        }
    }
    throw std::runtime_error("kappa incomplete-beta continued fraction did not converge");
}

double log_beta(double a, double b) {
    if (a < 1000.0) {
        return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
    }
    // Fixed b=4/3: log-Gamma ratio's Bernoulli-polynomial expansion.
    const double inv_a = 1.0 / a;
    const double log_ratio = b * std::log(a)
        + b * (b - 1.0) / 2.0 * inv_a
        - b * (2.0 * b - 1.0) * (b - 1.0) / 12.0 * inv_a * inv_a
        + b * b * (b - 1.0) * (b - 1.0) / 12.0 * inv_a * inv_a * inv_a;
    return std::lgamma(b) - log_ratio;
}

double kappa_log_weighted_hypergeometric(double kappa, double width) {
    // Euler's integral: 2F1(a,a+b;a+1;-q) = a*q^(-a)*B_x(a,b),
    // where a=kappa-1/3, b=4/3, q=kappa*width, and x=q/(1+q).
    // Evaluate at the stable end of the incomplete beta, keeping 1-x
    // directly instead of obtaining it by subtraction. Combine the
    // power q^(kappa-10/3) algebraically with the underlying logarithm.
    const double a = kappa - 1.0 / 3.0;
    const double b = 4.0 / 3.0;
    const double log_q = std::log(kappa) + std::log(width);
    double log_x;
    double log_y;
    if (log_q >= 0.0) {
        log_x = -std::log1p(std::exp(-log_q));
        log_y = -log_q + log_x;
    } else {
        log_y = -std::log1p(std::exp(log_q));
        log_x = log_q + log_y;
    }
    const double x = std::exp(log_x);
    const double y = std::exp(log_y);
    if (y >= (b + 1.0) / (a + b + 2.0)) {
        const double log_cf = std::log(beta_continued_fraction(a, b, x, y));
        return (a + b) * log_x - (13.0 / 3.0) * log_q + log_cf;
    }
    const double lbeta = log_beta(a, b);
    const double log_complement = b * log_y + a * log_x - lbeta
        + std::log(beta_continued_fraction(b, a, y, x)) - std::log(b);
    const double log_factor = std::log(a) + lbeta + std::log(-std::expm1(log_complement));
    return log_factor - 3.0 * log_q;
}

double log_bridge_coefficients(double log_low, double log_high, double exponent) {
    if (exponent <= 0.0 || !std::isfinite(exponent)) {
        return -std::numeric_limits<double>::infinity();
    }
    if (std::isnan(log_low) || std::isnan(log_high)) {
        return -std::numeric_limits<double>::infinity();
    }
    const double smaller = std::min(log_low, log_high);
    if (!std::isfinite(smaller)) {
        return smaller;
    }
    const double delta = std::abs(log_low - log_high);
    return smaller - std::log1p(std::exp(-exponent * delta)) / exponent;
}

double exp_kappa_coefficient(double log_value) {
    if (std::isnan(log_value)) {
        return 0.0;
    }
    const double value = std::exp(log_value);
    if (!std::isfinite(value)) {
        throw std::overflow_error("kappa synchrotron coefficient overflowed float64");
    }
    return value;
}

double kappa_log_dimensionless_emissivity(double log_x, double sine, double kappa) {
    const double log_sine = std::log(sine);
    const double log_n_low = std::log(4.0 * kPi) + std::lgamma(kappa - 4.0 / 3.0)
        - (7.0 / 3.0) * std::log(3.0) - std::lgamma(kappa - 2.0);
    const double log_n_high = ((kappa - 1.0) / 2.0) * std::log(3.0)
        + std::log(kappa - 2.0) + std::log(kappa - 1.0) - std::log(4.0)
        + std::lgamma(kappa / 4.0 - 1.0 / 3.0) + std::lgamma(kappa / 4.0 + 4.0 / 3.0);
    const double log_j_low = log_x / 3.0 + log_sine + log_n_low;
    const double log_j_high = -(kappa - 2.0) / 2.0 * log_x + log_sine + log_n_high;
    return log_bridge_coefficients(log_j_low, log_j_high, 3.0 * std::pow(kappa, -1.5));
}

double kappa_log_dimensionless_absorptivity(double log_x, double kappa, double width) {
    const double log_weighted_hyp = kappa_log_weighted_hypergeometric(kappa, width);
    if (!std::isfinite(log_weighted_hyp)) {
        return -std::numeric_limits<double>::infinity();
    }
    // Keep the hypergeometric factor and both asymptotes in log space.
    const double log_width_kappa = std::log(width) + std::log(kappa);
    const double log_a_low = (-2.0 / 3.0) * log_x + (1.0 / 6.0) * std::log(3.0)
        + std::log(10.0 / 41.0) + std::log(2.0 * kPi)
        + std::log(kappa - 2.0) + std::log(kappa - 1.0) + std::log(kappa)
        - std::log(3.0 * kappa - 1.0) + std::lgamma(5.0 / 3.0) + log_weighted_hyp;
    // 2 Gamma(2 + kappa/2)/(kappa + 2) - 1 = Gamma(1 + kappa/2) - 1.
    const double log_gamma = std::lgamma(1.0 + kappa / 2.0);
    const double log_gamma_minus_one = log_gamma + std::log(-std::expm1(-log_gamma));
    const double log_a_high = -(1.0 + kappa) / 2.0 * log_x + 1.5 * std::log(kPi)
        - std::log(3.0) + std::log(kappa - 2.0) + std::log(kappa - 1.0) + std::log(kappa)
        - 3.0 * log_width_kappa + log_gamma_minus_one
        + std::log(std::pow(3.0 / kappa, 19.0 / 4.0) + 3.0 / 5.0);
    const double exponent = std::pow(-7.0 / 4.0 + 8.0 / 5.0 * kappa, -43.0 / 50.0);
    return log_bridge_coefficients(log_a_low, log_a_high, exponent);
}

void kappa_log_frequency_ratio(
    double nu_hz,
    double b_gauss,
    double sine,
    double kappa,
    double width,
    double& log_nu_c,
    double& log_x
) {
    log_nu_c = std::log(kEEsu) + std::log(b_gauss) - std::log(2.0 * kPi)
        - std::log(kMElectronG) - std::log(kCCmS);
    log_x = std::log(nu_hz) - log_nu_c - 2.0 * (std::log(width) + std::log(kappa))
        - std::log(sine);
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
    double log_nu_c = 0.0;
    double log_x = 0.0;
    kappa_log_frequency_ratio(nu_hz, b_gauss, sine, kappa, width, log_nu_c, log_x);
    const double log_j_s = kappa_log_dimensionless_emissivity(log_x, sine, kappa);
    const double log_j_nu = std::log(n_e) + 2.0 * std::log(kEEsu) + log_nu_c
        - std::log(kCCmS) + log_j_s;
    return exp_kappa_coefficient(log_j_nu);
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
    double log_nu_c = 0.0;
    double log_x = 0.0;
    kappa_log_frequency_ratio(nu_hz, b_gauss, sine, kappa, width, log_nu_c, log_x);
    const double log_a_s = kappa_log_dimensionless_absorptivity(log_x, kappa, width);
    const double log_alpha = std::log(n_e) + 2.0 * std::log(kEEsu) - std::log(nu_hz)
        - std::log(kMElectronG) - std::log(kCCmS) + log_a_s;
    return exp_kappa_coefficient(log_alpha);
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
