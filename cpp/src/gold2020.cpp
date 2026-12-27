#include "simularity/gold2020.hpp"

#include "simularity/constants.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace simularity {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct BlContravariant {
    double gtt;
    double gtphi;
    double gphph;
};

BlContravariant bl_contravariant_metric(double M, double a, double r, double theta) {
    const double cos_th = std::cos(theta);
    const double sin_th = std::sin(theta);
    const double sigma = r * r + a * a * cos_th * cos_th;
    const double delta = r * r - 2.0 * M * r + a * a;
    if (sigma == 0.0 || delta == 0.0) {
        throw std::invalid_argument("metric evaluated on a coordinate singularity");
    }
    const double a2 = a * a;
    const double r2 = r * r;
    const double big_a = (r2 + a2) * (r2 + a2) - delta * a2 * sin_th * sin_th;
    BlContravariant g{};
    g.gtt = -big_a / (sigma * delta);
    g.gtphi = -(2.0 * M * a * r) / (sigma * delta);
    if (sin_th == 0.0) {
        g.gphph = std::numeric_limits<double>::infinity();
    } else {
        g.gphph = 1.0 / (sigma * sin_th * sin_th) - a2 / (sigma * delta);
    }
    return g;
}

FluidState vacuum_state(double x, double y, double z) {
    FluidState fluid;
    fluid.x = x;
    fluid.y = y;
    fluid.z = z;
    fluid.u_up = Vec4{1.0, 0.0, 0.0, 0.0};
    fluid.n_e = 0.0;
    return fluid;
}

}  // namespace

GoldTestSpec gold_test(int index) {
    switch (index) {
        case 1:
            return GoldTestSpec{1, 0.0, -3.0, 0.0, 0.0, 0.9};
        case 2:
            return GoldTestSpec{2, 0.0, -2.0, 0.0, 1.0, 0.0};
        case 3:
            return GoldTestSpec{3, 0.0, 0.0, 10.0 / 3.0, 1.0, 0.9};
        case 4:
            return GoldTestSpec{4, 1.0e5, 0.0, 10.0 / 3.0, 1.0, 0.9};
        case 5:
            return GoldTestSpec{5, 1.0e6, 0.0, 100.0 / 3.0, 1.0, 0.9};
        default:
            throw std::invalid_argument("Gold test index must be 1, 2, 3, 4 or 5");
    }
}

double gold_density_ratio(double r, double theta, double scale_height, double geometric_mass) {
    const double z = scale_height * std::cos(theta);
    const double radial = r / (10.0 * geometric_mass);
    return std::exp(-0.5 * (radial * radial + z * z));
}

double gold_angular_momentum(double r, double theta, double ell0) {
    const double radius_cyl = r * std::sin(theta);
    if (radius_cyl <= 0.0 || ell0 == 0.0) {
        return 0.0;
    }
    return ell0 * std::pow(radius_cyl, 1.0 + kGoldQ) / (1.0 + radius_cyl);
}

Vec4 gold_four_velocity_ks(
    const Geometry& geometry, double x, double y, double z, double ell0
) {
    if (geometry.flat()) {
        throw std::invalid_argument("Gold velocity requires positive geometric mass");
    }
    const BLColatitude bl = bl_colatitude(geometry, x, y, z);
    // Eq. 6 uses mass units; Eq. 8 contracts coordinate angular momentum.
    const double ell = geometry.M * gold_angular_momentum(bl.r / geometry.M, bl.theta, ell0);
    const BlContravariant g = bl_contravariant_metric(geometry.M, geometry.a, bl.r, bl.theta);
    double u_t = 0.0;
    double u_phi = 0.0;
    if (std::isinf(g.gphph)) {
        const double u_bar = 1.0 / std::sqrt(-g.gtt);
        u_t = u_bar * (-g.gtt);
        u_phi = u_bar * (-g.gtphi);
    } else {
        const double quadratic = g.gtt - 2.0 * g.gtphi * ell + g.gphph * ell * ell;
        if (quadratic >= 0.0) {
            throw std::invalid_argument("Gold four-velocity is not timelike");
        }
        const double u_bar = 1.0 / std::sqrt(-quadratic);
        u_t = u_bar * (-g.gtt + g.gtphi * ell);
        u_phi = u_bar * (-g.gtphi + g.gphph * ell);
    }
    return Vec4{u_t, -y * u_phi, x * u_phi, 0.0};
}

GoldAnalyticMedium::GoldAnalyticMedium(
    GoldTestSpec spec_, double r_max, double cn0_, double nu_pivot_hz_
)
    : spec(spec_), r_max_(r_max), cn0(cn0_), nu_pivot_hz(nu_pivot_hz_) {}

FluidState GoldAnalyticMedium::fluid_state(double x, double y, double z) const {
    const Geometry geometry = spec.geometry();
    const BLColatitude bl = bl_colatitude(geometry, x, y, z);
    const double r_plus = geometry.outer_horizon();
    if (bl.r <= r_plus || bl.r >= r_max_ * geometry.M) {
        return vacuum_state(x, y, z);
    }
    FluidState fluid;
    fluid.x = x;
    fluid.y = y;
    fluid.z = z;
    fluid.n_e = gold_density_ratio(bl.r, bl.theta, spec.scale_height, geometry.M);
    try {
        fluid.u_up = gold_four_velocity_ks(geometry, x, y, z, spec.ell0);
    } catch (const std::exception&) {
        return vacuum_state(x, y, z);
    }
    return fluid;
}

TransferCoefficients GoldAnalyticMedium::coefficients(
    const FluidState& fluid, const Vec4&, double nu_hz
) const {
    if (fluid.n_e <= 0.0 || nu_hz <= 0.0) {
        return TransferCoefficients{0.0, 0.0};
    }
    const double ratio = nu_hz / nu_pivot_hz;
    const double j_nu = cn0 * fluid.n_e * std::pow(ratio, -spec.spectral_index);
    double alpha_nu = 0.0;
    if (spec.absorption != 0.0) {
        const double source = std::pow(ratio, kGoldBeta) / spec.absorption;
        alpha_nu = j_nu / source;
    }
    return TransferCoefficients{j_nu, alpha_nu};
}

GoldAnalyticMedium gold_medium(int index, double r_max) {
    return GoldAnalyticMedium(gold_test(index), r_max);
}

}  // namespace simularity
