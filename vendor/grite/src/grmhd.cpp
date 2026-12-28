#include "simularity/grmhd.hpp"

#include "simularity/constants.hpp"
#include "simularity/transfer_units.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace simularity {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNewtonTol = 1.0e-15;
constexpr int kNewtonMax = 40;
constexpr int kPolarOdd[] = {3, 6};

void require_finite_values(std::initializer_list<double> values, const char* message) {
    for (double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(message);
        }
    }
}

double signed_pow(double base, double exponent) {
    if (exponent == std::trunc(exponent)) {
        const int iexp = static_cast<int>(exponent);
        const double magnitude = std::pow(std::fabs(base), iexp);
        if (iexp % 2 == 1) {
            return base == 0.0 ? 0.0 : std::copysign(magnitude, base);
        }
        return magnitude;
    }
    if (base < 0.0) {
        throw std::invalid_argument("non-integer power of a negative base is undefined");
    }
    return std::pow(base, exponent);
}

double mks_theta(double hslope, double x2) {
    return kPi * x2 + 0.5 * (1.0 - hslope) * std::sin(2.0 * kPi * x2);
}

double mks_dtheta_dx2(double hslope, double x2) {
    return kPi + (1.0 - hslope) * kPi * std::cos(2.0 * kPi * x2);
}

double fmks_theta_j(const GrmhdCoordinateMap& coords, double x2) {
    const double y = 2.0 * x2 - 1.0;
    return coords.poly_norm() * y
            * (1.0 + signed_pow(y / coords.poly_xt, coords.poly_alpha) / (coords.poly_alpha + 1.0))
        + 0.5 * kPi;
}

double invert_x2(const GrmhdCoordinateMap& coords, double x1, double theta) {
    double x2 = std::min(1.0, std::max(0.0, theta / kPi));
    for (int iter = 0; iter < kNewtonMax; ++iter) {
        const double residual = grmhd_native_theta(coords, x1, x2) - theta;
        const double deriv = grmhd_native_dtheta_dx2(coords, x1, x2);
        if (deriv == 0.0) {
            throw std::runtime_error("native colatitude map is singular");
        }
        const double step = residual / deriv;
        x2 -= step;
        if (std::fabs(step) < kNewtonTol && std::fabs(residual) < kNewtonTol) {
            return x2;
        }
    }
    const double residual = grmhd_native_theta(coords, x1, x2) - theta;
    if (std::fabs(residual) > 1.0e-12) {
        throw std::runtime_error("FMKS colatitude inversion failed to converge");
    }
    return x2;
}

std::pair<int, double> reflect_theta(int j, int n2) {
    double sign = 1.0;
    while (j < 0 || j >= n2) {
        if (j < 0) {
            j = -1 - j;
            sign = -sign;
        } else if (j >= n2) {
            j = 2 * n2 - 1 - j;
            sign = -sign;
        }
    }
    return {j, sign};
}

int wrap_phi(int k, int n3) {
    int wrapped = k % n3;
    if (wrapped < 0) {
        wrapped += n3;
    }
    return wrapped;
}

struct Bracket {
    int i0 = 0;
    int i1 = 0;
    double weight = 0.0;
};

Bracket bracket_axis(double start, double dx, int n, double value) {
    if (n == 1) {
        return Bracket{0, 0, 0.0};
    }
    const double centre0 = start + 0.5 * dx;
    const double f = (value - centre0) / dx;
    const int i0 = static_cast<int>(std::floor(f));
    return Bracket{i0, i0 + 1, f - static_cast<double>(i0)};
}

void sample_primitive(const GrmhdGrid& grid, int i, int j, int k, double* out) {
    const int i_clamped = std::min(grid.n1 - 1, std::max(0, i));
    const auto [j_mapped, sign] = reflect_theta(j, grid.n2);
    const int k_wrapped = wrap_phi(k, grid.n3);
    const double* sample = grid.primitive(i_clamped, j_mapped, k_wrapped);
    for (int p = 0; p < grid.nprim; ++p) {
        out[p] = sample[p];
    }
    if (sign < 0.0) {
        for (int index : kPolarOdd) {
            if (index < grid.nprim) {
                out[index] = -out[index];
            }
        }
    }
}

Vec4 normalize_timelike(const Geometry& geometry, double x, double y, double z, Vec4 u_up) {
    const Mat4 gcov = metric(geometry, x, y, z);
    const Vec4 u_cov = matvec(gcov, u_up);
    const double norm = dot4(u_up, u_cov);
    if (!std::isfinite(norm) || norm >= 0.0) {
        throw std::invalid_argument("four-velocity is not timelike");
    }
    const double scale = 1.0 / std::sqrt(-norm);
    for (int i = 0; i < 4; ++i) {
        u_up[static_cast<size_t>(i)] *= scale;
    }
    return u_up;
}

Vec4 project_orthogonal(
    const Geometry& geometry, double x, double y, double z, Vec4 b_up, const Vec4& u_up
) {
    const Mat4 gcov = metric(geometry, x, y, z);
    const double projection = dot4(b_up, matvec(gcov, u_up));
    for (int i = 0; i < 4; ++i) {
        b_up[static_cast<size_t>(i)] += projection * u_up[static_cast<size_t>(i)];
    }
    return b_up;
}

FluidState vacuum_state(double x, double y, double z) {
    FluidState fluid;
    fluid.x = x;
    fluid.y = y;
    fluid.z = z;
    fluid.u_up = Vec4{1.0, 0.0, 0.0, 0.0};
    fluid.n_e = 0.0;
    fluid.theta_e = 0.0;
    fluid.b_up = Vec4{0.0, 0.0, 0.0, 0.0};
    return fluid;
}

}  // namespace

GrmhdCoordinateMap::GrmhdCoordinateMap(
    std::string system_,
    double a_,
    double hslope_,
    double r0_,
    double startx1_,
    double poly_xt_,
    double poly_alpha_,
    double mks_smooth_,
    double mass_
)
    : system(std::move(system_)),
      a(a_),
      hslope(hslope_),
      r0(r0_),
      startx1(startx1_),
      poly_xt(poly_xt_),
      poly_alpha(poly_alpha_),
      mks_smooth(mks_smooth_),
      mass(mass_) {
    for (char& ch : system) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    validate();
}

void GrmhdCoordinateMap::validate() const {
    if (system != kCoordMks && system != kCoordFmks) {
        throw std::invalid_argument("coordinate system must be mks or fmks");
    }
    require_finite_values(
        {a, hslope, r0, startx1, poly_xt, poly_alpha, mks_smooth, mass},
        "coordinate parameters must be finite"
    );
    if (mass <= 0.0) {
        throw std::invalid_argument("mass must be positive");
    }
    if (!(hslope > 0.0 && hslope <= 1.0)) {
        throw std::invalid_argument("hslope must lie in (0, 1]");
    }
    if (system == kCoordFmks) {
        if (poly_xt <= 0.0) {
            throw std::invalid_argument("poly_xt must be positive");
        }
        if (poly_alpha <= 0.0) {
            throw std::invalid_argument("poly_alpha must be positive");
        }
    }
}

double GrmhdCoordinateMap::poly_norm() const {
    return 0.5 * kPi
        / (1.0 + 1.0 / ((poly_alpha + 1.0) * std::pow(poly_xt, poly_alpha)));
}

void GrmhdGrid::rebind_owned_data() {
    if (!owned.empty()) {
        data = owned.data();
    }
}

GrmhdGrid::GrmhdGrid(const GrmhdGrid& other)
    : n1(other.n1),
      n2(other.n2),
      n3(other.n3),
      nprim(other.nprim),
      startx(other.startx),
      dx(other.dx),
      r_in(other.r_in),
      r_out(other.r_out),
      gamma(other.gamma),
      owned(other.owned),
      data(other.data) {
    rebind_owned_data();
}

GrmhdGrid::GrmhdGrid(GrmhdGrid&& other) noexcept
    : n1(other.n1),
      n2(other.n2),
      n3(other.n3),
      nprim(other.nprim),
      startx(other.startx),
      dx(other.dx),
      r_in(other.r_in),
      r_out(other.r_out),
      gamma(other.gamma),
      owned(std::move(other.owned)),
      data(other.data) {
    const bool was_owning = !owned.empty();
    rebind_owned_data();
    if (was_owning) {
        other.data = nullptr;
    }
}

GrmhdGrid& GrmhdGrid::operator=(const GrmhdGrid& other) {
    if (this == &other) {
        return *this;
    }
    n1 = other.n1;
    n2 = other.n2;
    n3 = other.n3;
    nprim = other.nprim;
    startx = other.startx;
    dx = other.dx;
    r_in = other.r_in;
    r_out = other.r_out;
    gamma = other.gamma;
    owned = other.owned;
    data = other.data;
    rebind_owned_data();
    return *this;
}

GrmhdGrid& GrmhdGrid::operator=(GrmhdGrid&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    n1 = other.n1;
    n2 = other.n2;
    n3 = other.n3;
    nprim = other.nprim;
    startx = other.startx;
    dx = other.dx;
    r_in = other.r_in;
    r_out = other.r_out;
    gamma = other.gamma;
    owned = std::move(other.owned);
    data = other.data;
    const bool was_owning = !owned.empty();
    rebind_owned_data();
    if (was_owning) {
        other.data = nullptr;
    }
    return *this;
}

void GrmhdGrid::bind_owned(std::vector<double> values) {
    owned = std::move(values);
    data = owned.empty() ? nullptr : owned.data();
}

void GrmhdGrid::bind_view(const double* ptr, int n1_, int n2_, int n3_, int nprim_) {
    n1 = n1_;
    n2 = n2_;
    n3 = n3_;
    nprim = nprim_;
    owned.clear();
    data = ptr;
}

const double* GrmhdGrid::primitive(int i, int j, int k) const {
    if (data == nullptr) {
        throw std::invalid_argument("GRMHD primitive buffer is empty");
    }
    const std::size_t index =
        ((static_cast<std::size_t>(i) * static_cast<std::size_t>(n2) + static_cast<std::size_t>(j))
             * static_cast<std::size_t>(n3)
         + static_cast<std::size_t>(k))
            * static_cast<std::size_t>(nprim);
    return data + index;
}

std::array<double, 3> GrmhdGrid::stopx() const {
    return {startx[0] + n1 * dx[0], startx[1] + n2 * dx[1], startx[2] + n3 * dx[2]};
}

bool GrmhdGrid::contains_native(double x1, double x2, double x3) const {
    const auto stop = stopx();
    (void)x3;
    return startx[0] <= x1 && x1 <= stop[0] && startx[1] <= x2 && x2 <= stop[1];
}

GrmhdCodeUnits::GrmhdCodeUnits(double mass_msun_, double m_unit_g_)
    : mass_msun(mass_msun_), m_unit_g(m_unit_g_) {
    require_finite_values({mass_msun, m_unit_g}, "plasma parameters must be finite");
    if (mass_msun <= 0.0 || m_unit_g <= 0.0) {
        throw std::invalid_argument("black-hole mass and M_unit must be positive");
    }
    mass_g = mass_msun * kMSunG;
    r_g_cm = gravitational_radius_cm_from_msun(mass_msun);
    rho_unit = m_unit_g / (r_g_cm * r_g_cm * r_g_cm);
    u_unit = rho_unit * kCCmS * kCCmS;
    b_unit = kCCmS * std::sqrt(4.0 * kPi * rho_unit);
}

double GrmhdCodeUnits::electron_density(double rho_code) const {
    require_finite_values({rho_code}, "plasma parameters must be finite");
    if (rho_code <= 0.0) {
        return 0.0;
    }
    return rho_code * rho_unit / kMProtonG;
}

double grmhd_native_theta(const GrmhdCoordinateMap& coords, double x1, double x2) {
    require_finite_values({x1, x2}, "coordinate parameters must be finite");
    const double theta_g = mks_theta(coords.hslope, x2);
    if (coords.system == kCoordMks) {
        return theta_g;
    }
    const double blend = std::exp(coords.mks_smooth * (coords.startx1 - x1));
    return theta_g + blend * (fmks_theta_j(coords, x2) - theta_g);
}

double grmhd_native_dtheta_dx2(const GrmhdCoordinateMap& coords, double x1, double x2) {
    const double dtheta_g = mks_dtheta_dx2(coords.hslope, x2);
    if (coords.system == kCoordMks) {
        return dtheta_g;
    }
    const double y = 2.0 * x2 - 1.0;
    const double alpha = coords.poly_alpha;
    const double dtheta_j = 2.0 * coords.poly_norm()
        * (1.0 + signed_pow(y / coords.poly_xt, alpha) / (alpha + 1.0)
           + (alpha * y * signed_pow(y / coords.poly_xt, alpha - 1.0))
               / ((alpha + 1.0) * coords.poly_xt));
    const double blend = std::exp(coords.mks_smooth * (coords.startx1 - x1));
    return dtheta_g + blend * (dtheta_j - dtheta_g);
}

double grmhd_native_dtheta_dx1(const GrmhdCoordinateMap& coords, double x1, double x2) {
    if (coords.system == kCoordMks) {
        return 0.0;
    }
    const double theta_g = mks_theta(coords.hslope, x2);
    const double blend = std::exp(coords.mks_smooth * (coords.startx1 - x1));
    return -coords.mks_smooth * blend * (fmks_theta_j(coords, x2) - theta_g);
}

Vec3 grmhd_native_to_ks(const GrmhdCoordinateMap& coords, double x1, double x2, double x3) {
    require_finite_values({x1, x2, x3}, "coordinate parameters must be finite");
    return Vec3{coords.r0 + std::exp(x1), grmhd_native_theta(coords, x1, x2), x3};
}

Vec3 grmhd_ks_to_native(const GrmhdCoordinateMap& coords, double r, double theta, double phi) {
    require_finite_values({r, theta, phi}, "coordinate parameters must be finite");
    const double radial = r - coords.r0;
    if (radial <= 0.0) {
        throw std::invalid_argument("radius must exceed R0");
    }
    const double x1 = std::log(radial);
    const double x2 = invert_x2(coords, x1, theta);
    return Vec3{x1, x2, phi};
}

Vec3 grmhd_ks_spherical_to_cartesian(double a, double r, double theta, double phi) {
    require_finite_values({a, r, theta, phi}, "coordinate parameters must be finite");
    const double sin_th = std::sin(theta);
    const double cos_ph = std::cos(phi);
    const double sin_ph = std::sin(phi);
    return Vec3{
        (r * cos_ph - a * sin_ph) * sin_th,
        (r * sin_ph + a * cos_ph) * sin_th,
        r * std::cos(theta),
    };
}

Vec3 grmhd_cartesian_to_ks_spherical(double a, double x, double y, double z) {
    const double r = kerr_radius(x, y, z, a);
    Geometry geometry(1.0, a, 0.0);
    const BLColatitude bl = bl_colatitude(geometry, x, y, z);
    double phi = 0.0;
    if (!(x == 0.0 && y == 0.0)) {
        phi = std::atan2(r * y - a * x, r * x + a * y);
    }
    return Vec3{r, bl.theta, phi};
}

Vec3 grmhd_cartesian_to_native(
    const GrmhdCoordinateMap& coords, const Geometry& geometry, double x, double y, double z
) {
    const double scale = geometry.M;
    Geometry unit(1.0, geometry.a / scale, geometry.charge / scale);
    const Vec3 spherical = grmhd_cartesian_to_ks_spherical(unit.a, x / scale, y / scale, z / scale);
    return grmhd_ks_to_native(coords, spherical[0], spherical[1], spherical[2]);
}

Vec3 grmhd_native_to_cartesian(
    const GrmhdCoordinateMap& coords, const Geometry& geometry, double x1, double x2, double x3
) {
    const Vec3 spherical = grmhd_native_to_ks(coords, x1, x2, x3);
    const Vec3 cartesian =
        grmhd_ks_spherical_to_cartesian(coords.a, spherical[0], spherical[1], spherical[2]);
    const double scale = geometry.M;
    return Vec3{cartesian[0] * scale, cartesian[1] * scale, cartesian[2] * scale};
}

Mat4 grmhd_jacobian_ks_spherical_to_cartesian(double a, double r, double theta, double phi) {
    require_finite_values({a, r, theta, phi}, "coordinate parameters must be finite");
    const double sin_th = std::sin(theta);
    const double cos_th = std::cos(theta);
    const double cos_ph = std::cos(phi);
    const double sin_ph = std::sin(phi);
    Mat4 jac{};
    jac[0][0] = 1.0;
    jac[1][1] = cos_ph * sin_th;
    jac[1][2] = (r * cos_ph - a * sin_ph) * cos_th;
    jac[1][3] = (-r * sin_ph - a * cos_ph) * sin_th;
    jac[2][1] = sin_ph * sin_th;
    jac[2][2] = (r * sin_ph + a * cos_ph) * cos_th;
    jac[2][3] = (r * cos_ph - a * sin_ph) * sin_th;
    jac[3][1] = cos_th;
    jac[3][2] = -r * sin_th;
    return jac;
}

Mat4 grmhd_jacobian_native_to_ks(
    const GrmhdCoordinateMap& coords, double x1, double x2, double x3
) {
    (void)x3;
    Mat4 jac{};
    jac[0][0] = 1.0;
    jac[1][1] = std::exp(x1);
    jac[2][1] = grmhd_native_dtheta_dx1(coords, x1, x2);
    jac[2][2] = grmhd_native_dtheta_dx2(coords, x1, x2);
    jac[3][3] = 1.0;
    return jac;
}

Mat4 grmhd_jacobian_native_to_cartesian(
    const GrmhdCoordinateMap& coords, double x1, double x2, double x3
) {
    const Vec3 spherical = grmhd_native_to_ks(coords, x1, x2, x3);
    return matmul(
        grmhd_jacobian_ks_spherical_to_cartesian(
            coords.a, spherical[0], spherical[1], spherical[2]
        ),
        grmhd_jacobian_native_to_ks(coords, x1, x2, x3)
    );
}

std::vector<double> grmhd_interpolate_primitives(
    const GrmhdGrid& grid, double x1, double x2, double x3
) {
    if (grid.n1 < 1 || grid.n2 < 1 || grid.n3 < 1 || grid.nprim < kGrmhdPrimitiveCount) {
        throw std::invalid_argument("primitives must have shape (n1, n2, n3, n_prim>=8)");
    }
    const double period = grid.dx[2] * static_cast<double>(grid.n3);
    double x3_wrapped = grid.startx[2] + std::fmod(x3 - grid.startx[2], period);
    if (x3_wrapped < grid.startx[2]) {
        x3_wrapped += period;
    }
    const Bracket bi = bracket_axis(grid.startx[0], grid.dx[0], grid.n1, x1);
    const Bracket bj = bracket_axis(grid.startx[1], grid.dx[1], grid.n2, x2);
    Bracket bk;
    if (grid.n3 == 1) {
        bk = Bracket{0, 0, 0.0};
    } else {
        const double centre0 = grid.startx[2] + 0.5 * grid.dx[2];
        const double f3 = (x3_wrapped - centre0) / grid.dx[2];
        const int k0 = static_cast<int>(std::floor(f3));
        bk = Bracket{k0, k0 + 1, f3 - static_cast<double>(k0)};
    }

    std::vector<double> accum(static_cast<size_t>(grid.nprim), 0.0);
    std::vector<double> sample(static_cast<size_t>(grid.nprim), 0.0);
    const int i_index[2] = {bi.i0, bi.i1};
    const double i_weight[2] = {1.0 - bi.weight, bi.weight};
    const int j_index[2] = {bj.i0, bj.i1};
    const double j_weight[2] = {1.0 - bj.weight, bj.weight};
    const int k_index[2] = {bk.i0, bk.i1};
    const double k_weight[2] = {1.0 - bk.weight, bk.weight};
    for (int di = 0; di < 2; ++di) {
        for (int dj = 0; dj < 2; ++dj) {
            for (int dk = 0; dk < 2; ++dk) {
                const double weight = i_weight[di] * j_weight[dj] * k_weight[dk];
                sample_primitive(grid, i_index[di], j_index[dj], k_index[dk], sample.data());
                for (int p = 0; p < grid.nprim; ++p) {
                    accum[static_cast<size_t>(p)] += weight * sample[static_cast<size_t>(p)];
                }
            }
        }
    }
    return accum;
}

Mat4 grmhd_spherical_ks_metric(double mass, double a, double r, double theta) {
    require_finite_values({mass, a, r, theta}, "plasma parameters must be finite");
    if (r <= 0.0) {
        throw std::invalid_argument("spherical Kerr-Schild radius must be positive");
    }
    const double cos_th = std::cos(theta);
    const double sin_th = std::sin(theta);
    const double s2 = sin_th * sin_th;
    const double rho2 = r * r + a * a * cos_th * cos_th;
    Mat4 gcov{};
    gcov[0][0] = -1.0 + 2.0 * mass * r / rho2;
    gcov[0][1] = gcov[1][0] = 2.0 * mass * r / rho2;
    gcov[0][3] = gcov[3][0] = -2.0 * a * mass * r * s2 / rho2;
    gcov[1][1] = 1.0 + 2.0 * mass * r / rho2;
    gcov[1][3] = gcov[3][1] = -a * s2 * (1.0 + 2.0 * mass * r / rho2);
    gcov[2][2] = rho2;
    gcov[3][3] = s2 * (rho2 + a * a * s2 * (1.0 + 2.0 * mass * r / rho2));
    return gcov;
}

void grmhd_native_metric(
    const GrmhdCoordinateMap& coords, double x1, double x2, double x3, Mat4& gcov, Mat4& gcon
) {
    const Vec3 spherical = grmhd_native_to_ks(coords, x1, x2, x3);
    const Mat4 gcov_ks =
        grmhd_spherical_ks_metric(coords.mass, coords.a, spherical[0], spherical[1]);
    const Mat4 jac = grmhd_jacobian_native_to_ks(coords, x1, x2, x3);
    gcov = matmul(transpose(jac), matmul(gcov_ks, jac));
    gcon = invert4(gcov);
}

Vec4 grmhd_reconstruct_four_velocity(const Mat4& gcov, const Mat4& gcon, const double* u_prim) {
    double udotu = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            udotu += gcov[i + 1][j + 1] * u_prim[i] * u_prim[j];
        }
    }
    const double ufac = std::sqrt(-1.0 / gcon[0][0] * (1.0 + std::fabs(udotu)));
    Vec4 u_up{};
    u_up[0] = -ufac * gcon[0][0];
    for (int i = 0; i < 3; ++i) {
        u_up[static_cast<size_t>(i + 1)] = u_prim[i] - ufac * gcon[0][i + 1];
    }
    return u_up;
}

Vec4 grmhd_reconstruct_magnetic_field(const Mat4& gcov, const Vec4& u_up, const double* b_prim) {
    const Vec4 u_cov = matvec(gcov, u_up);
    const double udotb = u_cov[1] * b_prim[0] + u_cov[2] * b_prim[1] + u_cov[3] * b_prim[2];
    Vec4 b_up{};
    b_up[0] = udotb;
    if (u_up[0] == 0.0) {
        throw std::invalid_argument("four-velocity time component vanished");
    }
    for (int i = 0; i < 3; ++i) {
        b_up[static_cast<size_t>(i + 1)] = (b_prim[i] + udotb * u_up[static_cast<size_t>(i + 1)]) / u_up[0];
    }
    return b_up;
}

void grmhd_native_four_vectors(
    const GrmhdCoordinateMap& coords,
    double x1,
    double x2,
    double x3,
    const double* primitives,
    Vec4& u_up,
    Vec4& b_up,
    double& b2
) {
    Mat4 gcov{};
    Mat4 gcon{};
    grmhd_native_metric(coords, x1, x2, x3, gcov, gcon);
    u_up = grmhd_reconstruct_four_velocity(gcov, gcon, primitives + 2);
    b_up = grmhd_reconstruct_magnetic_field(gcov, u_up, primitives + 5);
    const Vec4 b_cov = matvec(gcov, b_up);
    b2 = std::max(dot4(b_up, b_cov), 0.0);
}

void grmhd_cartesian_four_vectors(
    const GrmhdCoordinateMap& coords,
    const Geometry& geometry,
    double x1,
    double x2,
    double x3,
    const double* primitives,
    Vec4& u_up,
    Vec4& b_up,
    double& b2
) {
    Vec4 u_native{};
    Vec4 b_native{};
    grmhd_native_four_vectors(coords, x1, x2, x3, primitives, u_native, b_native, b2);
    if (geometry.M <= 0.0) {
        throw std::invalid_argument("GRMHD four-vectors require a Kerr geometry");
    }
    const Mat4 jac = grmhd_jacobian_native_to_cartesian(coords, x1, x2, x3);
    u_up = matvec(jac, u_native);
    b_up = matvec(jac, b_native);
}

double grmhd_plasma_beta(double uu, double b2, double gamma) {
    require_finite_values({uu, b2, gamma}, "plasma parameters must be finite");
    if (b2 <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return 2.0 * (gamma - 1.0) * uu / b2;
}

double grmhd_temperature_ratio(double beta, double r_high, double r_low) {
    require_finite_values({r_high, r_low}, "plasma parameters must be finite");
    if (r_high <= 0.0 || r_low <= 0.0) {
        throw std::invalid_argument("R_high and R_low must be positive");
    }
    if (!std::isfinite(beta)) {
        return r_high;
    }
    const double beta2 = beta * beta;
    return r_high * beta2 / (1.0 + beta2) + r_low / (1.0 + beta2);
}

double grmhd_electron_theta(
    double uu, double rho, double ratio, double gamma_proton, double gamma_electron
) {
    require_finite_values({uu, rho, ratio, gamma_proton, gamma_electron}, "plasma parameters must be finite");
    if (rho <= 0.0 || uu <= 0.0) {
        return 0.0;
    }
    const double denom = (gamma_electron - 1.0) * ratio + (gamma_proton - 1.0);
    if (denom <= 0.0) {
        throw std::invalid_argument("adiabatic indices must exceed 1");
    }
    const double theta_unit = (kMProtonG / kMElectronG) * (gamma_electron - 1.0) * (gamma_proton - 1.0)
        / denom;
    return (uu / rho) * theta_unit;
}

double grmhd_magnetization(double rho, double b2) {
    require_finite_values({rho, b2}, "plasma parameters must be finite");
    if (rho <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return b2 / rho;
}

double grmhd_magnetic_norm_squared(
    const Geometry& geometry, double x, double y, double z, const Vec4& b_up
) {
    const Mat4 gcov = metric(geometry, x, y, z);
    const Vec4 b_cov = matvec(gcov, b_up);
    const double value = dot4(b_up, b_cov);
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return value;
}

double grmhd_fluid_frame_frequency_ratio(const Vec4& k_cov, const Vec4& u_up) {
    const double ratio = -dot4(k_cov, u_up);
    if (!std::isfinite(ratio)) {
        return 0.0;
    }
    return ratio;
}

double grmhd_pitch_angle_cosine(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& k_cov,
    const Vec4& u_up,
    const Vec4& b_up
) {
    const double b2 = grmhd_magnetic_norm_squared(geometry, x, y, z, b_up);
    if (b2 <= 0.0) {
        return 0.0;
    }
    const double nu_ratio = grmhd_fluid_frame_frequency_ratio(k_cov, u_up);
    if (nu_ratio <= 0.0) {
        return 0.0;
    }
    const double cosine = dot4(k_cov, b_up) / (nu_ratio * std::sqrt(b2));
    if (!std::isfinite(cosine)) {
        return 0.0;
    }
    return std::max(-1.0, std::min(1.0, cosine));
}

double grmhd_pitch_angle_sine(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& k_cov,
    const Vec4& u_up,
    const Vec4& b_up
) {
    const double b2 = grmhd_magnetic_norm_squared(geometry, x, y, z, b_up);
    if (b2 <= 0.0) {
        return 0.0;
    }
    const double nu_ratio = grmhd_fluid_frame_frequency_ratio(k_cov, u_up);
    if (nu_ratio <= 0.0) {
        return 0.0;
    }
    const double cosine = grmhd_pitch_angle_cosine(geometry, x, y, z, k_cov, u_up, b_up);
    const double sine = std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
    return std::max(0.0, std::min(1.0, sine));
}

GrmhdPlasma::GrmhdPlasma(
    GrmhdCoordinateMap coords_,
    GrmhdGrid grid_,
    Geometry geometry_,
    double mass_msun,
    double m_unit_g,
    double r_high_,
    double r_low_,
    double sigma_cut_,
    double gamma_electron_,
    std::optional<GrmhdSheathCuts> sheath_,
    double gamma_proton_
)
    : coords(std::move(coords_)),
      grid(std::move(grid_)),
      geometry(std::move(geometry_)),
      units(mass_msun, m_unit_g),
      r_high(r_high_),
      r_low(r_low_),
      sigma_cut(sigma_cut_),
      gamma_electron(gamma_electron_),
      sheath(sheath_),
      gamma_proton(gamma_proton_) {
    validate();
}

void GrmhdPlasma::validate() const {
    coords.validate();
    require_finite_values(
        {r_high, r_low, sigma_cut, gamma_electron, gamma_proton}, "GRMHD adapter parameters must be finite"
    );
    if (gamma_electron <= 1.0 || gamma_proton <= 1.0) {
        throw std::invalid_argument("species adiabatic indices must exceed 1");
    }
    if (r_high <= 0.0 || r_low <= 0.0) {
        throw std::invalid_argument("R_high and R_low must be positive");
    }
    if (sigma_cut <= 0.0) {
        throw std::invalid_argument("sigma_cut must be positive");
    }
    if (geometry.flat() || geometry.charge != 0.0) {
        throw std::invalid_argument("GRMHD dumps require an uncharged Kerr geometry");
    }
    if (sheath) {
        const auto& cut = *sheath;
        require_finite_values({cut.sigma_min, cut.sigma_max, cut.polar_axis_min_rad,
                               cut.density_floor_factor, cut.energy_floor_factor,
                               grid.gamma}, "MAD jet-sheath cut parameters must be finite");
        if (!(0.0 <= cut.sigma_min && cut.sigma_min < cut.sigma_max && cut.sigma_max <= 100.0)
            || !(0.0 < cut.polar_axis_min_rad && cut.polar_axis_min_rad < kPi / 2.0)
            || cut.density_floor_factor < 1.0 || cut.energy_floor_factor < 1.0
            || grid.gamma <= 1.0 || gamma_electron <= 1.0) {
            throw std::invalid_argument("invalid MAD jet-sheath cut, heating, or geometry");
        }
    }
    const double spin = geometry.a / geometry.M;
    if (std::fabs(spin - coords.a) > 1.0e-10) {
        throw std::invalid_argument("geometry spin does not match the dump");
    }
    if (grid.data == nullptr || grid.n1 < 1 || grid.n2 < 1 || grid.n3 < 1
        || grid.nprim < kGrmhdPrimitiveCount) {
        throw std::invalid_argument("primitives must have shape (n1, n2, n3, n_prim>=8)");
    }
}

bool GrmhdPlasma::interpolated_primitives(
    double x, double y, double z, std::vector<double>& out
) const {
    Vec3 native{};
    try {
        native = grmhd_cartesian_to_native(coords, geometry, x, y, z);
    } catch (const std::exception&) {
        return false;
    }
    if (!grid.contains_native(native[0], native[1], native[2])) {
        return false;
    }
    out = grmhd_interpolate_primitives(grid, native[0], native[1], native[2]);
    return true;
}

FluidState GrmhdPlasma::fluid_state(double x, double y, double z) const {
    Vec3 native{};
    try {
        native = grmhd_cartesian_to_native(coords, geometry, x, y, z);
    } catch (const std::exception&) {
        return vacuum_state(x, y, z);
    }
    if (!grid.contains_native(native[0], native[1], native[2])) {
        return vacuum_state(x, y, z);
    }
    const auto primitives = grmhd_interpolate_primitives(grid, native[0], native[1], native[2]);
    const double rho = primitives[0];
    const double uu = primitives[1];
    bool finite = true;
    for (double value : primitives) {
        if (!std::isfinite(value)) {
            finite = false;
            break;
        }
    }
    if (rho <= 0.0 || !finite) {
        return vacuum_state(x, y, z);
    }
    if (sheath) {
        const auto& cut = *sheath;
        const Vec3 spherical = grmhd_native_to_ks(coords, native[0], native[1], native[2]);
        const double r = spherical[0];
        const double theta = spherical[1];
        if (!(std::isfinite(r) && r > 0.0 && theta > cut.polar_axis_min_rad
              && theta < kPi - cut.polar_axis_min_rad
              && rho > cut.density_floor_factor * 1.0e-5 * std::pow(r, -1.5)
              && uu > cut.energy_floor_factor * 1.0e-7 * std::pow(r, -2.5))) {
            return vacuum_state(x, y, z);
        }
    }
    Vec4 u_up{};
    Vec4 b_up{};
    double b2 = 0.0;
    try {
        grmhd_cartesian_four_vectors(
            coords, geometry, native[0], native[1], native[2], primitives.data(), u_up, b_up, b2
        );
        u_up = normalize_timelike(geometry, x, y, z, u_up);
        b_up = project_orthogonal(geometry, x, y, z, b_up, u_up);
    } catch (const std::exception&) {
        return vacuum_state(x, y, z);
    }
    const double sigma = grmhd_magnetization(rho, b2);
    bool allowed = !(sigma > sigma_cut);
    if (sheath) {
        const double u_t = dot4(metric(geometry, x, y, z)[0], u_up);
        const double bernoulli = -(1.0 + grid.gamma * uu / rho) * u_t;
        allowed = sheath->sigma_min < sigma && sigma < sheath->sigma_max
            && std::isfinite(bernoulli) && bernoulli > 1.0;
    }
    if (!allowed) {
        FluidState cut = vacuum_state(x, y, z);
        cut.u_up = u_up;
        return cut;
    }
    FluidState fluid;
    fluid.x = x;
    fluid.y = y;
    fluid.z = z;
    fluid.u_up = u_up;
    fluid.n_e = units.electron_density(rho);
    const double beta = grmhd_plasma_beta(uu, b2, grid.gamma);
    const double ratio = grmhd_temperature_ratio(beta, r_high, r_low);
    fluid.theta_e = grmhd_electron_theta(uu, rho, ratio, gamma_proton, gamma_electron);
    for (int i = 0; i < 4; ++i) {
        b_up[static_cast<size_t>(i)] *= units.b_unit;
    }
    fluid.b_up = b_up;
    return fluid;
}

GrmhdMedium::GrmhdMedium(GrmhdPlasma plasma_, std::optional<KappaSynchrotronEmission> kappa_)
    : plasma(std::move(plasma_)), emission(plasma.geometry), kappa_emission(std::move(kappa_)) {
    plasma.validate();
}

FluidState GrmhdMedium::fluid_state(double x, double y, double z) const {
    return plasma.fluid_state(x, y, z);
}

TransferCoefficients GrmhdMedium::coefficients(
    const FluidState& fluid, const Vec4& k_cov, double nu_hz
) const {
    if (plasma.sheath && (fluid.n_e <= 0.0 || fluid.theta_e <= 0.0)) {
        return TransferCoefficients{0.0, 0.0};
    }
    if (kappa_emission) {
        return kappa_emission->coefficients(fluid, k_cov, nu_hz);
    }
    return emission.coefficients(fluid, k_cov, nu_hz);
}

}  // namespace simularity
