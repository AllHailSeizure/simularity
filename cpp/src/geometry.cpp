#include "simularity/geometry.hpp"

#include "simularity/exact.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace simularity {
namespace {

void require_radius(double r, const Geometry& geometry) {
    if (r == 0.0 && !geometry.flat()) {
        throw std::invalid_argument("Cartesian Kerr-Schild metric is singular at the Kerr ring r = 0");
    }
}

std::pair<double, Vec3> radius_and_gradient(double x, double y, double z, double a) {
    const double r = kerr_radius(x, y, z, a);
    if (a == 0.0) {
        if (r == 0.0) {
            throw std::invalid_argument("radial derivatives are undefined at the origin");
        }
        return {r, Vec3{x / r, y / r, z / r}};
    }
    if (r == 0.0) {
        throw std::invalid_argument("Kerr radius derivatives are singular on the disk r = 0");
    }
    const double tmp = x * x + y * y + z * z - a * a;
    const double scale = std::hypot(tmp, 2.0 * a * z);
    Vec3 dr{
        x * r / scale,
        y * r / scale,
        z * (scale + x * x + y * y + z * z + a * a) / (2.0 * r * scale),
    };
    return {r, dr};
}

struct SpatialDerivatives {
    double r;
    double H;
    Vec4 ell;
    Vec4 ell_up;
    Vec3 dH;
    std::array<Vec4, 3> dell;
};

SpatialDerivatives spatial_derivatives(const Geometry& geometry, double x, double y, double z) {
    SpatialDerivatives out{};
    if (geometry.flat()) {
        const KerrSchildFields fields = ks_scalar_fields(geometry, x, y, z);
        out.r = fields.r;
        out.H = fields.H;
        out.ell = fields.ell_cov;
        out.ell_up = fields.ell_up;
        return out;
    }
    const auto [r, dr] = radius_and_gradient(x, y, z, geometry.a);
    require_radius(r, geometry);
    const double a = geometry.a;
    const double q2 = geometry.charge * geometry.charge;
    const double polar = r * r * r * r + a * a * z * z;
    const double numer = (2.0 * geometry.M * r - q2) * r * r;
    const double two_h = numer / polar;
    out.r = r;
    out.H = 0.5 * two_h;
    const double denom = r * r + a * a;
    out.ell = Vec4{1.0, (r * x + a * y) / denom, (r * y - a * x) / denom, z / r};
    const double d_numer_dr = 6.0 * geometry.M * r * r - 2.0 * q2 * r;
    const double d_polar_dr = 4.0 * r * r * r;
    const double d_two_h_dr = (d_numer_dr * polar - numer * d_polar_dr) / (polar * polar);
    const double d_two_h_dz = -numer * (2.0 * a * a * z) / (polar * polar);
    for (int i = 0; i < 3; ++i) {
        out.dH[i] = 0.5 * (d_two_h_dr * dr[i] + (i == 2 ? d_two_h_dz : 0.0));
        const double d_denom = 2.0 * r * dr[i];
        out.dell[i][1] = ((dr[i] * x + (i == 0 ? r : 0.0) + (i == 1 ? a : 0.0)) * denom
                          - (r * x + a * y) * d_denom)
            / (denom * denom);
        out.dell[i][2] = ((dr[i] * y + (i == 1 ? r : 0.0) - (i == 0 ? a : 0.0)) * denom
                          - (r * y - a * x) * d_denom)
            / (denom * denom);
        out.dell[i][3] = (((i == 2) ? r : 0.0) - z * dr[i]) / (r * r);
    }
    out.ell_up = matvec(ETA, out.ell);
    return out;
}

double spherical_photon_orbit(double M, double charge) {
    if (M <= 0.0) {
        throw std::invalid_argument("a black hole requires positive mass");
    }
    if (charge == 0.0) {
        return 3.0 * M;
    }
    return (3.0 * M + std::sqrt(9.0 * M * M - 8.0 * charge * charge)) / 2.0;
}

double bisect_photon_radius(double M, double a, double spin, double charge, double horizon) {
    auto radial = [&](double r) {
        const double delta = (r - horizon) * (r + horizon - 2.0 * M);
        const double root = std::sqrt(M * r - charge * charge);
        return delta - (root - spin) * (root - spin);
    };
    double lo = horizon;
    double hi = 5.0 * M;
    double flo = radial(lo);
    double fhi = radial(hi);
    if (flo == 0.0) {
        return lo;
    }
    if (fhi == 0.0) {
        return hi;
    }
    if (flo * fhi > 0.0) {
        throw std::runtime_error("charged equatorial photon orbit is not bracketed");
    }
    const double xtol = 1e-15 * M;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fmid = radial(mid);
        if (std::fabs(hi - lo) <= xtol || fmid == 0.0) {
            return mid;
        }
        if (flo * fmid <= 0.0) {
            hi = mid;
            fhi = fmid;
        } else {
            lo = mid;
            flo = fmid;
        }
    }
    return 0.5 * (lo + hi);
}

}  // namespace

Geometry::Geometry(double M_, double a_, double charge_) : M(M_), a(a_), charge(charge_) {
    require_finite({M, a, charge});
    if (M == 0.0) {
        if (a != 0.0 || charge != 0.0) {
            throw std::invalid_argument("flat space requires M = a = charge = 0");
        }
        return;
    }
    if (M < 0.0) {
        throw std::invalid_argument("mass must be non-negative");
    }
    if (horizon_discriminant(M, a, charge) < 0.0) {
        throw std::invalid_argument("spin and charge exceed the extremal bound a² + charge² <= M²");
    }
}

double Geometry::discriminant() const {
    if (flat()) {
        return 0.0;
    }
    return horizon_discriminant(M, a, charge);
}

std::pair<double, double> Geometry::horizons() const {
    if (flat()) {
        throw std::invalid_argument("flat space has no horizon");
    }
    const double disc = discriminant();
    const double root = std::sqrt(disc);
    return {M + root, M - root};
}

double Geometry::outer_horizon() const {
    if (flat()) {
        return 0.0;
    }
    return M + std::sqrt(discriminant());
}

double Geometry::delta(double r) const { return delta_at(M, a, r, charge); }

bool Geometry::extremal() const { return !flat() && discriminant() == 0.0; }

double cartesian_distance(double x, double y, double z) {
    require_finite({x, y, z});
    return std::sqrt(x * x + y * y + z * z);
}

double kerr_radius(double x, double y, double z, double a) {
    require_finite({x, y, z, a});
    const double rho2 = x * x + y * y;
    const double radius2 = rho2 + z * z;
    if (a == 0.0) {
        return std::sqrt(radius2);
    }
    const double tmp = radius2 - a * a;
    const double disc = std::hypot(tmp, 2.0 * a * z);
    if (z == 0.0 && radius2 <= a * a) {
        return 0.0;
    }
    double r2 = 0.0;
    if (tmp >= 0.0) {
        r2 = 0.5 * (tmp + disc);
    } else {
        r2 = (a * a * z * z) / (0.5 * (disc - tmp));
    }
    return std::sqrt(std::max(r2, 0.0));
}

KerrSchildFields ks_scalar_fields(const Geometry& geometry, double x, double y, double z) {
    KerrSchildFields fields{};
    fields.r = kerr_radius(x, y, z, geometry.a);
    require_radius(fields.r, geometry);
    if (geometry.flat()) {
        if (fields.r == 0.0) {
            fields.ell_cov = Vec4{1.0, 0.0, 0.0, 0.0};
        } else {
            fields.ell_cov = Vec4{1.0, x / fields.r, y / fields.r, z / fields.r};
        }
        fields.H = 0.0;
        fields.ell_up = matvec(ETA, fields.ell_cov);
        return fields;
    }
    const double a = geometry.a;
    const double denom = fields.r * fields.r + a * a;
    const double polar = fields.r * fields.r * fields.r * fields.r + a * a * z * z;
    const double two_h =
        (2.0 * geometry.M * fields.r - geometry.charge * geometry.charge) * fields.r * fields.r / polar;
    fields.H = 0.5 * two_h;
    fields.ell_cov = Vec4{
        1.0,
        (fields.r * x + a * y) / denom,
        (fields.r * y - a * x) / denom,
        z / fields.r,
    };
    fields.ell_up = matvec(ETA, fields.ell_cov);
    return fields;
}

Mat4 metric(const Geometry& geometry, double x, double y, double z) {
    const KerrSchildFields fields = ks_scalar_fields(geometry, x, y, z);
    Mat4 g = ETA;
    const Mat4 ll = outer(fields.ell_cov, fields.ell_cov);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            g[i][j] += (2.0 * fields.H) * ll[i][j];
        }
    }
    return g;
}

Mat4 inverse_metric(const Geometry& geometry, double x, double y, double z) {
    const KerrSchildFields fields = ks_scalar_fields(geometry, x, y, z);
    Mat4 ginv = ETA;
    const Mat4 ll = outer(fields.ell_up, fields.ell_up);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            ginv[i][j] -= (2.0 * fields.H) * ll[i][j];
        }
    }
    return ginv;
}

Vec4 principal_null_covector(const Geometry& geometry, double x, double y, double z) {
    if (geometry.flat() && kerr_radius(x, y, z, geometry.a) == 0.0) {
        throw std::invalid_argument("principal null direction is undefined at the origin");
    }
    return ks_scalar_fields(geometry, x, y, z).ell_cov;
}

Vec4 principal_null_vector(const Geometry& geometry, double x, double y, double z) {
    if (geometry.flat() && kerr_radius(x, y, z, geometry.a) == 0.0) {
        throw std::invalid_argument("principal null direction is undefined at the origin");
    }
    return ks_scalar_fields(geometry, x, y, z).ell_up;
}

double kerr_schild_h(const Geometry& geometry, double x, double y, double z) {
    return ks_scalar_fields(geometry, x, y, z).H;
}

double delta_phi(const Geometry& geometry, double r) {
    require_finite({r});
    if (geometry.flat() || geometry.a == 0.0) {
        return 0.0;
    }
    const auto [r_plus, r_minus] = geometry.horizons();
    if (r <= r_plus) {
        throw std::invalid_argument("azimuth twist is defined for exterior radii r > r₊");
    }
    const double gap = r_plus - r_minus;
    if (gap == 0.0) {
        return geometry.a / (r - geometry.M);
    }
    return geometry.a / gap * std::log1p(gap / (r - r_plus));
}

double time_shift(const Geometry& geometry, double r) {
    require_finite({r});
    if (geometry.flat()) {
        return 0.0;
    }
    const auto [r_plus, r_minus] = geometry.horizons();
    const double gap = r_plus - r_minus;
    if (gap == 0.0) {
        if (r == geometry.M) {
            throw std::invalid_argument("Kerr-Schild time shift diverges on the extremal horizon");
        }
        return 2.0 * geometry.M * std::log(std::fabs(r - geometry.M))
            - (geometry.M * geometry.M + geometry.a * geometry.a) / (r - geometry.M);
    }
    if (r == r_plus || r == r_minus) {
        throw std::invalid_argument("Kerr-Schild time shift diverges on a horizon");
    }
    double log_ratio = 0.0;
    if (r > r_plus) {
        log_ratio = std::log1p(gap / (r - r_plus));
    } else {
        log_ratio = std::log(std::fabs((r - r_minus) / (r - r_plus)));
    }
    return -((r_plus * r_plus + geometry.a * geometry.a) / gap) * log_ratio
        + 2.0 * geometry.M * std::log(std::fabs(r - r_minus));
}

double time_shift_derivative(const Geometry& geometry, double r) {
    if (geometry.flat()) {
        return 0.0;
    }
    const double delta = geometry.delta(r);
    if (delta == 0.0) {
        throw std::invalid_argument("Kerr-Schild time shift derivative diverges on a horizon");
    }
    return (2.0 * geometry.M * r - geometry.charge * geometry.charge) / delta;
}

void metric_and_derivatives(
    const Geometry& geometry, double x, double y, double z, Mat4& g, Tensor3& dg
) {
    const SpatialDerivatives d = spatial_derivatives(geometry, x, y, z);
    g = ETA;
    const Mat4 ll = outer(d.ell, d.ell);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            g[i][j] += (2.0 * d.H) * ll[i][j];
        }
    }
    dg = Tensor3{};
    for (int i = 0; i < 3; ++i) {
        const Mat4 term1 = outer(d.ell, d.ell);
        const Mat4 term2 = outer(d.dell[i], d.ell);
        const Mat4 term3 = outer(d.ell, d.dell[i]);
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) {
                dg[i + 1][mu][nu] =
                    (2.0 * d.dH[i]) * term1[mu][nu] + (2.0 * d.H) * (term2[mu][nu] + term3[mu][nu]);
            }
        }
    }
}

void inverse_metric_and_derivatives(
    const Geometry& geometry, double x, double y, double z, Mat4& ginv, Tensor3& dginv
) {
    const SpatialDerivatives d = spatial_derivatives(geometry, x, y, z);
    ginv = ETA;
    const Mat4 ll = outer(d.ell_up, d.ell_up);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            ginv[i][j] -= (2.0 * d.H) * ll[i][j];
        }
    }
    dginv = Tensor3{};
    for (int i = 0; i < 3; ++i) {
        const Vec4 dell_up = matvec(ETA, d.dell[i]);
        const Mat4 term1 = outer(d.ell_up, d.ell_up);
        const Mat4 term2 = outer(dell_up, d.ell_up);
        const Mat4 term3 = outer(d.ell_up, dell_up);
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) {
                dginv[i + 1][mu][nu] = -(2.0 * d.dH[i]) * term1[mu][nu]
                    - (2.0 * d.H) * (term2[mu][nu] + term3[mu][nu]);
            }
        }
    }
}

double killing_energy(const Vec4& p_cov) { return -p_cov[0]; }

double axial_angular_momentum(const Vec4& p_cov, double x, double y) {
    return -y * p_cov[1] + x * p_cov[2];
}

double null_residual(const Geometry& geometry, double x, double y, double z, const Vec4& p_cov) {
    const Mat4 ginv = inverse_metric(geometry, x, y, z);
    const Vec4 p_up = matvec(ginv, p_cov);
    return dot4(p_cov, p_up);
}

double delta_at(double M, double a, double r, double charge) {
    const double gap = r - M;
    return gap * gap - horizon_discriminant(M, a, charge);
}

BLMetric metric_at(
    double M, double a, double r, double sin_theta, double cos_theta, double charge
) {
    const double sin2 = sin_theta * sin_theta;
    const double cos2 = cos_theta * cos_theta;
    const double sigma = r * r + a * a * cos2;
    const double delta = delta_at(M, a, r, charge);
    if (sigma == 0.0 || delta == 0.0 || sin2 == 0.0) {
        throw std::invalid_argument("metric evaluated on a coordinate singularity");
    }
    const double a2 = a * a;
    const double r2 = r * r;
    const double big_a = (r2 + a2) * (r2 + a2) - delta * a2 * sin2;
    BLMetric g{};
    g.sigma = sigma;
    g.delta = delta;
    g.g_tt = (a2 * sin2 - delta) / sigma;
    const double drag = 2.0 * M * a * r - a * charge * charge;
    g.g_tphi = -drag * sin2 / sigma;
    g.g_rr = sigma / delta;
    g.g_thth = sigma;
    g.g_phph = big_a * sin2 / sigma;
    g.gtt = -big_a / (sigma * delta);
    g.gtphi = -drag / (sigma * delta);
    g.grr = delta / sigma;
    g.gthth = 1.0 / sigma;
    g.gphph = 1.0 / (sigma * sin2) - a2 / (sigma * delta);
    return g;
}

void check_exterior(double M, double a, double r, double charge) {
    const double horizon = (M == 0.0 && a == 0.0 && charge == 0.0)
        ? 0.0
        : (M + std::sqrt(horizon_discriminant(M, a, charge)));
    if (!std::isfinite(r) || r <= horizon) {
        throw std::invalid_argument("observer must be exterior to the outer horizon");
    }
}

double equatorial_photon_radius(double M, double a, bool prograde, double charge) {
    const double horizon = M + std::sqrt(horizon_discriminant(M, a, charge));
    if (a == 0.0) {
        return spherical_photon_orbit(M, charge);
    }
    const double spin = prograde ? std::fabs(a) : -std::fabs(a);
    if (horizon_discriminant(M, a, charge) == 0.0) {
        return std::max(M, 2.0 * (M - spin));
    }
    if (charge != 0.0) {
        return bisect_photon_radius(M, a, spin, charge, horizon);
    }
    const double a_star = a / M;
    const double smaller = 2.0 * M * (1.0 + std::cos((2.0 / 3.0) * std::acos(-a_star)));
    const double larger = 2.0 * M * (1.0 + std::cos((2.0 / 3.0) * std::acos(a_star)));
    if (a >= 0.0) {
        return prograde ? smaller : larger;
    }
    return prograde ? larger : smaller;
}

}  // namespace simularity
