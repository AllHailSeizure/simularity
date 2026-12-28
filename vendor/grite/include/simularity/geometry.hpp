#pragma once

#include "simularity/linalg.hpp"

#include <utility>

namespace simularity {

class Geometry {
public:
    Geometry(double M, double a = 0.0, double charge = 0.0);

    double M;
    double a;
    double charge;

    bool flat() const { return M == 0.0; }
    double q() const { return charge; }
    double discriminant() const;
    std::pair<double, double> horizons() const;
    double outer_horizon() const;
    double delta(double r) const;
    bool extremal() const;
};

double cartesian_distance(double x, double y, double z);
double kerr_radius(double x, double y, double z, double a = 0.0);

struct KerrSchildFields {
    double r;
    double H;
    Vec4 ell_cov;
    Vec4 ell_up;
};

KerrSchildFields ks_scalar_fields(const Geometry& geometry, double x, double y, double z);

Mat4 metric(const Geometry& geometry, double x, double y, double z);
Mat4 inverse_metric(const Geometry& geometry, double x, double y, double z);
Vec4 principal_null_covector(const Geometry& geometry, double x, double y, double z);
Vec4 principal_null_vector(const Geometry& geometry, double x, double y, double z);
double kerr_schild_h(const Geometry& geometry, double x, double y, double z);

double delta_phi(const Geometry& geometry, double r);
double time_shift(const Geometry& geometry, double r);
double time_shift_derivative(const Geometry& geometry, double r);

void metric_and_derivatives(
    const Geometry& geometry, double x, double y, double z, Mat4& g, Tensor3& dg
);
void inverse_metric_and_derivatives(
    const Geometry& geometry, double x, double y, double z, Mat4& ginv, Tensor3& dginv
);

double killing_energy(const Vec4& p_cov);
double axial_angular_momentum(const Vec4& p_cov, double x, double y);
double null_residual(const Geometry& geometry, double x, double y, double z, const Vec4& p_cov);

void check_exterior(double M, double a, double r, double charge = 0.0);

struct BLMetric {
    double sigma;
    double delta;
    double g_tt;
    double g_tphi;
    double g_rr;
    double g_thth;
    double g_phph;
    double gtt;
    double gtphi;
    double grr;
    double gthth;
    double gphph;
};

BLMetric metric_at(
    double M, double a, double r, double sin_theta, double cos_theta, double charge = 0.0
);
double delta_at(double M, double a, double r, double charge = 0.0);
double equatorial_photon_radius(double M, double a, bool prograde, double charge = 0.0);

}  // namespace simularity
