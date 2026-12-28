#pragma once

#include "simularity/geometry.hpp"

#include <optional>

namespace simularity {

struct CartesianConstants {
    double r;
    double theta;
    std::optional<double> phi;
    double E;
    double L;
    double Q;
    double K;
    double p_r;
    double p_theta;
    bool on_axis;
    double null_residual;
};

struct KSInvariants {
    double r, theta;
    std::optional<double> psi;
    double E, L, Q, K, dr_future, dr_scale, p_theta;
    bool on_axis;
    double null_residual;
};

KSInvariants invariants_from_ks(const Geometry& geometry, double x, double y, double z, const Vec4& p_cov);
bool crosses_future_horizon(const Geometry& geometry, const KSInvariants& inv);

struct BLColatitude {
    double r;
    double theta;
    double sin_theta;
};

BLColatitude bl_colatitude(const Geometry& geometry, double x, double y, double z);
CartesianConstants constants_from_ks(
    const Geometry& geometry, double x, double y, double z, const Vec4& p_cov
);

}  // namespace simularity
