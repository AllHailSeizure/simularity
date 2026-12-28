#pragma once

#include "simularity/geometry.hpp"

namespace simularity {

inline constexpr double POLE_SIN_LIMIT = 1e-6;
inline constexpr double HORIZON_GAP_LIMIT = 1e-4;

struct BLEvent {
    double t;
    double r;
    double theta;
    double phi;
};

struct KSEvent {
    double T;
    double x;
    double y;
    double z;
};

struct BLEmbedding {
    double x;
    double y;
    double z;
    double psi;
};

bool exact_pole(double theta);
BLEmbedding bl_embedding(const Geometry& geometry, double r, double theta, double phi);
KSEvent bl_to_ks(const Geometry& geometry, const BLEvent& event);
BLEvent ks_to_bl(const Geometry& geometry, const KSEvent& event);
Mat4 jacobian_bl_to_ks(const Geometry& geometry, double r, double theta, double phi);
Mat4 jacobian_ks_to_bl(const Geometry& geometry, const KSEvent& event);

Vec4 transform_vector_bl_to_ks(const Mat4& jacobian, const Vec4& vector);
Vec4 transform_vector_ks_to_bl(const Mat4& jacobian, const Vec4& vector);
Vec4 transform_covector_bl_to_ks(const Mat4& jacobian, const Vec4& covector);
Vec4 transform_covector_ks_to_bl(const Mat4& jacobian, const Vec4& covector);

bool chart_is_ill_conditioned(const Geometry& geometry, double r, double theta);

}  // namespace simularity
