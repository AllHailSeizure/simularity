#pragma once

#include "simularity/charts.hpp"
#include "simularity/geometry.hpp"

#include <optional>
#include <string>

namespace simularity {

struct LocalLaunch {
    Vec4 p_cov;
    Vec4 p_up;
    double E;
    double Lz;
    std::optional<Vec4> bl_momentum;
};

class CartesianObserver {
public:
    CartesianObserver(
        Geometry geometry,
        double x,
        double y,
        double z,
        std::string model = "zamo",
        std::optional<Vec3> beta = std::nullopt,
        double T = 0.0,
        double roll = 0.0,
        std::optional<BLEvent> bl_event = std::nullopt
    );

    static CartesianObserver from_bl(
        double M,
        double a,
        double r,
        double theta = 1.5707963267948966,
        double phi = 0.0,
        double charge = 0.0,
        std::string model = "zamo",
        std::optional<Vec3> beta = std::nullopt,
        double t = 0.0,
        double roll = 0.0
    );

    static CartesianObserver from_ks(
        Geometry geometry,
        double T,
        double x,
        double y,
        double z,
        const Mat4& frame,
        std::optional<double> interior_margin = std::nullopt
    );

    LocalLaunch launch(const Vec3& direction) const;
    Vec3 pointing(bool outward = false) const;

    Geometry geometry;
    std::string model;
    double roll;
    KSEvent event;
    double r;
    Mat4 metric;
    Mat4 inverse_metric;
    Mat4 frame;
    Vec4 u;
    Vec3 beta;
    bool on_axis;
    std::optional<double> interior_stop;
    std::optional<Mat4> jacobian;
    std::optional<double> lapse;
    std::optional<BLEvent> bl_event;

private:
    CartesianObserver(Geometry geometry, KSEvent event, Mat4 frame, std::optional<double> interior_margin);
    void init_from_bl();
    void init_axis(const std::string& model, std::optional<Vec3> beta);
};

Vec3 direction_in_unrolled_frame(const Vec3& direction, double roll);
Mat4 boost_matrix(const Vec3& beta, std::optional<double> gamma = std::nullopt);

}  // namespace simularity
