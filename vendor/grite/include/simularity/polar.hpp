#pragma once

namespace simularity {

inline constexpr double kPolarChiFloor = 1e-18;

bool is_axis_crossing(double L);

struct TailCapResult {
    double u = 0.0;
    double w = 0.0;
    double chi = 0.0;
    double p_chi = 0.0;
    double phi = 0.0;
    double ds = 0.0;
    bool reached_u0 = false;
    int n_eval = 0;
};

TailCapResult continue_tail_polar_cap(
    double M,
    double a,
    double E,
    double L,
    double Q,
    double K,
    double u,
    double w,
    double chi,
    double p_chi,
    double phi,
    int hemisphere,
    double rtol,
    double atol,
    double charge
);

}  // namespace simularity
