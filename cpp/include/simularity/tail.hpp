#pragma once

namespace simularity {

struct TailResult {
    double theta = 0.0;
    double phi = 0.0;
    double w = 0.0;
    double w_target = 0.0;
    int n_steps = 0;
    int n_eval = 0;
    int pole_crossings = 0;
    bool reached_u0 = false;
};

TailResult extend_to_infinity(
    double M,
    double a,
    double E,
    double L,
    double Q,
    double K,
    double r,
    double theta,
    double phi,
    double p_theta,
    double rtol,
    double atol,
    double charge = 0.0
);

}  // namespace simularity
