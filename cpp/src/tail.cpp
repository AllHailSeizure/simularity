#include "simularity/tail.hpp"

#include "simularity/dop853.hpp"
#include "simularity/polar.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace simularity {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kPoleEpsilon = 1e-12;

double w2(double E, double B, double M, double K, double a, double Q, double u, double charge) {
    return E * E + B * u * u + 2.0 * M * K * u * u * u
        - (a * a * Q + charge * charge * K) * u * u * u * u;
}

}  // namespace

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
    double charge
) {
    if (r <= 0.0) {
        throw std::invalid_argument("tail handoff radius must be positive");
    }
    const double u0 = 1.0 / r;
    const double B = a * a * E * E - L * L - Q;
    const double rad = w2(E, B, M, K, a, Q, u0, charge);
    if (rad <= 0.0) {
        throw std::runtime_error("tail first integral is not positive at handoff");
    }
    const double w0 = -std::sqrt(rad);
    int hemisphere = 1;
    double chi = theta;
    double p_chi = p_theta;
    if (theta > kPi / 2.0) {
        hemisphere = -1;
        chi = kPi - theta;
        p_chi = -p_theta;
    }
    const bool freeze = std::fabs(theta - kPi / 2.0) <= 1e-14 && std::fabs(p_theta) <= 1e-14;
    if (freeze) {
        chi = kPi / 2.0;
        p_chi = 0.0;
        hemisphere = 1;
    }

    double lam = 0.0;
    const double lam_max = std::max(10.0 * u0 / std::max(E, 1e-6), 1.0);
    std::vector<double> y{u0, w0, chi, p_chi, phi};
    TailResult result;
    bool reached = false;
    double w_final = 0.0;

    auto field = [&](const std::vector<double>& state, int hemi, std::vector<double>& out) {
        const double u = state[0];
        const double w = state[1];
        const double chi_s = state[2];
        const double p_chi_s = state[3];
        double sin_theta;
        double cos_theta;
        double dchi;
        double dp_chi;
        if (freeze) {
            sin_theta = 1.0;
            cos_theta = 0.0;
            dchi = 0.0;
            dp_chi = 0.0;
        } else {
            sin_theta = chi_s > kPoleEpsilon ? std::sin(chi_s) : kPoleEpsilon;
            cos_theta = static_cast<double>(hemi) * std::cos(chi_s);
            dchi = -p_chi_s;
            const double s2 = sin_theta * sin_theta;
            double theta_prime = -2.0 * a * a * E * E * sin_theta * cos_theta;
            if (L != 0.0) {
                theta_prime += 2.0 * L * L * cos_theta / (sin_theta * s2);
            }
            const double dp_theta = -0.5 * theta_prime;
            dp_chi = static_cast<double>(hemi) * dp_theta;
        }
        const double dw = B * u + 3.0 * M * K * u * u - 2.0 * (a * a * Q + charge * charge * K) * u * u * u;
        const double delta_u = 1.0 - 2.0 * M * u + (a * a + charge * charge) * u * u;
        const double radial_phi = a * u * (2.0 * M * E - (a * L + charge * charge * E) * u) / delta_u;
        const double dphi = -radial_phi - L / (sin_theta * sin_theta);
        out = {w, dw, dchi, dp_chi, dphi};
    };

    for (int segment = 0; segment < 10000; ++segment) {
        OdeRhs rhs = [&](double, const double* state, double* out) {
            std::vector<double> yv(state, state + 5);
            std::vector<double> dy;
            field(yv, hemisphere, dy);
            for (int i = 0; i < 5; ++i) {
                out[i] = dy[static_cast<size_t>(i)];
            }
        };
        std::vector<EventSpec> events;
        EventSpec done;
        done.fn = [](double, const double* state) { return state[0]; };
        done.direction = -1.0;
        done.terminal = true;
        done.name = "u0";
        events.push_back(done);
        if (!freeze) {
            EventSpec pole;
            pole.fn = [](double, const double* state) { return state[2] - kPoleEpsilon; };
            pole.direction = -1.0;
            pole.terminal = true;
            pole.name = "pole";
            events.push_back(pole);
            EventSpec equator;
            equator.fn = [](double, const double* state) { return state[2] - kPi / 2.0; };
            equator.direction = 1.0;
            equator.terminal = true;
            equator.name = "equator";
            events.push_back(equator);
        }
        Dop853Options options;
        options.rtol = rtol;
        options.atol = atol;
        options.t_bound = lam_max;
        options.nfev_max = 250000;
        Dop853Result sol = integrate_dop853(rhs, lam, y, options, events);
        result.n_steps += sol.n_steps;
        result.n_eval += sol.nfev;
        if (!sol.success) {
            if (sol.y.size() == 5) {
                y = sol.y;
                lam = sol.t;
            }
            const double chi_now = y[2];
            const double p_chi_now = y[3];
            if (!freeze && chi_now < 1e-6 && p_chi_now > 0.0 && !is_axis_crossing(L)) {
                const TailCapResult cap = continue_tail_polar_cap(
                    M, a, E, L, Q, K, y[0], y[1], chi_now, p_chi_now, y[4],
                    hemisphere, rtol, atol, charge
                );
                result.n_eval += cap.n_eval;
                y[0] = cap.u;
                y[1] = cap.w;
                y[2] = cap.chi;
                y[3] = cap.p_chi;
                y[4] = cap.phi;
                lam += cap.ds;
                result.pole_crossings += 1;
                if (cap.reached_u0) {
                    y[0] = 0.0;
                    reached = true;
                    w_final = y[1];
                    break;
                }
                continue;
            }
            throw std::runtime_error(std::string("tail integrator failed: ") + sol.failure);
        }
        y = sol.y;
        lam = sol.t;
        if (sol.event == "u0") {
            y[0] = 0.0;
            reached = true;
            w_final = y[1];
            break;
        }
        if (!freeze && sol.event == "pole") {
            if (!is_axis_crossing(L)) {
                const TailCapResult cap = continue_tail_polar_cap(
                    M, a, E, L, Q, K, y[0], y[1], y[2], y[3], y[4],
                    hemisphere, rtol, atol, charge
                );
                result.n_eval += cap.n_eval;
                y[0] = cap.u;
                y[1] = cap.w;
                y[2] = cap.chi;
                y[3] = cap.p_chi;
                y[4] = cap.phi;
                lam += cap.ds;
                result.pole_crossings += 1;
                if (cap.reached_u0) {
                    y[0] = 0.0;
                    reached = true;
                    w_final = y[1];
                    break;
                }
                continue;
            }
            const double p_chi_s = y[3];
            const double speed = std::fabs(p_chi_s) > 1e-30 ? std::fabs(p_chi_s) : 1e-30;
            const double ds = 2.0 * kPoleEpsilon / speed;
            std::vector<double> rates;
            field(y, hemisphere, rates);
            const double u = y[0];
            const double du = rates[0];
            // The analytic nudge is not an ODE event. If u = 0 falls inside
            // that step, keep the infinity endpoint and the polar sky.
            if (u <= 0.0 || (du < 0.0 && u + ds * du <= 0.0)) {
                const double ds_inf = (u > 0.0 && du < 0.0) ? -u / du : 0.0;
                for (int i = 0; i < 5; ++i) {
                    y[static_cast<size_t>(i)] += ds_inf * rates[static_cast<size_t>(i)];
                }
                y[0] = 0.0;
                y[2] = 0.0;
                lam += ds_inf;
                reached = true;
                w_final = y[1];
                result.pole_crossings += 1;
                break;
            }
            for (int i = 0; i < 5; ++i) {
                y[static_cast<size_t>(i)] += ds * rates[static_cast<size_t>(i)];
            }
            y[2] = kPoleEpsilon;
            y[3] = -p_chi_s;
            y[4] = y[4] + kPi;
            lam += ds;
            result.pole_crossings += 1;
            continue;
        }
        if (!freeze && sol.event == "equator") {
            y[2] = kPi / 2.0;
            y[3] = -y[3];
            hemisphere = -hemisphere;
            continue;
        }
        break;
    }
    if (!reached) {
        throw std::runtime_error("tail did not reach u = 0");
    }
    chi = y[2];
    double theta_f;
    if (freeze) {
        theta_f = kPi / 2.0;
    } else if (hemisphere > 0) {
        theta_f = chi;
    } else {
        theta_f = kPi - chi;
    }
    result.theta = theta_f;
    result.phi = y[4];
    result.w = w_final;
    result.w_target = -E;
    result.reached_u0 = true;
    return result;
}

}  // namespace simularity
