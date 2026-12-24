#include "simularity/polar.hpp"

#include "simularity/dop853.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace simularity {
namespace {

constexpr double kPoleEpsilon = 1e-12;
constexpr double kCapTime = 10.0;

void to_regular(double chi, double p_chi, double phi, double L, double& x, double& y, double& p_x, double& p_y) {
    chi = std::max(chi, kPolarChiFloor);
    const double cosine = std::cos(phi);
    const double sine = std::sin(phi);
    x = chi * cosine;
    y = chi * sine;
    p_x = (x / chi) * p_chi - (y / (chi * chi)) * L;
    p_y = (y / chi) * p_chi + (x / (chi * chi)) * L;
}

void from_regular(double x, double y, double p_x, double p_y, double& chi, double& p_chi, double& phi) {
    chi = std::hypot(x, y);
    phi = std::atan2(y, x);
    if (chi == 0.0) {
        p_chi = std::hypot(p_x, p_y);
        return;
    }
    p_chi = (x * p_x + y * p_y) / chi;
}

void tail_raw_field(
    double M,
    double a,
    double E,
    double L,
    double Q,
    double K,
    double charge,
    double u,
    double chi,
    double p_chi,
    int hemisphere,
    double& dchi,
    double& dp_chi,
    double& dphi,
    double& dw
) {
    const double st = chi > 0.0 ? std::sin(chi) : kPolarChiFloor;
    const double ct = static_cast<double>(hemisphere) * std::cos(chi);
    dchi = -p_chi;
    const double s2 = st * st;
    double theta_prime = -2.0 * a * a * E * E * st * ct;
    if (L != 0.0) {
        theta_prime += 2.0 * L * L * ct / (st * s2);
    }
    dp_chi = static_cast<double>(hemisphere) * (-0.5 * theta_prime);
    const double b_coeff = a * a * E * E - L * L - Q;
    dw = b_coeff * u + 3.0 * M * K * u * u - 2.0 * (a * a * Q + charge * charge * K) * u * u * u;
    const double delta_u = 1.0 - 2.0 * M * u + (a * a + charge * charge) * u * u;
    const double radial_phi = a * u * (2.0 * M * E - (a * L + charge * charge * E) * u) / delta_u;
    dphi = -radial_phi - L / s2;
}

void regular_rhs(
    double M,
    double a,
    double E,
    double L,
    double Q,
    double K,
    double charge,
    int hemisphere,
    const double* state,
    double* out
) {
    const double u = state[0];
    const double w = state[1];
    const double x = state[2];
    const double y = state[3];
    const double p_x = state[4];
    const double p_y = state[5];
    double chi = 0.0;
    double p_chi = 0.0;
    double phi = 0.0;
    from_regular(x, y, p_x, p_y, chi, p_chi, phi);
    if (chi < kPolarChiFloor) {
        throw std::runtime_error("nonzero-L ray reached the coordinate axis");
    }
    double dchi = 0.0;
    double dp_chi = 0.0;
    double dphi = 0.0;
    double dw = 0.0;
    tail_raw_field(M, a, E, L, Q, K, charge, u, chi, p_chi, hemisphere, dchi, dp_chi, dphi, dw);
    const double dx = (x / chi) * dchi - y * dphi;
    const double dy = (y / chi) * dchi + x * dphi;
    const double d_xc = dx / chi - x * dchi / (chi * chi);
    const double d_yc = dy / chi - y * dchi / (chi * chi);
    const double d_ycc = dy / (chi * chi) - 2.0 * y * dchi / (chi * chi * chi);
    const double d_xcc = dx / (chi * chi) - 2.0 * x * dchi / (chi * chi * chi);
    const double dp_x = d_xc * p_chi + (x / chi) * dp_chi - L * d_ycc;
    const double dp_y = d_yc * p_chi + (y / chi) * dp_chi + L * d_xcc;
    out[0] = w;
    out[1] = dw;
    out[2] = dx;
    out[3] = dy;
    out[4] = dp_x;
    out[5] = dp_y;
    out[6] = dphi;
}

double p_chi_of(const double* state) {
    double chi = 0.0;
    double p_chi = 0.0;
    double phi = 0.0;
    from_regular(state[2], state[3], state[4], state[5], chi, p_chi, phi);
    return p_chi;
}

}  // namespace

bool is_axis_crossing(double L) { return L == 0.0; }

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
) {
    if (is_axis_crossing(L)) {
        throw std::runtime_error("regular polar continuation is reserved for L != 0");
    }
    double x = 0.0;
    double y = 0.0;
    double p_x = 0.0;
    double p_y = 0.0;
    to_regular(chi, p_chi, phi, L, x, y, p_x, p_y);
    std::vector<double> state{u, w, x, y, p_x, p_y, phi};
    const double leave_chi = std::max(kPoleEpsilon, chi);
    TailCapResult result;
    double s = 0.0;

    OdeRhs rhs = [&](double, const double* current, double* out) {
        regular_rhs(M, a, E, L, Q, K, charge, hemisphere, current, out);
    };

    EventSpec done;
    done.fn = [](double, const double* current) { return current[0]; };
    done.direction = -1.0;
    done.terminal = true;
    done.name = "u0";

    if (p_chi > 0.0) {
        EventSpec turn;
        turn.fn = [](double, const double* current) { return p_chi_of(current); };
        turn.direction = -1.0;
        turn.terminal = true;
        turn.name = "turn";
        Dop853Options options;
        options.rtol = rtol;
        options.atol = atol;
        options.t_bound = kCapTime;
        options.nfev_max = 250000;
        const Dop853Result turned = integrate_dop853(rhs, 0.0, state, options, {done, turn});
        result.n_eval += turned.nfev;
        if (turned.event == "u0") {
            from_regular(turned.y[2], turned.y[3], turned.y[4], turned.y[5], result.chi, result.p_chi, result.phi);
            result.phi = turned.y[6];
            result.u = 0.0;
            result.w = turned.y[1];
            result.ds = turned.t;
            result.reached_u0 = true;
            return result;
        }
        if (!turned.success || turned.event != "turn") {
            throw std::runtime_error("polar turn was not reached in the regular tail chart");
        }
        state = turned.y;
        s = turned.t;
    }

    EventSpec leave;
    leave.fn = [leave_chi](double, const double* current) {
        return std::hypot(current[2], current[3]) - leave_chi;
    };
    leave.direction = 1.0;
    leave.terminal = true;
    leave.name = "leave";
    Dop853Options options;
    options.rtol = rtol;
    options.atol = atol;
    options.t_bound = s + kCapTime;
    options.nfev_max = 250000;
    const Dop853Result left = integrate_dop853(rhs, s, state, options, {done, leave});
    result.n_eval += left.nfev;
    if (left.event == "u0") {
        from_regular(left.y[2], left.y[3], left.y[4], left.y[5], result.chi, result.p_chi, result.phi);
        result.phi = left.y[6];
        result.u = 0.0;
        result.w = left.y[1];
        result.ds = left.t;
        result.reached_u0 = true;
        return result;
    }
    if (!left.success || left.event != "leave") {
        throw std::runtime_error("polar continuation did not leave the tail cap");
    }
    from_regular(left.y[2], left.y[3], left.y[4], left.y[5], result.chi, result.p_chi, result.phi);
    result.phi = left.y[6];
    result.u = left.y[0];
    result.w = left.y[1];
    result.ds = left.t;
    result.reached_u0 = false;
    return result;
}

}  // namespace simularity
