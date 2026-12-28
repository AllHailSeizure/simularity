#include "simularity/worldline.hpp"
#include "simularity/hamiltonian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace simularity {
namespace {
Vec4 vec_at(const double* state, int start) {
    return Vec4{state[start], state[start+1], state[start+2], state[start+3]};
}

Vec4 projected_acceleration(const ProperAcceleration& callback, double tau,
                            const Vec4& pos, const Vec4& u, const Mat4& g) {
    if (!callback) return Vec4{};
    Vec4 acc = callback(tau, pos, u);
    require_finite({acc[0], acc[1], acc[2], acc[3]});
    const double parallel = dot4(u, matvec(g, acc));
    for (int i=0; i<4; ++i) acc[i] += parallel*u[i];
    return acc;
}

Tensor3 christoffel(const Mat4& ginv, const Tensor3& dg) {
    Tensor3 gamma{};
    for (int m=0; m<4; ++m) for (int a=0; a<4; ++a) for (int b=0; b<4; ++b) {
        for (int n=0; n<4; ++n) {
            gamma[m][a][b] += 0.5*ginv[m][n]*(dg[a][n][b]+dg[b][n][a]-dg[n][a][b]);
        }
    }
    return gamma;
}
}

Dop853Result integrate_worldline_segment(
    const Geometry& geometry, const std::vector<double>& state0,
    double tau0, double tau_max, double stop_radius,
    const ProperAcceleration& acceleration, bool watch_activation,
    double rtol, double atol, double max_step
) {
    if (state0.size() != kWorldlineStateSize || !std::all_of(state0.begin(), state0.end(), [](double x){return std::isfinite(x);})) {
        throw std::invalid_argument("worldline packed state must have 20 finite components");
    }
    if ((!geometry.flat() && !(stop_radius > 0.0)) || stop_radius < 0.0 || !std::isfinite(stop_radius)) throw std::invalid_argument("worldline stop radius must be positive and finite");
    const OdeRhs rhs = [&](double tau, const double* state, double* out) {
        const Vec4 pos = vec_at(state, 0), mom = vec_at(state, 4);
        Mat4 g{}, ginv{};
        Tensor3 dg{}, dginv{};
        metric_and_derivatives(geometry, pos[1], pos[2], pos[3], g, dg);
        inverse_metric_and_derivatives(geometry, pos[1], pos[2], pos[3], ginv, dginv);
        const Vec4 u = matvec(ginv, mom);
        const Vec4 acc = projected_acceleration(acceleration, tau, pos, u, g);
        const Vec4 acc_cov = matvec(g, acc);
        const Tensor3 gamma = christoffel(ginv, dg);
        for (int m=0; m<4; ++m) {
            out[m] = u[m];
            out[4+m] = -0.5*dot4(mom, matvec(dginv[m], mom)) + acc_cov[m];
        }
        for (int i=0; i<3; ++i) {
            const Vec4 e = vec_at(state, 8+4*i);
            const double fw = dot4(acc_cov, e);
            for (int m=0; m<4; ++m) {
                double transport = 0.0;
                for (int a=0; a<4; ++a) for (int b=0; b<4; ++b) {
                    transport -= gamma[m][a][b]*u[a]*e[b];
                }
                out[8+4*i+m] = transport + fw*u[m];
            }
        }
    };
    EventSpec radius;
    radius.name = "interior";
    radius.terminal = true;
    radius.direction = -1.0;
    radius.fn = [&](double, const double* state) { return kerr_radius(state[1], state[2], state[3], geometry.a)-stop_radius; };
    std::vector<EventSpec> events;
    if (!geometry.flat()) events.push_back(radius);
    if (watch_activation) {
        EventSpec activation;
        activation.name = "activation";
        activation.terminal = true;
        activation.direction = -1.0;
        activation.fn = [&](double tau, const double* state) {
            const Vec4 pos = vec_at(state, 0), mom = vec_at(state, 4);
            const Mat4 g = metric(geometry, pos[1], pos[2], pos[3]);
            const Vec4 u = matvec(inverse_metric(geometry, pos[1], pos[2], pos[3]), mom);
            const Vec4 acc = projected_acceleration(acceleration, tau, pos, u, g);
            return std::any_of(acc.begin(), acc.end(), [](double x){return x != 0.0;}) ? -1.0 : 1.0;
        };
        events.push_back(activation);
    }
    Dop853Options opt;
    opt.rtol=rtol; opt.atol=atol; opt.t_bound=tau_max; opt.max_step=max_step;
    // The per-ray 250k evaluation ceiling is not a worldline constraint:
    // long, regular powered trajectories may explicitly require small steps.
    // Leave only the representational bound of the native int counter,
    // reserving one increment so the budget check itself cannot overflow.
    opt.nfev_max = std::numeric_limits<int>::max() - 1;
    opt.dense_output=true;
    return integrate_dop853(rhs, tau0, state0, opt, events);
}

std::vector<double> evaluate_worldline_segment(const Dop853Result& segment, double tau) {
    if (!std::isfinite(tau) || segment.t_history.empty() || tau < segment.t_history.front() || tau > segment.t) {
        throw std::invalid_argument("worldline sample time is outside the integrated interval");
    }
    if (tau == segment.t) return segment.y;
    if (tau == segment.t_history.front()) return segment.y_history.front();
    const auto it = std::lower_bound(segment.interpolants.begin(), segment.interpolants.end(), tau,
                                    [](const DenseSegment& interval, double t){return interval.t < t;});
    if (it == segment.interpolants.end()) throw std::runtime_error("worldline dense output is unavailable");
    std::vector<double> sample(kWorldlineStateSize);
    it->evaluate(tau, sample.data());
    return sample;
}

}  // namespace simularity
