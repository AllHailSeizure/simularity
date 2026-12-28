#pragma once

#include "simularity/classify.hpp"
#include "simularity/constants.hpp"
#include "simularity/tail.hpp"
#include "simularity/trace.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace simularity {
namespace trace_detail {

constexpr double kPi = 3.14159265358979323846;
constexpr double kPoleSinHandoff = 1e-4;
constexpr double kAxisLeave = 1e-8;
constexpr double kHandoffRadiusAtol = 1e-9;
constexpr double kCapturedConservedAbs = 1e-10;
constexpr double kHTol = 1e-10;
constexpr double kKAbsTol = 1e-10;
constexpr double kKRelTol = 1e-10;
constexpr double kKSwitch = 1e-4;
constexpr const char* kBudgetExhausted = "field-evaluation budget exhausted";

// Both plain and recorded traces accept the same nonzero finite direction.
inline std::optional<Vec3> normalized_view_direction(const Vec3& direction) {
    const double norm = std::sqrt(
        direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]
    );
    if (!std::isfinite(norm) || norm == 0.0) return std::nullopt;
    return Vec3{direction[0] / norm, direction[1] / norm, direction[2] / norm};
}

inline bool exact_axis(double x, double y) { return x == 0.0 && y == 0.0; }

inline bool radius_reached(double r, double target) {
    return r >= target || std::fabs(r - target) <= std::max(1e-12 * std::max(std::fabs(r), std::fabs(target)), kHandoffRadiusAtol);
}

inline bool axis_preserving(const HamiltonianState& state) {
    return state.x == 0.0 && state.y == 0.0 && state.p_x == 0.0 && state.p_y == 0.0;
}

inline bool handoff_ready(const Geometry& geometry, const HamiltonianState& state, double handoff_r) {
    const BLColatitude bl = bl_colatitude(geometry, state.x, state.y, state.z);
    if (!radius_reached(bl.r, handoff_r)) {
        return false;
    }
    if (exact_axis(state.x, state.y) && !axis_preserving(state)) {
        return false;
    }
    if (bl.sin_theta < kPoleSinHandoff && !radius_reached(bl.r, 2.0 * handoff_r)) {
        return false;
    }
    return true;
}

inline double next_handoff_radius(const Geometry& geometry, const HamiltonianState& state, double handoff_r) {
    const BLColatitude bl = bl_colatitude(geometry, state.x, state.y, state.z);
    if (bl.sin_theta < kPoleSinHandoff && radius_reached(bl.r, handoff_r)
        && !radius_reached(bl.r, 2.0 * handoff_r)) {
        return 2.0 * handoff_r;
    }
    return handoff_r;
}

inline double radial_momentum(const Geometry& geometry, const HamiltonianState& state) {
    const Vec4 p{state.p_T, state.p_x, state.p_y, state.p_z};
    return constants_from_ks(geometry, state.x, state.y, state.z, p).p_r;
}

inline bool future_outward(const Geometry& geometry, const HamiltonianState& state) {
    try {
        return radial_momentum(geometry, state) < -1e-8;
    } catch (const std::exception&) {
        return false;
    }
}

inline EventSpec handoff_event(
    const Geometry& geometry, const HamiltonianState& state, double handoff_r
) {
    double p_r = 1.0;
    try {
        p_r = radial_momentum(geometry, state);
    } catch (const std::exception&) {
        p_r = 1.0;
    }
    if (p_r >= 0.0) {
        EventSpec after_turn;
        after_turn.direction = -1.0;
        after_turn.terminal = true;
        after_turn.name = "handoff";
        after_turn.fn = [geometry](double, const double* current) {
            try {
                const HamiltonianState s = HamiltonianState::from_array(current);
                return radial_momentum(geometry, s) + 1e-12;
            } catch (const std::exception&) {
                return 1.0;
            }
        };
        return after_turn;
    }
    const double r = kerr_radius_of(geometry, state);
    double target = next_handoff_radius(geometry, state, handoff_r);
    if (p_r >= -1e-8) {
        target = std::max(target, r + 1e-6 * std::max(1.0, std::fabs(r)));
        return radius_event(geometry, target, 1.0, "handoff");
    }
    if (r < target) {
        return radius_event(geometry, target, 1.0, "handoff");
    }
    if (exact_axis(state.x, state.y) && !axis_preserving(state)) {
        EventSpec leave_axis;
        leave_axis.direction = 1.0;
        leave_axis.terminal = true;
        leave_axis.name = "handoff";
        leave_axis.fn = [](double, const double* current) {
            return std::hypot(current[1], current[2]) - kAxisLeave;
        };
        return leave_axis;
    }
    throw std::runtime_error("handoff event requested for a ray that is already ready");
}

inline TailResult sky_from_handoff(
    const Geometry& geometry,
    const HamiltonianState& state,
    const CartesianConstants& constants,
    double rtol,
    double atol,
    double energy,
    double angular,
    double carter_q,
    double carter_k
) {
    if (axis_preserving(state)) {
        TailResult tail;
        tail.theta = constants.theta <= kPi / 2.0 ? 0.0 : kPi;
        tail.phi = 0.0;
        tail.w = -energy;
        tail.w_target = -energy;
        return tail;
    }
    if (!constants.phi.has_value() || constants.theta <= 0.0 || constants.theta >= kPi) {
        throw std::invalid_argument("angular tail handoff requires a ray that has left the spin axis");
    }
    double theta = constants.theta;
    double p_theta = constants.p_theta;
    if (std::fabs(theta - 0.5 * kPi) <= 1e-12 && std::fabs(p_theta) <= 1e-12) {
        theta = 0.5 * kPi;
        p_theta = 0.0;
    }
    return extend_to_infinity(
        geometry.M,
        geometry.a,
        energy,
        angular,
        carter_q,
        carter_k,
        constants.r,
        theta,
        *constants.phi,
        p_theta,
        rtol,
        atol,
        geometry.charge
    );
}

inline double capture_stop_radius(const Geometry& geometry, double r_o) {
    const double r_plus = geometry.outer_horizon();
    return r_plus + std::min(0.2, 0.5 * (r_o - r_plus));
}

inline bool captured_conservation_ok(
    const Geometry& geometry, const CartesianConstants& constants, const CartesianDiagnostics& diagnostics
) {
    if (diagnostics.n_eval <= 0 || diagnostics.n_steps <= 0) {
        return false;
    }
    const double energy = constants.E != 0.0 ? constants.E : 1.0;
    if (diagnostics.null_max / (energy * energy) > kHTol) {
        return false;
    }
    if (std::max(diagnostics.e_max_abs, diagnostics.l_max_abs)
        > kCapturedConservedAbs * std::max({1.0, std::fabs(constants.E), std::fabs(constants.L)})) {
        return false;
    }
    const double scale = std::pow(std::max(geometry.M, 1.0), 2.0) * std::pow(constants.E != 0.0 ? constants.E : 1.0, 2.0);
    const double kappa = std::fabs(constants.K) / std::max(scale, 1e-30);
    const double q_abs = diagnostics.q_max_abs / std::max(scale, 1e-30);
    const double q_rel = diagnostics.q_max_abs / std::max(std::fabs(constants.Q), 1e-30);
    const bool small = kappa < kKSwitch || std::fabs(constants.Q) / std::max(scale, 1e-30) < kKSwitch;
    return small ? q_abs <= kKAbsTol : q_rel <= kKRelTol;
}

inline void merge_diagnostics(CartesianDiagnostics& into, const CartesianDiagnostics& extra) {
    into.n_steps += extra.n_steps;
    into.n_eval += extra.n_eval;
    into.null_max = std::max(into.null_max, extra.null_max);
    into.e_max_abs = std::max(into.e_max_abs, extra.e_max_abs);
    into.l_max_abs = std::max(into.l_max_abs, extra.l_max_abs);
    into.q_max_abs = std::max(into.q_max_abs, extra.q_max_abs);
    into.r_min = std::min(into.r_min, extra.r_min);
}

template <class Observer>
inline constexpr bool observer_is_null_v =
    std::is_same_v<std::remove_cvref_t<Observer>, NullObserver>;

struct ObserverCallback {
    bool dense = false;
    double t = 0.0;
    double h = 0.0;
    int n = 0;
    std::vector<double> y;
};

// Records one capture attempt so discarded retries never reach the user hook.
struct BufferingObserver {
    bool dense = false;
    std::vector<ObserverCallback> callbacks;

    explicit BufferingObserver(bool record_dense) : dense(record_dense) {}

    void accepted_step(double t, const double* y, int n, double h) {
        ObserverCallback callback;
        callback.dense = false;
        callback.t = t;
        callback.h = h;
        callback.n = n;
        callback.y.assign(y, y + n);
        callbacks.push_back(std::move(callback));
    }
    bool record_dense() const { return dense; }
    void dense_sample(double t, const double* y, int n) {
        ObserverCallback callback;
        callback.dense = true;
        callback.t = t;
        callback.n = n;
        callback.y.assign(y, y + n);
        callbacks.push_back(std::move(callback));
    }
};

template <class Observer>
inline void replay_observer_callbacks(Observer& observer, const std::vector<ObserverCallback>& callbacks) {
    for (const ObserverCallback& callback : callbacks) {
        if (callback.dense) {
            observer.dense_sample(callback.t, callback.y.data(), callback.n);
        } else {
            observer.accepted_step(callback.t, callback.y.data(), callback.n, callback.h);
        }
    }
}

}  // namespace trace_detail

inline double default_handoff(double r_o) { return std::max(4.0 * r_o, 200.0); }

template <class Observer>
CartesianTraceResult trace_launch(
    const CartesianObserver& observer,
    const Vec4& p_cov,
    const TraceOptions& options,
    Observer& step_observer
) {
    using namespace trace_detail;
    const Geometry& geometry = observer.geometry;
    const double x = observer.event.x;
    const double y = observer.event.y;
    const double z = observer.event.z;
    CartesianTraceResult result;
    CartesianConstants constants{};
    const bool interior = !geometry.flat() && observer.r <= geometry.outer_horizon();
    KSInvariants inv{};
    try {
        if (interior) {
            inv = invariants_from_ks(geometry, x, y, z, p_cov);
            constants = CartesianConstants{inv.r, inv.theta, std::nullopt, inv.E, inv.L, inv.Q, inv.K,
                0.0, inv.p_theta, inv.on_axis, inv.null_residual};
        } else {
            constants = constants_from_ks(geometry, x, y, z, p_cov);
        }
    } catch (const std::exception& err) {
        result.failure = err.what();
        return result;
    }
    result.E = constants.E;
    result.L = constants.L;
    result.Q = constants.Q;
    result.K = constants.K;

    Classification classified;
    if (geometry.flat()) {
        classified = Classification{RayClass::Escaped, std::nullopt};
    } else if (interior) {
        classified = (!crosses_future_horizon(geometry, inv) || inv.E <= 0.0)
            ? Classification{RayClass::Captured, std::nullopt}
            : classify_radial(geometry.M, geometry.a, geometry.outer_horizon(), -std::fabs(inv.E), inv.E, inv.L, inv.Q, geometry.charge);
    } else {
        classified = classify_radial(
            geometry.M, geometry.a, constants.r, constants.p_r, constants.E, constants.L, constants.Q,
            geometry.charge
        );
    }
    result.ray_class = ray_class_name(classified.kind);
    result.turn = classified.turn;
    if (interior) result.r_min = constants.r;
    if (classified.kind == RayClass::Critical) {
        return result;
    }
    const double handoff_r = options.handoff_r.value_or(default_handoff(constants.r));
    if (interior) {
        if (!std::isfinite(handoff_r) || handoff_r <= geometry.outer_horizon()) {
            throw std::invalid_argument("interior sky handoff must be outside the outer horizon");
        }
        if (classified.kind == RayClass::Captured && (!classified.turn || !options.sample_captured)) return result;
    }
    if (classified.kind == RayClass::Captured && !options.sample_captured) {
        return result;
    }

    const HamiltonianState state0 =
        pack_state(observer.event.T, x, y, z, p_cov);
    IntegrateOptions iopt;
    iopt.orientation = "backward";
    iopt.rtol = options.rtol;
    iopt.atol = options.atol;
    iopt.lam_max = options.lam_max;
    iopt.nfev_max = options.nfev_max;

    if (classified.kind == RayClass::Captured) {
        double stop_r;
        if (interior) {
            const double rp = geometry.outer_horizon();
            stop_r = rp + std::min(0.05*geometry.M, 0.5*(*classified.turn-rp));
            if (!(rp < stop_r && stop_r < *classified.turn)) return result;
        } else stop_r = capture_stop_radius(geometry, constants.r);
        std::vector<EventSpec> capture_events{radius_event(geometry, stop_r, -1.0, "capture_sample")};
        if (interior) capture_events.push_back(radius_event(geometry, *observer.interior_stop, -1.0, "interior_stop"));
        const double max_steps[] = {
            std::numeric_limits<double>::infinity(), 0.01, 0.002, 0.001
        };
        std::optional<IntegrationResult> integrated;
        std::vector<ObserverCallback> retained_callbacks;
        for (double max_step : max_steps) {
            iopt.max_step = max_step;
            IntegrationResult candidate;
            std::vector<ObserverCallback> attempt_callbacks;
            if constexpr (observer_is_null_v<Observer>) {
                candidate = integrate_hamiltonian(geometry, state0, iopt, capture_events, step_observer);
            } else {
                BufferingObserver buffer(step_observer.record_dense());
                candidate = integrate_hamiltonian(geometry, state0, iopt, capture_events, buffer);
                attempt_callbacks = std::move(buffer.callbacks);
            }
            if (!integrated.has_value() || candidate.success || !integrated->success) {
                integrated = candidate;
                if constexpr (!observer_is_null_v<Observer>) {
                    retained_callbacks = std::move(attempt_callbacks);
                }
            }
            if (candidate.failure.has_value() && *candidate.failure == kBudgetExhausted) {
                break;
            }
            if (candidate.success && captured_conservation_ok(geometry, constants, candidate.diagnostics)) {
                integrated = candidate;
                break;
            }
        }
        if constexpr (!observer_is_null_v<Observer>) {
            replay_observer_callbacks(step_observer, retained_callbacks);
        }
        result.diagnostics = integrated->diagnostics;
        result.r_min = integrated->diagnostics.r_min;
        if (!integrated->success) {
            result.ray_class = "unresolved";
            result.failure = integrated->failure;
            return result;
        }
        result.sample_r = integrated->r;
        result.sample_state = integrated->state;
        if (!result.sample_r.has_value() || *result.sample_r <= geometry.outer_horizon()) {
            result.ray_class = "unresolved";
            result.failure = "captured sample crossed the outer horizon";
        }
        return result;
    }

    const bool future_is_outward = !interior && constants.p_r < 0.0;
    if (future_is_outward && handoff_ready(geometry, state0, handoff_r)) {
        result.handoff_r = constants.r;
        result.handoff_theta = constants.theta;
        result.handoff_phi = constants.phi.value_or(0.0);
        result.handoff_p_theta = constants.p_theta;
        result.r_min = constants.r;
        try {
            const TailResult tail = sky_from_handoff(
                geometry, state0, constants, options.rtol, options.atol, result.E, result.L, result.Q,
                result.K
            );
            result.theta = tail.theta;
            result.phi = tail.phi;
            if (result.E > 0.0) {
                result.frequency = 1.0 / result.E;
            }
        } catch (const std::exception& err) {
            result.ray_class = "unresolved";
            result.failure = err.what();
        }
        return result;
    }

    const double r_plus = geometry.flat() ? 0.0 : geometry.outer_horizon();
    std::vector<EventSpec> events;
    if (interior) {
        events = {radius_event(geometry, handoff_r, 1.0, "handoff"),
                  radius_event(geometry, *observer.interior_stop, -1.0, "interior_stop")};
    } else events.push_back(handoff_event(geometry, state0, handoff_r));
    if (!geometry.flat() && !interior) {
        EventSpec plunge;
        plunge.direction = -1.0;
        plunge.terminal = true;
        plunge.name = "plunge";
        plunge.fn = [geometry, r_plus](double, const double* state) {
            const double r = kerr_radius(state[1], state[2], state[3], geometry.a);
            const double floor = r_plus + 1e-8 * std::max(geometry.M, 1.0);
            return r - floor;
        };
        events.push_back(plunge);
    }

    IntegrationResult integrated =
        integrate_hamiltonian(geometry, state0, iopt, events, step_observer);
    result.diagnostics = integrated.diagnostics;
    result.r_min = integrated.diagnostics.r_min;
    if ((integrated.event.has_value() && (*integrated.event == "plunge" || *integrated.event == "interior_stop"))
        || (integrated.r.has_value() && !geometry.flat() && *integrated.r <= r_plus)) {
        result.ray_class = "unresolved";
        result.failure = "escaped ray entered the classified capture region";
        return result;
    }
    if (!integrated.success || !integrated.event.has_value() || *integrated.event != "handoff") {
        if (!(integrated.success && integrated.r.has_value() && radius_reached(*integrated.r, handoff_r))) {
            result.ray_class = "unresolved";
            result.failure = integrated.failure.value_or("escaped ray did not reach the handoff");
            return result;
        }
    }

    HamiltonianState state = integrated.state;
    double lam = integrated.lam;
    int guard = 0;
    while (!(future_outward(geometry, state) && handoff_ready(geometry, state, handoff_r)) && guard < 8) {
        guard += 1;
        const EventSpec event = handoff_event(geometry, state, handoff_r);
        iopt.lam0 = lam;
        iopt.emit_initial = false;
        IntegrationResult continued =
            integrate_hamiltonian(geometry, state, iopt, {event}, step_observer);
        lam = continued.lam;
        if (result.diagnostics.has_value()) {
            merge_diagnostics(*result.diagnostics, continued.diagnostics);
            result.r_min = result.diagnostics->r_min;
        }
        if (!continued.success) {
            result.ray_class = "unresolved";
            result.failure = continued.failure;
            return result;
        }
        state = continued.state;
    }
    if (!(future_outward(geometry, state) && handoff_ready(geometry, state, handoff_r))) {
        result.ray_class = "unresolved";
        result.failure = "escaped ray did not reach an angular handoff";
        return result;
    }

    try {
        const Vec4 p{state.p_T, state.p_x, state.p_y, state.p_z};
        const CartesianConstants handoff = constants_from_ks(geometry, state.x, state.y, state.z, p);
        const TailResult tail = sky_from_handoff(
            geometry, state, handoff, options.rtol, options.atol, result.E, result.L, result.Q, result.K
        );
        result.handoff_r = handoff.r;
        result.handoff_theta = handoff.theta;
        result.handoff_phi = handoff.phi.value_or(0.0);
        result.handoff_p_theta = handoff.p_theta;
        result.theta = tail.theta;
        result.phi = tail.phi;
        if (result.diagnostics.has_value()) {
            result.diagnostics->n_steps += tail.n_steps;
            result.diagnostics->n_eval += tail.n_eval;
        }
        if (result.E > 0.0) {
            result.frequency = 1.0 / result.E;
        }
    } catch (const std::exception& err) {
        result.ray_class = "unresolved";
        result.failure = err.what();
        return result;
    }
    if (!result.theta.has_value() || !result.phi.has_value() || !std::isfinite(*result.theta)
        || !std::isfinite(*result.phi)) {
        result.ray_class = "unresolved";
        result.failure = "tail did not return a finite sky direction";
    }
    return result;
}

template <class Observer>
CartesianTraceResult trace_observer(
    const CartesianObserver& observer,
    const Vec3& direction,
    const TraceOptions& options,
    Observer& step_observer
) {
    const auto unit = trace_detail::normalized_view_direction(direction);
    if (!unit) {
        CartesianTraceResult result;
        result.failure = "expected a nonzero three-direction";
        return result;
    }
    const LocalLaunch launch = observer.launch(*unit);
    return trace_launch(observer, launch.p_cov, options, step_observer);
}

inline CartesianTraceResult trace_launch(
    const CartesianObserver& observer,
    const Vec4& p_cov,
    const TraceOptions& options
) {
    NullObserver step_observer;
    return trace_launch(observer, p_cov, options, step_observer);
}

inline CartesianTraceResult trace_observer(
    const CartesianObserver& observer,
    const Vec3& direction,
    const TraceOptions& options
) {
    NullObserver step_observer;
    return trace_observer(observer, direction, options, step_observer);
}

}  // namespace simularity
