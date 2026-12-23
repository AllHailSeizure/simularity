#pragma once

#include "simularity/constants.hpp"
#include "simularity/hamiltonian.hpp"
#include "simularity/numeric.hpp"

#include <cmath>
#include <stdexcept>

namespace simularity {
namespace hamiltonian_detail {

inline void sample_conservation(
    const Geometry& geometry,
    const HamiltonianState& state,
    CartesianDiagnostics& diag,
    bool sample_q
) {
    const Vec4 p{state.p_T, state.p_x, state.p_y, state.p_z};
    const double null = null_residual(geometry, state.x, state.y, state.z, p);
    const double energy = killing_energy(p);
    const double angular = axial_angular_momentum(p, state.x, state.y);
    diag.samples += 1;
    diag.null_max = std::max(diag.null_max, std::fabs(null));
    diag.e_max_abs = std::max(diag.e_max_abs, std::fabs(energy - diag.e0));
    diag.l_max_abs = std::max(diag.l_max_abs, std::fabs(angular - diag.l0));
    try {
        const double r = kerr_radius_of(geometry, state);
        diag.r_min = std::min(diag.r_min, r);
    } catch (const std::exception&) {
    }
    if (!sample_q) {
        return;
    }
    try {
        const CartesianConstants constants =
            constants_from_ks(geometry, state.x, state.y, state.z, p);
        if (std::isfinite(constants.Q)) {
            diag.q_max_abs = std::max(diag.q_max_abs, std::fabs(constants.Q - diag.q0));
        }
    } catch (const std::exception&) {
    }
}

inline std::optional<double> safe_radius(const Geometry& geometry, const HamiltonianState& state) {
    try {
        return kerr_radius_of(geometry, state);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

}  // namespace hamiltonian_detail

template <class Observer>
IntegrationResult integrate_hamiltonian(
    const Geometry& geometry,
    const HamiltonianState& state0,
    const IntegrateOptions& options,
    const std::vector<EventSpec>& events,
    Observer& observer
) {
    using namespace hamiltonian_detail;
    IntegrationResult result;
    result.state = state0;
    if (options.orientation != "forward" && options.orientation != "backward") {
        result.failure = "orientation must be 'forward' or 'backward'";
        result.r = safe_radius(geometry, state0);
        return result;
    }
    const auto packed = state0.as_array();
    for (double v : packed) {
        if (!std::isfinite(v)) {
            result.failure = "state must be finite";
            result.r = safe_radius(geometry, state0);
            return result;
        }
    }
    const Vec4 p0{state0.p_T, state0.p_x, state0.p_y, state0.p_z};
    CartesianDiagnostics diag;
    diag.rtol_requested = options.rtol;
    diag.rtol_effective = effective_rtol(options.rtol);
    diag.atol = options.atol;
    diag.orientation = options.orientation;
    diag.e0 = killing_energy(p0);
    diag.l0 = axial_angular_momentum(p0, state0.x, state0.y);
    try {
        diag.q0 = constants_from_ks(geometry, state0.x, state0.y, state0.z, p0).Q;
    } catch (const std::exception&) {
        diag.q0 = 0.0;
    }

    const double sign = options.orientation == "forward" ? 1.0 : -1.0;
    OdeRhs rhs = [&](double, const double* state, double* out) {
        const HamiltonianRhs field = hamiltonian_rhs(
            geometry, state[1], state[2], state[3], state[4], state[5], state[6], state[7]
        );
        out[0] = sign * field.dT;
        out[1] = sign * field.dx;
        out[2] = sign * field.dy;
        out[3] = sign * field.dz;
        out[4] = sign * field.dp_T;
        out[5] = sign * field.dp_x;
        out[6] = sign * field.dp_y;
        out[7] = sign * field.dp_z;
    };

    std::vector<EventSpec> user_events = events;
    const bool have_ring = options.stop_on_ring && !geometry.flat();
    if (have_ring) {
        EventSpec ring;
        ring.terminal = true;
        ring.direction = -1.0;
        ring.name = "ring";
        ring.fn = [geometry](double, const double* state) {
            try {
                return kerr_radius(state[1], state[2], state[3], geometry.a) - 1e-14;
            } catch (const std::exception&) {
                return -1.0;
            }
        };
        user_events.push_back(ring);
    }

    sample_conservation(geometry, state0, diag, true);

    Dop853Options dop;
    dop.rtol = options.rtol;
    dop.atol = options.atol;
    dop.t_bound = options.lam0 + options.lam_max;
    dop.max_step = options.max_step;
    dop.nfev_max = options.nfev_max;
    dop.dense_output = options.record_history || options.dense_output;
    dop.emit_initial = options.emit_initial;

    const std::vector<double> y0(packed.begin(), packed.end());
    Dop853Result integrated = integrate_dop853(rhs, options.lam0, y0, dop, user_events, observer);
    diag.n_steps = integrated.n_steps;
    diag.n_eval = integrated.nfev;
    for (const auto& column : integrated.y_history) {
        sample_conservation(geometry, HamiltonianState::from_array(column.data()), diag, true);
    }

    HamiltonianState last = integrated.y.size() == 8 ? HamiltonianState::from_array(integrated.y.data())
                                                     : state0;
    result.diagnostics = diag;
    result.state = last;
    result.lam = integrated.t;
    result.r = safe_radius(geometry, last);
    result.interpolants = integrated.interpolants;
    result.roots = integrated.roots;

    if (!integrated.success) {
        result.success = false;
        result.failure = integrated.failure;
        return result;
    }
    if (integrated.event == "ring") {
        result.success = false;
        result.event = "ring";
        result.failure = "reached the Kerr ring r = 0";
        return result;
    }
    if (!integrated.event.empty()) {
        result.success = true;
        result.event = integrated.event;
        sample_conservation(geometry, last, result.diagnostics, true);
        return result;
    }
    if (integrated.t >= options.lam0 + options.lam_max - 1e-15) {
        result.success = false;
        result.failure = "step budget exhausted";
        return result;
    }
    sample_conservation(geometry, last, result.diagnostics, true);
    result.success = true;
    return result;
}

inline IntegrationResult integrate_hamiltonian(
    const Geometry& geometry,
    const HamiltonianState& state0,
    const IntegrateOptions& options,
    const std::vector<EventSpec>& events
) {
    NullObserver observer;
    return integrate_hamiltonian(geometry, state0, options, events, observer);
}

}  // namespace simularity
