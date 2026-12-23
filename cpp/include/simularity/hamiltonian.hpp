#pragma once

#include "simularity/dop853.hpp"
#include "simularity/geometry.hpp"

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace simularity {

inline constexpr int kHamiltonianStateSize = 8;

struct HamiltonianState {
    double T;
    double x;
    double y;
    double z;
    double p_T;
    double p_x;
    double p_y;
    double p_z;

    std::array<double, 8> as_array() const {
        return {T, x, y, z, p_T, p_x, p_y, p_z};
    }

    static HamiltonianState from_array(const double* s) {
        return HamiltonianState{s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]};
    }
};

struct HamiltonianRhs {
    double dT, dx, dy, dz, dp_T, dp_x, dp_y, dp_z;
};

struct CartesianDiagnostics {
    double rtol_requested = 0.0;
    double rtol_effective = 0.0;
    double atol = 0.0;
    std::string orientation;
    int n_steps = 0;
    int n_eval = 0;
    int samples = 0;
    double null_max = 0.0;
    double e_max_abs = 0.0;
    double l_max_abs = 0.0;
    double q_max_abs = 0.0;
    double e0 = 0.0;
    double l0 = 0.0;
    double q0 = 0.0;
    double r_min = std::numeric_limits<double>::infinity();
};

struct IntegrationResult {
    bool success = false;
    HamiltonianState state{};
    double lam = 0.0;
    CartesianDiagnostics diagnostics;
    std::optional<std::string> event;
    std::optional<std::string> failure;
    std::optional<double> r;
    std::vector<DenseSegment> interpolants;
    std::vector<EventRoot> roots;
};

HamiltonianRhs hamiltonian_rhs(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    double p_t,
    double p_x,
    double p_y,
    double p_z
);

void hamiltonian_rhs_metric(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& p_cov,
    Vec4& dx,
    Vec4& dp
);

HamiltonianState pack_state(double T, double x, double y, double z, const Vec4& p_cov);
double kerr_radius_of(const Geometry& geometry, const HamiltonianState& state);

struct IntegrateOptions {
    std::string orientation = "forward";
    double rtol = 1e-10;
    double atol = 1e-12;
    double lam_max = 1.0e6;
    int nfev_max = 250000;
    bool stop_on_ring = true;
    double max_step = std::numeric_limits<double>::infinity();
    bool record_history = false;
    double lam0 = 0.0;
    bool emit_initial = true;
    bool dense_output = false;
};

template <class Observer>
IntegrationResult integrate_hamiltonian(
    const Geometry& geometry,
    const HamiltonianState& state0,
    const IntegrateOptions& options,
    const std::vector<EventSpec>& events,
    Observer& observer
);

IntegrationResult integrate_hamiltonian(
    const Geometry& geometry,
    const HamiltonianState& state0,
    const IntegrateOptions& options,
    const std::vector<EventSpec>& events
);

EventSpec radius_event(const Geometry& geometry, double radius, double direction, std::string name);

}  // namespace simularity

#include "simularity/hamiltonian_impl.hpp"
