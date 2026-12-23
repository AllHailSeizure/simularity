#pragma once

#include "simularity/camera.hpp"
#include "simularity/hamiltonian.hpp"

#include <limits>
#include <optional>
#include <string>

namespace simularity {

inline constexpr const char* kChartKerrSchild = "kerr-schild";

struct TraceOptions {
    double rtol = 1e-13;
    double atol = 1e-14;
    std::optional<double> handoff_r;
    bool sample_captured = false;
    double lam_max = 1.0e6;
    int nfev_max = 250000;
};

struct CartesianTraceResult {
    std::string ray_class = "unresolved";
    std::optional<double> theta;
    std::optional<double> phi;
    std::optional<double> turn;
    std::optional<double> handoff_r;
    std::optional<double> handoff_theta;
    std::optional<double> handoff_phi;
    std::optional<double> handoff_p_theta;
    std::optional<std::string> failure;
    std::optional<CartesianDiagnostics> diagnostics;
    double E = 0.0;
    double L = 0.0;
    double Q = 0.0;
    double K = 0.0;
    std::string chart = kChartKerrSchild;
    std::optional<double> sample_r;
    std::optional<HamiltonianState> sample_state;
    std::optional<double> r_min;
    double frequency = std::numeric_limits<double>::quiet_NaN();
};

double default_handoff(double r_o);

template <class Observer>
CartesianTraceResult trace_launch(
    const CartesianObserver& observer,
    const Vec4& p_cov,
    const TraceOptions& options,
    Observer& step_observer
);

CartesianTraceResult trace_launch(
    const CartesianObserver& observer,
    const Vec4& p_cov,
    const TraceOptions& options = {}
);

template <class Observer>
CartesianTraceResult trace_observer(
    const CartesianObserver& observer,
    const Vec3& direction,
    const TraceOptions& options,
    Observer& step_observer
);

CartesianTraceResult trace_observer(
    const CartesianObserver& observer,
    const Vec3& direction,
    const TraceOptions& options = {}
);

}  // namespace simularity

#include "simularity/trace_impl.hpp"
