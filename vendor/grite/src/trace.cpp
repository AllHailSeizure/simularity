#include "simularity/trace.hpp"

namespace simularity {
namespace {
struct AcceptedHistoryObserver {
    std::vector<RayHistorySample>& samples;
    void accepted_step(double t, const double* y, int n, double) {
        if (n != kHamiltonianStateSize) {
            throw std::logic_error("unexpected ray history state dimension");
        }
        // The trace integrator emits the same launch state at t=0.
        if (!samples.empty() && t == samples.back().affine) return;
        if (!samples.empty() && t < samples.back().affine) {
            throw std::logic_error("ray history affine parameter is not monotonic");
        }
        samples.push_back(RayHistorySample{t, HamiltonianState::from_array(y)});
    }
    bool record_dense() const noexcept { return false; }
    void dense_sample(double, const double*, int) const noexcept {}
};
}  // namespace

CartesianTraceHistory trace_observer_history(
    const CartesianObserver& observer,
    const Vec3& direction,
    const TraceOptions& options
) {
    CartesianTraceHistory history;
    const auto unit = trace_detail::normalized_view_direction(direction);
    if (!unit) {
        history.result.failure = "expected a nonzero three-direction";
        return history;
    }
    const LocalLaunch launch = observer.launch(*unit);
    const auto& event = observer.event;
    history.samples.push_back({0.0, pack_state(event.T, event.x, event.y, event.z, launch.p_cov)});
    AcceptedHistoryObserver recorder{history.samples};
    history.result = trace_launch(observer, launch.p_cov, options, recorder);
    history.asymptotic_tail_not_sampled =
        history.result.ray_class == "escaped" && history.result.handoff_r.has_value();
    return history;
}


template CartesianTraceResult trace_launch<NullObserver>(
    const CartesianObserver&, const Vec4&, const TraceOptions&, NullObserver&
);

template CartesianTraceResult trace_observer<NullObserver>(
    const CartesianObserver&, const Vec3&, const TraceOptions&, NullObserver&
);

}  // namespace simularity
