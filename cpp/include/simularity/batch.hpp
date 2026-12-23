#pragma once

#include "simularity/camera.hpp"
#include "simularity/trace.hpp"

#include <cstddef>
#include <exception>
#include <functional>
#include <vector>

namespace simularity {

struct BatchTraceOptions {
    TraceOptions trace;
    int workers = 1;
};

struct BatchTraceResult {
    std::vector<CartesianTraceResult> rays;
};

// workers must be >= 1. Empty batches are valid and return no rays.
int require_workers(int workers);

// Deterministic index scheduling. Each index is visited once. If the
// callback throws, every worker is joined and the first exception is rethrown.
void parallel_for(std::size_t n, int workers, const std::function<void(std::size_t)>& fn);

BatchTraceResult trace_directions_batch(
    const CartesianObserver& observer,
    const std::vector<Vec3>& directions,
    const BatchTraceOptions& options = {}
);

BatchTraceResult trace_launches_batch(
    const CartesianObserver& observer,
    const std::vector<Vec4>& launches,
    const BatchTraceOptions& options = {}
);

}  // namespace simularity
