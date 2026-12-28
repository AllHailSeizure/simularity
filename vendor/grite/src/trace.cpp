#include "simularity/trace.hpp"

namespace simularity {

template CartesianTraceResult trace_launch<NullObserver>(
    const CartesianObserver&, const Vec4&, const TraceOptions&, NullObserver&
);

template CartesianTraceResult trace_observer<NullObserver>(
    const CartesianObserver&, const Vec3&, const TraceOptions&, NullObserver&
);

}  // namespace simularity
