#pragma once

#include "simularity/dop853.hpp"
#include "simularity/geometry.hpp"
#include <functional>

namespace simularity {

inline constexpr int kWorldlineStateSize = 20;
using ProperAcceleration = std::function<Vec4(double, const Vec4&, const Vec4&)>;

// The packed state is (position[4], covariant momentum[4], spatial tetrad[12]).
// Integrate one geodesic/powered phase, stopping at the chosen radius or at
// the first activation event. Dense output supports exact requested samples.
Dop853Result integrate_worldline_segment(
    const Geometry& geometry, const std::vector<double>& state0,
    double tau0, double tau_max, double stop_radius,
    const ProperAcceleration& acceleration, bool watch_activation,
    double rtol, double atol, double max_step
);

std::vector<double> evaluate_worldline_segment(const Dop853Result& segment, double tau);

}  // namespace simularity
