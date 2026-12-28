#pragma once

#include "simularity/camera.hpp"
#include "simularity/disc.hpp"
#include "simularity/hamiltonian.hpp"
#include "simularity/trace.hpp"

#include <optional>
#include <string>
#include <vector>

namespace simularity {

inline constexpr double kDiscZAtol = 1e-12;
inline constexpr double kDiscLamAtol = 1e-12;
inline constexpr double kDiscPzAtol = 1e-12;
inline constexpr double kDiscEdgeAtol = 1e-9;
inline constexpr int kDiscDenseSamples = 12;
inline constexpr int kDiscMaxCrossings = 64;
inline constexpr double kDiscStepOff = 1e-8;

struct DiscHit {
    bool hit = false;
    std::optional<double> r;
    std::optional<double> phi;
    std::optional<double> g;
    std::optional<double> g_inf;
    std::optional<double> mu_em;
    int order = 0;
    std::string status = "miss";
};

struct DiscTraceOptions {
    double rtol = 1e-13;
    double atol = 1e-14;
    std::optional<double> handoff_r;
    double lam_max = 1.0e6;
    int nfev_max = 250000;
};

// Actual accepted finite KS states, clipped to each selected equator
// crossing. The existing numerical equator nudge fallback is identified.
struct DiscTraceHistory {
    DiscHit result;
    std::vector<RayHistorySample> samples;
    bool contains_artificial_nudge = false;
};
DiscTraceHistory trace_disc_observer_history(
    const CartesianObserver& observer, const Vec3& direction,
    const ThinDisc& disc, const DiscTraceOptions& options = {}
);

double inner_stop_radius(const ThinDisc& disc);
double outer_stop_radius(const ThinDisc& disc, double r_o, std::optional<double> handoff_r = std::nullopt);

DiscHit trace_disc_hit(
    const CartesianObserver& observer,
    const Vec4& p_cov,
    const ThinDisc& disc,
    const DiscTraceOptions& options = {}
);

DiscHit trace_disc_observer(
    const CartesianObserver& observer,
    const Vec3& direction,
    const ThinDisc& disc,
    const DiscTraceOptions& options = {}
);

std::vector<DiscHit> trace_disc_batch(
    const CartesianObserver& observer,
    const std::vector<Vec3>& directions,
    const ThinDisc& disc,
    const DiscTraceOptions& options = {},
    int workers = 1
);

}  // namespace simularity
