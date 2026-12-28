#pragma once

#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace simularity {

inline constexpr int kDop853Order = 8;
inline constexpr int kDop853ErrorOrder = 7;
inline constexpr int kDop853Stages = 12;
inline constexpr int kDop853StagesExtended = 16;

struct Dop853Options {
    double rtol = 1e-10;
    double atol = 1e-12;
    double t_bound = 1.0e6;
    double max_step = std::numeric_limits<double>::infinity();
    int nfev_max = 250000;
    bool dense_output = false;
    bool emit_initial = true;
};

struct EventSpec {
    std::function<double(double, const double*)> fn;
    double direction = 0.0;
    bool terminal = false;
    std::string name;
    // Sample the DOP853 interpolant so a double crossing inside one step is
    // not missed when the endpoints keep the same sign.
    bool scan_dense = false;
    int dense_samples = 12;
    // If set, a located root is terminal only when this predicate is true.
    std::function<bool(double, const double*)> terminal_if;
};

struct EventRoot {
    double t = 0.0;
    std::vector<double> y;
    std::string name;
    bool terminal = false;
};

struct DenseSegment {
    double t_old = 0.0;
    double t = 0.0;
    std::vector<double> y_old;
    std::vector<double> F;  // 7 x n, row-major
    int n = 0;

    void evaluate(double t_eval, double* y_out) const;
};

struct Dop853Result {
    bool success = false;
    std::string failure;
    std::string event;
    double t = 0.0;
    std::vector<double> y;
    int n_steps = 0;
    int nfev = 0;
    std::vector<double> t_history;
    std::vector<std::vector<double>> y_history;
    std::vector<DenseSegment> interpolants;
    std::vector<EventRoot> roots;
};

// Locate every root of ``event`` on one dense interpolant, including
// same-sign double crossings that endpoint tests miss.
std::vector<double> dense_event_roots(
    const DenseSegment& segment,
    const EventSpec& event,
    int samples = 12
);

// Zero-overhead default observer. A custom observer is any callable with:
//   void accepted_step(double t, const double* y, int n, double h)
//   bool record_dense() const
//   void dense_sample(double t, const double* y, int n)
struct NullObserver {
    void accepted_step(double, const double*, int, double) const noexcept {}
    bool record_dense() const noexcept { return false; }
    void dense_sample(double, const double*, int) const noexcept {}
};

using OdeRhs = std::function<void(double, const double*, double*)>;

template <class Observer>
Dop853Result integrate_dop853(
    const OdeRhs& fun,
    double t0,
    const std::vector<double>& y0,
    const Dop853Options& options,
    const std::vector<EventSpec>& events,
    Observer& observer
);

// Default NullObserver path: zero overhead when no intermediate-state hook is supplied.
Dop853Result integrate_dop853(
    const OdeRhs& fun,
    double t0,
    const std::vector<double>& y0,
    const Dop853Options& options,
    const std::vector<EventSpec>& events = {}
);

}  // namespace simularity

#include "simularity/dop853_impl.hpp"
