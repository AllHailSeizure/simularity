#include "simularity/batch.hpp"
#include "simularity/camera.hpp"

#include <atomic>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& message) {
    if (!cond) {
        ++g_failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

bool same_optional(const std::optional<double>& a, const std::optional<double>& b) {
    if (a.has_value() != b.has_value()) {
        return false;
    }
    if (!a.has_value()) {
        return true;
    }
    return *a == *b || (std::isnan(*a) && std::isnan(*b));
}

bool same_ray(const simularity::CartesianTraceResult& a, const simularity::CartesianTraceResult& b) {
    if (a.ray_class != b.ray_class || a.failure != b.failure) {
        return false;
    }
    if (!same_optional(a.theta, b.theta) || !same_optional(a.phi, b.phi) || !same_optional(a.turn, b.turn)
        || !same_optional(a.r_min, b.r_min) || !same_optional(a.handoff_r, b.handoff_r)) {
        return false;
    }
    if (a.E != b.E || a.L != b.L || a.Q != b.Q || a.K != b.K) {
        return false;
    }
    if (!(a.frequency == b.frequency || (std::isnan(a.frequency) && std::isnan(b.frequency)))) {
        return false;
    }
    if (a.diagnostics.has_value() != b.diagnostics.has_value()) {
        return false;
    }
    if (a.diagnostics.has_value()) {
        const auto& da = *a.diagnostics;
        const auto& db = *b.diagnostics;
        if (da.n_steps != db.n_steps || da.n_eval != db.n_eval || da.null_max != db.null_max
            || da.e_max_abs != db.e_max_abs || da.l_max_abs != db.l_max_abs || da.q_max_abs != db.q_max_abs
            || da.r_min != db.r_min) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    using namespace simularity;

    bool threw = false;
    try {
        require_workers(0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "workers=0 is rejected");
    threw = false;
    try {
        require_workers(-3);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "negative workers are rejected");

    std::atomic<int> seen{0};
    parallel_for(0, 4, [&](std::size_t) { seen.fetch_add(1); });
    check(seen.load() == 0, "empty parallel_for does no work");

    std::vector<int> order(17, 0);
    parallel_for(order.size(), 4, [&](std::size_t i) { order[i] = static_cast<int>(i) + 1; });
    bool ordered = true;
    for (std::size_t i = 0; i < order.size(); ++i) {
        ordered = ordered && order[i] == static_cast<int>(i) + 1;
    }
    check(ordered, "parallel_for writes every index exactly once");

    threw = false;
    std::atomic<int> completed{0};
    try {
        parallel_for(32, 4, [&](std::size_t i) {
            completed.fetch_add(1);
            if (i == 7) {
                throw std::runtime_error("worker boom");
            }
        });
    } catch (const std::runtime_error& err) {
        threw = std::string(err.what()) == "worker boom";
    }
    check(threw, "parallel_for rethrows a worker exception after joining");
    check(completed.load() >= 1, "workers ran before the exception propagated");

    const CartesianObserver camera = CartesianObserver::from_bl(1.0, 0.9, 10.0, 1.5707963267948966, 0.0, 0.0, "static");
    BatchTraceOptions serial;
    serial.workers = 1;
    serial.trace.rtol = 1e-10;
    serial.trace.atol = 1e-12;
    BatchTraceOptions parallel = serial;
    parallel.workers = 4;

    const BatchTraceResult empty = trace_directions_batch(camera, {}, serial);
    check(empty.rays.empty(), "empty direction batch returns no rays");

    std::vector<Vec3> directions = {
        {1.0, 0.0, 0.0},
        {-1.0, 0.0, 0.0},
        {0.4, 0.2, std::sqrt(1.0 - 0.16 - 0.04)},
        {0.0, 0.0, 1.0},
        {-0.35, 0.45, 0.8215838362577492},
        {0.15, 0.55, 0.8215838362577492},
        {0.0, 1.0, 0.0},
        {0.3, -0.4, 0.8660254037844386},
    };
    const BatchTraceResult one = trace_directions_batch(camera, directions, serial);
    const BatchTraceResult many = trace_directions_batch(camera, directions, parallel);
    check(one.rays.size() == directions.size(), "serial batch size matches input");
    check(many.rays.size() == directions.size(), "parallel batch size matches input");
    bool identical = one.rays.size() == many.rays.size();
    for (std::size_t i = 0; i < one.rays.size() && identical; ++i) {
        identical = same_ray(one.rays[i], many.rays[i]);
        const CartesianTraceResult single = trace_observer(camera, directions[i], serial.trace);
        identical = identical && same_ray(one.rays[i], single);
    }
    check(identical, "workers=1 and workers=N match single-ray traces bit-for-bit");

    std::vector<Vec4> launches;
    launches.reserve(directions.size());
    for (const Vec3& direction : directions) {
        launches.push_back(camera.launch(direction).p_cov);
    }
    const BatchTraceResult launch_one = trace_launches_batch(camera, launches, serial);
    const BatchTraceResult launch_many = trace_launches_batch(camera, launches, parallel);
    bool launch_identical = launch_one.rays.size() == launch_many.rays.size();
    for (std::size_t i = 0; i < launch_one.rays.size() && launch_identical; ++i) {
        launch_identical = same_ray(launch_one.rays[i], launch_many.rays[i]);
    }
    check(launch_identical, "launch batches are bit-for-bit identical across worker counts");

    threw = false;
    try {
        BatchTraceOptions bad = serial;
        bad.workers = 0;
        trace_directions_batch(camera, directions, bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "batched tracing rejects workers=0");

    if (g_failures) {
        std::cerr << g_failures << " batch checks failed\n";
        return 1;
    }
    std::cout << "batch checks passed\n";
    return 0;
}
