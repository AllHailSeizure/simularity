#include "simularity/camera.hpp"
#include "simularity/classify.hpp"
#include "simularity/constants.hpp"
#include "simularity/geometry.hpp"
#include "simularity/hamiltonian.hpp"
#include "simularity/polar.hpp"
#include "simularity/tail.hpp"
#include "simularity/trace.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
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

void check_near(double got, double expected, double tol, const std::string& message) {
    if (!(std::fabs(got - expected) <= tol)) {
        ++g_failures;
        std::cerr << "FAIL: " << message << " got " << got << " expected " << expected << "\n";
    }
}

struct RecordingObserver {
    mutable std::vector<double> times;
    mutable std::vector<std::array<double, 8>> states;
    mutable std::vector<double> dense_times;
    mutable std::vector<double> dense_r;
    mutable int accepted = 0;
    mutable int dense = 0;

    void accepted_step(double t, const double* y, int n, double) const {
        ++accepted;
        times.push_back(t);
        std::array<double, 8> state{};
        for (int i = 0; i < n && i < 8; ++i) {
            state[static_cast<size_t>(i)] = y[i];
        }
        states.push_back(state);
    }
    bool record_dense() const { return true; }
    void dense_sample(double t, const double* y, int) const {
        ++dense;
        dense_times.push_back(t);
        dense_r.push_back(simularity::kerr_radius(y[1], y[2], y[3], 0.9));
    }
};

struct CountingNullObserver {
    mutable int calls = 0;
    void accepted_step(double, const double*, int, double) const { ++calls; }
    bool record_dense() const { return false; }
    void dense_sample(double, const double*, int) const {}
};

}  // namespace

int main() {
    using namespace simularity;

    const Geometry kerr(1.0, 0.9, 0.0);
    const HamiltonianRhs fast = hamiltonian_rhs(kerr, 2.4, -1.1, 0.7, -1.1, 0.3, -0.4, 0.2);
    Vec4 dx{};
    Vec4 dp{};
    hamiltonian_rhs_metric(kerr, 2.4, -1.1, 0.7, Vec4{-1.1, 0.3, -0.4, 0.2}, dx, dp);
    check_near(fast.dT, dx[0], 1e-14, "Hamiltonian dT matches metric form");
    check_near(fast.dx, dx[1], 1e-14, "Hamiltonian dx matches metric form");
    check_near(fast.dp_T, 0.0, 0.0, "stationary p_T derivative");
    check_near(fast.dp_x, dp[1], 1e-13, "Hamiltonian dp_x matches metric form");

    const Geometry flat(0.0, 0.0, 0.0);
    const HamiltonianRhs flat_rhs = hamiltonian_rhs(flat, 1.0, 2.0, 3.0, -1.0, 0.2, -0.3, 0.4);
    check_near(flat_rhs.dT, 1.0, 0.0, "flat dT");
    check_near(flat_rhs.dx, 0.2, 0.0, "flat dx");

    const Classification captured = classify_radial(1.0, 0.9, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0);
    check(captured.kind == RayClass::Captured, "inward Schwarzschild/Kerr ray is captured");
    const Classification escaped = classify_radial(1.0, 0.0, 10.0, -1.0, 1.0, 0.0, 0.0, 0.0);
    check(escaped.kind == RayClass::Escaped, "outward Schwarzschild ray escapes");
    const Classification minkowski = classify_radial(0.0, 0.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0);
    check(minkowski.kind == RayClass::Escaped, "flat rays escape");
    const Classification ergosphere = classify_radial(1.0, 0.9, 1.8, 0.1, -0.2, 0.0, 0.0, 0.0);
    check(ergosphere.kind == RayClass::Captured, "non-positive energy is captured");

    IntegrateOptions iopt;
    iopt.orientation = "forward";
    iopt.rtol = 1e-13;
    iopt.atol = 1e-14;
    const HamiltonianState principal = pack_state(0.0, 3.0, 0.9, 0.0, Vec4{-1.0, -1.0, 0.0, 0.0});
    const IntegrationResult horizon = integrate_hamiltonian(
        kerr, principal, iopt, {radius_event(kerr, kerr.outer_horizon(), -1.0, "horizon")}
    );
    check(horizon.success && horizon.event.has_value() && *horizon.event == "horizon",
          "principal null crosses the outer horizon");
    check_near(horizon.lam, 3.0 - kerr.outer_horizon(), 1e-12, "principal-null horizon lambda");
    check(horizon.diagnostics.null_max < 1e-10, "null residual conserved");
    check(horizon.diagnostics.e_max_abs < 1e-12, "energy conserved");
    check(horizon.diagnostics.r_min <= 3.0, "r_min tracks the inward principal null");

    iopt.orientation = "forward";
    iopt.nfev_max = 1;
    const IntegrationResult budget =
        integrate_hamiltonian(kerr, principal, iopt, {radius_event(kerr, 1.2, -1.0, "interior")});
    check(!budget.success, "nfev_max stops Hamiltonian integration");
    check(budget.failure.has_value() && budget.failure->find("budget") != std::string::npos,
          "Hamiltonian budget message");

    TraceOptions topt;
    topt.rtol = 1e-10;
    topt.atol = 1e-12;
    const CartesianObserver camera = CartesianObserver::from_bl(1.0, 0.9, 10.0);
    const LocalLaunch outward = camera.launch(camera.pointing(true));
    const CartesianTraceResult escaped_ray = trace_launch(camera, outward.p_cov, topt);
    check(escaped_ray.ray_class == "escaped" && !escaped_ray.failure.has_value(),
          "outward Kerr camera ray escapes");
    check(escaped_ray.theta.has_value() && escaped_ray.phi.has_value(), "escaped sky is finite");
    check(escaped_ray.frequency > 0.0, "escaped frequency is positive");
    check(escaped_ray.diagnostics.has_value() && escaped_ray.diagnostics->n_eval > 0,
          "escaped ray reports evaluations");
    check(escaped_ray.r_min.has_value() && *escaped_ray.r_min > kerr.outer_horizon(),
          "escaped r_min stays outside the horizon");

    const LocalLaunch inward = camera.launch(camera.pointing(false));
    const CartesianTraceResult captured_ray = trace_launch(camera, inward.p_cov, topt);
    check(captured_ray.ray_class == "captured", "inward camera ray is captured");
    check(!captured_ray.diagnostics.has_value(), "captured rays are classified without integration");

    topt.sample_captured = true;
    const CartesianTraceResult sampled = trace_launch(camera, inward.p_cov, topt);
    check(sampled.ray_class == "captured" && sampled.sample_r.has_value(),
          "captured sample stays outside the horizon");
    check(*sampled.sample_r > kerr.outer_horizon(), "captured sample radius");

    topt.sample_captured = false;
    topt.nfev_max = 250000;
    const CartesianObserver schw = CartesianObserver::from_bl(1.0, 0.0, 10.0);
    const CartesianTraceResult schw_ray =
        trace_observer(schw, schw.pointing(true), topt);
    check(schw_ray.ray_class == "escaped", "Schwarzschild a=0 escaped ray");

    const CartesianObserver extremal = CartesianObserver::from_bl(1.0, 0.6, 8.0, 1.5707963267948966, 0.1, 0.8, "zamo");
    const CartesianTraceResult extremal_ray = trace_observer(extremal, extremal.pointing(true), topt);
    check(extremal_ray.ray_class == "escaped", "extremal escaped ray");

    const CartesianObserver moving =
        CartesianObserver::from_bl(1.0, 0.9, 10.0, 1.5707963267948966, 0.0, 0.0, "boost", Vec3{0.2, 0.1, -0.3});
    const CartesianTraceResult moving_ray = trace_observer(moving, Vec3{0.0, 0.0, 1.0}, topt);
    check(moving_ray.ray_class == "escaped" || moving_ray.ray_class == "captured",
          "moving observer ray classifies");
    if (moving_ray.ray_class == "escaped") {
        check(std::fabs(moving_ray.frequency - 1.0 / moving_ray.E) < 1e-15, "moving frequency is 1/E");
    }

    RecordingObserver recorder;
    topt.handoff_r = 40.0;
    const CartesianTraceResult curved = trace_launch(camera, outward.p_cov, topt, recorder);
    check(curved.ray_class == "escaped", "observer-hook ray escapes");
    check(recorder.accepted >= 2, "observer records accepted steps");
    check(recorder.dense >= 1, "observer records dense samples");
    bool radius_changed = false;
    for (size_t i = 1; i < recorder.states.size(); ++i) {
        const double r0 = kerr_radius(
            recorder.states[i - 1][1], recorder.states[i - 1][2], recorder.states[i - 1][3], 0.9
        );
        const double r1 =
            kerr_radius(recorder.states[i][1], recorder.states[i][2], recorder.states[i][3], 0.9);
        if (std::fabs(r1 - r0) > 1e-8) {
            radius_changed = true;
        }
        check(recorder.times[i] >= recorder.times[i - 1], "observer times are monotone");
    }
    check(radius_changed, "recorded states follow a curved geodesic");

    NullObserver disabled;
    const CartesianTraceResult silent = trace_launch(camera, outward.p_cov, topt, disabled);
    check(silent.ray_class == curved.ray_class, "null observer matches recorded class");
    check_near(*silent.theta, *curved.theta, 1e-12, "null observer matches recorded sky theta");
    check_near(*silent.phi, *curved.phi, 1e-12, "null observer matches recorded sky phi");

    CountingNullObserver counter;
    const CartesianTraceResult counted = trace_launch(camera, outward.p_cov, topt, counter);
    check(counted.ray_class == "escaped" && counter.calls >= 2, "optional observer can count steps");

    {
        const CartesianObserver clip_camera = CartesianObserver::from_bl(1.0, 0.9, 10.0);
        TraceOptions clip_opt;
        clip_opt.rtol = 1e-10;
        clip_opt.atol = 1e-12;
        clip_opt.handoff_r = 40.0;
        RecordingObserver clip_recorder;
        const CartesianTraceResult clipped =
            trace_observer(clip_camera, Vec3{0.5, 0.0, -1.0}, clip_opt, clip_recorder);
        check(clipped.ray_class == "escaped", "handoff-clip ray escapes");
        check(clipped.handoff_r.has_value(), "handoff-clip ray reports a handoff radius");
        check(!clip_recorder.states.empty(), "handoff-clip observer recorded states");
        const auto& last = clip_recorder.states.back();
        const double last_r = kerr_radius(last[1], last[2], last[3], 0.9);
        check_near(last_r, 40.0, 1e-8, "final observer radius matches the terminal handoff");
        for (size_t i = 0; i < clip_recorder.states.size(); ++i) {
            const double r = kerr_radius(
                clip_recorder.states[i][1],
                clip_recorder.states[i][2],
                clip_recorder.states[i][3],
                0.9
            );
            check(r <= 40.0 + 1e-8, "accepted observer radius stays inside the handoff");
        }
        for (size_t i = 0; i < clip_recorder.dense_times.size(); ++i) {
            check(clip_recorder.dense_r[i] <= 40.0 + 1e-8, "dense observer radius stays inside the handoff");
            if (i > 0) {
                check(
                    clip_recorder.dense_times[i] >= clip_recorder.dense_times[i - 1],
                    "dense observer times stay ordered"
                );
            }
            check(
                clip_recorder.dense_times[i] <= clip_recorder.times.back() + 1e-15,
                "dense samples stay inside the retained terminal interval"
            );
        }
        check(
            clip_recorder.times.back() + 1e-15 >= clip_recorder.times.front(),
            "terminal observer time is retained"
        );
    }

    {
        const CartesianObserver turn_camera = CartesianObserver::from_bl(1.0, 0.9, 10.0);
        TraceOptions turn_opt;
        turn_opt.rtol = 1e-10;
        turn_opt.atol = 1e-12;
        turn_opt.handoff_r = 40.0;
        RecordingObserver turn_recorder;
        const CartesianTraceResult turned =
            trace_observer(turn_camera, Vec3{-0.5, 0.0, -1.0}, turn_opt, turn_recorder);
        check(turned.ray_class == "escaped", "turning-point ray escapes");
        check(turn_recorder.times.size() >= 3, "turning-point observer recorded the continuation");
        for (size_t i = 1; i < turn_recorder.times.size(); ++i) {
            check(
                turn_recorder.times[i] > turn_recorder.times[i - 1],
                "observer affine timestamps stay strictly monotonic across the radial turn"
            );
        }
        for (size_t i = 1; i < turn_recorder.dense_times.size(); ++i) {
            check(
                turn_recorder.dense_times[i] > turn_recorder.dense_times[i - 1],
                "dense affine timestamps stay strictly monotonic across the radial turn"
            );
        }
        const auto& last = turn_recorder.states.back();
        const double last_r = kerr_radius(last[1], last[2], last[3], 0.9);
        check_near(last_r, 40.0, 1e-8, "turning-point final observer radius matches handoff_r");
    }

    {
        const CartesianObserver capture_camera = CartesianObserver::from_bl(1.0, 0.9, 10.0);
        TraceOptions capture_opt;
        capture_opt.sample_captured = true;
        RecordingObserver capture_recorder;
        const CartesianTraceResult sampled_obs = trace_observer(
            capture_camera, capture_camera.pointing(false), capture_opt, capture_recorder
        );
        check(sampled_obs.ray_class == "captured", "sampled capture ray stays captured");
        check(sampled_obs.sample_r.has_value(), "sampled capture ray reports a sample radius");
        check(sampled_obs.sample_state.has_value(), "sampled capture ray reports a sample state");
        check(sampled_obs.diagnostics.has_value(), "sampled capture ray reports diagnostics");
        check(!capture_recorder.times.empty(), "capture observer recorded the retained trajectory");
        check(capture_recorder.times.front() == 0.0, "capture observer starts at affine time zero");
        check(
            capture_recorder.accepted == sampled_obs.diagnostics->n_steps + 1,
            "capture observer records only the retained attempt's accepted steps"
        );
        for (size_t i = 1; i < capture_recorder.times.size(); ++i) {
            check(
                capture_recorder.times[i] > capture_recorder.times[i - 1],
                "capture observer timestamps stay strictly monotonic"
            );
        }
        for (size_t i = 1; i < capture_recorder.dense_times.size(); ++i) {
            check(
                capture_recorder.dense_times[i] > capture_recorder.dense_times[i - 1],
                "capture dense timestamps stay strictly monotonic"
            );
        }
        if (sampled_obs.sample_state.has_value() && !capture_recorder.states.empty()) {
            const auto expected = sampled_obs.sample_state->as_array();
            const auto& last = capture_recorder.states.back();
            for (int i = 0; i < 8; ++i) {
                check_near(
                    last[static_cast<size_t>(i)],
                    expected[static_cast<size_t>(i)],
                    1e-12,
                    "final capture observer state matches the retained sample"
                );
            }
        }

        // Same camera and inward pointing, with looser step control so the
        // conservation retry path is exercised even when default tolerances
        // retain the first attempt.
        TraceOptions retry_opt;
        retry_opt.rtol = 1e-10;
        retry_opt.atol = 1e-12;
        retry_opt.sample_captured = true;
        RecordingObserver retry_recorder;
        const CartesianTraceResult retried = trace_observer(
            capture_camera, capture_camera.pointing(false), retry_opt, retry_recorder
        );
        check(retried.ray_class == "captured", "retried capture ray stays captured");
        check(retried.diagnostics.has_value(), "retried capture ray reports diagnostics");
        check(!retry_recorder.times.empty(), "retried capture observer recorded the retained trajectory");
        check(retry_recorder.times.front() == 0.0, "retried capture observer starts at affine time zero");
        check(
            retry_recorder.accepted == retried.diagnostics->n_steps + 1,
            "retried capture observer records only the retained attempt's accepted steps"
        );
        for (size_t i = 1; i < retry_recorder.times.size(); ++i) {
            check(
                retry_recorder.times[i] > retry_recorder.times[i - 1],
                "retried capture observer timestamps stay strictly monotonic"
            );
        }
        for (size_t i = 1; i < retry_recorder.dense_times.size(); ++i) {
            check(
                retry_recorder.dense_times[i] > retry_recorder.dense_times[i - 1],
                "retried capture dense timestamps stay strictly monotonic"
            );
        }
        check(
            retried.diagnostics->n_steps > sampled_obs.diagnostics->n_steps,
            "looser capture tolerances take the conservation retry path"
        );
    }

    {
        const double pi = 3.14159265358979323846;
        TraceOptions polar_opt;
        const CartesianObserver flat_camera = CartesianObserver::from_bl(0.0, 0.0, 10.0);
        const CartesianTraceResult south =
            trace_observer(flat_camera, Vec3{0.0, 1.0, 0.0}, polar_opt);
        check(south.ray_class == "escaped" && !south.failure.has_value(),
              "flat south-pole ray escapes");
        check(south.theta.has_value() && south.phi.has_value(), "flat south-pole sky is finite");
        check_near(*south.theta, pi, 1e-12, "flat +y ray returns the south pole");

        const CartesianTraceResult north =
            trace_observer(flat_camera, Vec3{0.0, -1.0, 0.0}, polar_opt);
        check(north.ray_class == "escaped" && !north.failure.has_value(),
              "flat north-pole ray escapes");
        check(north.theta.has_value() && north.phi.has_value(), "flat north-pole sky is finite");
        check_near(*north.theta, 0.0, 1e-12, "flat -y ray returns the north pole");

        const CartesianObserver kerr_camera = CartesianObserver::from_bl(1.0, 0.9, 10.0);
        const CartesianTraceResult kerr_south =
            trace_observer(kerr_camera, Vec3{0.0, 1.0, 0.0}, polar_opt);
        check(kerr_south.ray_class == "escaped" && !kerr_south.failure.has_value(),
              "Kerr polar-axis +y ray escapes");
        check(kerr_south.theta.has_value() && std::isfinite(*kerr_south.theta),
              "Kerr polar-axis +y sky is finite");
        const CartesianTraceResult kerr_north =
            trace_observer(kerr_camera, Vec3{0.0, -1.0, 0.0}, polar_opt);
        check(kerr_north.ray_class == "escaped" && !kerr_north.failure.has_value(),
              "Kerr polar-axis -y ray escapes");
        check(kerr_north.theta.has_value() && std::isfinite(*kerr_north.theta),
              "Kerr polar-axis -y sky is finite");

        const TailResult flat_south_tail = extend_to_infinity(
            0.0, 0.0, 1.0, 0.0, 100.0, 100.0, 200.0, 3.0915717967840233, 0.0, -10.0, 1e-13, 1e-14
        );
        check(flat_south_tail.reached_u0, "flat south tail reaches u = 0");
        check_near(flat_south_tail.theta, pi, 1e-12, "flat south tail returns the south pole");
        const TailResult flat_north_tail = extend_to_infinity(
            0.0, 0.0, 1.0, 0.0, 100.0, 100.0, 200.0, 0.050020856805769953, 0.0, 10.0, 1e-13, 1e-14
        );
        check(flat_north_tail.reached_u0, "flat north tail reaches u = 0");
        check_near(flat_north_tail.theta, 0.0, 1e-12, "flat north tail returns the north pole");

        const TailResult kerr_south_tail = extend_to_infinity(
            1.0, 0.9, 1.0, 0.0, 100.0, 100.0, 200.0, 3.0915717967840233, 0.0, -10.0, 1e-13, 1e-14
        );
        check(kerr_south_tail.reached_u0, "Kerr south-aimed tail reaches u = 0");
        check(std::isfinite(kerr_south_tail.theta), "Kerr south-aimed tail sky is finite");
        const TailResult kerr_north_tail = extend_to_infinity(
            1.0, 0.9, 1.0, 0.0, 100.0, 100.0, 200.0, 0.050020856805769953, 0.0, 10.0, 1e-13, 1e-14
        );
        check(kerr_north_tail.reached_u0, "Kerr north-aimed tail reaches u = 0");
        check(std::isfinite(kerr_north_tail.theta), "Kerr north-aimed tail sky is finite");
        const TailResult schw_south_tail = extend_to_infinity(
            1.0, 0.0, 1.0, 0.0, 100.0, 100.0, 200.0, 3.0915717967840233, 0.0, -10.0, 1e-13, 1e-14
        );
        check(schw_south_tail.reached_u0, "Schwarzschild south-aimed tail reaches u = 0");
        check(std::isfinite(schw_south_tail.theta), "Schwarzschild south-aimed tail sky is finite");
    }

    TraceOptions bad = topt;
    Vec4 nan_p = outward.p_cov;
    nan_p[1] = std::numeric_limits<double>::quiet_NaN();
    const CartesianTraceResult nonfinite = trace_launch(camera, nan_p, bad);
    check(nonfinite.ray_class == "unresolved", "non-finite launch is unresolved");

    {
        const double cases[2][2] = {{6.0, 1e-9}, {10.0, -1e-9}};
        for (const auto& item : cases) {
            const double radius = item[0];
            const double slope = item[1];
            const CartesianObserver camera =
                CartesianObserver::from_bl(1.0, 0.0, radius, 1.5707963267948966, 0.0, 0.0, "static");
            const Vec3 direction{slope, 0.0, std::sqrt(1.0 - slope * slope)};
            const LocalLaunch launch = camera.launch(direction);
            const CartesianConstants constants = constants_from_ks(
                camera.geometry, camera.event.x, camera.event.y, camera.event.z, launch.p_cov
            );
            const Classification classified = classify_radial(
                1.0, 0.0, constants.r, constants.p_r, constants.E, constants.L, constants.Q
            );
            check(classified.kind == RayClass::Escaped, "near-tangent Schwarzschild ray classifies as escaped");
            const CartesianTraceResult traced = trace_observer(camera, direction, topt);
            check(traced.ray_class == "escaped", "near-tangent Schwarzschild ray escapes");
        }
        const double photon = 3.0 * std::sqrt(3.0);
        const Classification critical = classify_radial(1.0, 0.0, 3.0, 0.0, 1.0, photon, 0.0);
        check(critical.kind == RayClass::Critical, "Schwarzschild photon-orbit double root stays critical");
        for (double radius : {2.5, 6.0, 10.0}) {
            for (double slope : {-1e-3, -1e-9, 0.0, 1e-9, 1e-3}) {
                const CartesianObserver camera =
                    CartesianObserver::from_bl(1.0, 0.0, radius, 1.5707963267948966, 0.0, 0.0, "static");
                const Vec3 direction{slope, 0.0, std::sqrt(1.0 - slope * slope)};
                const LocalLaunch launch = camera.launch(direction);
                const CartesianConstants constants = constants_from_ks(
                    camera.geometry, camera.event.x, camera.event.y, camera.event.z, launch.p_cov
                );
                const Classification classified = classify_radial(
                    1.0, 0.0, constants.r, constants.p_r, constants.E, constants.L, constants.Q
                );
                check(
                    classified.kind == RayClass::Escaped || classified.kind == RayClass::Captured
                        || classified.kind == RayClass::Critical,
                    "radial sweep classifies"
                );
                if (radius > 3.0 && constants.p_r < 0.0) {
                    check(classified.kind == RayClass::Escaped, "outward exterior Schwarzschild ray escapes");
                }
            }
        }
    }

    {
        const CartesianObserver camera =
            CartesianObserver::from_bl(1.0, 0.0, 10.0, 1.5707963267948966, 0.0, 0.0, "static");
        TraceOptions near = topt;
        near.handoff_r = 200.0;
        TraceOptions far = topt;
        far.handoff_r = 400.0;
        const Vec3 axis_dir{5e-13, 1.0, 0.0};
        const double norm = std::sqrt(axis_dir[0] * axis_dir[0] + axis_dir[1] * axis_dir[1] + axis_dir[2] * axis_dir[2]);
        const Vec3 unit{axis_dir[0] / norm, axis_dir[1] / norm, axis_dir[2] / norm};
        const CartesianTraceResult near_ray = trace_observer(camera, unit, near);
        const CartesianTraceResult far_ray = trace_observer(camera, unit, far);
        check(near_ray.ray_class == "escaped", "near-axis C++ tail escapes at 200 M");
        check(far_ray.ray_class == "escaped", "near-axis C++ tail escapes at 400 M");
        if (near_ray.theta.has_value() && far_ray.theta.has_value() && near_ray.phi.has_value()
            && far_ray.phi.has_value()) {
            const double dth = *near_ray.theta - *far_ray.theta;
            const double dph = *near_ray.phi - *far_ray.phi;
            check(std::hypot(dth, dph) < 1e-8, "near-axis C++ tail sky is stable across handoff radii");
        }
    }

    {
        const TailCapResult base = continue_tail_polar_cap(
            1.0, 0.0, 1.0, 1e-6, 1.0, 1.0, 0.01, 0.0, 1e-12, 1.0, 0.0, 1, 1e-12, 1e-13, 0.0
        );
        const TailCapResult wound = continue_tail_polar_cap(
            1.0, 0.0, 1.0, 1e-6, 1.0, 1.0, 0.01, 0.0, 1e-12, 1.0, 4.0 * 3.141592653589793, 1, 1e-12, 1e-13, 0.0
        );
        check_near(wound.phi - base.phi, 4.0 * 3.141592653589793, 1e-9, "polar continuation keeps unwrapped azimuth");
    }

    {
        const auto camera = CartesianObserver::from_bl(1.0, 0.0, 10.0);
        for (bool outward : {true, false}) {
            TraceOptions options;
            options.sample_captured = true;
            const auto direction = camera.pointing(outward);
            const auto bare = trace_observer(camera, direction, options);
            const auto history = trace_observer_history(camera, direction, options);
            check(history.result.ray_class == bare.ray_class &&
                  history.result.failure == bare.failure &&
                  history.result.theta == bare.theta &&
                  history.result.phi == bare.phi &&
                  history.result.sample_r == bare.sample_r,
                  "recording the actual accepted states does not change the trace result");
            check(history.samples.size() > 1, "integrated ray has accepted samples");
            check(history.samples.front().affine == 0.0, "history includes launch");
            for (size_t i = 1; i < history.samples.size(); ++i) {
                check(history.samples[i].affine > history.samples[i - 1].affine,
                      "history affine is strictly monotonic");
            }
            const auto& end = history.samples.back().state;
            const double radius = kerr_radius_of(camera.geometry, end);
            if (outward) {
                check(history.asymptotic_tail_not_sampled, "finite history explicitly omits tail");
                check(bare.handoff_r.has_value(), "escaped reference has finite handoff");
                if (bare.handoff_r) check_near(radius, *bare.handoff_r, 1e-7, "history endpoint matches handoff");
            } else {
                check(!history.asymptotic_tail_not_sampled, "capture has no asymptotic tail");
                check(bare.sample_r.has_value(), "captured reference has sample radius");
                if (bare.sample_r) check_near(radius, *bare.sample_r, 1e-9, "history endpoint matches capture sample");
            }
        }
        const Vec3 scaled{2.0, 0.0, 0.0};
        const auto bare_scaled = trace_observer(camera, scaled);
        const auto recorded_scaled = trace_observer_history(camera, scaled);
        check(recorded_scaled.result.ray_class == bare_scaled.ray_class &&
              recorded_scaled.result.failure == bare_scaled.failure &&
              recorded_scaled.result.theta == bare_scaled.theta &&
              recorded_scaled.result.phi == bare_scaled.phi &&
              !recorded_scaled.samples.empty(),
              "history accepts normalized non-unit directions like plain trace");
        for (const Vec3 bad : {Vec3{0.0, 0.0, 0.0},
                               Vec3{std::numeric_limits<double>::infinity(), 0.0, 0.0}}) {
            const auto bare_bad = trace_observer(camera, bad);
            const auto recorded_bad = trace_observer_history(camera, bad);
            check(recorded_bad.result.ray_class == bare_bad.ray_class &&
                  recorded_bad.result.failure == bare_bad.failure &&
                  recorded_bad.samples.empty(),
                  "invalid directions return same unresolved status without fabricated history");
        }
        const auto capture = trace_observer_history(camera, camera.pointing(false));
        check(capture.result.ray_class == "captured" && capture.samples.size() == 1,
              "unsampled analytical capture records launch only");
        TraceOptions limited;
        limited.nfev_max = 1;
        const auto failed = trace_observer_history(camera, camera.pointing(true), limited);
        check(failed.result.ray_class == "unresolved" && failed.result.failure.has_value(),
              "history does not hide unresolved budget exhaustion");
    }

    if (g_failures) {
        std::cerr << g_failures << " trace checks failed\n";
        return 1;
    }
    std::cout << "all C++ trace checks passed\n";
    return 0;
}
