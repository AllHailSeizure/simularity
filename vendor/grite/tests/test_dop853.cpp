#include "simularity/dop853.hpp"

#include <cmath>
#include <iostream>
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

simularity::OdeRhs exponential_rhs() {
    return [](double, const double* y, double* f) { f[0] = y[0]; };
}

simularity::OdeRhs decay_rhs() {
    return [](double, const double* y, double* f) { f[0] = -y[0]; };
}

}  // namespace

int main() {
    using namespace simularity;

    {
        Dop853Options options;
        options.rtol = 1e-12;
        options.atol = 1e-14;
        options.t_bound = 1.0;
        const Dop853Result loose = integrate_dop853(exponential_rhs(), 0.0, {1.0}, options);
        check(loose.success, "exponential integration succeeds");
        const double err_loose = std::fabs(loose.y[0] - std::exp(1.0));
        options.rtol = 1e-13;
        options.atol = 1e-15;
        const Dop853Result tight = integrate_dop853(exponential_rhs(), 0.0, {1.0}, options);
        check(tight.success, "tight exponential integration succeeds");
        const double err_tight = std::fabs(tight.y[0] - std::exp(1.0));
        check(err_tight < 5e-13, "DOP853 exponential error at rtol=1e-13");
        check(err_tight <= err_loose * 1.1 + 1e-16, "tighter tolerance does not worsen error");
        check(loose.n_steps > 0 && tight.nfev > 0, "DOP853 reports steps and evaluations");
    }

    {
        auto global_error = [](double max_step) {
            Dop853Options options;
            options.rtol = 1e-3;
            options.atol = 1e-6;
            options.t_bound = 1.0;
            options.max_step = max_step;
            const Dop853Result sol = integrate_dop853(exponential_rhs(), 0.0, {1.0}, options);
            return std::fabs(sol.y[0] - std::exp(1.0));
        };
        const double err_coarse = global_error(0.2);
        const double err_fine = global_error(0.1);
        check(err_fine > 0.0 && err_coarse > 0.0, "fixed-step DOP853 errors are measurable");
        check(err_fine < err_coarse / 20.0, "DOP853 shows high-order convergence as the step halves");
    }

    {
        Dop853Options options;
        options.rtol = 1e-12;
        options.atol = 1e-14;
        options.t_bound = 1.0;
        options.dense_output = true;
        const Dop853Result sol = integrate_dop853(exponential_rhs(), 0.0, {1.0}, options);
        check(sol.success && !sol.interpolants.empty(), "dense output recorded");
        double max_err = 0.0;
        for (const DenseSegment& segment : sol.interpolants) {
            for (int k = 1; k <= 3; ++k) {
                const double t = segment.t_old + (segment.t - segment.t_old) * (k / 4.0);
                double y = 0.0;
                segment.evaluate(t, &y);
                max_err = std::max(max_err, std::fabs(y - std::exp(t)));
            }
        }
        check(max_err < 5e-12, "dense output matches exp(t)");
    }

    {
        EventSpec half;
        half.fn = [](double, const double* y) { return y[0] - 0.5; };
        half.direction = -1.0;
        half.terminal = true;
        half.name = "half";
        Dop853Options options;
        options.rtol = 1e-12;
        options.atol = 1e-14;
        options.t_bound = 2.0;
        const Dop853Result sol = integrate_dop853(decay_rhs(), 0.0, {1.0}, options, {half});
        check(sol.success && sol.event == "half", "terminal decay event fires");
        check_near(sol.y[0], 0.5, 1e-12, "event state is y=1/2");
        check_near(sol.t, std::log(2.0), 5e-12, "event time is ln 2");
    }

    {
        EventSpec up;
        up.fn = [](double t, const double*) { return t - 0.3; };
        up.direction = 1.0;
        up.terminal = false;
        up.name = "up";
        EventSpec down;
        down.fn = [](double t, const double*) { return 0.7 - t; };
        down.direction = -1.0;
        down.terminal = true;
        down.name = "down";
        EventSpec later;
        later.fn = [](double t, const double*) { return t - 0.9; };
        later.direction = 1.0;
        later.terminal = true;
        later.name = "later";
        Dop853Options options;
        options.rtol = 1e-10;
        options.atol = 1e-12;
        options.t_bound = 1.0;
        const Dop853Result sol =
            integrate_dop853(exponential_rhs(), 0.0, {1.0}, options, {later, down, up});
        check(sol.success && sol.event == "down", "earliest terminal event wins");
        check_near(sol.t, 0.7, 1e-12, "stopped at earliest terminal root");
    }

    {
        EventSpec endpoint;
        endpoint.fn = [](double, const double* y) { return y[0] - 1.0; };
        endpoint.direction = 0.0;
        endpoint.terminal = true;
        endpoint.name = "start";
        Dop853Options options;
        options.t_bound = 0.2;
        options.rtol = 1e-10;
        options.atol = 1e-12;
        // Starts exactly on the event; SciPy treats a subsequent sign pattern
        // using g<=0 / g>=0, so a vanishing initial event can fire after a step
        // if the interpolant returns to zero. The integrator must not crash.
        const Dop853Result sol = integrate_dop853(exponential_rhs(), 0.0, {1.0}, options, {endpoint});
        check(sol.success, "endpoint-zero event does not crash");
    }

    {
        Dop853Options options;
        options.t_bound = 1.0;
        options.nfev_max = 1;
        const Dop853Result sol = integrate_dop853(exponential_rhs(), 0.0, {1.0}, options);
        check(!sol.success, "nfev_max budget stops integration");
        check(sol.failure.find("budget") != std::string::npos, "budget failure message");
    }

    {
        Dop853Options options;
        options.t_bound = 1.0;
        options.max_step = 1e-20;
        const Dop853Result sol = integrate_dop853(exponential_rhs(), 0.0, {1.0}, options);
        check(!sol.success, "tiny max_step eventually fails or cannot progress");
    }

    {
        Dop853Options options;
        options.t_bound = 1.0;
        const Dop853Result sol =
            integrate_dop853(exponential_rhs(), 0.0, {std::numeric_limits<double>::quiet_NaN()}, options);
        check(!sol.success, "non-finite initial state is rejected");
    }

    {
        DenseSegment segment;
        segment.t_old = 0.0;
        segment.t = 2.0;
        segment.n = 1;
        segment.y_old = {0.0};
        segment.F.assign(7, 0.0);

        auto event_from = [](auto fn, double direction) {
            EventSpec event;
            event.fn = fn;
            event.direction = direction;
            event.name = "zero";
            return event;
        };

        const auto downward = [](double t, const double*) { return 1.0 - t; };
        const auto down_up = dense_event_roots(segment, event_from(downward, 1.0), 3);
        const auto down_down = dense_event_roots(segment, event_from(downward, -1.0), 3);
        const auto down_either = dense_event_roots(segment, event_from(downward, 0.0), 3);
        check(down_up.empty(), "exact sampled downward zero is rejected for direction=+1");
        check(down_down.size() == 1, "exact sampled downward zero is kept for direction=-1");
        check(down_either.size() == 1, "exact sampled downward zero is kept for direction=0");
        if (down_down.size() == 1) {
            check_near(down_down[0], 1.0, 1e-14, "exact sampled downward zero is at t=1");
        }

        const auto upward = [](double t, const double*) { return t - 1.0; };
        const auto up_up = dense_event_roots(segment, event_from(upward, 1.0), 3);
        const auto up_down = dense_event_roots(segment, event_from(upward, -1.0), 3);
        check(up_up.size() == 1, "exact sampled upward zero is kept for direction=+1");
        check(up_down.empty(), "exact sampled upward zero is rejected for direction=-1");
        if (up_up.size() == 1) {
            check_near(up_up[0], 1.0, 1e-14, "exact sampled upward zero is at t=1");
        }

        DenseSegment endpoint = segment;
        endpoint.t = 1.0;
        const auto end_down = [](double t, const double*) { return 1.0 - t; };
        const auto end_down_up = dense_event_roots(endpoint, event_from(end_down, 1.0), 3);
        const auto end_down_down = dense_event_roots(endpoint, event_from(end_down, -1.0), 3);
        check(end_down_up.empty(), "exact endpoint downward zero is rejected for direction=+1");
        check(end_down_down.size() == 1, "exact endpoint downward zero is kept for direction=-1");
        if (end_down_down.size() == 1) {
            check_near(end_down_down[0], 1.0, 1e-14, "exact endpoint downward zero is at t=1");
        }

        const auto end_up = [](double t, const double*) { return t - 1.0; };
        const auto end_up_up = dense_event_roots(endpoint, event_from(end_up, 1.0), 3);
        const auto end_up_down = dense_event_roots(endpoint, event_from(end_up, -1.0), 3);
        check(end_up_up.size() == 1, "exact endpoint upward zero is kept for direction=+1");
        check(end_up_down.empty(), "exact endpoint upward zero is rejected for direction=-1");
        if (end_up_up.size() == 1) {
            check_near(end_up_up[0], 1.0, 1e-14, "exact endpoint upward zero is at t=1");
        }

        const auto tangent = [](double t, const double*) { return (t - 1.0) * (t - 1.0); };
        const auto graze_up = dense_event_roots(segment, event_from(tangent, 1.0), 3);
        const auto graze_down = dense_event_roots(segment, event_from(tangent, -1.0), 3);
        check(graze_up.empty(), "tangent exact zero is rejected for direction=+1");
        check(graze_down.empty(), "tangent exact zero is rejected for direction=-1");

        // y = (t-0.5)(t-1.5) starts and ends positive, so endpoint tests miss
        // both zeros. samples=5 lands exactly on t=0.5 and t=1.5.
        OdeRhs double_cross = [](double, const double* y, double* f) {
            f[0] = y[1];
            f[1] = 2.0;
        };
        Dop853Options scan_options;
        scan_options.rtol = 1e-12;
        scan_options.atol = 1e-14;
        scan_options.t_bound = 2.0;
        scan_options.max_step = 2.0;
        EventSpec scan_up = event_from([](double, const double* y) { return y[0]; }, 1.0);
        scan_up.terminal = true;
        scan_up.scan_dense = true;
        scan_up.dense_samples = 5;
        const Dop853Result upward_hit =
            integrate_dop853(double_cross, 0.0, {0.75, -2.0}, scan_options, {scan_up});
        check(upward_hit.success && upward_hit.event == "zero",
              "scan_dense skips the downward exact zero when direction=+1");
        check_near(upward_hit.t, 1.5, 1e-8, "direction=+1 stops at the upward exact zero");

        EventSpec scan_down = event_from([](double, const double* y) { return y[0]; }, -1.0);
        scan_down.terminal = true;
        scan_down.scan_dense = true;
        scan_down.dense_samples = 5;
        const Dop853Result downward_hit =
            integrate_dop853(double_cross, 0.0, {0.75, -2.0}, scan_options, {scan_down});
        check(downward_hit.success && downward_hit.event == "zero",
              "scan_dense terminates on the downward exact sampled zero");
        check_near(downward_hit.t, 0.5, 1e-8, "direction=-1 stops at the downward exact zero");
    }

    if (g_failures) {
        std::cerr << g_failures << " DOP853 checks failed\n";
        return 1;
    }
    std::cout << "all DOP853 checks passed\n";
    return 0;
}
