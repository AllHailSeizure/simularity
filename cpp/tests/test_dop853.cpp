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

    if (g_failures) {
        std::cerr << g_failures << " DOP853 checks failed\n";
        return 1;
    }
    std::cout << "all DOP853 checks passed\n";
    return 0;
}
