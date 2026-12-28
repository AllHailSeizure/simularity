#include "simularity/camera.hpp"
#include "simularity/disc.hpp"
#include "simularity/disc_trace.hpp"
#include "simularity/dop853.hpp"
#include "simularity/geometry.hpp"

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

}  // namespace

int main() {
    using namespace simularity;

    check_near(r_isco(1.0, 0.0), 6.0, 0.0, "Schwarzschild ISCO is 6M");
    check(r_isco(1.0, 0.9) < r_isco(1.0, 0.0), "prograde ISCO is inside Schwarzschild");
    check(r_isco(1.0, -0.9) > r_isco(1.0, 0.0), "retrograde ISCO is outside Schwarzschild");
    check_near(r_isco(1.0, 3.746227170463187e-12), 6.0, 1e-12, "small-spin ISCO clamp");
    check_near(r_isco(1.0, -3.746227170463187e-12), 6.0, 1e-12, "small negative-spin ISCO clamp");

    {
        const ThinDisc disc(1.0, 0.0, 18.0);
        const double inner = inner_stop_radius(disc);
        const double r_photon = equatorial_photon_radius(1.0, 0.0, true);
        check(disc.geometry().outer_horizon() < inner, "inner stop is outside the horizon");
        check(inner < r_photon, "inner stop is below the photon orbit");
        check(inner < disc.r_isco(), "inner stop is below the ISCO");
        check(outer_stop_radius(disc, 40.0) > std::max(200.0, disc.r_out), "outer stop past handoff");
    }

    {
        // Harmonic oscillator y'' = -y written as a first-order system.
        // A coarse max_step can hide a double zero of y; dense scanning finds both.
        OdeRhs oscillator = [](double, const double* y, double* f) {
            f[0] = y[1];
            f[1] = -y[0];
        };
        EventSpec zero;
        zero.fn = [](double, const double* y) { return y[0]; };
        zero.direction = 0.0;
        zero.terminal = false;
        zero.scan_dense = true;
        zero.dense_samples = 12;
        zero.name = "zero";
        Dop853Options options;
        options.rtol = 1e-12;
        options.atol = 1e-14;
        options.t_bound = 3.2;
        options.max_step = 3.2;
        options.dense_output = true;
        const Dop853Result sol = integrate_dop853(oscillator, 0.0, {0.0, 1.0}, options, {zero});
        check(sol.success, "oscillator integration succeeds");
        check(sol.roots.size() >= 1, "dense scan records equatorial-style zero roots");
        bool found_pi = false;
        for (const EventRoot& root : sol.roots) {
            if (std::fabs(root.t - 3.141592653589793) < 1e-6) {
                found_pi = true;
            }
        }
        check(found_pi, "dense scan locates the pi crossing of sin(t)");
    }

    {
        const Geometry geometry(1.0, 0.0, 0.0);
        const CartesianObserver camera(geometry, 0.0, 0.0, 50.0, "static");
        const ThinDisc disc(1.0, 0.0, 20.0);
        const Vec3 direction{-std::cos(0.20), std::sin(0.20), 0.0};
        const double norm = std::sqrt(
            direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]
        );
        const Vec3 unit{direction[0] / norm, direction[1] / norm, direction[2] / norm};
        DiscTraceOptions options;
        options.rtol = 1e-10;
        options.atol = 1e-12;
        const DiscHit hit = trace_disc_observer(camera, unit, disc, options);
        const auto history = trace_disc_observer_history(camera, unit, disc, options);
        check(history.result.hit == hit.hit && history.result.status == hit.status &&
              history.result.order == hit.order && history.result.r == hit.r &&
              history.result.g == hit.g && history.result.phi == hit.phi,
              "disc history preserves chosen hit and crossing order");
        check(!history.contains_artificial_nudge, "ordinary disc fixtures need no artificial nudge");
        check(history.samples.size() > 1, "integrated disc hit retains finite path");
        check(history.samples.front().affine == 0.0, "disc history includes the launch");
        for (size_t i = 1; i < history.samples.size(); ++i) {
            check(history.samples[i].affine > history.samples[i - 1].affine,
                  "disc history strictly increasing after discarded continuation is clipped");
        }
        if (hit.r && !history.samples.empty()) {
            const auto& end = history.samples.back().state;
            check_near(kerr_radius_of(camera.geometry, end), *hit.r, 1e-8,
                       "disc history ends at the selected root, not a later solver endpoint");
            check_near(end.z, 0.0, 1e-9, "disc endpoint lies in the equator");
        }
        check(hit.hit && hit.r.has_value() && hit.g.has_value(), "face-on Schwarzschild ray hits the disc");
        if (hit.hit && hit.r.has_value() && hit.g.has_value()) {
            const double expected =
                std::sqrt(1.0 - 3.0 / *hit.r) / std::sqrt(1.0 - 2.0 / 50.0);
            check_near(*hit.g, expected, 2e-12, "face-on Schwarzschild redshift");
            check(hit.g_inf.has_value(), "asymptotic redshift is set");
            if (hit.g_inf.has_value()) {
                check_near(
                    *hit.g_inf, std::sqrt(1.0 - 3.0 / *hit.r), 2e-12,
                    "face-on Schwarzschild asymptotic redshift"
                );
            }
            check(*hit.mu_em >= 0.0 && *hit.mu_em <= 1.0, "mu_em lies in [0, 1]");
        }
    }

    {
        const ThinDisc disc(1.0, 0.0, 15.0);
        const CartesianObserver camera =
            CartesianObserver::from_bl(1.0, 0.0, 40.0, 75.0 * 3.141592653589793 / 180.0, 0.0, 0.0, "static");
        const Vec3 raw{-std::cos(0.129), -std::sin(0.129), 0.0};
        const double norm = std::sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]);
        const Vec3 unit{raw[0] / norm, raw[1] / norm, raw[2] / norm};
        DiscTraceOptions options;
        options.rtol = 1e-10;
        options.atol = 1e-12;
        const DiscHit hit = trace_disc_observer(camera, unit, disc, options);
        const auto history = trace_disc_observer_history(camera, unit, disc, options);
        check(history.result.hit == hit.hit && history.result.status == hit.status &&
              history.result.order == hit.order && history.result.r == hit.r &&
              history.result.g == hit.g && history.result.phi == hit.phi,
              "disc history preserves chosen hit and crossing order");
        check(!history.contains_artificial_nudge, "ordinary disc fixtures need no artificial nudge");
        check(history.samples.size() > 1, "integrated disc hit retains finite path");
        check(history.samples.front().affine == 0.0, "disc history includes the launch");
        for (size_t i = 1; i < history.samples.size(); ++i) {
            check(history.samples[i].affine > history.samples[i - 1].affine,
                  "disc history strictly increasing after discarded continuation is clipped");
        }
        if (hit.r && !history.samples.empty()) {
            const auto& end = history.samples.back().state;
            check_near(kerr_radius_of(camera.geometry, end), *hit.r, 1e-8,
                       "disc history ends at the selected root, not a later solver endpoint");
            check_near(end.z, 0.0, 1e-9, "disc endpoint lies in the equator");
        }
        check(hit.hit, "turning-point ray that dips inside the gap still hits the disc");
        check(hit.order == 1, "turning-point hit is the first lensed image");
        check(hit.status == "hit", "turning-point hit status");
        if (hit.r.has_value()) {
            check_near(*hit.r, 7.51, 0.02, "turning-point hit radius");
        }
    }

    {
        const ThinDisc disc(1.0, 0.0, 20.0);
        const CartesianObserver camera =
            CartesianObserver::from_bl(1.0, 0.0, 40.0, 3.141592653589793 / 6.0, 0.0, 0.0, "static");
        DiscTraceOptions options;
        options.rtol = 1e-10;
        options.atol = 1e-12;
        const DiscHit miss = trace_disc_observer(camera, Vec3{0.0, 0.0, 1.0}, disc, options);
        check(!miss.hit, "outward inclined ray misses the disc");
        check(miss.status == "miss", "confirmed miss keeps miss status");

        options.lam_max = 1.0;
        const DiscHit limited = trace_disc_observer(camera, Vec3{-1.0, 0.0, 0.0}, disc, options);
        check(!limited.hit, "short affine budget is not a hit");
        check(limited.status == "affine_limit", "short affine budget is unresolved");

        options.lam_max = 1.0e6;
        options.nfev_max = 1;
        const DiscHit failed = trace_disc_observer(camera, Vec3{-1.0, 0.0, 0.0}, disc, options);
        check(!failed.hit, "exhausted function evaluations are not a hit");
        check(failed.status == "solver_failure", "failed integration is unresolved");
    }

    if (g_failures) {
        std::cerr << g_failures << " disc checks failed\n";
        return 1;
    }
    std::cout << "all disc checks passed\n";
    return 0;
}
