#include "simularity/camera.hpp"
#include "simularity/charts.hpp"
#include "simularity/constants.hpp"
#include "simularity/exact.hpp"
#include "simularity/geometry.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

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

double max_mat_diff(const simularity::Mat4& a, const simularity::Mat4& b) {
    double err = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            err = std::max(err, std::fabs(a[i][j] - b[i][j]));
        }
    }
    return err;
}

}  // namespace

int main() {
    using namespace simularity;

    check_near(Geometry(1.0, 0.6, 0.8).discriminant(), 0.0, 0.0, "decimal extremality 0.6/0.8");
    check(Geometry(1.0, 0.6, 0.8).extremal(), "Geometry(1,0.6,0.8) is extremal");

    const Geometry kerr(1.0, 0.9, 0.0);
    const double r = kerr_radius(3.0, 0.9, 0.0, 0.9);
    check_near(r, 3.0, 1e-15, "principal-null smoke radius");

    const Mat4 g = metric(kerr, 3.0, 0.9, 0.0);
    const Mat4 ginv = inverse_metric(kerr, 3.0, 0.9, 0.0);
    check(max_mat_diff(matmul(g, ginv), identity4()) < 1e-12, "metric inversion");

    const Vec4 p{-1.0, -1.0, 0.0, 0.0};
    check_near(null_residual(kerr, 3.0, 0.9, 0.0, p), 0.0, 1e-14, "smoke ray is null");
    const Vec4 velocity = matvec(ginv, p);
    check_near(velocity[0], 1.0, 1e-14, "smoke dx^T");
    check_near(velocity[1], -1.0, 1e-14, "smoke dx^x");

    const Geometry flat(0.0, 0.0, 0.0);
    const Mat4 g0 = metric(flat, 0.0, 0.0, 0.0);
    check(max_mat_diff(g0, ETA) == 0.0, "flat origin metric");
    bool threw = false;
    try {
        principal_null_covector(flat, 0.0, 0.0, 0.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "flat principal null undefined at origin");

    const Geometry extremal(1.0, 0.6, 0.8);
    const double r_ext = extremal.outer_horizon() + 1.5;
    check_near(delta_phi(extremal, r_ext), extremal.a / (r_ext - extremal.M), 1e-15, "extremal delta_phi");

    const BLEvent bl{0.25, 8.0, 0.7, -0.4};
    const KSEvent ks = bl_to_ks(kerr, bl);
    const BLEvent back = ks_to_bl(kerr, ks);
    check_near(back.r, bl.r, 1e-12, "chart round-trip r");
    check_near(back.theta, bl.theta, 1e-12, "chart round-trip theta");
    check_near(back.phi, bl.phi, 1e-12, "chart round-trip phi");
    check_near(back.t, bl.t, 1e-12, "chart round-trip t");

    threw = false;
    try {
        ks_to_bl(kerr, KSEvent{0.0, 0.0, 0.0, 8.0});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "axis rejects Boyer-Lindquist azimuth");

    const CartesianObserver camera = CartesianObserver::from_bl(1.0, 0.9, 50.0, 0.0, 0.0, 0.0, "static");
    check(camera.on_axis, "exact-axis camera");
    const LocalLaunch launch = camera.launch(camera.pointing(false));
    check_near(launch.Lz, 0.0, 1e-14, "axial Lz");
    check_near(dot4(launch.p_cov, camera.u) + 1.0, 0.0, 1e-12, "observer normalisation");
    const CartesianConstants constants =
        constants_from_ks(kerr, camera.event.x, camera.event.y, camera.event.z, launch.p_cov);
    check(constants.on_axis, "constants on axis");
    check_near(constants.null_residual, 0.0, 1e-12, "launch null residual");

    const CartesianObserver stored = CartesianObserver::from_ks(
        camera.geometry, camera.event.T, camera.event.x, camera.event.y, camera.event.z, camera.frame
    );
    check(stored.model == "ks", "stored Kerr-Schild camera model");
    check_near(stored.event.x, camera.event.x, 0.0, "stored camera x");
    const LocalLaunch stored_launch = stored.launch(stored.pointing(false));
    check_near(dot4(stored_launch.p_cov, stored.u) + 1.0, 0.0, 1e-12, "stored camera normalisation");

    const CartesianObserver moving =
        CartesianObserver::from_bl(1.0, 0.9, 10.0, 1.5707963267948966, 0.0, 0.0, "boost", Vec3{0.2, 0.1, -0.3});
    const LocalLaunch moving_launch = moving.launch(Vec3{0.0, 0.0, 1.0});
    check_near(
        null_residual(moving.geometry, moving.event.x, moving.event.y, moving.event.z, moving_launch.p_cov),
        0.0,
        1e-12,
        "boosted launch is null"
    );

    Mat4 g_d{};
    Tensor3 dg{};
    metric_and_derivatives(kerr, 2.4, -1.1, 3.3, g_d, dg);
    check(max_mat_diff(dg[0], Mat4{}) == 0.0, "stationary metric T derivative");

    threw = false;
    try {
        CartesianObserver::from_bl(1.0, 0.9, 10.0, 1.5707963267948966, 0.0, 0.0, "boost");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "off-axis boost camera requires beta");

    const double denorm = std::numeric_limits<double>::denorm_min();
    check(horizon_discriminant(0x1.8p-538, 0x1.0p-539, 0.0) == 0.0, "exact +2^-1075 ties to +0");
    check(!std::signbit(horizon_discriminant(0x1.8p-538, 0x1.0p-539, 0.0)), "exact +2^-1075 sign");
    check(horizon_discriminant(0x1.0p-539, 0x1.8p-538, 0.0) == 0.0, "exact -2^-1075 ties to -0");
    check(std::signbit(horizon_discriminant(0x1.0p-539, 0x1.8p-538, 0.0)), "exact -2^-1075 sign");
    check(horizon_discriminant(0x1.cp-538, 0x1.08p-538, 0.0) == 0.0, "below +2^-1075 flushes to +0");
    check(horizon_discriminant(0x1.8p-539, 0x1.98p-538, 0.0) == 0.0, "below -2^-1075 flushes to -0");
    check(std::signbit(horizon_discriminant(0x1.8p-539, 0x1.98p-538, 0.0)), "below -2^-1075 sign");
    check(horizon_discriminant(0x1.0p-537, 0x1.68p-538, 0.0) == denorm, "above +2^-1075 rounds to +denorm_min");
    check(horizon_discriminant(0x1.0p-540, 0x1.7p-538, 0.0) == -denorm, "above -2^-1075 rounds to -denorm_min");
    check(horizon_discriminant(0x1.4p-538, 0x1.8p-539, 0.0) == 0.0, "+2^-1076 flushes to +0");
    check(horizon_discriminant(0x1.8p-539, 0x1.4p-538, 0.0) == 0.0, "-2^-1076 flushes to -0");
    check(std::signbit(horizon_discriminant(0x1.8p-539, 0x1.4p-538, 0.0)), "-2^-1076 sign");
    check(horizon_discriminant(0x1.0p-537, 0.0, 0.0) == denorm, "exact +denorm_min stays +denorm_min");
    check(horizon_discriminant(1e-162, 2e-162, 0.0) == -denorm, "1e-162/2e-162 discriminant rounds to -denorm_min");
    threw = false;
    try {
        Geometry(1e-162, 2e-162, 0.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "Geometry(1e-162, 2e-162, 0) rejects super-extremal spin");

    const double probe_m = 5.000000000000005e16;
    const double probe_a = 3.000000000000003e16;
    const double probe_q = 4.000000000000004e16;
    check(horizon_discriminant(probe_m, probe_a, probe_q) == 0.0, "decimal 3-4-5 probe is extremal");
    check(Geometry(probe_m, probe_a, probe_q).extremal(), "Geometry decimal 3-4-5 probe constructs");

    const double scales[] = {1.0, 1e16, 1e20, 1e-100};
    for (double scale : scales) {
        const double mass = 5.0 * scale;
        const double spin = 3.0 * scale;
        const double charge = 4.0 * scale;
        check(
            horizon_discriminant(mass, spin, charge) == 0.0,
            "scaled decimal 3-4-5 triple is extremal"
        );
        check(Geometry(mass, spin, charge).extremal(), "scaled decimal 3-4-5 Geometry constructs");
    }
    check(horizon_discriminant(5e100, 3e100, 4e100) == 0.0, "decimal 5e100/3e100/4e100 is extremal");
    check(Geometry(5e100, 3e100, 4e100).extremal(), "Geometry 5e100/3e100/4e100 constructs");
    check(
        horizon_discriminant(5.0 * 1e100, 3.0 * 1e100, 4.0 * 1e100) < 0.0,
        "products 5*1e100, 3*1e100, 4*1e100 are not extremal"
    );
    threw = false;
    try {
        Geometry(5.0 * 1e100, 3.0 * 1e100, 4.0 * 1e100);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "Geometry rejects non-extremal 1e100 products");

    if (g_failures) {
        std::cerr << g_failures << " C++ checks failed\n";
        return 1;
    }
    std::cout << "all C++ geometry checks passed\n";
    return 0;
}
