#include <grite/version.hpp>
#include <simularity/camera.hpp>
#include <simularity/trace.hpp>
#include <simularity/transfer.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    using namespace simularity;
    // Schwarzschild observer at r=10M: emitted-at-infinity frequency shift
    // to a static observer is 1/sqrt(1-2M/r), and an outward ray escapes.
    const auto camera = CartesianObserver::from_bl(1.0, 0.0, 10.0,
        1.5707963267948966, 0.0, 0.0, "static");
    const auto ray = trace_observer(camera, camera.pointing(true));
    const double expected_g = 1.0 / std::sqrt(0.8);
    if (ray.ray_class != "escaped" || ray.failure.has_value() ||
        !std::isfinite(ray.frequency) || std::abs(ray.frequency - expected_g) > 1e-12 ||
        !ray.theta.has_value() || !ray.phi.has_value() ||
        !std::isfinite(*ray.theta) || !std::isfinite(*ray.phi)) {
        std::cerr << "Schwarzschild trace known-answer failure: " << ray.ray_class
                  << ", g=" << ray.frequency << '\n';
        return 1;
    }
    const auto inward = trace_observer(camera, camera.pointing(false));
    if (inward.ray_class != "captured") {
        std::cerr << "Schwarzschild capture known-answer failure\n";
        return 1;
    }

    // Independent constant-coefficient slab solution, no reference package.
    // Returned intensity is I_nu / nu^3, not I_nu.
    constexpr double nu = 2.3e11;
    constexpr double alpha = 4e-14;
    constexpr double source_nu = 2.5e-5;
    constexpr double ds = 1e11;
    const auto [intensity, tau] = integrate_constant_slab(alpha * source_nu, alpha, nu, ds, 25.0, 48);
    const double expected_tau = alpha * ds;
    const double expected_intensity = source_nu / (nu * nu * nu) * (-std::expm1(-expected_tau));
    if (!std::isfinite(tau) || !std::isfinite(intensity) ||
        std::abs(tau / expected_tau - 1.0) > 1e-12 ||
        std::abs(intensity / expected_intensity - 1.0) > 1e-10) {
        std::cerr << "Transfer slab known-answer failure\n";
        return 1;
    }

    std::cout << std::setprecision(17) << "GRITE " << grite::version
              << " (" << grite::revision << ")" << ": trace=" << ray.ray_class << ", g=" << ray.frequency
              << ", inward=" << inward.ray_class
              << ", tau=" << tau << ", I_nu/nu^3=" << intensity << '\n';
}
