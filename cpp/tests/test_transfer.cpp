#include "simularity/camera.hpp"
#include "simularity/fluid.hpp"
#include "simularity/geometry.hpp"
#include "simularity/gold2020.hpp"
#include "simularity/riaf.hpp"
#include "simularity/synchrotron.hpp"
#include "simularity/transfer.hpp"

#include <algorithm>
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

void check_rel(double got, double expected, double rel, const std::string& message) {
    const double scale = std::max(std::fabs(expected), 1.0e-30);
    if (!(std::fabs(got - expected) <= rel * scale)) {
        ++g_failures;
        std::cerr << "FAIL: " << message << " got " << got << " expected " << expected << "\n";
    }
}

class ConstantMedium : public simularity::TransferMedium {
public:
    ConstantMedium(double j_nu, double alpha_nu) : j_nu_(j_nu), alpha_nu_(alpha_nu) {}

    simularity::FluidState fluid_state(double x, double y, double z) const override {
        simularity::FluidState fluid;
        fluid.x = x;
        fluid.y = y;
        fluid.z = z;
        fluid.n_e = 1.0;
        return fluid;
    }

    simularity::TransferCoefficients coefficients(
        const simularity::FluidState&, const simularity::Vec4&, double
    ) const override {
        return simularity::TransferCoefficients{j_nu_, alpha_nu_};
    }

private:
    double j_nu_;
    double alpha_nu_;
};

}  // namespace

int main() {
    using namespace simularity;

    {
        const auto [intensity, tau] = accumulate_invariant_step(1.2, 0.4, 3.0, 0.5, 0.0);
        check(intensity == 1.2 && tau == 0.4, "zero affine step is the identity");
    }

    {
        const double nu = kGoldNuObsHz;
        const double brightness = 2.5e-5;
        const double alpha = 4.0e-14;
        const double j_nu = alpha * brightness;
        const double source = brightness / (nu * nu * nu);
        const auto thin = integrate_constant_slab(j_nu, alpha, nu, 1.0e11, 25.0, 48);
        check_rel(thin.second, alpha * 1.0e11, 1e-12, "thin slab optical depth");
        check(thin.second < 0.01, "thin slab stays optically thin");
        check_rel(
            thin.first, source * (1.0 - std::exp(-thin.second)), 1e-10, "thin slab invariant intensity"
        );

        const auto thick = integrate_constant_slab(j_nu, alpha, nu, 1.0e16, 25.0, 64);
        check_near(thick.second, 25.0, 0.0, "tau cutoff stops at 25");
        check_rel(
            thick.first,
            source * (1.0 - std::exp(-25.0)),
            1e-12,
            "thick slab recovers the blackbody invariant"
        );
    }

    {
        const Geometry geometry(0.0, 0.0, 0.0);
        const CartesianObserver observer =
            CartesianObserver::from_bl(0.0, 0.0, 100.0, 0.0, 0.0, 0.0, "static");
        ConstantMedium medium(0.0, 1.0e-3);
        TransferOptions options;
        options.r_g_cm = 1.0;
        options.nu_obs_hz = 1.0;
        options.r_obs = 100.0;
        options.r_stop = 0.0;
        options.r_escape = 100.0;
        options.tau_cut = 1.0e6;
        const Vec3 direction{-1.0, 0.0, 0.0};
        const double norm = std::sqrt(direction[0] * direction[0] + direction[2] * direction[2]);
        const HamiltonianState state0 =
            launch_state(observer, Vec3{direction[0] / norm, 0.0, direction[2] / norm});
        const RayTransferResult ray = integrate_ray(geometry, state0, observer.u, medium, options);
        check(ray.stop == "escape", "flat uniform absorber escapes at the camera sphere");
        check_rel(ray.optical_depth, 0.2, 1e-3, "flat diameter optical depth");
    }

    {
        const Geometry geometry(1.0, 0.5, 0.0);
        RiafPlasma plasma(geometry);
        plasma.b0 = 25.0;
        plasma.validate();
        const FluidState fluid = plasma.fluid_state(6.0, 0.0, 0.0);
        const Vec4 k_cov{-1.0, -0.3, 0.2, 0.4};
        const double sine = pitch_angle_sine(
            geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, fluid.b_up
        );
        check(sine >= 0.0 && sine <= 1.0, "covariant pitch-angle sine lies in [0, 1]");
        const double zero = pitch_angle_sine(
            geometry, 6.0, 0.0, 0.0, k_cov, fluid.u_up, Vec4{0.0, 0.0, 0.0, 0.0}
        );
        check(zero == 0.0, "vanishing magnetic field gives zero pitch sine");
        const Mat4 g = metric(geometry, fluid.x, fluid.y, fluid.z);
        const Vec4 u_cov = matvec(g, fluid.u_up);
        check_near(dot4(fluid.u_up, u_cov), -1.0, 1e-8, "RIAF four-velocity is normalised");
        const Vec4 b_cov = matvec(g, fluid.b_up);
        check_near(dot4(fluid.u_up, b_cov), 0.0, 1e-6, "magnetic four-vector is orthogonal to u");
    }

    {
        const double n_e = 1.0e5;
        const double theta_e = 20.0;
        const double b_gauss = 30.0;
        const double sine = 0.7;
        const double nu = kNu230GhzHz;
        const double j_nu = thermal_synchrotron_emissivity(nu, n_e, theta_e, b_gauss, sine);
        const double alpha = thermal_synchrotron_absorptivity(nu, n_e, theta_e, b_gauss, sine);
        const double brightness = planck_nu(nu, electron_temperature_k(theta_e));
        check(j_nu > 0.0, "thermal synchrotron emissivity is positive");
        check_rel(alpha, j_nu / brightness, 1e-12, "Kirchhoff absorptivity is j_nu / B_nu");

        const double k2_scaled = scaled_bessel_k2(1.0 / theta_e);
        check(k2_scaled > 0.0 && std::isfinite(k2_scaled), "scaled K2 is finite at Theta_e = 20");
        check_rel(scaled_bessel_k2(1.0), 4.416770052333411, 1e-12, "scaled K2 matches the Theta_e = 1 normalisation");
        check_rel(scaled_bessel_k2(0.05), 840.4925105049377, 1e-12, "scaled K2 matches the Theta_e = 20 series regime");
        check_rel(scaled_bessel_k2(20.0), 0.30708742635125486, 1e-12, "scaled K2 matches the cold Theta_e = 0.05 quadrature regime");
        check_rel(scaled_bessel_k2(500.0), 0.05626028311071674, 1e-12, "scaled K2 stays finite and accurate in the cold tail");
        const double cold_j = thermal_synchrotron_emissivity(
            20.0 * (2.0 / 9.0) * cyclotron_frequency_hz(20.0) * 0.002 * 0.002 * 0.8,
            1.0e4,
            0.002,
            20.0,
            0.8
        );
        check(std::isfinite(cold_j) && cold_j > 0.0, "cold Maxwellian emissivity stays finite");
        check(
            thermal_synchrotron_emissivity(nu, n_e, theta_e, b_gauss, 0.0) == 0.0,
            "vanishing pitch sine zeros the emissivity"
        );
    }

    {
        const double inf = std::numeric_limits<double>::infinity();
        const double n_e = 1.0e5;
        const double theta_e = 20.0;
        const double b_gauss = 30.0;
        const double sine = 0.7;
        const double frequencies[] = {4.3e10, 8.6e10, 2.3e11};
        const double sines[] = {0.2, 0.5, 0.9};
        const double kappas[] = {3.5, 4.0, 5.0, 7.0};
        for (double nu : frequencies) {
            check_rel(
                kappa_synchrotron_emissivity(nu, n_e, theta_e, b_gauss, sine, inf),
                thermal_synchrotron_emissivity(nu, n_e, theta_e, b_gauss, sine),
                0.0,
                "infinite kappa emissivity matches the thermal Maxwell-Juettner fit"
            );
            check_rel(
                kappa_synchrotron_absorptivity(nu, n_e, theta_e, b_gauss, sine, inf),
                thermal_synchrotron_absorptivity(nu, n_e, theta_e, b_gauss, sine),
                0.0,
                "infinite kappa absorptivity matches the thermal Kirchhoff value"
            );
        }
        for (double kappa : kappas) {
            for (double nu : frequencies) {
                for (double pitch : sines) {
                    const double j_nu = kappa_synchrotron_emissivity(
                        nu, n_e, theta_e, b_gauss, pitch, kappa
                    );
                    const double alpha = kappa_synchrotron_absorptivity(
                        nu, n_e, theta_e, b_gauss, pitch, kappa
                    );
                    check(j_nu > 0.0, "kappa emissivity is positive");
                    check(alpha > 0.0, "kappa absorptivity is positive");
                    const double kirchhoff = j_nu / planck_nu(nu, electron_temperature_k(theta_e));
                    check(
                        std::fabs(alpha - kirchhoff) > 1.0e-6 * std::max(alpha, kirchhoff),
                        "kappa absorptivity is independent of j_nu / B_nu"
                    );
                }
            }
        }
        bool rejected = false;
        try {
            kappa_synchrotron_emissivity(2.3e11, n_e, theta_e, b_gauss, sine, 3.0);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "kappa = 3 is rejected");
        rejected = false;
        try {
            kappa_synchrotron_absorptivity(2.3e11, n_e, theta_e, b_gauss, sine, 2.5);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "kappa <= 3 is rejected");
        const double kappa_small_width = 20.0;
        const double width_small = 0.0445;
        const double alpha_small = kappa_synchrotron_absorptivity(
            2.3e11, n_e, theta_e, b_gauss, sine, kappa_small_width, width_small
        );
        check(alpha_small > 0.0, "kappa=20 width=0.0445 absorptivity is positive");
        check(
            std::isfinite(alpha_small),
            "kappa=20 width=0.0445 absorptivity is finite"
        );
        // High-precision Pfaff evaluation of the symphony hypergeometric factor
        // is 2.9977507672251627e-6; the unstabilized alternating series is O(10).
        check_rel(
            alpha_small,
            6.627829027867119e-38,
            1.0e-10,
            "kappa=20 width=0.0445 absorptivity matches the stable hypergeometric value"
        );
        const double kappa_wide = 100.0;
        const double width_wide = 20.0;
        const double alpha_wide = kappa_synchrotron_absorptivity(
            2.3e11, n_e, theta_e, b_gauss, sine, kappa_wide, width_wide
        );
        check(alpha_wide > 0.0, "kappa=100 width=20 absorptivity is positive");
        check(
            std::isfinite(alpha_wide),
            "kappa=100 width=20 absorptivity is finite"
        );
        // High-precision evaluation keeps log 2F1 (~ -759.22) through the
        // compensating power (w kappa)^{kappa - 10/3}; exponentiating first
        // underflows to 0.
        check_rel(
            alpha_wide,
            4.194073129919411e-14,
            1.0e-10,
            "kappa=100 width=20 absorptivity matches the log-space hypergeometric value"
        );
        // 100-digit independent evaluation of the original fitting formulae.
        // Check the ratios to keep relative comparisons strict below 1e-30.
        const double j_refs[] = {1.814851781245665e-65, 3.149118718203671e-69, 4.821383276008397e-75};
        const double a_refs[] = {7.709428198668819e-13, 2.401905737849711e-13, 4.534396385678486e-14};
        for (int i = 0; i < 3; ++i) {
            const double j = kappa_synchrotron_emissivity(
                frequencies[i], n_e, theta_e, b_gauss, sine, 150.0, 20.0
            );
            const double alpha = kappa_synchrotron_absorptivity(
                frequencies[i], n_e, theta_e, b_gauss, sine, 150.0, 20.0
            );
            check_rel(j / j_refs[i], 1.0, 1.0e-10, "log-bridged kappa=150 emissivity");
            check_rel(alpha / a_refs[i], 1.0, 1.0e-10, "log-bridged kappa=150 absorptivity");
        }
        check_rel(
            kappa_synchrotron_emissivity(2.3e11, n_e, theta_e, b_gauss, sine, 200.0, 20.0)
                / 1.181087148668738e-114,
            1.0, 1.0e-10, "log-Gamma kappa=200 emissivity"
        );
        check_rel(
            kappa_synchrotron_absorptivity(2.3e11, n_e, theta_e, b_gauss, sine, 200.0, 20.0)
                / 4.679499298301270e-14,
            1.0, 1.0e-10, "log-bridged kappa=200 absorptivity"
        );
        // The same independently evaluated cases exercise the stable
        // incomplete-beta branch and avoid loss of 1-x when x rounds to 1.
        struct EdgeCase {
            double kappa;
            double width;
            double alpha;
        };
        const EdgeCase edge_cases[] = {
            {500.0, 0.02, 1.314695193793486e-76},
            {1000.0, 0.01, 9.389075616004727e-97},
            {10000.0, 0.1, 3.852192104331334e-14},
            {20.0, 1.0e16, 1.362828148171339e-38},
            {3.5, 1.0e160, 5.169065679424731e-279},
        };
        for (const auto& edge : edge_cases) {
            check_rel(
                kappa_synchrotron_absorptivity(2.3e11, n_e, theta_e, b_gauss, sine, edge.kappa, edge.width)
                    / edge.alpha,
                1.0, 1.0e-10, "incomplete-beta kappa absorptivity"
            );
        }
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " transfer checks failed\n";
        return 1;
    }
    std::cout << "transfer tests passed\n";
    return 0;
}
