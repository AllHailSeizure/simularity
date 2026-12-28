#include "simularity/geometry.hpp"
#include "simularity/grmhd.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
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

simularity::GrmhdGrid make_constant_grid(int n, double rho, double uu) {
    simularity::GrmhdGrid grid;
    grid.n1 = n;
    grid.n2 = n;
    grid.n3 = n;
    grid.nprim = 8;
    grid.startx = {std::log(1.5), 0.0, 0.0};
    const double stopx1 = std::log(20.0);
    grid.dx = {(stopx1 - grid.startx[0]) / n, 1.0 / n, (2.0 * 3.14159265358979323846) / n};
    grid.r_in = 1.5;
    grid.r_out = 20.0;
    grid.gamma = 4.0 / 3.0;
    std::vector<double> values(static_cast<size_t>(n * n * n * 8), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                double* prim = values.data()
                    + static_cast<size_t>(((i * n + j) * n + k) * 8);
                prim[0] = rho;
                prim[1] = uu;
                prim[2] = 0.01;
                prim[4] = 0.02;
                prim[5] = 0.05;
                prim[7] = 0.01;
            }
        }
    }
    grid.bind_owned(std::move(values));
    return grid;
}

}  // namespace

int main() {
    using namespace simularity;

    GrmhdCoordinateMap mks(kCoordMks, 0.94, 0.3, 0.0, std::log(1.5));
    GrmhdCoordinateMap fmks(kCoordFmks, 0.94, 0.3, 0.0, std::log(1.5), 0.82, 14.0, 0.5, 1.0);

    const double samples[][3] = {
        {0.4, 0.15, 0.2},
        {1.1, 0.5, 1.7},
        {2.0, 0.85, 5.9},
        {0.7, 0.02, 0.0},
        {1.4, 0.98, 3.1},
    };
    for (const auto& coords : {mks, fmks}) {
        for (const auto& sample : samples) {
            const Vec3 ks = grmhd_native_to_ks(coords, sample[0], sample[1], sample[2]);
            const Vec3 back = grmhd_ks_to_native(coords, ks[0], ks[1], ks[2]);
            check_near(back[0], sample[0], 1.0e-12, "X1 round trip");
            check_near(back[1], sample[1], 1.0e-12, "X2 round trip");
            check_near(back[2], sample[2], 1.0e-12, "X3 round trip");
        }
    }

    GrmhdGrid grid = make_constant_grid(8, 1.0, 0.1);
    const double x1 = grid.startx[0] + 0.5 * grid.dx[0];
    const double x2 = grid.startx[1] + 0.5 * grid.dx[1];
    const double x3 = grid.startx[2] + 0.5 * grid.dx[2];
    const auto centre = grmhd_interpolate_primitives(grid, x1, x2, x3);
    check_near(centre[0], 1.0, 1.0e-14, "cell-centre density");
    check_near(centre[5], 0.05, 1.0e-14, "cell-centre B1");

    const auto wrapped = grmhd_interpolate_primitives(grid, x1, x2, x3 + 2.0 * 3.14159265358979323846);
    check_near(wrapped[0], centre[0], 1.0e-14, "periodic phi interpolation");

    Geometry geometry(1.0, 0.94, 0.0);
    GrmhdPlasma plasma(mks, grid, geometry, 6.2e9, 1.0e24, 3.0, 3.0, 10.0);
    const FluidState fluid = plasma.fluid_state(5.0, 0.2, 0.1);
    check(fluid.n_e > 0.0, "interpolated fluid has positive density");
    check(fluid.theta_e > 0.0, "interpolated fluid has positive temperature");

    GrmhdPlasma cut(mks, make_constant_grid(8, 0.01, 0.1), geometry, 6.2e9, 1.0e24, 3.0, 3.0, 1.0e-6);
    const FluidState masked = cut.fluid_state(5.0, 0.2, 0.1);
    check(masked.n_e == 0.0, "sigma_cut masks magnetized fluid");

    GrmhdMedium medium(plasma);
    const Vec4 k_cov{-1.0, -0.1, 0.2, 0.3};
    const TransferCoefficients coeffs = medium.coefficients(fluid, k_cov, 2.30e11);
    check(coeffs.j_nu >= 0.0, "thermal emissivity is non-negative");
    check(coeffs.alpha_nu >= 0.0, "thermal absorptivity is non-negative");

    const double sine = grmhd_pitch_angle_sine(
        geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, fluid.b_up
    );
    check(sine >= 0.0 && sine <= 1.0, "pitch-angle sine stays in [0, 1]");
    const Vec4 zero_b{0.0, 0.0, 0.0, 0.0};
    check(
        grmhd_pitch_angle_sine(geometry, fluid.x, fluid.y, fluid.z, k_cov, fluid.u_up, zero_b) == 0.0,
        "vanishing field returns zero pitch sine"
    );

    GrmhdGrid original = make_constant_grid(8, 1.0, 0.1);
    GrmhdGrid copied = original;
    original.owned[0] = 99.0;
    original.bind_owned(std::vector<double>(original.owned.size(), 0.0));
    const auto copied_centre = grmhd_interpolate_primitives(copied, x1, x2, x3);
    check_near(copied_centre[0], 1.0, 1.0e-14, "copied owning grid keeps independent storage");

    GrmhdPlasma copied_plasma(mks, copied, geometry, 6.2e9, 1.0e24, 3.0, 3.0, 10.0);
    {
        GrmhdGrid temporary = make_constant_grid(8, 1.0, 0.1);
        copied_plasma = GrmhdPlasma(mks, temporary, geometry, 6.2e9, 1.0e24, 3.0, 3.0, 10.0);
        temporary.owned[0] = 0.0;
    }
    const FluidState copied_fluid = copied_plasma.fluid_state(5.0, 0.2, 0.1);
    check(copied_fluid.n_e > 0.0, "copied plasma survives destruction of the original grid");

    GrmhdGrid moved_source = make_constant_grid(8, 1.0, 0.1);
    GrmhdGrid moved = std::move(moved_source);
    const auto moved_centre = grmhd_interpolate_primitives(moved, x1, x2, x3);
    check_near(moved_centre[0], 1.0, 1.0e-14, "moved owning grid rebinds primitive storage");

    bool rejected_r_high = false;
    try {
        GrmhdPlasma invalid(mks, make_constant_grid(8, 1.0, 0.1), geometry, 6.2e9, 1.0e24, 0.0, 1.0, 10.0);
        (void)invalid;
    } catch (const std::invalid_argument&) {
        rejected_r_high = true;
    }
    check(rejected_r_high, "r_high=0 is rejected at plasma construction");

    bool rejected_r_low = false;
    try {
        GrmhdPlasma invalid(mks, make_constant_grid(8, 1.0, 0.1), geometry, 6.2e9, 1.0e24, 3.0, 0.0, 10.0);
        (void)invalid;
    } catch (const std::invalid_argument&) {
        rejected_r_low = true;
    }
    check(rejected_r_low, "r_low=0 is rejected at plasma construction");

    if (g_failures != 0) {
        std::cerr << g_failures << " GRMHD checks failed\n";
        return 1;
    }
    return 0;
}
