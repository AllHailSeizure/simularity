#include "simularity/gold2020.hpp"
#include "simularity/geometry.hpp"
#include "simularity/constants.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace simularity;
    for (const double spin : {0.0, 0.9}) {
        for (const double ell0 : {0.0, 1.0}) {
            const Vec4 reference = gold_four_velocity_ks(Geometry(1.0, spin), 6.0, 0.0, 1.0, ell0);
            for (const double mass : {1.0, 2.0, 0.5, 0.1}) {
                const Geometry g(mass, spin * mass);
                const double x = 6.0 * mass, y = 0.0, z = mass;
                const Vec4 u = gold_four_velocity_ks(g, x, y, z, ell0);
                const Vec4 p = matvec(metric(g, x, y, z), u);
                const auto bl = bl_colatitude(g, x, y, z);
                const double R = bl.r * std::sin(bl.theta) / mass;
                const double expected = ell0 * std::pow(R, 1.5) / (1.0 + R);
                const double ell_over_mass = -axial_angular_momentum(p, x, y) / p[0] / mass;
                if (!(std::abs(ell_over_mass - expected) <= 1e-12) || !(std::abs(dot4(u, p) + 1.0) <= 1e-12)) {
                    std::cerr << "Gold velocity invariant failed at M=" << mass << ", spin=" << spin
                              << ", ell/M=" << ell_over_mass << " expected=" << expected << "\n";
                    return 1;
                }
                for (int i = 0; i < 4; ++i) {
                    if (!(std::abs(u[i] - reference[i]) <= 1e-12)) {
                        std::cerr << "Gold Cartesian velocity changes under mass rescaling\n";
                        return 1;
                    }
                }
            }
        }
    }
    try {
        gold_four_velocity_ks(Geometry(0.0), 6.0, 0.0, 0.0, 1.0);
        std::cerr << "Gold profile is undefined at zero geometric mass\n";
        return 1;
    } catch (const std::invalid_argument&) {
        // The mass-normalized profile requires positive M.
    }
    return 0;
}
