#pragma once
#include "simularity/camera.hpp"
#include "simularity/hamiltonian.hpp"
#include <array>

namespace simularity {

// Parallel transported screen axes e1,e2 in Cartesian Kerr-Schild
// coordinates. The photon momentum is future-directed even during
// observer-to-source integration (backward=true).
struct PolarizationScreen {
    Vec4 e1{};
    Vec4 e2{};
};
struct PolarizedRayState {
    HamiltonianState ray{};
    PolarizationScreen screen{};
    std::array<double,16> as_array() const;
    static PolarizedRayState from_array(const double* values);
};

// e1: projected observer azimuthal axis; e2 completes a right-handed
// basis with the future photon propagation direction. Near the projection
// pole e1 uses the projected observer polar axis instead.
PolarizedRayState launch_polarized_ray(const CartesianObserver& observer, const Vec3& look);
OdeRhs polarized_hamiltonian_rhs(const Geometry& geometry, bool backward);

// Maximum absolute Gram and photon-orthogonality residual (k normalized
// by max abs of its coordinate covector components).
double polarization_screen_error(const Geometry& geometry, const PolarizedRayState& state);

// The polarization gauge is fixed locally by e_i dot u = 0. Only the
// addition of a vector proportional to k is used, not a rotation.
PolarizationScreen polarization_in_fluid_frame(const Geometry& geometry,
    const PolarizedRayState& state, const Vec4& u);

// Finite affine interval. Caller supplies integration bounds and events;
// failure remains explicit and the screen is never silently reorthogonalized.
Dop853Result integrate_polarization_segment(const Geometry& geometry,
    const PolarizedRayState& initial, double affine_start,
    const Dop853Options& options, bool backward,
    const std::vector<EventSpec>& events = {});

}  // namespace simularity
