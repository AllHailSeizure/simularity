#pragma once

#include "simularity/linalg.hpp"
#include <optional>

namespace simularity {

// Order I,Q,U,V. Coefficients in a single, fixed right-handed screen basis.
// dS/ds = j - K S, where s increases along future-directed photon propagation.
// rho = (rho_Q,rho_U,rho_V): in the absence of other terms d(Q,U,V)/ds
// = rho x (Q,U,V), so positive rho_V rotates +Q toward +U.
struct PolarizedCoefficients {
    Vec4 j{};
    Vec4 alpha{};
    Vec3 rho{};
};

enum class PolarizedDomain {
    passive_physical,
    formal_benchmark // Explicitly allow published nonphysical linear test equations.
};

struct ModalStokesStep {
    Vec3 axis{};
    bool pure_faraday{};
    Vec3 scaled_axis{}; // exact power-of-two scaling before cross products
    double scaled_norm{};
    bool half_modes{}; // true for well-separated attenuation modes
    double transmission_plus{}, transmission_minus{}; // avg/diff when !half_modes
    double source_plus{}, source_minus{}; // intensity and parallel source directly when !half_modes
    double perp_cos{}, perp_sin{}, perp_delta{}; // delta=decay*(1-cos phase) for pure Faraday
    Vec3 source_perp{};
};
struct StokesStep {
    // Keep the modal representation for stable action on very attenuated
    // incident eigenmodes; use apply_stokes_step, not a dense multiply.
    std::optional<ModalStokesStep> modal;
    Mat4 attenuation{};  // Maps incident Stokes vector from back to front of slab.
    Vec4 emission{};    // Emergent Stokes vector for zero incident radiation.
};

// Constant coefficients, comoving cgs or consistently scaled invariant units.
// path has units inverse to alpha and rho; j*path has Stokes units.
// Does not truncate at optical depth, even for strong Faraday rotation/conversion.
StokesStep polarized_step(const PolarizedCoefficients& coefficients,
                          double path,
                          PolarizedDomain domain = PolarizedDomain::passive_physical);
Vec4 apply_stokes_step(const StokesStep& step, const Vec4& incident);

// Physical orientation is basis-dependent; I >= sqrt(Q^2+U^2+V^2).
bool in_stokes_cone(const Vec4& stokes, double relative_tolerance = 1e-12);
Vec4 integrate_polarized_slab(const PolarizedCoefficients& coefficients,
                              double path, const Vec4& incident = {},
                              PolarizedDomain domain = PolarizedDomain::passive_physical);

// Change to a screen basis obtained by rotating the old axes through psi,
// following (e1',e2')=(cos psi e1 + sin psi e2, -sin psi e1 + cos psi e2).
Vec4 rotate_stokes_basis(const Vec4& stokes, double psi);
PolarizedCoefficients rotate_polarized_basis(const PolarizedCoefficients& coefficients,
                                            double psi);

}  // namespace simularity
