#pragma once
#include "simularity/polarized_transfer.hpp"
#include "simularity/polarization_transport.hpp"
#include "simularity/fluid.hpp"

namespace simularity {

// Published thermal coefficient fit (Marszewski et al. 2021 Eq 30-37),
// with Stokes I set by the existing strict scalar evaluator and Q,V using
// the published fractional emissivity. The fit is provisional until the
// independent numerical domain validation is complete. Q>0 corresponds
// to electric field parallel to the projected magnetic field (e1).
// cos_pitch is signed for the future photon momentum. X=4.5*(nu/nu_c)/
// (sin(pitch)*theta_e^2) < 20 is excluded because of independently detected
// conversion-sign discrepancy; the remaining domain is still provisional.
PolarizedCoefficients polarized_thermal_fit(double nu_hz,double n_e,
    double theta_e,double b_gauss,double cos_pitch);

// Construct coefficient vector in the parallel-transported screen,
// fixing the gauge to the plasma rest frame and applying one basis rotation.
PolarizedCoefficients polarized_thermal_fit_in_screen(const Geometry& geometry,
    const PolarizedRayState& state,const FluidState& fluid,double nu_hz);

}  // namespace simularity
