#pragma once
#include "simularity/polarization_transport.hpp"
#include "simularity/disc.hpp"
#include <optional>

namespace simularity {

struct PolarizedDiscOptions {
    double mass_msun=10.;
    double mdot_edd_rest=0.1; // Mdot / (L_Edd / c^2), not efficiency-corrected
    double nu_obs_hz=2.417989e17;
    double color_factor=1.8;
    double r_stop=0.;
    double r_escape=0.;
    double lam_max=1e5;
    double max_step=50.;
    double rtol=1e-11;
    double atol=1e-13;
};

// Relativistic zero-torque Page-Thorne flux in units Mdot*c^2/r_g^2,
// for dimensionless radius r and spin a_star.
double page_thorne_flux_factor(double r,double a_star);

struct PolarizedDiscRay {
    Vec4 stokes_nu_cgs{};
    std::string stop;
    std::optional<double> r_hit;
};

PolarizedDiscRay polarized_thin_disc_ray(const CartesianObserver& camera,
    const Vec3& look,const ThinDisc& disc,const PolarizedDiscOptions& options);

}  // namespace simularity
