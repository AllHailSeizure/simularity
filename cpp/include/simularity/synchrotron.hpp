#pragma once

#include "simularity/fluid.hpp"
#include "simularity/geometry.hpp"

namespace simularity {

double cyclotron_frequency_hz(double b_gauss);
double electron_temperature_k(double theta_e);
double planck_nu(double nu_hz, double temperature_k);
double scaled_bessel_k2(double x);
double magnetic_field_gauss(
    const Geometry& geometry, double x, double y, double z, const Vec4& b_up
);
double pitch_angle_sine(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& k_cov,
    const Vec4& u_up,
    const Vec4& b_up
);
double thermal_synchrotron_emissivity(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
);
double thermal_synchrotron_absorptivity(
    double nu_hz, double n_e, double theta_e, double b_gauss, double sin_theta_b
);

class ThermalSynchrotronEmission {
public:
    explicit ThermalSynchrotronEmission(Geometry geometry);
    TransferCoefficients coefficients(
        const FluidState& fluid, const Vec4& k_cov, double nu_hz
    ) const;

    Geometry geometry;
};

}  // namespace simularity
