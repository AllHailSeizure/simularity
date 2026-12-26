#pragma once

#include "simularity/fluid.hpp"
#include "simularity/geometry.hpp"
#include "simularity/synchrotron.hpp"

#include <optional>
#include <string>

namespace simularity {

inline constexpr const char* kBFieldToroidal = "toroidal";
inline constexpr const char* kBFieldHelical = "helical";
inline constexpr const char* kBFieldVertical = "vertical";
inline constexpr const char* kBNormDirect = "direct";
inline constexpr const char* kBNormBeta = "beta";
inline constexpr double kRiafHorizonGapM = 1.0e-4;

double keplerian_angular_velocity(double M, double a, double r);
Vec4 riaf_four_velocity_ks(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    double kappa_k,
    double kappa_ff
);
Vec4 magnetic_four_vector_ks(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& u_up,
    double b_gauss,
    const std::string& geometry_name,
    double helical_pitch = 0.5
);

struct RiafPlasma {
    Geometry geometry;
    double n_e0 = 1.0e5;
    double n_index = 1.5;
    double theta_e0 = 20.0;
    double theta_index = 0.84;
    double scale_height = 0.5;
    double r_ref = 1.0;
    double r_max = 40.0;
    double kappa_k = 0.7;
    double kappa_ff = 0.3;
    std::string b_geometry = kBFieldToroidal;
    std::string b_norm = kBNormDirect;
    double b0 = 30.0;
    double b_index = 1.0;
    double plasma_beta = 1.0;
    double ion_temperature_ratio = 3.0;
    double helical_pitch = 0.5;
    double horizon_gap = kRiafHorizonGapM;

    RiafPlasma(Geometry geometry);
    void validate() const;

    double r_stop() const;
    double r_isco() const;
    bool in_domain(double r) const;
    double electron_density(double r, double theta) const;
    double theta_e(double r, double theta) const;
    double magnetic_strength(double r, double theta, double n_e) const;
    FluidState fluid_state(double x, double y, double z) const;
};

class RiafMedium : public TransferMedium {
public:
    explicit RiafMedium(RiafPlasma plasma);
    RiafMedium(RiafPlasma plasma, KappaSynchrotronEmission kappa_emission);

    FluidState fluid_state(double x, double y, double z) const override;
    TransferCoefficients coefficients(
        const FluidState& fluid, const Vec4& k_cov, double nu_hz
    ) const override;
    std::optional<double> r_max() const override { return plasma.r_max; }

    RiafPlasma plasma;
    ThermalSynchrotronEmission emission;
    std::optional<KappaSynchrotronEmission> kappa_emission;
};

}  // namespace simularity
