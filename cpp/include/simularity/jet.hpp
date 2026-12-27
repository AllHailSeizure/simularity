#pragma once

#include "simularity/fluid.hpp"
#include "simularity/geometry.hpp"
#include "simularity/synchrotron.hpp"

namespace simularity {

// Native equivalent of the approximate, floor-free parabolic jet reference.
// Length parameters are expressed in units of GM/c^2; fields are in cgs.
struct ParabolicJetPlasma {
    explicit ParabolicJetPlasma(Geometry geometry_) : geometry(geometry_) {}

    Geometry geometry;
    double r_max = 300.0;
    double z_min = 6.0;
    double r_ref = 10.0;
    double n_e0 = 1.0e3;
    double n_index = 1.5;
    double theta_e0 = 20.0;
    double theta_index = 0.5;
    double b0 = 30.0;
    double field_rotation_fraction = 0.5;
    double parallel_beta = 0.4;
    double sheath_inner_flux = 0.45;

    void validate() const;
    double psi_edge() const;
    double omega_f_m() const;
    double flux_label(double cylindrical_r_m, double z_m) const;
    double electron_density(double x, double y, double z) const;
    FluidState fluid_state(double x, double y, double z) const;
};

class ParabolicJetMedium : public TransferMedium {
public:
    ParabolicJetMedium(ParabolicJetPlasma plasma, double kappa);
    FluidState fluid_state(double x, double y, double z) const override;
    TransferCoefficients coefficients(const FluidState& fluid, const Vec4& k_cov, double nu_hz) const override;
    std::optional<double> r_max() const override { return plasma_.r_max; }
    const Geometry& geometry() const { return plasma_.geometry; }
private:
    ParabolicJetPlasma plasma_;
    KappaSynchrotronEmission emission_;
};

}  // namespace simularity
