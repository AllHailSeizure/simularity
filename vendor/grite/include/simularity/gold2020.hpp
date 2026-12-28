#pragma once

#include "simularity/fluid.hpp"
#include "simularity/geometry.hpp"
#include "simularity/transfer_units.hpp"

namespace simularity {

inline constexpr double kGoldSpinInclinationDeg = 60.0;
inline constexpr double kGoldCameraRadiusM = 1000.0;
inline constexpr double kGoldFarCameraRadiusM = 1.0e4;
inline constexpr double kGoldFovM = 30.0;
inline constexpr int kGoldProductionSize = 128;
inline constexpr double kGoldHorizonGapM = 1.0e-4;
inline constexpr double kGoldRMaxM = 80.0;
inline constexpr double kGoldQ = 0.5;
inline constexpr double kGoldBeta = 2.5;

struct GoldTestSpec {
    int index = 1;
    double absorption = 0.0;
    double spectral_index = -3.0;
    double scale_height = 0.0;
    double ell0 = 0.0;
    double spin = 0.9;

    double geometric_mass() const { return 1.0; }
    Geometry geometry() const { return Geometry(geometric_mass(), spin * geometric_mass(), 0.0); }
};

GoldTestSpec gold_test(int index);
double gold_density_ratio(double r, double theta, double scale_height, double geometric_mass = 1.0);
// Dimensionless Gold angular momentum ell/M at radius r/M.
double gold_angular_momentum(double r, double theta, double ell0);
Vec4 gold_four_velocity_ks(
    const Geometry& geometry, double x, double y, double z, double ell0
);

class GoldAnalyticMedium : public TransferMedium {
public:
    GoldAnalyticMedium(
        GoldTestSpec spec,
        double r_max = kGoldRMaxM,
        double cn0 = kGoldCn0,
        double nu_pivot_hz = kGoldNuPivotHz
    );

    FluidState fluid_state(double x, double y, double z) const override;
    TransferCoefficients coefficients(
        const FluidState& fluid, const Vec4& k_cov, double nu_hz
    ) const override;
    std::optional<double> r_max() const override { return r_max_; }

    GoldTestSpec spec;
    double r_max_ = kGoldRMaxM;
    double cn0 = kGoldCn0;
    double nu_pivot_hz = kGoldNuPivotHz;
};

GoldAnalyticMedium gold_medium(int index, double r_max = kGoldRMaxM);

}  // namespace simularity
