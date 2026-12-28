#pragma once

namespace simularity {

inline constexpr double kCCmS = 2.99792458e10;
inline constexpr double kGCgs = 6.6743e-8;
inline constexpr double kMSunG = 1.98847e33;
inline constexpr double kJyCgs = 1.0e-23;
inline constexpr double kEEsu = 4.80320425e-10;
inline constexpr double kMElectronG = 9.1093837015e-28;
inline constexpr double kMProtonG = 1.67262192369e-24;
inline constexpr double kBoltzmann = 1.380649e-16;
inline constexpr double kPlanck = 6.62607015e-27;
inline constexpr double kParsecCm = 3.0856775814913673e18;

inline constexpr double kNu230GhzHz = 2.30e11;
inline constexpr double kM87MassMsun = 6.5e9;
inline constexpr double kM87DistancePc = 16.8e6;
inline constexpr double kM87DistanceCm = kM87DistancePc * kParsecCm;
inline constexpr double kM87InclinationDeg = 163.0;

inline constexpr double kGoldMassCm = 6.0e11;
inline constexpr double kGoldDistanceCm = 2.4e22;
inline constexpr double kGoldNuObsHz = 2.30e11;
inline constexpr double kGoldNuPivotHz = 2.30e11;
inline constexpr double kGoldCn0 = 3.0e-18;

inline constexpr double kDefaultTauCut = 25.0;
inline constexpr double kDefaultTransferRtol = 1e-8;
inline constexpr double kDefaultTransferAtol = 1e-10;

double gravitational_radius_cm(double mass_g);
double gravitational_radius_cm_from_msun(double mass_msun);
double length_unit_cm(double r_g_cm, double geometric_mass);
double affine_step_cgs(
    double dlam_geom, double r_g_cm, double geometric_mass, double nu_unit_hz
);
double jansky_from_cgs(double flux_cgs);

}  // namespace simularity
