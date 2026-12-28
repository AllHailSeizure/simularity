#pragma once

#include "simularity/fluid.hpp"
#include "simularity/geometry.hpp"
#include "simularity/synchrotron.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace simularity {

inline constexpr const char* kCoordMks = "mks";
inline constexpr const char* kCoordFmks = "fmks";
inline constexpr double kDefaultSigmaCut = 1.0;
inline constexpr double kDefaultRHigh = 10.0;
inline constexpr double kDefaultRLow = 1.0;
inline constexpr double kGammaElectron = 4.0 / 3.0;
inline constexpr double kGammaProton = 5.0 / 3.0;
inline constexpr int kGrmhdPrimitiveCount = 8;

struct GrmhdCoordinateMap {
    std::string system = kCoordMks;
    double a = 0.0;
    double hslope = 0.3;
    double r0 = 0.0;
    double startx1 = 0.0;
    double poly_xt = 0.82;
    double poly_alpha = 14.0;
    double mks_smooth = 0.5;
    double mass = 1.0;

    GrmhdCoordinateMap() = default;
    GrmhdCoordinateMap(
        std::string system,
        double a,
        double hslope,
        double r0 = 0.0,
        double startx1 = 0.0,
        double poly_xt = 0.82,
        double poly_alpha = 14.0,
        double mks_smooth = 0.5,
        double mass = 1.0
    );

    void validate() const;
    double poly_norm() const;
};

struct GrmhdGrid {
    int n1 = 0;
    int n2 = 0;
    int n3 = 0;
    int nprim = kGrmhdPrimitiveCount;
    std::array<double, 3> startx{0.0, 0.0, 0.0};
    std::array<double, 3> dx{1.0, 1.0, 1.0};
    double r_in = 0.0;
    double r_out = 0.0;
    double gamma = 4.0 / 3.0;
    std::vector<double> owned;
    const double* data = nullptr;

    GrmhdGrid() = default;
    GrmhdGrid(const GrmhdGrid& other);
    GrmhdGrid(GrmhdGrid&& other) noexcept;
    GrmhdGrid& operator=(const GrmhdGrid& other);
    GrmhdGrid& operator=(GrmhdGrid&& other) noexcept;

    void bind_owned(std::vector<double> values);
    void bind_view(const double* ptr, int n1_, int n2_, int n3_, int nprim_);
    const double* primitive(int i, int j, int k) const;
    std::array<double, 3> stopx() const;
    bool contains_native(double x1, double x2, double x3) const;

private:
    void rebind_owned_data();
};

struct GrmhdCodeUnits {
    double mass_msun = 0.0;
    double mass_g = 0.0;
    double m_unit_g = 0.0;
    double r_g_cm = 0.0;
    double rho_unit = 0.0;
    double u_unit = 0.0;
    double b_unit = 0.0;

    GrmhdCodeUnits() = default;
    GrmhdCodeUnits(double mass_msun, double m_unit_g);
    double electron_density(double rho_code) const;
};

Vec3 grmhd_native_to_ks(const GrmhdCoordinateMap& coords, double x1, double x2, double x3);
Vec3 grmhd_ks_to_native(const GrmhdCoordinateMap& coords, double r, double theta, double phi);
Vec3 grmhd_cartesian_to_ks_spherical(double a, double x, double y, double z);
Vec3 grmhd_ks_spherical_to_cartesian(double a, double r, double theta, double phi);
Vec3 grmhd_cartesian_to_native(
    const GrmhdCoordinateMap& coords, const Geometry& geometry, double x, double y, double z
);
Vec3 grmhd_native_to_cartesian(
    const GrmhdCoordinateMap& coords, const Geometry& geometry, double x1, double x2, double x3
);
double grmhd_native_theta(const GrmhdCoordinateMap& coords, double x1, double x2);
double grmhd_native_dtheta_dx2(const GrmhdCoordinateMap& coords, double x1, double x2);
double grmhd_native_dtheta_dx1(const GrmhdCoordinateMap& coords, double x1, double x2);
Mat4 grmhd_jacobian_native_to_ks(const GrmhdCoordinateMap& coords, double x1, double x2, double x3);
Mat4 grmhd_jacobian_ks_spherical_to_cartesian(double a, double r, double theta, double phi);
Mat4 grmhd_jacobian_native_to_cartesian(
    const GrmhdCoordinateMap& coords, double x1, double x2, double x3
);

std::vector<double> grmhd_interpolate_primitives(
    const GrmhdGrid& grid, double x1, double x2, double x3
);

Mat4 grmhd_spherical_ks_metric(double mass, double a, double r, double theta);
void grmhd_native_metric(
    const GrmhdCoordinateMap& coords, double x1, double x2, double x3, Mat4& gcov, Mat4& gcon
);
Vec4 grmhd_reconstruct_four_velocity(const Mat4& gcov, const Mat4& gcon, const double* u_prim);
Vec4 grmhd_reconstruct_magnetic_field(const Mat4& gcov, const Vec4& u_up, const double* b_prim);
void grmhd_native_four_vectors(
    const GrmhdCoordinateMap& coords,
    double x1,
    double x2,
    double x3,
    const double* primitives,
    Vec4& u_up,
    Vec4& b_up,
    double& b2
);
void grmhd_cartesian_four_vectors(
    const GrmhdCoordinateMap& coords,
    const Geometry& geometry,
    double x1,
    double x2,
    double x3,
    const double* primitives,
    Vec4& u_up,
    Vec4& b_up,
    double& b2
);

double grmhd_plasma_beta(double uu, double b2, double gamma);
double grmhd_temperature_ratio(double beta, double r_high, double r_low);
double grmhd_electron_theta(
    double uu, double rho, double ratio, double gamma_proton, double gamma_electron = kGammaElectron
);
double grmhd_magnetization(double rho, double b2);

double grmhd_magnetic_norm_squared(
    const Geometry& geometry, double x, double y, double z, const Vec4& b_up
);
double grmhd_fluid_frame_frequency_ratio(const Vec4& k_cov, const Vec4& u_up);
double grmhd_pitch_angle_cosine(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& k_cov,
    const Vec4& u_up,
    const Vec4& b_up
);
double grmhd_pitch_angle_sine(
    const Geometry& geometry,
    double x,
    double y,
    double z,
    const Vec4& k_cov,
    const Vec4& u_up,
    const Vec4& b_up
);

// Optional KHARMA v3 MAD sheath selection, matching the reference plasma.
struct GrmhdSheathCuts {
    double sigma_min;
    double sigma_max;
    double polar_axis_min_rad;
    double density_floor_factor;
    double energy_floor_factor;
};

class GrmhdPlasma {
public:
    GrmhdPlasma(
        GrmhdCoordinateMap coords,
        GrmhdGrid grid,
        Geometry geometry,
        double mass_msun,
        double m_unit_g,
        double r_high = kDefaultRHigh,
        double r_low = kDefaultRLow,
        double sigma_cut = kDefaultSigmaCut,
        double gamma_electron = kGammaElectron,
        std::optional<GrmhdSheathCuts> sheath = std::nullopt,
        double gamma_proton = kGammaProton
    );

    void validate() const;
    FluidState fluid_state(double x, double y, double z) const;
    bool interpolated_primitives(double x, double y, double z, std::vector<double>& out) const;

    GrmhdCoordinateMap coords;
    GrmhdGrid grid;
    Geometry geometry;
    GrmhdCodeUnits units;
    double r_high = kDefaultRHigh;
    double r_low = kDefaultRLow;
    double sigma_cut = kDefaultSigmaCut;
    double gamma_electron = kGammaElectron;
    std::optional<GrmhdSheathCuts> sheath;
    double gamma_proton = kGammaProton;
};

class GrmhdMedium : public TransferMedium {
public:
    explicit GrmhdMedium(GrmhdPlasma plasma,
                         std::optional<KappaSynchrotronEmission> kappa_emission = std::nullopt);

    FluidState fluid_state(double x, double y, double z) const override;
    TransferCoefficients coefficients(
        const FluidState& fluid, const Vec4& k_cov, double nu_hz
    ) const override;
    std::optional<double> r_max() const override { return plasma.grid.r_out; }

    GrmhdPlasma plasma;
    ThermalSynchrotronEmission emission;
    std::optional<KappaSynchrotronEmission> kappa_emission;
};

}  // namespace simularity
