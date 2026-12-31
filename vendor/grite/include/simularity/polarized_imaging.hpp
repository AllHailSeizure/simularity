#pragma once
#include "simularity/polarized_transfer.hpp"
#include "simularity/polarization_transport.hpp"
#include "simularity/fluid.hpp"
#include <functional>
#include <optional>

namespace simularity {

struct PolarizedSample {
    double nu_em_hz;
    PolarizedCoefficients coefficients; // comoving cgs, in transported screen
};
using PolarizedSampler=std::function<PolarizedSample(const PolarizedRayState&,double)>;

struct PolarizedImageOptions {
    double r_g_cm=1.;
    double nu_obs_hz=2.3e11;
    double r_stop=0.;
    double r_escape=0.;
    std::optional<double> r_emit;
    std::optional<double> r_emit_inner;
    double lam_max=1000.;
    double max_step=0.25;
    double rtol=1e-10;
    double atol=1e-12;
    int n_sub=1;
};
struct PolarizedRayResult {
    Vec4 stokes_nu_cgs{};
    double optical_depth_I=0.;
    std::string stop;
    int transfer_steps=0;
};

// Trace observer-to-source with future photon momentum, then apply
// noncommuting source/attenuation steps in reverse order, source-to-observer.
// No scalar optical-depth cutoff: a less absorbed polarization mode could
// still transmit. No partial output on unresolved rays.
PolarizedRayResult integrate_polarized_ray(const Geometry& geometry,
    const PolarizedRayState& start,const PolarizedSampler& sampler,
    const PolarizedImageOptions& options);
std::vector<PolarizedRayResult> integrate_polarized_camera_batch(const CartesianObserver& camera,
    const std::vector<std::pair<double,double>>& pixels,const PolarizedSampler& sampler,
    const PolarizedImageOptions& options,int workers=1);

// Provisional thermal fit wrapper for RIAF/GRMHD only. Reject geometry
// mismatch or nonthermal media instead of silently selecting thermal physics.
PolarizedSampler thermal_polarized_sampler(const Geometry& geometry,const TransferMedium& medium);

}  // namespace simularity
