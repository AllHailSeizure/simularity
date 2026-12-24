#pragma once

#include "simularity/camera.hpp"
#include "simularity/fluid.hpp"
#include "simularity/hamiltonian.hpp"
#include "simularity/transfer_units.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace simularity {

struct RayTransferResult {
    double intensity_invariant = 0.0;
    double optical_depth = 0.0;
    double intensity_nu = 0.0;
    std::string stop = "affine_limit";
    int n_steps = 0;
    double r_min = 0.0;
};

struct TransferOptions {
    double r_g_cm = kGoldMassCm;
    double nu_obs_hz = kGoldNuObsHz;
    double r_obs = 1000.0;
    double r_stop = 0.0;
    std::optional<double> r_escape;
    double tau_cut = kDefaultTauCut;
    double rtol = kDefaultTransferRtol;
    double atol = kDefaultTransferAtol;
    double lam_max = 2.0e4;
    int n_sub = 1;
    std::optional<double> r_emit;
};

std::pair<double, double> accumulate_invariant_step(
    double intensity, double tau, double j_inv, double alpha_inv, double dlam_phys
);

std::pair<double, double> integrate_constant_slab(
    double j_nu,
    double alpha_nu,
    double nu_hz,
    double path_cm,
    double tau_cut = kDefaultTauCut,
    int n_steps = 64
);

RayTransferResult integrate_ray(
    const Geometry& geometry,
    const HamiltonianState& state0,
    const Vec4& observer_u,
    const TransferMedium& medium,
    const TransferOptions& options
);

HamiltonianState launch_state(const CartesianObserver& observer, const Vec3& direction);

struct TransferBatchResult {
    std::vector<double> intensity_nu;
    std::vector<double> optical_depth;
    std::vector<std::string> stop;
};

TransferBatchResult integrate_camera_batch(
    const CartesianObserver& observer,
    const std::vector<std::pair<double, double>>& pixels,
    const TransferMedium& medium,
    const TransferOptions& options,
    int workers = 1
);

}  // namespace simularity
