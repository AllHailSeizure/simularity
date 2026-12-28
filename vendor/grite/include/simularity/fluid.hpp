#pragma once

#include "simularity/linalg.hpp"

#include <optional>

namespace simularity {

// Local plasma sample in Cartesian Kerr–Schild coordinates. The unpolarized
// integrator never inspects a plasma model; it only asks a TransferMedium for
// this state and for comoving (j_ν, α_ν). A later polarized solver can reuse
// the same four-velocity, density, temperature and magnetic four-vector.
struct FluidState {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    Vec4 u_up{1.0, 0.0, 0.0, 0.0};
    double n_e = 0.0;
    double theta_e = 0.0;
    Vec4 b_up{0.0, 0.0, 0.0, 0.0};
};

struct TransferCoefficients {
    double j_nu = 0.0;
    double alpha_nu = 0.0;
};

class TransferMedium {
public:
    virtual ~TransferMedium() = default;
    virtual FluidState fluid_state(double x, double y, double z) const = 0;
    virtual TransferCoefficients coefficients(
        const FluidState& fluid, const Vec4& k_cov, double nu_hz
    ) const = 0;
    virtual std::optional<double> r_max() const { return std::nullopt; }
};

}  // namespace simularity
