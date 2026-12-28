#pragma once

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace simularity {

inline constexpr double kEps = std::numeric_limits<double>::epsilon();
inline constexpr double kRtolFloor = 100.0 * kEps;

double rms_norm(const double* values, int n);
double effective_rtol(double rtol);

// Brent root finder matching SciPy's brentq defaults used by solve_ivp events.
double brentq(
    const std::function<double(double)>& f,
    double xa,
    double xb,
    double xtol = 4.0 * kEps,
    double rtol = 4.0 * kEps,
    int maxiter = 100
);

}  // namespace simularity
