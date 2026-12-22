#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace simularity {

enum class RayClass { Captured, Escaped, Critical, Unresolved };

inline const char* ray_class_name(RayClass kind) {
    switch (kind) {
        case RayClass::Captured:
            return "captured";
        case RayClass::Escaped:
            return "escaped";
        case RayClass::Critical:
            return "critical";
        case RayClass::Unresolved:
            return "unresolved";
    }
    return "unresolved";
}

struct Classification {
    RayClass kind = RayClass::Unresolved;
    std::optional<double> turn;
};

double radial_offset(double M, double a, double E, double L);
double radial_value(double M, double a, double E, double L, double Q, double r, double charge = 0.0);
std::vector<double> exterior_roots(
    double M, double a, double E, double L, double Q, std::optional<double> r_plus, double charge = 0.0
);
Classification classify_radial(
    double M,
    double a,
    double r_o,
    double p_r,
    double E,
    double L,
    double Q,
    double charge = 0.0
);

}  // namespace simularity
