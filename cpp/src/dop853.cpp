#include "simularity/dop853.hpp"

namespace simularity {

// Keep a non-template translation unit so the static library always
// contains the default NullObserver instantiation.
template Dop853Result integrate_dop853<NullObserver>(
    const OdeRhs&,
    double,
    const std::vector<double>&,
    const Dop853Options&,
    const std::vector<EventSpec>&,
    NullObserver&
);

}  // namespace simularity
