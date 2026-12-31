#include "simularity/polarized_transfer.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace simularity;
namespace {
void close(double x, double y, double tol, const char* name) {
    if (!std::isfinite(x) || std::abs(x-y) > tol) {
        std::cerr << name << ": got " << x << ", expected " << y << '\n';
        throw std::runtime_error("polarized slab mismatch");
    }
}
void close_vec(const Vec4& x, const Vec4& y, double tol, const char* name) {
    for (int i=0;i<4;++i) close(x[i],y[i],tol,name);
}
}

int main() {
    const PolarizedCoefficients empty{};
    close_vec(integrate_polarized_slab(empty,1e6,{1,0.1,0.2,-0.5}),{1,0.1,0.2,-0.5},0,"vacuum");
    const PolarizedCoefficients scalar{{2,0,0,0},{3,0,0,0},{0,0,0}};
    const double s=0.6;
    close_vec(integrate_polarized_slab(scalar,s),{2.0/3.0*(-std::expm1(-3*s)),0,0,0},2e-14,"scalar absorption");
    close_vec(integrate_polarized_slab(scalar,1e6),{2.0/3.0,0,0,0},2e-10,"thick slab");
    const PolarizedCoefficients rotation{{},{},{0,0,2}};
    close_vec(integrate_polarized_slab(rotation,0.5,{1,1,0,0}),{1,std::cos(1.),std::sin(1.),0},2e-14,"positive rho_V");
    const PolarizedCoefficients conversion{{},{},{2,0,0}};
    close_vec(integrate_polarized_slab(conversion,0.5,{1,0,1,0}),{1,0,std::cos(1.),std::sin(1.)},2e-14,"positive rho_Q");
    close_vec(integrate_polarized_slab(rotation,5e5,{1,1,0,0}),{1,std::cos(1e6),std::sin(1e6),0},5e-9,"large depth rho_V");
    close_vec(integrate_polarized_slab(rotation,5e6,{1,1,0,0}),{1,std::cos(1e7),std::sin(1e7),0},5e-12,"very large Faraday phase");
    close_vec(integrate_polarized_slab(conversion,0.5,{1e20,1,0,0}),{1e20,1,0,0},0,"weak Faraday-parallel incident");
    const PolarizedCoefficients conversion_source{{1e20,1,0,0},{},{1,0,0}};
    close_vec(integrate_polarized_slab(conversion_source,1.),{1e20,1,0,0},0,"weak Faraday-parallel source");
    const PolarizedCoefficients oblique_rotation{{},{},{3e-20,4e-20,0}};
    // Rodrigues: n cross P gives V=-4e20/5, phase=5e-20;
    // corrections to U are O(1e-19), far below its own binary64 ulp.
    close_vec(integrate_polarized_slab(oblique_rotation,1.,{2e20,1e20,1,0}),
              {2e20,1e20,1,-4},2e-14,"tiny oblique Faraday incident");
    const PolarizedCoefficients aligned{{},{},{1,6,0}};
    // Q/U is exactly parallel to the original rho in binary64. It
    // must not generate a spurious V from separately rounded unit axes.
    close_vec(integrate_polarized_slab(aligned,1.,{1e23,1e20,6e20,1}),
              {1e23,1e20,6e20,std::cos(std::sqrt(37.))},2e-14,"aligned oblique Faraday incident");
    const PolarizedCoefficients aligned_source{{1e23,1e20,6e20,1},{},{1,6,0}};
    close_vec(integrate_polarized_slab(aligned_source,1.),
              {1e23,1e20,6e20,std::sin(std::sqrt(37.))/std::sqrt(37.)},2e-14,"aligned oblique Faraday source");
    const PolarizedCoefficients oblique_source{{2e20,1e20,1,0},{},{3e-20,4e-20,0}};
    close_vec(integrate_polarized_slab(oblique_source,1.),{2e20,1e20,1,-2},2e-14,
              "tiny oblique Faraday source");
    const PolarizedCoefficients oblique_thick_source{{2e20,1e20,1,0},{10,0,0,0},{3e-20,4e-20,0}};
    const auto thick_source=integrate_polarized_slab(oblique_thick_source,1.);
    close(thick_source[2],-std::expm1(-10.)/10,2e-14,"tiny oblique thick-source U");
    close(thick_source[3],-4*(1-11*std::exp(-10.))/100,2e-14,"tiny oblique thick-source V");
    const PolarizedCoefficients thin_dichroism{{},{1e-20,1e-20,0,0},{}};
    close_vec(integrate_polarized_slab(thin_dichroism,1.,{1e20,0,0,0}),
              {1e20,0.5e20*std::expm1(-2e-20),0,0},2e-15,"thin dichroic incident");
    const PolarizedCoefficients thin_source{{1e20,0,0,0},{1e-20,1e-20,0,0},{}};
    // Exact Taylor limit Q=-j_I delta/2+O(delta^2), correction < 1e-20.
    close_vec(integrate_polarized_slab(thin_source,1.),{1e20,-.5,0,0},2e-15,"thin dichroic source");
    const PolarizedCoefficients high_tau_weak_dichroism{{1e20,0,0,0},{10,1e-20,0,0},{}};
    // Exact high-precision derivative of (1-exp(-tau))/tau at tau=10.
    close(integrate_polarized_slab(high_tau_weak_dichroism,1.)[1],
          (11*std::exp(-10.)-1)/100.,2e-16,"thick I weak dichroic source");
    const PolarizedCoefficients oblique_dichroism{{},{1e-19,3e-20,4e-20,0},{}};
    // First-order weak dichroism: U=1-alpha_U*I=-7; the discarded
    // higher terms are <1e-17 in this independently representable U.
    close_vec(integrate_polarized_slab(oblique_dichroism,1.,{2e20,1e20,1,0}),
              {2e20,1e20,-7,0},2e-14,"thin oblique dichroic incident");
    const PolarizedCoefficients oblique_dichroic_source{{2e20,1e20,1,0},{1e-19,3e-20,4e-20,0},{}};
    close_vec(integrate_polarized_slab(oblique_dichroic_source,1.),
              {2e20,1e20,-3,0},2e-14,"thin oblique dichroic source");
    const PolarizedCoefficients oblique_thick_dichroic_source{{2e20,1e20,1,0},{10,3e-20,4e-20,0},{}};
    close(integrate_polarized_slab(oblique_thick_dichroic_source,1.)[2],
              -std::expm1(-10.)/10-8*(1-11*std::exp(-10.))/100,2e-14,
              "weak oblique thick dichroic source");
    const PolarizedCoefficients dichroism{{},{1,1,0,0},{}};
    const double transmitted=1e20*std::exp(-40.);
    close_vec(integrate_polarized_slab(dichroism,20.,{1e20,1e20,0,0}),
              {transmitted,transmitted,0,0},1e-10,"strongly attenuated mode");
    for(double psi: {.2,-.2,.73,1.3}) {
        const auto boundary=integrate_polarized_slab(dichroism,1.,{1,0,0,0});
        const auto rotated_boundary=integrate_polarized_slab(rotate_polarized_basis(dichroism,psi),1.,{1,0,0,0});
        close_vec(rotated_boundary,rotate_stokes_basis(boundary,psi),2e-15,"passive boundary covariance");
    }
    // An active input is never made passive merely by rotating it.
    const PolarizedCoefficients genuine_active{{},{1.,std::nextafter(1.,2.),0,0},{}};
    bool active_rotated_rejected=false;
    try{integrate_polarized_slab(rotate_polarized_basis(genuine_active,.2),1.);}
    catch(const std::invalid_argument&){active_rotated_rejected=true;}
    if(!active_rotated_rejected)throw std::runtime_error("active input was masked by rotation");
    const PolarizedCoefficients thick_oblique{{},{25,7,24,0},{}};
    const double oblique_transmission=std::exp(-100.);
    const auto aligned_absorption=integrate_polarized_slab(thick_oblique,2.,{25,7,24,0});
    close_vec(aligned_absorption,{25*oblique_transmission,7*oblique_transmission,24*oblique_transmission,0},
              25*oblique_transmission*1e-13,"thick oblique absorbing eigenmode");
    const auto aligned_transparent=integrate_polarized_slab(thick_oblique,2.,{25,-7,-24,0});
    close_vec(aligned_transparent,{25,-7,-24,0},1e-13,"thick oblique transparent eigenmode");
    const PolarizedCoefficients thick_oblique_source{{25,7,24,0},{25,7,24,0},{}};
    close_vec(integrate_polarized_slab(thick_oblique_source,2.),
              {.5,.14,.48,0},1e-14,"thick oblique emitting eigenmode");
    const double aweak=std::nextafter(1.,2.);
    const PolarizedCoefficients weak{{},{aweak,1,0,0},{}};
    const double tw=std::exp(-(aweak-1.)*1e16);
    close_vec(integrate_polarized_slab(weak,1e16,{1.,-1.,0.,0.}),
              {tw,-tw,0,0},1e-14,"nearly transparent eigenmode");
    const PolarizedCoefficients oblique{{},{1.0000000000000002,0.3,0.9539392014169457,0},{}};
    // 100-digit Decimal reference computed from exact binary64 inputs.
    const double expected=0.0577074790145879;
    close_vec(integrate_polarized_slab(oblique,1e16,{1,0,0,0}),
              {expected,-0.3*expected,-0.9539392014169457*expected,0},1e-15,"oblique weak eigenvalue");
    // An absorption cone violation smaller than rounded hypot resolution
    // must not turn into an exponentially driven passive mode.
    const PolarizedCoefficients outside{{},{1.,0.3,0.9539392014169457,0},{}};
    // Depending on exact binary inputs this vector is on the passive side;
    // use the next higher representable component to force an active mode.
    auto active=outside;active.alpha[2]=std::nextafter(active.alpha[2],2.);
    bool active_rejected=false;
    try { integrate_polarized_slab(active,1e16,{1,0,0,0}); }
    catch(const std::invalid_argument&) { active_rejected=true; }
    if(!active_rejected)throw std::runtime_error("rounded norm masked active absorption");
    // Prather et al. 2023 Table 1 Eq. 1. The coefficients deliberately
    // violate passive absorption/emission cone constraints; formal mode
    // is explicitly reserved for these math benchmarks.
    const PolarizedCoefficients paper1{{2,1,0,0},{1,1.2,0,0},{}};
    bool rejected=false;
    try { integrate_polarized_slab(paper1,1); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) throw std::runtime_error("nonpassive benchmark must require explicit domain");
    for (double t : {1e-8,0.02,0.1,1.,10.}) {
        const double plus=3*(-std::expm1(-2.2*t))/2.2;
        const double minus=std::expm1(0.2*t)/0.2;
        close_vec(integrate_polarized_slab(paper1,t,{},PolarizedDomain::formal_benchmark),
                  {0.5*(plus+minus),0.5*(plus-minus),0,0},5e-12,"published EA solution");
    }
    const PolarizedCoefficients mixed{{2.,0.4,-0.2,0.1},{1.3,0.2,-0.2,0.4},{3,-4,1}};
    const Vec4 incoming{1.,-0.2,0.4,-0.1};
    const auto result=integrate_polarized_slab(mixed,1.2,incoming);
    auto two=integrate_polarized_slab(mixed,0.4,incoming);
    two=integrate_polarized_slab(mixed,0.8,two);
    close_vec(result,two,4e-13,"homogeneous composition");
    const auto rotated=integrate_polarized_slab(rotate_polarized_basis(mixed,.73),1.2,rotate_stokes_basis(incoming,.73));
    close_vec(rotated,rotate_stokes_basis(result,.73),3e-13,"basis covariance");
    if (!in_stokes_cone(result)) throw std::runtime_error("passive cone failed");
    close_vec(integrate_polarized_slab(mixed,0,incoming),incoming,0,"zero path");
}
