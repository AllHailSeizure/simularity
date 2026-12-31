#include "simularity/polarized_synchrotron.hpp"
#include "simularity/synchrotron.hpp"
#include "simularity/thermal_table.hpp"
#include "simularity/transfer_units.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <numbers>

namespace simularity {
namespace {
constexpr double pi=std::numbers::pi_v<double>;

// K0 and K1 series for 0<x<=1/3 (the temperature domain below).
// K0 = -[log(x/2)+gamma] I0 + sum H_k (x^2/4)^k/(k!)^2
// and K1=-K0'. Use independent scipy.special.kv in the validation suite.
std::pair<double,double> small_k0_k1(double x) {
    const double z=x*x/4, logterm=std::log(x/2)+0.5772156649015328606;
    double power=1., harmonic=0.,i0=1.,i0prime=0.,hs=0.,hsprime=0.;
    for(int k=1;k<=20;++k){
        power*=z/(k*k);harmonic+=1./k;
        const double derivative=2.*k*power/x;
        i0+=power;i0prime+=derivative;hs+=harmonic*power;hsprime+=harmonic*derivative;
    }
    return {-logterm*i0+hs,i0/x+logterm*i0prime-hsprime};
}
double metric_inner(const Mat4& g,const Vec4& x,const Vec4& y){
    return dot4(x,matvec(g,y));
}

}  // namespace

PolarizedCoefficients polarized_thermal_fit(double nu,double ne,double theta,double b,double cosine){
    require_finite({nu,ne,theta,b,cosine});
    if(nu<=0||ne<0||theta<0||b<0||std::abs(cosine)>1.)
        throw std::invalid_argument("invalid thermal polarized plasma state");
    if(ne==0||b==0)return {};
    const double nc=cyclotron_frequency_hz(b);
    const double ratio=nu/nc;
    const double sine=std::sqrt((1-cosine)*(1+cosine));
    const double plasma_freq=std::sqrt(ne)*kEEsu/std::sqrt(pi*kMElectronG);
    // Explicit provisional high-temperature, weakly dispersive model
    // domain; no extrapolation into the cold/low-harmonic or near-axis
    // regime, and no zeroing of valid but unsupported emitting cells.
    if(theta<3.||theta>100.||ratio<100.||ratio>1e6||sine<0.3||
       !std::isfinite(plasma_freq)||nu/plasma_freq<100.){
        std::ostringstream message;
        message<<std::setprecision(17)<<"unsupported polarized thermal fit domain: theta_e="<<theta
               <<", nu/nu_c="<<ratio<<", cos_pitch="<<cosine<<", nu/nu_p="<<nu/plasma_freq
               <<", nu_hz="<<nu<<", n_e_cm3="<<ne<<", B_gauss="<<b;
        throw std::invalid_argument(message.str());
    }
    const double X=4.5*ratio/(sine*theta*theta);
    // Independent susceptibility integration detects a conversion-sign
    // reversal at theta=10, nu/nu_c=210, cos(pitch)=0.5 (X about 10.91).
    // Conservatively exclude the low-X/crossover region pending a
    // validated replacement. X>=20 is a research guard, not a certificate
    // of continuous accuracy over the remaining fit domain.
    if(!std::isfinite(X)||X<20.) {
        std::ostringstream message;
        message<<std::setprecision(17)<<"unsupported polarized thermal Faraday conversion region: X="<<X
               <<", theta_e="<<theta<<", nu/nu_c="<<ratio<<", cos_pitch="<<cosine
               <<", nu_hz="<<nu<<", n_e_cm3="<<ne<<", B_gauss="<<b;
        throw std::invalid_argument(message.str());
    }
    // Strict scalar guard stays in force. There is no legacy fit fallback.
    const auto [ji,ai]=thermal_synchrotron_coefficients(nu,ne,theta,b,sine);
    const double h=std::pow(2.,11./12.)*std::pow(X,1./6.);
    const double root=std::sqrt(X);
    const double qfactor=(7*std::pow(theta,24./25.)+35)/(10*std::pow(theta,24./25.)+75);
    const double shape=std::sqrt(2.)*pi*sine/27*std::pow(root+h,2.);
    const double shape_q=-std::sqrt(2.)*pi*sine/27*std::pow(root+qfactor*h,2.);
    const double shape_v=cosine/theta*(pi/3*(1+std::cbrt(X))+
                         (2./300.)*root+(2*pi/19)*std::pow(X,2./3.));
    const double jq=ji*shape_q/shape,jv=ji*shape_v/shape;
    const double aq=ai*shape_q/shape,av=ai*shape_v/shape;
    const auto [k0,k1]=small_k0_k1(1/theta);
    const double k2=scaled_bessel_k2(1/theta)*std::exp(-1/theta);
    const double invsqrt=1/root;
    const double extra=(.011*std::exp(-1.69*invsqrt)-.003135*std::pow(X,4./3.))
        *.5*(1+std::tanh(10*std::log(.6648*invsqrt)));
    const double f=2.011*std::exp(-19.78*std::pow(X,-.5175))-
        std::cos(39.89*invsqrt)*std::exp(-70.16*std::pow(X,-.6))-
        .011*std::exp(-1.69*invsqrt)+extra;
    const double dJ=.4379*std::log1p(1.3414*std::pow(X,-.7515));
    const double scale=ne*kEEsu*kEEsu/(kMElectronG*kCCmS*nu);
    const double rho_q=-scale*(nc/nu)*(nc/nu)*sine*sine*f*(k1/k2+6*theta);
    const double rho_v=2*scale*(nc/nu)*cosine*(k0-dJ)/k2;
    const PolarizedCoefficients result{{ji,jq,0.,jv},{ai,aq,0.,av},{rho_q,0.,rho_v}};
    if(!in_stokes_cone(result.j)||!in_stokes_cone(result.alpha)||
       !std::isfinite(rho_q)||!std::isfinite(rho_v))
        throw std::runtime_error("polarized thermal fit violates physical cone or is nonfinite");
    return result;
}

PolarizedCoefficients polarized_thermal_fit_in_screen(const Geometry& geometry,
    const PolarizedRayState& state,const FluidState& fluid,double nu_hz){
    if(fluid.n_e==0.)return {};
    const auto& ray=state.ray;
    if(fluid.x!=ray.x||fluid.y!=ray.y||fluid.z!=ray.z)
        throw std::invalid_argument("polarized plasma sample must refer to ray event");
    const auto screen=polarization_in_fluid_frame(geometry,state,fluid.u_up);
    const Mat4 g=metric(geometry,ray.x,ray.y,ray.z);
    const Vec4 p{ray.p_T,ray.p_x,ray.p_y,ray.p_z};
    const double omega=-dot4(p,fluid.u_up);
    const double b2=metric_inner(g,fluid.b_up,fluid.b_up);
    if(!std::isfinite(b2)||b2<0.)throw std::invalid_argument("invalid magnetic four-vector");
    if(b2==0.) {
        for(double v:fluid.b_up)if(v!=0.)throw std::invalid_argument("nonzero null magnetic vector");
        return {};
    }
    const double b=std::sqrt(b2);
    if(std::abs(metric_inner(g,fluid.b_up,fluid.u_up))/b>1e-8)
        throw std::invalid_argument("magnetic field not orthogonal to fluid velocity");
    const double c=dot4(p,fluid.b_up)/(omega*b);
    const auto coefficients=polarized_thermal_fit(nu_hz,fluid.n_e,fluid.theta_e,b,c);
    // chi: magnetic projection angle in transported screen; rotating from
    // the magnetic basis to that screen changes basis by -chi.
    const double bx=metric_inner(g,fluid.b_up,screen.e1);
    const double by=metric_inner(g,fluid.b_up,screen.e2);
    if(std::hypot(bx,by)/b<0.3-1e-8)
        throw std::runtime_error("unresolved magnetic screen projection");
    return rotate_polarized_basis(coefficients,-std::atan2(by,bx));
}

}  // namespace simularity
