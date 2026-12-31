#include "simularity/polarized_disc.hpp"
#include <cmath>
#include <numbers>
#include <stdexcept>
using namespace simularity;
int main(){
    constexpr double r=12;
    const double y=std::sqrt(r),y0=std::sqrt(6.),s=std::sqrt(3.);
    const auto primitive=[&](double x){return x-s/2*std::log((x-s)/(x+s));};
    const double expected=1.5*std::pow(r,-2.5)*(primitive(y)-primitive(y0))/(4*std::numbers::pi*r*(1-3/r));
    if(std::abs(page_thorne_flux_factor(r,0.)/expected-1)>1e-9)
        throw std::runtime_error("Schwarzschild Page-Thorne analytic integral mismatch");
    if(page_thorne_flux_factor(6.,0.)!=0)throw std::runtime_error("zero torque inner boundary");
    const double inner=r_isco(1.,.99);
    const double flux_near=page_thorne_flux_factor(inner+1e-6,.99);
    const double flux_twice=page_thorne_flux_factor(inner+2e-6,.99);
    if(!(flux_near>0)||std::abs(flux_twice/flux_near-4)>1e-3)
        throw std::runtime_error("near-ISCO flux must rise quadratically from zero torque");
    if(!(page_thorne_flux_factor(100.,.99)>0))
        throw std::runtime_error("wide disk flux integral failed");
    const auto cam=CartesianObserver::from_bl(1.,.99,100.,1.309,0.);
    const ThinDisc disc(1.,.99,90.);
    PolarizedDiscOptions opts;opts.r_stop=cam.geometry.outer_horizon()+.01;
    opts.r_escape=101.;opts.lam_max=500.;opts.max_step=5.;
    const auto result=polarized_thin_disc_ray(cam,{-std::sqrt(.99),.1,0.},disc,opts);
    if(result.stop.empty()||result.stokes_nu_cgs[3]!=0.)
        throw std::runtime_error("thin disk ray unresolved or circular polarization nonzero");
}
