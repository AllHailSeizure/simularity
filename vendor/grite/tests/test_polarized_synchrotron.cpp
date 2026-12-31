#include "simularity/polarized_synchrotron.hpp"
#include "simularity/synchrotron.hpp"
#include "simularity/transfer_units.hpp"
#include <cmath>
#include <stdexcept>
using namespace simularity;
int main(){
    const double n=1e5,b=10.,theta=5.,nu=100*cyclotron_frequency_hz(b);
    const auto coeff=polarized_thermal_fit(nu,n,theta,b,.5);
    const auto reverse=polarized_thermal_fit(nu,n,theta,b,-.5);
    if(!(coeff.j[0]>0 && coeff.j[1]<0 && coeff.j[3]>0 && coeff.rho[2]>0))
        throw std::runtime_error("thermal coefficient sign mismatch");
    if(coeff.j[0]!=reverse.j[0]||coeff.j[1]!=reverse.j[1]||coeff.j[3]!=-reverse.j[3]||
       coeff.rho[0]!=reverse.rho[0]||coeff.rho[2]!=-reverse.rho[2])
        throw std::runtime_error("signed pitch parity failed");
    const double brightness=planck_nu(nu,electron_temperature_k(theta));
    for(int i=0;i<4;++i)if(std::abs(coeff.alpha[i]*brightness-coeff.j[i])>1e-13*coeff.j[0])
        throw std::runtime_error("Kirchhoff law mismatch");
    bool rejected=false;
    try{polarized_thermal_fit(nu,n,.1,b,.5);}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)throw std::runtime_error("cold polarized thermal regime was not rejected");
    rejected=false;
    try{polarized_thermal_fit(210*cyclotron_frequency_hz(30),1.,10.,30.,.5);}
    catch(const std::invalid_argument& error){rejected=std::string(error.what()).find("Faraday conversion region")!=std::string::npos;}
    if(!rejected)throw std::runtime_error("known conversion-sign failure was not rejected");
    const auto flat=CartesianObserver::from_bl(0,0,10,std::acos(0.),0);
    const auto ray=launch_polarized_ray(flat,{-1.,0.,0.});
    FluidState fluid;fluid.x=ray.ray.x;fluid.y=ray.ray.y;fluid.z=ray.ray.z;
    fluid.n_e=n;fluid.theta_e=theta;fluid.u_up=flat.u;
    // At flat equator the ray travels +x, e1 +y, e2 +z.
    fluid.b_up={0,b*.5,b*std::sqrt(.75),0};
    const auto screen=polarized_thermal_fit_in_screen(flat.geometry,ray,fluid,nu);
    for(int i=0;i<4;++i)if(std::abs(screen.j[i]-coeff.j[i])>1e-13*coeff.j[0])
        throw std::runtime_error("field-aligned basis change failed");
    fluid.b_up={0,b*.5,0,b*std::sqrt(.75)};
    const auto rotated=polarized_thermal_fit_in_screen(flat.geometry,ray,fluid,nu);
    if(std::abs(rotated.j[1]+coeff.j[1])>1e-13*coeff.j[0]||std::abs(rotated.j[2])>1e-13*coeff.j[0])
        throw std::runtime_error("90-degree magnetic basis rotation failed");
}
