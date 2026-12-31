#include "simularity/polarization_transport.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace simularity;
namespace {
void require(bool v,const char* reason){if(!v)throw std::runtime_error(reason);}
double delta(const Vec4& a,const Vec4& b){double e=0;for(int i=0;i<4;++i)e=std::max(e,std::abs(a[i]-b[i]));return e;}
}
int main(){
    Dop853Options options; options.t_bound=2;options.rtol=1e-12;options.atol=1e-14;options.max_step=.2;
    const auto flat=CartesianObserver::from_bl(0,0,10,1.2,0.);
    auto start=launch_polarized_ray(flat,{-1,0,0});
    auto run=integrate_polarization_segment(flat.geometry,start,0.,options,true);
    require(run.success,"flat transport failed");
    auto end=PolarizedRayState::from_array(run.y.data());
    require(delta(end.screen.e1,start.screen.e1)==0&&delta(end.screen.e2,start.screen.e2)==0,"flat basis changed");
    const auto sch=CartesianObserver::from_bl(1,0,10,std::acos(0.),0.);
    auto equator=launch_polarized_ray(sch,{-std::sqrt(.96),0.,.2});
    run=integrate_polarization_segment(sch.geometry,equator,0.,options,true);
    require(run.success,"equatorial Schwarzschild failed");
    end=PolarizedRayState::from_array(run.y.data());
    require(std::abs(std::abs(end.screen.e2[3])-1)<1e-11&&delta(end.screen.e2,equator.screen.e2)<1e-11,
            "Schwarzschild orbit-normal axis changed");
    const auto kerr=CartesianObserver::from_bl(1,.94,12,1.2,.3);
    start=launch_polarized_ray(kerr,{-std::sqrt(.87),.3,.2});
    run=integrate_polarization_segment(kerr.geometry,start,0.,options,true);
    require(run.success,"Kerr transport failed");
    end=PolarizedRayState::from_array(run.y.data());
    require(polarization_screen_error(kerr.geometry,end)<1e-10,"Kerr screen Gram drift");
    auto inv=integrate_polarization_segment(kerr.geometry,end,0.,options,false);
    require(inv.success,"Kerr inverse transport failed");
    const auto back=PolarizedRayState::from_array(inv.y.data());
    require(delta(back.screen.e1,start.screen.e1)<2e-11&&delta(back.screen.e2,start.screen.e2)<2e-11,
            "Kerr round-trip screen drift");
    auto gauged=start;
    const Vec4 p{start.ray.p_T,start.ray.p_x,start.ray.p_y,start.ray.p_z};
    const auto k=matvec(kerr.inverse_metric,p);
    for(int i=0;i<4;++i)gauged.screen.e1[i]+=0.25*k[i];
    const auto projected=polarization_in_fluid_frame(kerr.geometry,gauged,kerr.u);
    require(delta(projected.e1,start.screen.e1)<1e-12,"gauge fixing failed");
}
