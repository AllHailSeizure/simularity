#include "simularity/polarized_disc.hpp"
#include "simularity/polarized_transfer.hpp"
#include "simularity/synchrotron.hpp"
#include "simularity/transfer_units.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace simularity {
namespace {
constexpr double pi=std::numbers::pi_v<double>;
constexpr double sigma_t=6.6524587321e-25;
constexpr double sigma_sb=5.670374419e-5;

// Chandrasekhar (1960) Table 24 as numerically tabulated in pinned ipole
// model/thin_disk/ch24_vals.txt. Third-party data license and provenance
// included under licenses/ipole-ch24-LICENSE.
constexpr std::array<double,21> intensity_factor{
 .414410,.474900,.523970,.570010,.614390,.657700,.700290,.742340,.783980,
 .825300,.866370,.907220,.947890,.988420,1.02882,1.06911,1.10931,1.14943,
 1.18947,1.22945,1.26938};
constexpr std::array<double,21> polarization_fraction{
 .117130,.0897900,.0744800,.0631100,.0541000,.0466700,.0404100,.0350200,
 .0303300,.0261900,.0225200,.0192300,.0162700,.0135800,.0111230,.0088800,
 .00681800,.00491900,.00315500,.00152200,0.0};

std::pair<double,double> scattering_atmosphere(double mu){
    if(!std::isfinite(mu)||mu<0||mu>1+1e-10)throw std::runtime_error("invalid thin disc emission cosine");
    // Boundary roundoff only; true |cosine| cannot exceed 1.
    mu=std::min(mu,1.);
    const double index=20*mu;
    const int i=std::min(19,static_cast<int>(index));
    const double t=index-i;
    return {std::lerp(intensity_factor[i],intensity_factor[i+1],t),
            std::lerp(polarization_fraction[i],polarization_fraction[i+1],t)};
}

struct Orbit {
    double E,L,omega,domega,dL;
};
Orbit orbit(double r,double a){
    const double root=std::sqrt(r),r32=r*root,D=r32-3*root+2*a;
    const double den=std::sqrt(r32*D);
    const double N=r*r-2*a*root+a*a;
    const double L=N/den;
    // Analytic derivative, factoring the marginal-stability polynomial
    // around its known ISCO root. Directly subtracting terms in dL/dr
    // makes the small near-ISCO flux integration nonconvergent.
    const double inner=r_isco(1.,a),x0=std::sqrt(inner);
    const double dx=(r-inner)/(root+x0);
    const double stability=dx*((root+x0)*(r+inner-6.)+8*a);
    const double dL=root*(a+r32)*stability/(2*den*den*den);
    return {(r32-2*root+a)/den,L,1/(r32+a),-1.5*root/((r32+a)*(r32+a)),dL};
}
double integral_term(double r,double a) {
    const auto o=orbit(r,a);
    return (o.E-o.omega*o.L)*o.dL;
}
double simpson(double lo,double hi,double a,int n) {
    // Log-radius sampling resolves the steep inner profile without
    // requiring a uniformly tiny step across a wide disk.
    const double max_t=std::log1p((hi-lo)/lo),h=max_t/n;
    auto sample=[&](int i){
        const double r=i==n?hi:lo+lo*std::expm1(i*h);
        return r*integral_term(r,a);
    };
    double sum=sample(0)+sample(n);
    for(int i=1;i<n;++i)sum+=(i%2?4.:2.)*sample(i);
    return h/3*sum;
}
EventSpec radius_event(const Geometry& g,double radius,double direction,const char* name){
    EventSpec event;event.name=name;event.direction=direction;event.terminal=true;event.scan_dense=true;
    event.fn=[g,radius](double,const double* y){return kerr_radius_of(g,HamiltonianState::from_array(y))-radius;};
    return event;
}
}  // namespace

double page_thorne_flux_factor(double r,double a){
    require_spin(a);
    const double inner=r_isco(1.,a);
    if(!std::isfinite(r)||r<inner)throw std::invalid_argument("Page-Thorne flux requires exterior stable orbit");
    if(r==inner)return 0.;
    double previous=simpson(inner,r,a,32),value=previous;
    bool converged=false;
    for(int n=64;n<=16384;n*=2){
        value=simpson(inner,r,a,n);
        if(std::abs(value-previous)<=1e-10*std::max(std::abs(value),1e-30)){converged=true;break;}
        previous=value;
    }
    if(!converged)throw std::runtime_error("Page-Thorne radial integral did not converge at r="+std::to_string(r));
    const auto o=orbit(r,a);
    const double D=o.E-o.omega*o.L;
    const double flux=-o.domega*value/(4*pi*r*D*D);
    if(!std::isfinite(flux)||flux<0)throw std::runtime_error("invalid Page-Thorne flux");
    return flux;
}

PolarizedDiscRay polarized_thin_disc_ray(const CartesianObserver& camera,const Vec3& look,
    const ThinDisc& disc,const PolarizedDiscOptions& o){
    const auto g=disc.geometry();
    require_finite({o.mass_msun,o.mdot_edd_rest,o.nu_obs_hz,o.color_factor,o.r_stop,o.r_escape,
                    o.lam_max,o.max_step,o.rtol,o.atol});
    if(camera.geometry.M!=g.M||camera.geometry.a!=g.a||camera.geometry.charge!=0.||
       o.mass_msun<=0||o.mdot_edd_rest<=0||o.nu_obs_hz<=0||o.color_factor<=0||
       o.r_stop<=g.outer_horizon()||o.r_stop>=disc.r_isco()||o.r_escape<=camera.r||
       camera.r<=disc.r_out||o.lam_max<=0||o.max_step<=0||o.rtol<=0||o.atol<=0||
       std::abs(camera.event.z)<1e-12)
        throw std::invalid_argument("invalid polarized thin-disc camera, geometry or scale");
    const auto seed=launch_polarized_ray(camera,look);
    Dop853Options dop;dop.rtol=o.rtol;dop.atol=o.atol;dop.max_step=o.max_step;
    dop.t_bound=o.lam_max;dop.emit_initial=true;
    EventSpec crossing;
    crossing.name="disc";crossing.direction=0;crossing.terminal=true;crossing.scan_dense=true;
    crossing.fn=[](double,const double* y){return y[3];};
    crossing.terminal_if=[&](double,const double* y){
        const double r=kerr_radius_of(g,HamiltonianState::from_array(y));
        return r>=disc.r_isco()&&r<=disc.r_out;
    };
    const std::vector<EventSpec> events{crossing,radius_event(g,o.r_stop,-1.,"capture"),radius_event(g,o.r_escape,1.,"escape")};
    const auto solution=integrate_polarization_segment(g,seed,0.,dop,true,events);
    if(!solution.success&&solution.failure=="polarization screen drift"&&
       (solution.event=="capture"||solution.event=="escape")) {
        // In vacuum a ray that never intersects the emitting annulus carries
        // exactly zero Stokes, irrespective of its screen. Reclassify this
        // dark ray independently with an eight-dimensional Hamiltonian solve,
        // never treating a failed/unknown or emitting ray as a black pixel.
        const auto rhs=[g](double,const double* y,double* f){
            const auto h=hamiltonian_rhs(g,y[1],y[2],y[3],y[4],y[5],y[6],y[7]);
            f[0]=-h.dT;f[1]=-h.dx;f[2]=-h.dy;f[3]=-h.dz;
            f[4]=-h.dp_T;f[5]=-h.dp_x;f[6]=-h.dp_y;f[7]=-h.dp_z;
        };
        const auto values=seed.ray.as_array();
        const auto ray=integrate_dop853(rhs,0.,{values.begin(),values.end()},dop,events);
        auto null_valid=[&](const std::vector<double>& y){
            if(y.size()!=8)return false;
            const auto h=HamiltonianState::from_array(y.data());
            const Vec4 p{h.p_T,h.p_x,h.p_y,h.p_z};
            const auto k=matvec(inverse_metric(g,h.x,h.y,h.z),p);
            const double scale=std::max({std::abs(p[0]),std::abs(p[1]),std::abs(p[2]),std::abs(p[3])});
            const double error=std::abs(dot4(p,k)/scale/scale);
            return std::isfinite(error)&&error<=1e-7;
        };
        if(ray.success&&ray.event==solution.event&&null_valid(ray.y)&&
           std::all_of(ray.y_history.begin(),ray.y_history.end(),null_valid))
            return {{},ray.event,std::nullopt};
    }
    if(!solution.success||solution.event.empty())
        throw std::runtime_error("unresolved polarized thin-disc ray ("+solution.event+"): "+solution.failure);
    PolarizedDiscRay result;result.stop=solution.event;
    if(solution.event!="disc")return result;
    const auto state=PolarizedRayState::from_array(solution.y.data());
    const auto& ray=state.ray;
    const double r=kerr_radius(ray.x,ray.y,0.,g.a);
    if(std::abs(ray.z)>1e-7*g.M)throw std::runtime_error("thin-disc crossing not equatorial");
    result.r_hit=r;
    const Vec4 u=ks_disc_four_velocity(g,ray.x,ray.y);
    const Vec4 p{ray.p_T,ray.p_x,ray.p_y,ray.p_z};
    const double omega=-dot4(p,u);
    if(!(omega>0.)||!std::isfinite(omega))throw std::runtime_error("invalid thin-disc fluid frequency");
    const double mu=std::abs(p[3])/omega;
    const auto [limb,frac]=scattering_atmosphere(mu);
    const double rg=gravitational_radius_cm_from_msun(o.mass_msun);
    const double mdot=o.mdot_edd_rest*4*pi*kGCgs*(o.mass_msun*kMSunG)*kMProtonG/(sigma_t*kCCmS);
    const double flux_factor=page_thorne_flux_factor(r/g.M,disc.a_star);
    if(flux_factor==0)return result;
    const double temperature=std::pow(flux_factor*mdot*kCCmS*kCCmS/(rg*rg*sigma_sb),.25);
    const double intensity=limb*planck_nu(o.nu_obs_hz*omega,temperature*o.color_factor)/
            (std::pow(o.color_factor,4.)*std::pow(omega,3.));
    const auto screen=polarization_in_fluid_frame(g,state,u);
    // At z=0 Cartesian KS disk normal +z is an orthonormal spacelike
    // vector. Horizontal polarization is perpendicular to the projected
    // normal, i.e. Q<0 with e1 aligned to that projection.
    const double nx=screen.e1[3],ny=screen.e2[3];
    if(std::hypot(nx,ny)<1e-12){
        if(frac>1e-9)throw std::runtime_error("degenerate thin-disc polarization projection");
        result.stokes_nu_cgs={intensity,0.,0.,0.};
    }else result.stokes_nu_cgs=rotate_stokes_basis({intensity,-frac*intensity,0.,0.},-std::atan2(ny,nx));
    if(!in_stokes_cone(result.stokes_nu_cgs))throw std::runtime_error("invalid thin-disc Stokes result");
    return result;
}
}  // namespace simularity
