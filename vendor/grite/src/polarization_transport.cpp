#include "simularity/polarization_transport.hpp"
#include "simularity/transfer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace simularity {
namespace {

double inner(const Mat4& g,const Vec4& a,const Vec4& b) {
    return dot4(a,matvec(g,b));
}
Vec3 cross(const Vec3& a,const Vec3& b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double inner3(const Vec3& a,const Vec3& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
Vec4 to_coords(const Mat4& frame,const Vec3& vec) {
    Vec4 result{};
    for (int i=0;i<4;++i)
        for (int j=0;j<3;++j) result[i]+=frame[j+1][i]*vec[j];
    return result;
}
double determinant(const Mat4& frame) {
    Mat4 a=frame;
    double d=1;
    for (int i=0;i<4;++i) {
        int p=i;
        for (int k=i+1;k<4;++k) if (std::abs(a[k][i])>std::abs(a[p][i])) p=k;
        if (a[p][i]==0) return 0;
        if (p!=i) { std::swap(a[p],a[i]); d=-d; }
        d*=a[i][i];
        for (int k=i+1;k<4;++k) {
            const double factor=a[k][i]/a[i][i];
            for (int j=i+1;j<4;++j) a[k][j]-=factor*a[i][j];
        }
    }
    return d;
}

}  // namespace

std::array<double,16> PolarizedRayState::as_array() const {
    const auto r=ray.as_array();
    std::array<double,16> result{};
    std::copy(r.begin(),r.end(),result.begin());
    std::copy(screen.e1.begin(),screen.e1.end(),result.begin()+8);
    std::copy(screen.e2.begin(),screen.e2.end(),result.begin()+12);
    return result;
}
PolarizedRayState PolarizedRayState::from_array(const double* v) {
    PolarizedRayState state;
    state.ray=HamiltonianState::from_array(v);
    std::copy(v+8,v+12,state.screen.e1.begin());
    std::copy(v+12,v+16,state.screen.e2.begin());
    return state;
}

PolarizedRayState launch_polarized_ray(const CartesianObserver& observer,const Vec3& look) {
    const auto ray=launch_state(observer,look);
    const Vec3 n{-look[0],-look[1],-look[2]};
    for (double v:n) if (!std::isfinite(v)) throw std::invalid_argument("invalid polarized viewing direction");
    Vec3 e1{0,0,1};
    const auto project=[&](Vec3 seed) {
        const double dn=inner3(n,seed);
        for(int i=0;i<3;++i) seed[i]-=dn*n[i];
        return seed;
    };
    e1=project(e1);
    if (inner3(e1,e1)<1e-16) e1=project({0,-1,0});
    const double norm=std::sqrt(inner3(e1,e1));
    if (!(norm>0)) throw std::invalid_argument("degenerate polarized screen seed");
    for(double& v:e1)v/=norm;
    Vec3 e2=cross(n,e1);
    // Custom tetrads can be left-handed. Correct the orientation to that
    // of the spacetime chart, rather than silently reversing Stokes V.
    const double orientation=determinant(observer.frame);
    if (!std::isfinite(orientation) || std::abs(std::abs(orientation)-1)>1e-6)
        throw std::invalid_argument("observer frame has unresolved orientation");
    if (orientation<0) for(double& v:e2)v=-v;
    const PolarizedRayState result{ray,{to_coords(observer.frame,e1),to_coords(observer.frame,e2)}};
    if (polarization_screen_error(observer.geometry,result)>1e-8)
        throw std::invalid_argument("invalid initial polarization screen");
    return result;
}

OdeRhs polarized_hamiltonian_rhs(const Geometry& geometry,bool backward) {
    return [geometry,backward](double,const double* a,double* out) {
        const double sign=backward ? -1. : 1.;
        const auto state=PolarizedRayState::from_array(a);
        const auto& r=state.ray;
        const auto ham=hamiltonian_rhs(geometry,r.x,r.y,r.z,r.p_T,r.p_x,r.p_y,r.p_z);
        const Vec4 k{ham.dT,ham.dx,ham.dy,ham.dz};
        const Vec4 d_p{ham.dp_T,ham.dp_x,ham.dp_y,ham.dp_z};
        for(int i=0;i<4;++i) {out[i]=sign*k[i];out[4+i]=sign*d_p[i];}
        if (geometry.flat()) {
            std::fill(out+8,out+16,0.);
            return;
        }
        Mat4 g{};
        Tensor3 dg{};
        metric_and_derivatives(geometry,r.x,r.y,r.z,g,dg);
        const Mat4 gi=inverse_metric(geometry,r.x,r.y,r.z);
        // Contract the connection with k once; A^mu_nu = Gamma^mu_ab k^a
        // with b=nu. k remains future directed for either traversal.
        Mat4 a_lower{};
        for(int mu=0;mu<4;++mu)
            for(int nu=0;nu<4;++nu)
                for(int alpha=0;alpha<4;++alpha)
                    a_lower[mu][nu]+=0.5*k[alpha]*(dg[alpha][mu][nu]+dg[nu][mu][alpha]-dg[mu][alpha][nu]);
        const Mat4 connection=matmul(gi,a_lower);
        const auto d1=matvec(connection,state.screen.e1);
        const auto d2=matvec(connection,state.screen.e2);
        for(int i=0;i<4;++i) {out[8+i]=-sign*d1[i];out[12+i]=-sign*d2[i];}
    };
}

double polarization_screen_error(const Geometry& geometry,const PolarizedRayState& state) {
    for(double v:state.as_array()) if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
    const auto& r=state.ray;
    const Mat4 g=metric(geometry,r.x,r.y,r.z);
    const Vec4 cov{r.p_T,r.p_x,r.p_y,r.p_z};
    const Vec4 k=matvec(inverse_metric(geometry,r.x,r.y,r.z),cov);
    const auto& a=state.screen.e1;
    const auto& b=state.screen.e2;
    const double p=std::max({std::abs(cov[0]),std::abs(cov[1]),std::abs(cov[2]),std::abs(cov[3])});
    if (!(p>0)) return std::numeric_limits<double>::infinity();
    const std::array<double,6> errors{std::abs(inner(g,a,a)-1),std::abs(inner(g,b,b)-1),
                     std::abs(inner(g,a,b)),std::abs(dot4(cov,a))/p,
                     std::abs(dot4(cov,b))/p,std::abs(dot4(cov,k)/p/p)};
    if(!std::all_of(errors.begin(),errors.end(),[](double v){return std::isfinite(v);}))
        return std::numeric_limits<double>::infinity();
    return *std::max_element(errors.begin(),errors.end());
}

PolarizationScreen polarization_in_fluid_frame(const Geometry& geometry,
    const PolarizedRayState& state,const Vec4& u) {
    for(double v:u) if(!std::isfinite(v)) throw std::invalid_argument("fluid velocity not finite");
    const auto& r=state.ray;
    const Mat4 g=metric(geometry,r.x,r.y,r.z);
    const Vec4 cov{r.p_T,r.p_x,r.p_y,r.p_z};
    const Vec4 k=matvec(inverse_metric(geometry,r.x,r.y,r.z),cov);
    const double omega=-dot4(cov,u);
    if (!std::isfinite(omega)||omega<=0 || std::abs(inner(g,u,u)+1)>1e-8)
        throw std::invalid_argument("invalid fluid rest frame for polarization");
    if (polarization_screen_error(geometry,state)>1e-7)
        throw std::runtime_error("unresolved parallel-transported screen");
    const auto fix=[&](Vec4 e){
        const double factor=inner(g,e,u)/omega;
        for(int i=0;i<4;++i) e[i]+=factor*k[i];
        const double error=std::max(std::abs(inner(g,e,u)),std::abs(inner(g,e,e)-1));
        if(!std::isfinite(error)||error>1e-7)
            throw std::runtime_error("unresolved fluid-frame polarization screen");
        return e;
    };
    PolarizationScreen result{fix(state.screen.e1),fix(state.screen.e2)};
    if(std::abs(inner(g,result.e1,result.e2))>1e-7)
        throw std::runtime_error("unresolved fluid-frame cross product");
    return result;
}

Dop853Result integrate_polarization_segment(const Geometry& geometry,
    const PolarizedRayState& initial,double affine_start,const Dop853Options& options,
    bool backward,const std::vector<EventSpec>& events) {
    if (polarization_screen_error(geometry,initial)>1e-7)
        throw std::invalid_argument("invalid initial polarization screen");
    const auto packed=initial.as_array();
    auto solved=integrate_dop853(polarized_hamiltonian_rhs(geometry,backward),affine_start,
        {packed.begin(),packed.end()},options,events);
    if (!solved.success || solved.y.size()!=16) return solved;
    for(const auto& y:solved.y_history) {
        if(y.size()!=16 || polarization_screen_error(geometry,PolarizedRayState::from_array(y.data()))>1e-7){
            solved.success=false;solved.failure="polarization screen drift";return solved;
        }
    }
    if(polarization_screen_error(geometry,PolarizedRayState::from_array(solved.y.data()))>1e-7){
        solved.success=false;solved.failure="polarization screen drift";
    }
    return solved;
}

}  // namespace simularity
