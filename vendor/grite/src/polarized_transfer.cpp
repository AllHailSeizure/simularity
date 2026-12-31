#include "simularity/polarized_transfer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace simularity {
namespace {
using Mat5 = std::array<std::array<double, 5>, 5>;

Mat5 multiply(const Mat5& a, const Mat5& b) {
    Mat5 result{};
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            for (int k = 0; k < 5; ++k)
                result[i][j] += a[i][k] * b[k][j];
    return result;
}

Mat5 identity() {
    Mat5 m{};
    for (int i = 0; i < 5; ++i) m[i][i] = 1.0;
    return m;
}

double max_norm(const Mat5& a) {
    double r = 0.0;
    for (const auto& row : a)
        for (double value : row) {
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite polarized matrix");
            r = std::max(r, std::abs(value));
        }
    return r;
}

// Scaling/squaring Taylor exponential. Max-entry norm <= 1/32 means the
// induced infinity norm <= 5/32; 18 terms have truncation error below
// 2e-32 before rounding. Squaring propagates both transmission and source
// together, avoiding K^-1 (K is singular in vacuum and at pure Faraday depth).
Mat5 exponential(Mat5 a) {
    const double magnitude = max_norm(a);
    int squarings = 0;
    if (magnitude > 0.03125) {
        const int exponent = std::ilogb(magnitude);
        squarings = std::max(0, exponent + 6);
        if (squarings > 32)
            throw std::runtime_error("polarized step exceeds numerical depth domain");
        for (auto& row : a)
            for (double& value : row) value = std::ldexp(value, -squarings);
    }
    Mat5 sum = identity(), term = sum;
    for (int n = 1; n <= 18; ++n) {
        term = multiply(term, a);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) {
                term[i][j] /= n;
                sum[i][j] += term[i][j];
            }
    }
    for (int i = 0; i < squarings; ++i) sum = multiply(sum, sum);
    max_norm(sum);
    return sum;
}

void require_finite_vector(const Vec4& v) {
    for (double x : v) if (!std::isfinite(x))
        throw std::invalid_argument("Stokes vector and coefficients must be finite");
}
// Compute a_I-|a_P| without rounding the norm before subtraction.
// Power-of-two normalization and an error-free expansion of the squared
// components preserve cancellation in binary64 even on platforms where
// long double has no additional precision. The expansion uses TwoSum.
double weak_absorption(const Vec4& a, double d) {
    if(a[0]<=0. || d==0.) return a[0]-d;
    if(!std::isfinite(d)) throw std::runtime_error("nonfinite dichroism norm");
    if(d<a[0]*0.5 || a[0]<d*0.5) return a[0]-d;
    int exponent{};
    std::frexp(std::max(a[0],d),&exponent);
    std::array<double,8> partials{};
    int count=0;
    auto add=[&](double x){
        int next=0;
        for(int i=0;i<count;++i) {
            double y=partials[i];
            if(std::abs(x)<std::abs(y)) std::swap(x,y);
            const double hi=x+y,lo=y-(hi-x);
            if(lo!=0.) partials[next++]=lo;
            x=hi;
        }
        partials[next++]=x;
        count=next;
    };
    for(int i=0;i<4;++i) {
        const double v=std::ldexp(a[i],-exponent),square=v*v;
        const double sign=i==0?1.:-1.;
        add(sign*square);
        add(sign*std::fma(v,v,-square));
    }
    double numerator=0.;
    for(int i=0;i<count;++i) numerator+=partials[i];
    return std::ldexp(numerator/(std::ldexp(a[0],-exponent)+std::ldexp(d,-exponent)),exponent);
}

void validate(const PolarizedCoefficients& c, double path, PolarizedDomain domain) {
    require_finite_vector(c.j);
    require_finite_vector(c.alpha);
    for (double x : c.rho) if (!std::isfinite(x))
        throw std::invalid_argument("Faraday coefficients must be finite");
    if (!std::isfinite(path) || path < 0.0)
        throw std::invalid_argument("polarized path must be finite and nonnegative");
    if (domain == PolarizedDomain::passive_physical) {
        if (!in_stokes_cone(c.j) || !in_stokes_cone(c.alpha) ||
            weak_absorption(c.alpha,std::hypot(c.alpha[1],c.alpha[2],c.alpha[3]))<0.)
            throw std::invalid_argument("nonphysical emissivity or passive absorption cone");
    } else if (domain != PolarizedDomain::formal_benchmark) {
        throw std::invalid_argument("unknown polarized coefficient domain");
    }
}

double checked_product(double a, double b) {
    const double c = a * b;
    if (!std::isfinite(c)) throw std::runtime_error("polarized coefficient-depth overflow");
    return c;
}

// Stable modal evaluation for zero dichroism or zero Faraday vector.
// Constructing and then multiplying a dense matrix can cancel a fully
// absorbed eigenmode against the transmitted one. Keep eigenmode amplitudes
// until applying the result instead.
struct ModeIntegrals { double transmission; double source_path; };
ModeIntegrals modes(double depth) {
    if (!std::isfinite(depth)) throw std::runtime_error("nonfinite polarized modal depth");
    const double transmission=std::exp(-depth);
    const double integral=depth==0. ? 1. : -std::expm1(-depth)/depth;
    if (!std::isfinite(transmission)||!std::isfinite(integral))
        throw std::runtime_error("polarized mode amplified beyond numerical domain");
    return {transmission,integral};
}
double dot3(const Vec3& a,const Vec3& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
Vec3 cross3(const Vec3& a,const Vec3& b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
// Difference of products with a compensated rounding residual. Form the
// cross using the original (power-of-two scaled) axis before dividing by
// its norm: independently rounded normalized components can turn exactly
// parallel large vectors into a spurious rotation.
double difference_products(double a,double b,double c,double d) {
    const double cd=c*d;
    return std::fma(a,b,-cd)+std::fma(-c,d,cd);
}
Vec3 normalized_cross(const ModalStokesStep& m,const Vec3& p) {
    const auto& a=m.scaled_axis;
    const double n=m.scaled_norm;
    return {difference_products(a[1],p[2],a[2],p[1])/n,
            difference_products(a[2],p[0],a[0],p[2])/n,
            difference_products(a[0],p[1],a[1],p[0])/n};
}
Vec3 perpendicular(const ModalStokesStep& m,const Vec3& p) {
    const auto c=normalized_cross(m,p);
    auto pp=normalized_cross(m,c);
    for(double& value:pp)value=-value;
    return pp;
}
std::pair<double,double> half_amplitudes(const Vec4& s,
                                        double par,const Vec3& perp) {
    const double norm=std::hypot(s[1],s[2],s[3]);
    if(norm==0.)return {0.5*s[0],0.5*s[0]};
    // I-|P_parallel|=(I-|P|)+|P_perp|^2/(|P|+|P_parallel|).
    // Use the compensated cone distance and raw-axis perpendicular
    // residual before forming the weak incident eigenmode amplitude.
    // An exactly aligned passive boundary now stays exactly in its mode.
    const double norm_perp=std::hypot(perp[0],perp[1],perp[2]);
    const double angular_loss=(norm_perp/norm)*(norm_perp/(1+std::abs(par)/norm));
    const double weak=0.5*weak_absorption(s,norm)+0.5*angular_loss;
    const double strong=0.5*s[0]+0.5*std::abs(par);
    return par>=0.?std::pair{strong,weak}:std::pair{weak,strong};
}
Vec4 modal_action(const ModalStokesStep& m,const Vec4& incident,bool emit) {
    const Vec3 p{incident[1],incident[2],incident[3]};
    if(m.pure_faraday) {
        // Rodrigues increment, avoiding subtraction/reconstruction of
        // large parallel/perpendicular projections. The small cosine
        // change is retained independently even when cos(angle)==1.
        const auto cross=normalized_cross(m,p),double_cross=normalized_cross(m,cross);
        Vec4 result{m.transmission_plus*incident[0]+(emit?m.source_plus:0.),0.,0.,0.};
        for(int i=0;i<3;++i)
            result[i+1]=std::fma(m.perp_delta,double_cross[i],
                         std::fma(m.perp_sin,cross[i],m.transmission_plus*p[i]))+
                         (emit?m.source_perp[i]:0.);
        return result;
    }
    const double par=dot3(p,m.axis);
    if(!m.half_modes) {
        // Weak dichroism has a small boost along its axis. Evaluate that
        // boost as an increment to the independently attenuated vector,
        // rather than projecting and reconstructing large components.
        Vec4 result{std::fma(m.transmission_minus,par,m.transmission_plus*incident[0])+
                    (emit?m.source_plus:0.),0.,0.,0.};
        const double increment=std::fma(m.perp_delta,par,m.transmission_minus*incident[0]);
        for(int i=0;i<3;++i)
            result[i+1]=std::fma(increment,m.axis[i],m.perp_cos*p[i])+(emit?m.source_perp[i]:0.);
        return result;
    }
    // Half-modes avoid overflowing I +/- P at a finite incident intensity.
    // The two raw-axis cross products preserve exact parallel cancellation
    // instead of leaving a false perturbation in a more transparent mode.
    const auto perp=perpendicular(m,p);
    const auto [incident_plus,incident_minus]=half_amplitudes(incident,par,perp);
    const double plus=m.transmission_plus*incident_plus+(emit?m.source_plus:0.);
    const double minus=m.transmission_minus*incident_minus+(emit?m.source_minus:0.);
    const double intensity=plus+minus,parallel=plus-minus;
    Vec4 result{intensity,0,0,0};
    for(int i=0;i<3;++i)
        result[i+1]=parallel*m.axis[i]+m.perp_cos*perp[i]+(emit?m.source_perp[i]:0.);
    return result;
}
// Half the difference of the two source integrals, evaluated without
// subtracting nearly equal values: -integral_0^1 exp(-tau*t)sinh(delta*t)dt.
// On the compact |tau|<=5, delta<=1/4 domain, 16-point Gauss-Legendre
// integrates the smooth function to binary64 precision. At larger |tau|
// use the analytic, cancellation-safe exponential identity.
double thin_source_difference(double tau,double delta,double plus_depth,
                              const ModeIntegrals& minus) {
    if(delta==0.) return 0.;
    if(std::abs(tau)>5.) {
        return (minus.transmission*(-std::expm1(-2*delta))-2*delta*minus.source_path)/plus_depth*0.5;
    }
    constexpr std::array<double,8> x{.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,
        .755404408355003,.8656312023878318,.9445750230732326,.9894009349916499};
    constexpr std::array<double,8> w{.1894506104550685,.1826034150449236,.1691565193950025,.1495959888165767,
        .1246289712555339,.09515851168249278,.06225352393864789,.02715245941175409};
    double sum=0.;
    for(int i=0;i<8;++i) {
        const double lo=(1-x[i])/2,hi=(1+x[i])/2;
        sum+=w[i]*(std::exp(-tau*lo)*std::sinh(delta*lo)+std::exp(-tau*hi)*std::sinh(delta*hi));
    }
    return -.5*sum;
}
// Integral of the cosine decrement for a Faraday source. Direct
// subtraction of the scalar and complex integrals would round away a
// weak second-order rotation of a large source.
double integrated_cosine_decrement(double tau,double angle,double scalar_integral,
                                   double cosine_integral,double decay) {
    if(angle==0.)return 0.;
    if(std::abs(tau)>5.) {
        const double h=std::hypot(tau,angle),x=tau/h,y=angle/h,scaled_decay=decay/h;
        const double hs=std::sin(angle/2);
        return y*y*scalar_integral-x*scaled_decay*2*hs*hs-y*scaled_decay*std::sin(angle);
    }
    if(std::abs(angle)>=0.25)return scalar_integral-cosine_integral;
    constexpr std::array<double,8> x{.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,
        .755404408355003,.8656312023878318,.9445750230732326,.9894009349916499};
    constexpr std::array<double,8> w{.1894506104550685,.1826034150449236,.1691565193950025,.1495959888165767,
        .1246289712555339,.09515851168249278,.06225352393864789,.02715245941175409};
    const auto sample=[&](double t){const double hs=std::sin(angle*t/2);return std::exp(-tau*t)*hs*hs;};
    double sum=0.;
    for(int i=0;i<8;++i)sum+=w[i]*(sample((1-x[i])/2)+sample((1+x[i])/2));
    return sum;
}
// Half-mode source average minus the scalar source integral, i.e.
// integral exp(-tau*t)*(cosh(delta*t)-1)dt. Use a stable hyperbolic
// increment for weak dichroism, instead of subtracting two averages.
double integrated_cosh_increment(double tau,double delta,double scalar_integral,double decay) {
    if(delta==0.)return 0.;
    if(std::abs(tau)>5.) {
        const double r=delta/tau,scaled_decay=decay/tau,sh=std::sinh(delta/2);
        return (r*r*scalar_integral-scaled_decay*2*sh*sh-r*scaled_decay*std::sinh(delta))/(1-r*r);
    }
    constexpr std::array<double,8> x{.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,
        .755404408355003,.8656312023878318,.9445750230732326,.9894009349916499};
    constexpr std::array<double,8> w{.1894506104550685,.1826034150449236,.1691565193950025,.1495959888165767,
        .1246289712555339,.09515851168249278,.06225352393864789,.02715245941175409};
    const auto sample=[&](double t){const double sh=std::sinh(delta*t/2);return std::exp(-tau*t)*sh*sh;};
    double sum=0.;
    for(int i=0;i<8;++i)sum+=w[i]*(sample((1-x[i])/2)+sample((1+x[i])/2));
    return sum;
}
StokesStep commuting_step(const PolarizedCoefficients& c,double path,double d,double f) {
    ModalStokesStep m;
    const double delta=checked_product(d,path);
    m.half_modes=delta>0.25;
    m.pure_faraday=d==0.;
    const Vec3 dich{c.alpha[1],c.alpha[2],c.alpha[3]};
    const Vec3 j{c.j[1],c.j[2],c.j[3]};
    if(d>0.) for(int i=0;i<3;++i)m.axis[i]=dich[i]/d;
    else if(f>0.) for(int i=0;i<3;++i)m.axis[i]=c.rho[i]/f;
    else m.axis={1.,0.,0.};
    const double tau=checked_product(c.alpha[0],path);
    const double angle=checked_product(f,path);
    int exponent{};
    m.scaled_norm=std::frexp(m.pure_faraday?f:d,&exponent);
    for(int i=0;i<3;++i)m.scaled_axis[i]=std::ldexp(m.pure_faraday?c.rho[i]:dich[i],-exponent);
    if(std::abs(angle)>1e8) throw std::runtime_error("Faraday phase exceeds verified numerical domain");
    // Form the weak eigenvalue before multiplication; subtracting large
    // rounded optical depths destroys a nearly transparent mode.
    const double plus_depth=checked_product(c.alpha[0]+d,path),minus_depth=checked_product(weak_absorption(c.alpha,d),path);
    const auto plus=modes(plus_depth),minus=modes(minus_depth);
    const double jpar=dot3(j,m.axis);
    if(m.half_modes) {
        m.transmission_plus=plus.transmission;m.transmission_minus=minus.transmission;
        const auto [source_plus,source_minus]=half_amplitudes(c.j,jpar,perpendicular(m,j));
        m.source_plus=checked_product(checked_product(source_plus,path),plus.source_path);
        m.source_minus=checked_product(checked_product(source_minus,path),minus.source_path);
    } else {
        m.transmission_plus=0.5*plus.transmission+0.5*minus.transmission;
        m.transmission_minus=0.5*minus.transmission*std::expm1(-2*delta);
        const double avg=0.5*plus.source_path+0.5*minus.source_path;
        const double diff=thin_source_difference(tau,delta,plus_depth,minus);
        m.source_plus=checked_product(std::fma(diff,jpar,avg*c.j[0]),path);
        m.source_minus=checked_product(std::fma(diff,c.j[0],avg*jpar),path);
    }
    const double decay=std::exp(-tau);
    m.perp_cos=decay*std::cos(angle);m.perp_sin=decay*std::sin(angle);
    std::complex<double> integrated;
    const std::complex<double> z{-tau,angle};
    if(std::abs(z)<1e-4){
        integrated=1.;
        std::complex<double> term=1.;
        for (int i=1;i<=12;++i) {term*=z/static_cast<double>(i+1);integrated+=term;}
    } else {
        // exp(z)-1 with cancellation-resistant real component.
        const double hs=std::sin(angle/2);
        integrated=std::complex<double>{std::expm1(-tau)*std::cos(angle)-2*hs*hs,
            decay*std::sin(angle)}/z;
    }
    if(m.pure_faraday) {
        const double hs=std::sin(angle/2);
        m.perp_delta=decay*(2*hs*hs);
        const auto cross=normalized_cross(m,j),double_cross=normalized_cross(m,cross);
        const double decrement=integrated_cosine_decrement(tau,angle,plus.source_path,integrated.real(),decay);
        for(int i=0;i<3;++i)
            m.source_perp[i]=checked_product(std::fma(decrement,double_cross[i],
                   std::fma(integrated.imag(),cross[i],plus.source_path*j[i])),path);
    } else if(!m.half_modes) {
        const auto scalar=modes(tau);
        const double sh=std::sinh(delta/2);
        m.perp_delta=decay*(2*sh*sh);
        const double diff=thin_source_difference(tau,delta,plus_depth,minus);
        const double inc=integrated_cosh_increment(tau,delta,scalar.source_path,decay);
        const double source_inc=std::fma(inc,jpar,diff*c.j[0]);
        for(int i=0;i<3;++i)
            m.source_perp[i]=checked_product(std::fma(source_inc,m.axis[i],scalar.source_path*j[i]),path);
    } else {
        const auto jp=perpendicular(m,j);
        const double source_path=modes(tau).source_path;
        for(int i=0;i<3;++i)m.source_perp[i]=checked_product(source_path*jp[i],path);
    }
    StokesStep result;
    result.modal=m;
    result.emission=modal_action(m,{},true);
    for(int j=0;j<4;++j){
        Vec4 unit{};unit[j]=1;
        const auto output=modal_action(m,unit,false);
        for(int i=0;i<4;++i)result.attenuation[i][j]=output[i];
    }
    return result;
}

}  // namespace

bool in_stokes_cone(const Vec4& stokes, double relative_tolerance) {
    if (!std::isfinite(relative_tolerance) || relative_tolerance < 0.0) return false;
    for (double v : stokes) if (!std::isfinite(v)) return false;
    if (stokes[0] < 0.0) return false;
    const double p = std::hypot(stokes[1], stokes[2], stokes[3]);
    // Avoid adding tiny absolute tolerances to intensities expressed in cgs.
    return std::isfinite(p) && (p <= stokes[0] ||
        (p - stokes[0]) <= relative_tolerance * stokes[0]);
}

StokesStep polarized_step(const PolarizedCoefficients& c, double path,
                          PolarizedDomain domain) {
    validate(c, path, domain);
    const double d=std::hypot(c.alpha[1],c.alpha[2],c.alpha[3]);
    const double f=std::hypot(c.rho[0],c.rho[1],c.rho[2]);
    if(path==0. || (d==0. && f==0.)) {
        const auto scalar=modes(checked_product(c.alpha[0],path));
        StokesStep result;
        for(int i=0;i<4;++i) {
            result.attenuation[i][i]=scalar.transmission;
            result.emission[i]=checked_product(checked_product(c.j[i],path),scalar.source_path);
        }
        return result;
    }
    if (d==0. || f==0.) return commuting_step(c,path,d,f);
    // Noncommuting propagation retains the dense exponential path. Bound
    // attenuation conditioning and squaring error instead of accepting
    // arbitrary depths with a potentially cancelled polarization mode.
    if (checked_product(d,path)>12. || checked_product(f,path)>1e4)
        throw std::runtime_error("noncommuting polarized depth exceeds verified numerical domain");
    // Augmented matrix [ -K*path, j*path ; 0, 0 ]; normalization of the
    // source column does not alter attenuation or the physical error scale.
    Mat5 a{};
    const auto& al = c.alpha;
    const auto& rho = c.rho;
    const Mat4 k{{
        {{al[0], al[1], al[2], al[3]}},
        {{al[1], al[0], rho[2], -rho[1]}},
        {{al[2], -rho[2], al[0], rho[0]}},
        {{al[3], rho[1], -rho[0], al[0]}}
    }};
    double emission_scale = 0.0;
    Vec4 source{};
    for (int i = 0; i < 4; ++i) {
        source[i] = checked_product(c.j[i], path);
        emission_scale = std::max(emission_scale, std::abs(source[i]));
        for (int j = 0; j < 4; ++j) a[i][j] = checked_product(-k[i][j], path);
    }
    if (emission_scale > 0.0)
        for (int i = 0; i < 4; ++i) a[i][4] = source[i] / emission_scale;
    const Mat5 e = exponential(a);
    StokesStep result;
    for (int i = 0; i < 4; ++i) {
        result.emission[i] = checked_product(e[i][4], emission_scale);
        for (int j = 0; j < 4; ++j) result.attenuation[i][j] = e[i][j];
    }
    return result;
}

Vec4 apply_stokes_step(const StokesStep& step, const Vec4& incident) {
    require_finite_vector(incident);
    if(step.modal) {
        const auto result=modal_action(*step.modal,incident,true);
        for(double v:result) if(!std::isfinite(v)) throw std::runtime_error("nonfinite emergent Stokes vector");
        return result;
    }
    Vec4 result = matvec(step.attenuation, incident);
    for (int i = 0; i < 4; ++i) {
        result[i] += step.emission[i];
        if (!std::isfinite(result[i])) throw std::runtime_error("nonfinite emergent Stokes vector");
    }
    return result;
}

Vec4 integrate_polarized_slab(const PolarizedCoefficients& c, double path,
                              const Vec4& incident, PolarizedDomain domain) {
    if (domain == PolarizedDomain::passive_physical && !in_stokes_cone(incident))
        throw std::invalid_argument("nonphysical incident Stokes vector");
    const Vec4 result = apply_stokes_step(polarized_step(c, path, domain), incident);
    if (domain == PolarizedDomain::passive_physical && !in_stokes_cone(result, 1e-8))
        throw std::runtime_error("polarized integration violated the physical Stokes cone");
    return result;
}

Vec4 rotate_stokes_basis(const Vec4& s, double psi) {
    require_finite_vector(s);
    if (!std::isfinite(psi)) throw std::invalid_argument("basis angle must be finite");
    const double angle = 2.0 * std::remainder(psi, std::acos(-1.0));
    const double c = std::cos(angle), a = std::sin(angle);
    return {s[0], c*s[1] + a*s[2], -a*s[1] + c*s[2], s[3]};
}

PolarizedCoefficients rotate_polarized_basis(const PolarizedCoefficients& coeffs,
                                            double psi) {
    const Vec4 rho = rotate_stokes_basis({0.0, coeffs.rho[0], coeffs.rho[1], coeffs.rho[2]}, psi);
    auto a=rotate_stokes_basis(coeffs.alpha,psi);
    const auto weak=[](const Vec4& v){return weak_absorption(v,std::hypot(v[1],v[2],v[3]));};
    // An exact orthogonal screen rotation preserves the passive cone.
    // For a known valid input, round the rotated Q/U inward by at most a
    // few ulps if binary64 trig/multiply rounding crossed that boundary.
    // Do not repair an originally active input or relax the slab guard.
    // This is only representation roundoff, not a physical change in I/V.
    if(weak(coeffs.alpha)>=0. && weak(a)<0.) {
        if(-weak(a)>8*std::numeric_limits<double>::epsilon()*a[0])
            throw std::runtime_error("absorption cone drift in screen rotation");
        for(int i=0;i<8&&weak(a)<0.;++i) {
            a[1]=std::nextafter(a[1],0.);
            a[2]=std::nextafter(a[2],0.);
        }
        if(weak(a)<0.)throw std::runtime_error("unresolved absorption cone rotation roundoff");
    }
    return {rotate_stokes_basis(coeffs.j, psi), a, {rho[1], rho[2], rho[3]}};
}
}  // namespace simularity
