#include "simularity/thermal_table.hpp"
#include "simularity/synchrotron.hpp"
#include "simularity/transfer_units.hpp"
#include "thermal_table_data.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace simularity {
namespace {
using Coordinates = std::array<double,3>;
constexpr double pi = 3.1415926535897932384626433832795;
Coordinates coordinates(double theta, double ratio, double sine) {
    if (!std::isfinite(theta) || !std::isfinite(ratio) || !std::isfinite(sine)
        || theta <= 0 || ratio <= 0 || sine < 0 || sine > 1)
        throw std::invalid_argument("require positive finite theta_e, nu/nu_c and pitch sine in [0, 1]");
    return {theta, ratio, std::asin(sine) * 180.0 / pi};
}
bool inside(const Coordinates& c) {
    for (int i=0; i<3; ++i) {
        double lo=table_data::bounds[i][0], hi=table_data::bounds[i][1];
        if (c[i] < lo-1e-12*std::max(1.,std::abs(lo)) ||
            c[i] > hi+1e-12*std::max(1.,std::abs(hi))) return false;
    }
    return true;
}
struct Weights { int i; std::array<double,4> w; };
Weights weights(int n, double lo, double hi, double x) {
    double step = (hi-lo)/(n-1);
    // Mirrors searchsorted(side=left)-2, including mathematical grid points.
    int i=std::clamp(static_cast<int>(std::ceil((x-lo)/step))-2,0,n-4);
    double p=(x-(lo+i*step))/step;
    Weights result{i,{}};
    for (int j=0;j<4;++j) {
        result.w[j]=1.;
        for (int k=0;k<4;++k) if(j!=k) result.w[j]*=(p-k)/static_cast<double>(j-k);
    }
    return result;
}
}
std::string_view thermal_fit_status(double theta, double ratio, double sine) {
    auto c=coordinates(theta,ratio,sine);
    if(inside(c)) return "table";
    if(sine==0) return "unsupported_angle";
    return std::log(theta)<-0.2*(std::log(ratio)-std::log(sine)) ? "cold_risk" : "approximate_fit";
}
double thermal_table_log_coefficient(double theta, double ratio, double sine) {
    auto c=coordinates(theta,ratio,sine);
    if(!inside(c)) throw std::invalid_argument("thermal coefficient outside validated numerical table domain");
    for(int i=0;i<3;++i) c[i]=std::clamp(c[i],table_data::bounds[i][0],table_data::bounds[i][1]);
    auto a=weights(table_data::t_count,std::log(table_data::grid_bounds[0][0]),std::log(table_data::grid_bounds[0][1]),std::log(c[0]));
    double v=0;
    for(int i=0;i<4;++i) {
        int it=a.i+i;
        bool fine=it<table_data::fine_count;
        const auto& dims = fine ? table_data::fine_shape : table_data::coarse_shape;
        int nr=dims[0], na=dims[1];
        const auto& bounds = fine ? table_data::fine_bounds : table_data::coarse_bounds;
        auto b=weights(nr,bounds[0][0],bounds[0][1],c[1]);
        auto d=weights(na,bounds[1][0],bounds[1][1],c[2]);
        int offset = fine ? it*nr*na : table_data::fine_count*table_data::fine_shape[0]*table_data::fine_shape[1]+(it-table_data::fine_count)*nr*na;
        double plane=0;
        for(int j=0;j<4;++j) for(int k=0;k<4;++k) {
            auto index=offset+(b.i+j)*na+d.i+k;
            plane+=b.w[j]*d.w[k]*table_data::log_values[index]/table_data::scale;
        }
        v+=a.w[i]*plane;
    }
    return v;
}
std::pair<double,double> thermal_table_coefficients(double nu, double ne, double theta, double B, double sine) {
    if(!std::isfinite(nu)||!std::isfinite(ne)||!std::isfinite(theta)||!std::isfinite(B)||!std::isfinite(sine))
        throw std::invalid_argument("thermal table parameters must be finite");
    if(nu<=0 || ne<0 || B<=0)
        throw std::invalid_argument("require positive frequency and field and nonnegative density");
    double nc=cyclotron_frequency_hz(B);
    double logj=thermal_table_log_coefficient(theta,nu/nc,sine);
    double j=ne*kEEsu*kEEsu*nc/kCCmS*std::exp(logj);
    double brightness=planck_nu(nu,electron_temperature_k(theta));
    if(!std::isfinite(j)||!std::isfinite(brightness)||brightness<=0)
        throw std::invalid_argument("thermal table physical coefficient not representable");
    double alpha=j/brightness;
    if(!std::isfinite(alpha)) throw std::invalid_argument("thermal table absorption not representable");
    return {j,alpha};
}
}
