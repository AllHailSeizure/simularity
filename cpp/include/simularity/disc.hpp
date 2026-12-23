#pragma once

#include "simularity/geometry.hpp"

namespace simularity {

double r_isco(double M, double a_star);
void require_uncharged_kerr(double charge);
void require_spin(double a_star);

struct CircularVelocity {
    double u_t;
    double u_phi;
};

CircularVelocity circular_equatorial_velocity(double M, double a, double r);
Vec4 ks_disc_four_velocity(const Geometry& geometry, double x, double y);

struct ThinDisc {
    double M;
    double a_star;
    double r_out;
    double charge = 0.0;

    ThinDisc(double M, double a_star, double r_out, double charge = 0.0);

    double a() const { return a_star * M; }
    double r_isco() const { return simularity::r_isco(M, a_star); }
    Geometry geometry() const { return Geometry(M, a(), 0.0); }
};

}  // namespace simularity
