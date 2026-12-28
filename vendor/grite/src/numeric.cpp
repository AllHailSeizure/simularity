#include "simularity/numeric.hpp"

#include <algorithm>
#include <cmath>

namespace simularity {

double rms_norm(const double* values, int n) {
    if (n <= 0) {
        return 0.0;
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += values[i] * values[i];
    }
    return std::sqrt(sum / static_cast<double>(n));
}

double effective_rtol(double rtol) { return std::max(rtol, kRtolFloor); }

double brentq(
    const std::function<double(double)>& f,
    double xa,
    double xb,
    double xtol,
    double rtol,
    int maxiter
) {
    double fa = f(xa);
    double fb = f(xb);
    if (fa == 0.0) {
        return xa;
    }
    if (fb == 0.0) {
        return xb;
    }
    if (fa * fb > 0.0) {
        throw std::runtime_error("brentq: root is not bracketed");
    }
    double a = xa;
    double b = xb;
    double c = xa;
    double fc = fa;
    double d = xb - xa;
    double e = d;
    for (int iter = 0; iter < maxiter; ++iter) {
        if (fb * fc > 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if (std::fabs(fc) < std::fabs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const double tol = 2.0 * rtol * std::fabs(b) + 0.5 * xtol;
        const double m = 0.5 * (c - b);
        if (std::fabs(m) <= tol || fb == 0.0) {
            return b;
        }
        if (std::fabs(e) >= tol && std::fabs(fa) > std::fabs(fb)) {
            const double s = fb / fa;
            double p;
            double q;
            if (a == c) {
                p = 2.0 * m * s;
                q = 1.0 - s;
            } else {
                const double qq = fa / fc;
                const double r = fb / fc;
                p = s * (2.0 * m * qq * (qq - r) - (b - a) * (r - 1.0));
                q = (qq - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) {
                q = -q;
            } else {
                p = -p;
            }
            if (2.0 * p < std::min(3.0 * m * q - std::fabs(tol * q), std::fabs(e * q))) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        } else {
            d = m;
            e = m;
        }
        a = b;
        fa = fb;
        if (std::fabs(d) > tol) {
            b += d;
        } else {
            b += (m > 0.0 ? tol : -tol);
        }
        fb = f(b);
    }
    return b;
}

}  // namespace simularity
