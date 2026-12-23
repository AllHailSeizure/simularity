#pragma once

#include "simularity/dop853.hpp"
#include "simularity/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace simularity {
namespace dop853_detail {

inline constexpr double kSafety = 0.9;
inline constexpr double kMinFactor = 0.2;
inline constexpr double kMaxFactor = 10.0;

// Hairer–Nørsett–Wanner / SciPy DOP853 Butcher tableau.
inline constexpr double C[16] = {
    0.0,
    0.526001519587677318785587544488e-01,
    0.789002279381515978178381316732e-01,
    0.118350341907227396726757197510,
    0.281649658092772603273242802490,
    0.333333333333333333333333333333,
    0.25,
    0.307692307692307692307692307692,
    0.651282051282051282051282051282,
    0.6,
    0.857142857142857142857142857142,
    1.0,
    1.0,
    0.1,
    0.2,
    0.777777777777777777777777777778,
};

inline constexpr double A[16][16] = {
    {},
    {5.26001519587677318785587544488e-2},
    {1.97250569845378994544595329183e-2, 5.91751709536136983633785987549e-2},
    {2.95875854768068491816892993775e-2, 0.0, 8.87627564304205475450678981324e-2},
    {2.41365134159266685502369798665e-1, 0.0, -8.84549479328286085344864962717e-1,
     9.24834003261792003115737966543e-1},
    {3.7037037037037037037037037037e-2, 0.0, 0.0, 1.70828608729473871279604482173e-1,
     1.25467687566822425016691814123e-1},
    {3.7109375e-2, 0.0, 0.0, 1.70252211019544039314978060272e-1, 6.02165389804559606850219397283e-2,
     -1.7578125e-2},
    {3.70920001185047927108779319836e-2, 0.0, 0.0, 1.70383925712239993810214054705e-1,
     1.07262030446373284651809199168e-1, -1.53194377486244017527936158236e-2,
     8.27378916381402288758473766002e-3},
    {6.24110958716075717114429577812e-1, 0.0, 0.0, -3.36089262944694129406857109825,
     -8.68219346841726006818189891453e-1, 2.75920996994467083049415600797e1,
     2.01540675504778934086186788979e1, -4.34898841810699588477366255144e1},
    {4.77662536438264365890433908527e-1, 0.0, 0.0, -2.48811461997166764192642586468,
     -5.90290826836842996371446475743e-1, 2.12300514481811942347288949897e1,
     1.52792336328824235832596922938e1, -3.32882109689848629194453265587e1,
     -2.03312017085086261358222928593e-2},
    {-9.3714243008598732571704021658e-1, 0.0, 0.0, 5.18637242884406370830023853209,
     1.09143734899672957818500254654, -8.14978701074692612513997267357,
     -1.85200656599969598641566180701e1, 2.27394870993505042818970056734e1,
     2.49360555267965238987089396762, -3.0467644718982195003823669022},
    {2.27331014751653820792359768449, 0.0, 0.0, -1.05344954667372501984066689879e1,
     -2.00087205822486249909675718444, -1.79589318631187989172765950534e1,
     2.79488845294199600508499808837e1, -2.85899827713502369474065508674,
     -8.87285693353062954433549289258, 1.23605671757943030647266201528e1,
     6.43392746015763530355970484046e-1},
    {5.42937341165687622380535766363e-2, 0.0, 0.0, 0.0, 0.0, 4.45031289275240888144113950566,
     1.89151789931450038304281599044, -5.8012039600105847814672114227,
     3.1116436695781989440891606237e-1, -1.52160949662516078556178806805e-1,
     2.01365400804030348374776537501e-1, 4.47106157277725905176885569043e-2},
    {5.61675022830479523392909219681e-2, 0.0, 0.0, 0.0, 0.0, 0.0, 2.53500210216624811088794765333e-1,
     -2.46239037470802489917441475441e-1, -1.24191423263816360469010140626e-1,
     1.5329179827876569731206322685e-1, 8.20105229563468988491666602057e-3,
     7.56789766054569976138603589584e-3, -8.298e-3},
    {3.18346481635021405060768473261e-2, 0.0, 0.0, 0.0, 0.0, 2.83009096723667755288322961402e-2,
     5.35419883074385676223797384372e-2, -5.49237485713909884646569340306e-2, 0.0, 0.0,
     -1.08347328697249322858509316994e-4, 3.82571090835658412954920192323e-4,
     -3.40465008687404560802977114492e-4, 1.41312443674632500278074618366e-1},
    {-4.28896301583791923408573538692e-1, 0.0, 0.0, 0.0, 0.0, -4.69762141536116384314449447206,
     7.68342119606259904184240953878, 4.06898981839711007970213554331,
     3.56727187455281109270669543021e-1, 0.0, 0.0, 0.0, -1.39902416515901462129418009734e-3,
     2.9475147891527723389556272149, -9.15095847217987001081870187138},
};

inline constexpr double E3[13] = {
    5.42937341165687622380535766363e-2 - 0.244094488188976377952755905512,
    0.0,
    0.0,
    0.0,
    0.0,
    4.45031289275240888144113950566,
    1.89151789931450038304281599044,
    -5.8012039600105847814672114227,
    3.1116436695781989440891606237e-1 - 0.733846688281611857341361741547,
    -1.52160949662516078556178806805e-1,
    2.01365400804030348374776537501e-1,
    4.47106157277725905176885569043e-2 - 0.220588235294117647058823529412e-1,
    0.0,
};

inline constexpr double E5[13] = {
    0.1312004499419488073250102996e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    -0.1225156446376204440720569753e+1,
    -0.4957589496572501915214079952,
    0.1664377182454986536961530415e+1,
    -0.3503288487499736816886487290,
    0.3341791187130174790297318841,
    0.8192320648511571246570742613e-1,
    -0.2235530786388629525884427845e-1,
    0.0,
};

inline constexpr double D[4][16] = {
    {-0.84289382761090128651353491142e+1, 0.0, 0.0, 0.0, 0.0, 0.56671495351937776962531783590,
     -0.30689499459498916912797304727e+1, 0.23846676565120698287728149680e+1,
     0.21170345824450282767155149946e+1, -0.87139158377797299206789907490,
     0.22404374302607882758541771650e+1, 0.63157877876946881815570249290,
     -0.88990336451333310820698117400e-1, 0.18148505520854727256656404962e+2,
     -0.91946323924783554000451984436e+1, -0.44360363875948939664310572000e+1},
    {0.10427508642579134603413151009e+2, 0.0, 0.0, 0.0, 0.0, 0.24228349177525818288430175319e+3,
     0.16520045171727028198505394887e+3, -0.37454675472269020279518312152e+3,
     -0.22113666853125306036270938578e+2, 0.77334326684722638389603898808e+1,
     -0.30674084731089398182061213626e+2, -0.93321305264302278729567221706e+1,
     0.15697238121770843886131091075e+2, -0.31139403219565177677282850411e+2,
     -0.93529243588444783865713862664e+1, 0.35816841486394083752465898540e+2},
    {0.19985053242002433820987653617e+2, 0.0, 0.0, 0.0, 0.0, -0.38703730874935176555105901742e+3,
     -0.18917813819516756882830838328e+3, 0.52780815920542364900561016686e+3,
     -0.11573902539959630126141871134e+2, 0.68812326946963000169666922661e+1,
     -0.10006050966910838403183860980e+1, 0.77771377980534432092869265740,
     -0.27782057523535084065932004339e+1, -0.60196695231264120758267380846e+2,
     0.84320405506677161018159903784e+2, 0.11992291136182789328035130030e+2},
    {-0.25693933462703749003312586129e+2, 0.0, 0.0, 0.0, 0.0, -0.15418974869023643374053993627e+3,
     -0.23152937917604549567536039109e+3, 0.35763911791061412378285349910e+3,
     0.93405324183624310003907691704e+2, -0.37458323136451633156875139351e+2,
     0.10409964950896230045147246184e+3, 0.29840293426660503123344363579e+2,
     -0.43533456590011143754432175058e+2, 0.96324553959188282948394950600e+2,
     -0.39177261675615439165231486172e+2, -0.14972683625798562581422125276e+3},
};

struct Budget {
    int nfev = 0;
    int nfev_max = 0;
};

inline void eval_rhs(const OdeRhs& fun, double t, const double* y, double* f, int n, Budget& budget) {
    budget.nfev += 1;
    if (budget.nfev > budget.nfev_max) {
        throw std::runtime_error("field-evaluation budget exhausted");
    }
    fun(t, y, f);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(f[i])) {
            throw std::runtime_error("right-hand side returned a non-finite value");
        }
    }
}

inline double select_initial_step(
    const OdeRhs& fun,
    double t0,
    const std::vector<double>& y0,
    const std::vector<double>& f0,
    double t_bound,
    double max_step,
    double rtol,
    double atol,
    Budget& budget
) {
    const int n = static_cast<int>(y0.size());
    const double interval = std::fabs(t_bound - t0);
    if (interval == 0.0) {
        return 0.0;
    }
    std::vector<double> scale(n);
    std::vector<double> tmp(n);
    for (int i = 0; i < n; ++i) {
        scale[i] = atol + std::fabs(y0[i]) * rtol;
        tmp[i] = y0[i] / scale[i];
    }
    const double d0 = rms_norm(tmp.data(), n);
    for (int i = 0; i < n; ++i) {
        tmp[i] = f0[i] / scale[i];
    }
    const double d1 = rms_norm(tmp.data(), n);
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    h0 = std::min(h0, interval);
    std::vector<double> y1(n);
    std::vector<double> f1(n);
    for (int i = 0; i < n; ++i) {
        y1[i] = y0[i] + h0 * f0[i];
    }
    eval_rhs(fun, t0 + h0, y1.data(), f1.data(), n, budget);
    for (int i = 0; i < n; ++i) {
        tmp[i] = (f1[i] - f0[i]) / scale[i];
    }
    const double d2 = rms_norm(tmp.data(), n) / h0;
    double h1;
    if (d1 <= 1e-15 && d2 <= 1e-15) {
        h1 = std::max(1e-6, h0 * 1e-3);
    } else {
        h1 = std::pow(0.01 / std::max(d1, d2), 1.0 / (kDop853ErrorOrder + 1));
    }
    return std::min({100.0 * h0, h1, interval, max_step});
}

inline bool event_active(double g, double g_new, double direction) {
    const bool up = (g <= 0.0) && (g_new >= 0.0);
    const bool down = (g >= 0.0) && (g_new <= 0.0);
    if (direction > 0.0) {
        return up;
    }
    if (direction < 0.0) {
        return down;
    }
    return up || down;
}

inline bool nearly_same_root(double a, double b) {
    return std::fabs(a - b) <= 1e-14 * std::max({1.0, std::fabs(a), std::fabs(b)});
}

// Classify an exact sampled zero from the neighbouring event values.
// A missing neighbour is treated as unknown so start and end samples still
// use the one-sided approach or departure. Tangencies that return to the
// same side are rejected for every direction.
inline bool exact_zero_active(
    bool have_before,
    double g_before,
    bool have_after,
    double g_after,
    double direction
) {
    bool up = false;
    bool down = false;
    if (have_before && have_after) {
        up = (g_before < 0.0 && g_after >= 0.0) || (g_before <= 0.0 && g_after > 0.0);
        down = (g_before > 0.0 && g_after <= 0.0) || (g_before >= 0.0 && g_after < 0.0);
    } else if (have_after) {
        up = g_after > 0.0;
        down = g_after < 0.0;
    } else if (have_before) {
        up = g_before < 0.0;
        down = g_before > 0.0;
    }
    if (direction > 0.0) {
        return up;
    }
    if (direction < 0.0) {
        return down;
    }
    return up || down;
}

}  // namespace dop853_detail

inline std::vector<double> dense_event_roots(
    const DenseSegment& segment,
    const EventSpec& event,
    int samples
) {
    using namespace dop853_detail;
    std::vector<double> roots;
    if (segment.n <= 0 || !(segment.t > segment.t_old) || samples < 2) {
        return roots;
    }
    std::vector<double> y_left(static_cast<size_t>(segment.n));
    std::vector<double> y_right(static_cast<size_t>(segment.n));
    const double span = segment.t - segment.t_old;
    segment.evaluate(segment.t_old, y_left.data());
    double g_left = event.fn(segment.t_old, y_left.data());
    bool have_before = false;
    double g_before = 0.0;
    auto record_root = [&](double root) {
        if (roots.empty() || !nearly_same_root(roots.back(), root)) {
            roots.push_back(root);
        }
    };
    for (int i = 1; i < samples; ++i) {
        const double t_right =
            segment.t_old + span * (static_cast<double>(i) / static_cast<double>(samples - 1));
        segment.evaluate(t_right, y_right.data());
        const double g_right = event.fn(t_right, y_right.data());
        const double t_left =
            segment.t_old + span * (static_cast<double>(i - 1) / static_cast<double>(samples - 1));
        if (g_left == 0.0) {
            if (exact_zero_active(have_before, g_before, true, g_right, event.direction)) {
                record_root(t_left);
            }
        } else if (g_right == 0.0) {
            // Defer an exact zero on the right sample so the next neighbour,
            // or the final-endpoint branch, can classify the local crossing.
        } else if (event_active(g_left, g_right, event.direction)) {
            try {
                const double root = brentq(
                    [&](double te) {
                        std::vector<double> ye(static_cast<size_t>(segment.n));
                        segment.evaluate(te, ye.data());
                        return event.fn(te, ye.data());
                    },
                    t_left,
                    t_right
                );
                record_root(root);
            } catch (const std::exception&) {
            }
        }
        have_before = true;
        g_before = g_left;
        g_left = g_right;
        y_left.swap(y_right);
    }
    if (g_left == 0.0
        && exact_zero_active(have_before, g_before, false, 0.0, event.direction)) {
        record_root(segment.t);
    }
    return roots;
}

inline void DenseSegment::evaluate(double t_eval, double* y_out) const {
    const double h = t - t_old;
    const double x = (h == 0.0) ? 0.0 : (t_eval - t_old) / h;
    for (int j = 0; j < n; ++j) {
        y_out[j] = 0.0;
    }
    for (int i = 6; i >= 0; --i) {
        for (int j = 0; j < n; ++j) {
            y_out[j] += F[i * n + j];
        }
        if ((6 - i) % 2 == 0) {
            for (int j = 0; j < n; ++j) {
                y_out[j] *= x;
            }
        } else {
            for (int j = 0; j < n; ++j) {
                y_out[j] *= (1.0 - x);
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        y_out[j] += y_old[j];
    }
}

template <class Observer>
Dop853Result integrate_dop853(
    const OdeRhs& fun,
    double t0,
    const std::vector<double>& y0,
    const Dop853Options& options,
    const std::vector<EventSpec>& events,
    Observer& observer
) {
    using namespace dop853_detail;
    Dop853Result result;
    const int n = static_cast<int>(y0.size());
    result.y = y0;
    result.t = t0;
    if (n <= 0) {
        result.failure = "state must be non-empty";
        return result;
    }
    if (!std::isfinite(t0) || !std::isfinite(options.t_bound) || !std::isfinite(options.rtol)
        || !std::isfinite(options.atol) || options.rtol < 0.0 || options.atol < 0.0) {
        result.failure = "integrator inputs must be finite";
        return result;
    }
    for (double v : y0) {
        if (!std::isfinite(v)) {
            result.failure = "initial state must be finite";
            return result;
        }
    }
    if (options.max_step <= 0.0) {
        result.failure = "max_step must be positive";
        return result;
    }
    const double t_bound = options.t_bound;
    if (t_bound < t0) {
        result.failure = "DOP853 currently integrates forward in the independent variable";
        return result;
    }
    const double rtol = effective_rtol(options.rtol);
    const double atol = options.atol;
    Budget budget{0, options.nfev_max};
    std::vector<double> y = y0;
    std::vector<double> f(n);
    std::vector<double> y_new(n);
    std::vector<double> f_new(n);
    std::vector<double> y_stage(n);
    std::vector<double> K(16 * n, 0.0);
    auto krow = [&](int s) { return K.data() + s * n; };

    try {
        eval_rhs(fun, t0, y.data(), f.data(), n, budget);
        double h_abs = select_initial_step(
            fun, t0, y, f, t_bound, options.max_step, rtol, atol, budget
        );
        double t = t0;
        result.t_history.push_back(t);
        result.y_history.push_back(y);
        if (options.emit_initial) {
            observer.accepted_step(t, y.data(), n, 0.0);
        }

        std::vector<double> g(events.size());
        std::vector<double> g_new(events.size());
        for (size_t i = 0; i < events.size(); ++i) {
            g[i] = events[i].fn(t, y.data());
        }

        const double error_exponent = -1.0 / (kDop853ErrorOrder + 1);
        bool finished = false;
        while (!finished) {
            if (t >= t_bound) {
                finished = true;
                break;
            }
            const double min_step =
                10.0 * std::fabs(std::nextafter(t, std::numeric_limits<double>::infinity()) - t);
            double h_use = h_abs;
            if (h_use > options.max_step) {
                h_use = options.max_step;
            } else if (h_use < min_step) {
                h_use = min_step;
            }

            bool accepted = false;
            bool rejected = false;
            double h = 0.0;
            while (!accepted) {
                if (h_use < min_step) {
                    result.success = false;
                    result.failure = "step size underflow";
                    result.t = t;
                    result.y = y;
                    result.nfev = budget.nfev;
                    return result;
                }
                h = h_use;
                double t_new = t + h;
                if (t_new > t_bound) {
                    t_new = t_bound;
                    h = t_new - t;
                    h_use = h;
                }

                for (int i = 0; i < n; ++i) {
                    krow(0)[i] = f[i];
                }
                for (int s = 1; s < kDop853Stages; ++s) {
                    for (int i = 0; i < n; ++i) {
                        double dy = 0.0;
                        for (int j = 0; j < s; ++j) {
                            dy += A[s][j] * krow(j)[i];
                        }
                        y_stage[i] = y[i] + h * dy;
                    }
                    eval_rhs(fun, t + C[s] * h, y_stage.data(), krow(s), n, budget);
                }
                for (int i = 0; i < n; ++i) {
                    double acc = 0.0;
                    for (int s = 0; s < kDop853Stages; ++s) {
                        acc += A[12][s] * krow(s)[i];
                    }
                    y_new[i] = y[i] + h * acc;
                }
                eval_rhs(fun, t + h, y_new.data(), f_new.data(), n, budget);
                for (int i = 0; i < n; ++i) {
                    krow(12)[i] = f_new[i];
                }

                double err5_norm_2 = 0.0;
                double err3_norm_2 = 0.0;
                for (int i = 0; i < n; ++i) {
                    double err5 = 0.0;
                    double err3 = 0.0;
                    for (int s = 0; s < 13; ++s) {
                        err5 += krow(s)[i] * E5[s];
                        err3 += krow(s)[i] * E3[s];
                    }
                    const double scale = atol + std::max(std::fabs(y[i]), std::fabs(y_new[i])) * rtol;
                    err5 /= scale;
                    err3 /= scale;
                    err5_norm_2 += err5 * err5;
                    err3_norm_2 += err3 * err3;
                }
                double error_norm = 0.0;
                if (!(err5_norm_2 == 0.0 && err3_norm_2 == 0.0)) {
                    const double denom = err5_norm_2 + 0.01 * err3_norm_2;
                    error_norm = std::fabs(h) * err5_norm_2 / std::sqrt(denom * static_cast<double>(n));
                }

                if (error_norm < 1.0) {
                    double factor = kMaxFactor;
                    if (error_norm != 0.0) {
                        factor = std::min(kMaxFactor, kSafety * std::pow(error_norm, error_exponent));
                    }
                    if (rejected) {
                        factor = std::min(1.0, factor);
                    }
                    h_abs = h_use * factor;
                    accepted = true;
                } else {
                    h_use *= std::max(kMinFactor, kSafety * std::pow(error_norm, error_exponent));
                    rejected = true;
                }
            }

            const double t_old = t;
            std::vector<double> y_old = y;
            t = t_old + h;
            y = y_new;
            f = f_new;
            result.n_steps += 1;

            const bool need_dense =
                options.dense_output || !events.empty() || observer.record_dense();
            DenseSegment segment;
            if (need_dense) {
                for (int s = 13; s < 16; ++s) {
                    for (int i = 0; i < n; ++i) {
                        double dy = 0.0;
                        for (int j = 0; j < s; ++j) {
                            dy += A[s][j] * krow(j)[i];
                        }
                        y_stage[i] = y_old[i] + h * dy;
                    }
                    eval_rhs(fun, t_old + C[s] * h, y_stage.data(), krow(s), n, budget);
                }
                segment.t_old = t_old;
                segment.t = t;
                segment.y_old = y_old;
                segment.n = n;
                segment.F.assign(7 * n, 0.0);
                for (int i = 0; i < n; ++i) {
                    const double delta = y[i] - y_old[i];
                    segment.F[0 * n + i] = delta;
                    segment.F[1 * n + i] = h * krow(0)[i] - delta;
                    segment.F[2 * n + i] = 2.0 * delta - h * (f[i] + krow(0)[i]);
                    for (int p = 0; p < 4; ++p) {
                        double acc = 0.0;
                        for (int s = 0; s < 16; ++s) {
                            acc += D[p][s] * krow(s)[i];
                        }
                        segment.F[(3 + p) * n + i] = h * acc;
                    }
                }
            }

            bool terminated = false;
            if (!events.empty()) {
                for (size_t i = 0; i < events.size(); ++i) {
                    g_new[i] = events[i].fn(t, y.data());
                }
                if (!need_dense) {
                    throw std::runtime_error("dense output required for events");
                }
                struct Hit {
                    int index;
                    double root;
                };
                std::vector<Hit> hits;
                for (size_t i = 0; i < events.size(); ++i) {
                    const EventSpec& event = events[i];
                    if (event_active(g[i], g_new[i], event.direction)) {
                        const double root = brentq(
                            [&](double te) {
                                std::vector<double> ye(n);
                                segment.evaluate(te, ye.data());
                                return event.fn(te, ye.data());
                            },
                            t_old,
                            t
                        );
                        hits.push_back(Hit{static_cast<int>(i), root});
                    }
                    if (event.scan_dense) {
                        const int samples = event.dense_samples < 2 ? 12 : event.dense_samples;
                        for (double root : dense_event_roots(segment, event, samples)) {
                            bool duplicate = false;
                            for (const Hit& hit : hits) {
                                if (hit.index == static_cast<int>(i)
                                    && dop853_detail::nearly_same_root(hit.root, root)) {
                                    duplicate = true;
                                    break;
                                }
                            }
                            if (!duplicate && root > t_old + 1e-15) {
                                hits.push_back(Hit{static_cast<int>(i), root});
                            }
                        }
                    }
                }
                if (!hits.empty()) {
                    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
                        if (a.root != b.root) {
                            return a.root < b.root;
                        }
                        return a.index < b.index;
                    });
                    int terminal_hit = -1;
                    for (size_t k = 0; k < hits.size(); ++k) {
                        const EventSpec& event = events[static_cast<size_t>(hits[k].index)];
                        std::vector<double> y_root(static_cast<size_t>(n));
                        segment.evaluate(hits[k].root, y_root.data());
                        const bool conditional =
                            !event.terminal_if || event.terminal_if(hits[k].root, y_root.data());
                        EventRoot recorded;
                        recorded.t = hits[k].root;
                        recorded.y = y_root;
                        recorded.name = event.name;
                        recorded.terminal = event.terminal && conditional;
                        result.roots.push_back(recorded);
                        if (recorded.terminal) {
                            terminal_hit = static_cast<int>(k);
                            break;
                        }
                    }
                    if (terminal_hit >= 0) {
                        const Hit& last = hits[static_cast<size_t>(terminal_hit)];
                        t = last.root;
                        segment.evaluate(t, y.data());
                        result.event = events[static_cast<size_t>(last.index)].name;
                        terminated = true;
                    }
                }
                g.swap(g_new);
                if (terminated) {
                    for (size_t i = 0; i < events.size(); ++i) {
                        g[i] = events[i].fn(t, y.data());
                    }
                }
            }

            if (need_dense) {
                if (options.dense_output) {
                    result.interpolants.push_back(segment);
                }
                if (observer.record_dense()) {
                    std::vector<double> sample(n);
                    for (int k = 1; k <= 3; ++k) {
                        const double ts = t_old + (static_cast<double>(k) / 4.0) * h;
                        if (ts > t) {
                            break;
                        }
                        segment.evaluate(ts, sample.data());
                        observer.dense_sample(ts, sample.data(), n);
                    }
                }
            }

            observer.accepted_step(t, y.data(), n, t - t_old);

            result.t_history.push_back(t);
            result.y_history.push_back(y);
            if (terminated) {
                finished = true;
            } else if (t >= t_bound) {
                finished = true;
            }
        }

        result.success = true;
        result.t = t;
        result.y = y;
        result.nfev = budget.nfev;
        return result;
    } catch (const std::exception& err) {
        result.success = false;
        result.failure = err.what();
        result.t = result.t_history.empty() ? t0 : result.t_history.back();
        result.y = result.y_history.empty() ? y0 : result.y_history.back();
        result.nfev = budget.nfev;
        return result;
    }
}

inline Dop853Result integrate_dop853(
    const OdeRhs& fun,
    double t0,
    const std::vector<double>& y0,
    const Dop853Options& options,
    const std::vector<EventSpec>& events
) {
    NullObserver observer;
    return integrate_dop853(fun, t0, y0, options, events, observer);
}

}  // namespace simularity
