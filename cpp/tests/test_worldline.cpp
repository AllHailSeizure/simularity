#include "simularity/camera.hpp"
#include "simularity/trace.hpp"
#include "simularity/worldline.hpp"
#include <cmath>
#include <iostream>
#include <limits>

int main() {
    using namespace simularity;
    const Geometry geometry(1.0, .9, 0.0);
    const auto source = CartesianObserver::from_bl(1., .9, 3., 1.1, .4, 0., "infall");
    std::vector<double> state{source.event.T, source.event.x, source.event.y, source.event.z};
    const auto momentum = matvec(source.metric, source.u);
    state.insert(state.end(), momentum.begin(), momentum.end());
    for (int i=1; i<4; ++i) state.insert(state.end(), source.frame[i].begin(), source.frame[i].end());
    const auto solution = integrate_worldline_segment(geometry, state, 0., 2.2, .6, {}, false,
        1e-13, 1e-14, std::numeric_limits<double>::infinity());
    auto fail = [](const char* reason) { std::cerr << reason << "\n"; return 1; };
    if (!solution.success) return fail("native worldline failed");
    const auto camera = [&](double tau) {
        const auto y = evaluate_worldline_segment(solution, tau);
        Mat4 frame{};
        frame[0] = matvec(inverse_metric(geometry, y[1], y[2], y[3]), Vec4{y[4], y[5], y[6], y[7]});
        for (int i=1; i<4; ++i) for (int j=0; j<4; ++j) frame[i][j] = y[4+4*i+j];
        return CartesianObserver::from_ks(geometry, y[0], y[1], y[2], y[3], frame);
    };
    const auto before = camera(1.5658), after = camera(1.5660);
    const double horizon = geometry.outer_horizon();
    if (!(before.r > horizon && after.r < horizon)) return fail("native samples did not straddle future horizon");
    for (const auto* cam : {&before, &after}) {
        for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) {
            double expected = i==j ? (i==0 ? -1. : 1.) : 0.;
            if (std::fabs(dot4(cam->frame[i], matvec(cam->metric, cam->frame[j]))-expected)>1e-11)
                return fail("tetrad Gram matrix drift");
        }
        TraceOptions options; options.handoff_r=25.; options.rtol=1e-12;
        const auto ray = trace_observer(*cam, Vec3{0.,1.,0.}, options);
        if (ray.ray_class!="escaped" || ray.failure || !ray.diagnostics)
            return fail("native sky did not escape");
        if (ray.diagnostics->null_max>1e-11 || ray.diagnostics->q_max_abs>1e-11)
            return fail("native sky invariants drifted");
    }
    // A long but regular stationary flat worldline exceeds the ray solver's
    // 250k RHS ceiling with this documented maximum step. It must finish.
    const Geometry flat(0., 0., 0.);
    const std::vector<double> stationary{0., 6., 0., 0., -1., 0., 0., 0.,
        0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.};
    const auto long_run = integrate_worldline_segment(flat, stationary, 0., 100., .001,
        {}, false, 1e-13, 1e-14, .005);
    if (!long_run.success || long_run.t != 100. || long_run.nfev <= 250000)
        return fail("regular worldline was capped by per-ray evaluation budget");
    if (std::fabs(long_run.y[0]-100.)>1e-10 || std::fabs(long_run.y[1]-6.)>1e-14)
        return fail("stationary Minkowski reference drifted");
    return 0;
}
