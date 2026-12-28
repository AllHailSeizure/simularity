#include "simularity/disc_trace.hpp"

#include "simularity/batch.hpp"
#include "simularity/charts.hpp"
#include "simularity/constants.hpp"
#include "simularity/classify.hpp"
#include "simularity/trace.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simularity {
namespace {

DiscHit miss(int order, const std::string& status = "miss") {
    DiscHit hit;
    hit.order = order;
    hit.status = status;
    return hit;
}

bool on_disc(const ThinDisc& disc, double radius) {
    return disc.r_isco() <= radius && radius <= disc.r_out;
}

double max_step(const Geometry& geometry, const HamiltonianState& state) {
    const double radius = kerr_radius_of(geometry, state);
    const double mass = geometry.M;
    const double gap = std::fabs(radius - geometry.outer_horizon());
    if (gap < 0.2 * mass) {
        return std::max(1.0e-4 * mass, 0.2 * gap);
    }
    if (radius < 6.0 * mass) {
        return 0.04 * mass;
    }
    if (radius < 20.0 * mass) {
        return 0.1 * mass;
    }
    return std::min(0.4 * mass, 0.02 * radius);
}

double chunk_span(const Geometry& geometry, const HamiltonianState& state) {
    const double radius = kerr_radius_of(geometry, state);
    const double mass = geometry.M;
    const double gap = std::fabs(radius - geometry.outer_horizon());
    if (gap < 0.2 * mass) {
        return std::max(0.02 * mass, 2.0 * gap);
    }
    if (radius < 8.0 * mass) {
        return 1.0 * mass;
    }
    return 4.0 * mass;
}

EventSpec z_event(const ThinDisc& disc) {
    EventSpec event;
    event.fn = [](double, const double* state) { return state[3]; };
    event.direction = 0.0;
    event.terminal = true;
    event.name = "equator";
    event.scan_dense = true;
    event.dense_samples = kDiscDenseSamples;
    event.terminal_if = [disc](double, const double* state) {
        try {
            const double radius = kerr_radius(state[1], state[2], state[3], disc.a());
            return on_disc(disc, radius);
        } catch (const std::exception&) {
            return false;
        }
    };
    return event;
}

EventSpec named_radius_event(
    const Geometry& geometry, double radius, double direction, std::string name
) {
    return radius_event(geometry, radius, direction, std::move(name));
}

void append_history(DiscTraceHistory* history, double lam, const HamiltonianState& state) {
    if (!history) return;
    auto& samples = history->samples;
    if (!samples.empty() && lam == samples.back().affine) {
        samples.back().state = state;
        return;
    }
    if (!samples.empty() && lam < samples.back().affine) {
        throw std::logic_error("disc history affine parameter is not monotonic");
    }
    samples.push_back({lam, state});
}

void append_integrator_history(DiscTraceHistory* history, const Dop853Result& integrated) {
    if (!history) return;
    for (size_t i = 0; i < integrated.t_history.size(); ++i) {
        append_history(history, integrated.t_history[i],
                       HamiltonianState::from_array(integrated.y_history[i].data()));
    }
}

void clip_history(DiscTraceHistory* history, double lam, const HamiltonianState& chosen) {
    if (!history) return;
    // Dense scanning can discover an earlier equator crossing than the
    // integrator's returned event; discard the abandoned continuation.
    while (!history->samples.empty() && history->samples.back().affine > lam) {
        history->samples.pop_back();
    }
    append_history(history, lam, chosen);
}

struct SegmentResult {
    bool success = false;
    std::string failure;
    std::string event;
    HamiltonianState state{};
    double lam = 0.0;
    std::vector<DenseSegment> interpolants;
    std::vector<EventRoot> roots;
};

OdeRhs backward_rhs(const Geometry& geometry) {
    return [geometry](double, const double* state, double* out) {
        const HamiltonianRhs field = hamiltonian_rhs(
            geometry, state[1], state[2], state[3], state[4], state[5], state[6], state[7]
        );
        out[0] = -field.dT;
        out[1] = -field.dx;
        out[2] = -field.dy;
        out[3] = -field.dz;
        out[4] = -field.dp_T;
        out[5] = -field.dp_x;
        out[6] = -field.dp_y;
        out[7] = -field.dp_z;
    };
}

SegmentResult integrate_segment(
    const Geometry& geometry,
    const HamiltonianState& state0,
    double lam,
    double lam_max,
    const std::vector<EventSpec>& events,
    const DiscTraceOptions& options,
    DiscTraceHistory* history
) {
    SegmentResult result;
    result.state = state0;
    result.lam = lam;
    HamiltonianState current = state0;
    double time = lam;
    const OdeRhs rhs = backward_rhs(geometry);
    while (time < lam_max - 1e-15) {
        const double chunk_end = std::min(lam_max, time + chunk_span(geometry, current));
        Dop853Options dop;
        dop.rtol = options.rtol;
        dop.atol = options.atol;
        dop.t_bound = chunk_end;
        dop.max_step = max_step(geometry, current);
        dop.nfev_max = options.nfev_max;
        dop.dense_output = true;
        dop.emit_initial = false;
        const auto packed = current.as_array();
        const std::vector<double> y0(packed.begin(), packed.end());
        const Dop853Result integrated = integrate_dop853(rhs, time, y0, dop, events);
        append_integrator_history(history, integrated);
        result.interpolants.insert(
            result.interpolants.end(), integrated.interpolants.begin(), integrated.interpolants.end()
        );
        result.roots.insert(result.roots.end(), integrated.roots.begin(), integrated.roots.end());
        if (!integrated.success) {
            result.success = false;
            result.failure = integrated.failure;
            if (integrated.y.size() == 8) {
                result.state = HamiltonianState::from_array(integrated.y.data());
            }
            result.lam = integrated.t;
            return result;
        }
        result.state = HamiltonianState::from_array(integrated.y.data());
        result.lam = integrated.t;
        if (!integrated.event.empty()) {
            result.success = true;
            result.event = integrated.event;
            return result;
        }
        if (integrated.t <= time + 1e-15) {
            result.success = true;
            return result;
        }
        current = result.state;
        time = integrated.t;
    }
    result.success = true;
    return result;
}

DiscHit unresolved_segment(int order, const SegmentResult& sol, double lam_max) {
    if (!sol.success) {
        return miss(order, "solver_failure");
    }
    if (sol.lam >= lam_max - 1e-12) {
        return miss(order, "affine_limit");
    }
    return miss(order, "stall");
}

std::vector<std::pair<double, HamiltonianState>> dense_equator_crossings(
    const std::vector<DenseSegment>& interpolants, double lam0, double lam1
) {
    std::vector<std::pair<double, HamiltonianState>> found;
    if (interpolants.empty() || !(lam1 > lam0)) {
        return found;
    }
    EventSpec equator;
    equator.fn = [](double, const double* state) { return state[3]; };
    equator.direction = 0.0;
    for (const DenseSegment& segment : interpolants) {
        const double left = std::max(segment.t_old, lam0);
        const double right = std::min(segment.t, lam1);
        if (!(right > left)) {
            continue;
        }
        DenseSegment clipped = segment;
        for (double root : dense_event_roots(clipped, equator, kDiscDenseSamples)) {
            if (root + 1e-15 < lam0 || root - 1e-15 > lam1) {
                continue;
            }
            std::vector<double> y(8);
            segment.evaluate(root, y.data());
            if (!found.empty() && std::fabs(found.back().first - root) <= 1e-14) {
                continue;
            }
            found.emplace_back(root, HamiltonianState::from_array(y.data()));
        }
    }
    return found;
}

std::pair<HamiltonianState, double> step_off_equator(
    const Geometry& geometry, const HamiltonianState& state, double lam,
    const DiscTraceOptions& options, DiscTraceHistory* history
) {
    const HamiltonianRhs future = hamiltonian_rhs(
        geometry, state.x, state.y, state.z, state.p_T, state.p_x, state.p_y, state.p_z
    );
    const double dz_backward = -future.dz;
    double step = kDiscStepOff * std::max(geometry.M, 1.0);
    if (std::fabs(dz_backward) < 1e-16) {
        step = 1e-6 * std::max(geometry.M, 1.0);
    }
    Dop853Options dop;
    dop.rtol = 1e-12;
    dop.atol = 1e-14;
    dop.t_bound = lam + step;
    dop.max_step = step;
    dop.nfev_max = options.nfev_max;
    dop.dense_output = false;
    dop.emit_initial = false;
    const auto packed = state.as_array();
    const std::vector<double> y0(packed.begin(), packed.end());
    const Dop853Result advanced = integrate_dop853(backward_rhs(geometry), lam, y0, dop, {});
    if (!advanced.success || advanced.y.size() != 8) {
        HamiltonianState nudged = state;
        nudged.z = std::copysign(kDiscZAtol * 10.0, dz_backward != 0.0 ? dz_backward : 1.0);
        if (history) history->contains_artificial_nudge = true;
        append_history(history, lam + step, nudged);
        return {nudged, lam + step};
    }
    append_integrator_history(history, advanced);
    return {HamiltonianState::from_array(advanced.y.data()), advanced.t};
}

DiscHit hit_from_state(
    const CartesianObserver& observer,
    const ThinDisc& disc,
    HamiltonianState state,
    int order,
    const Vec4& p_obs
) {
    const Geometry geometry = observer.geometry;
    state.z = 0.0;
    const double radius = kerr_radius(state.x, state.y, state.z, geometry.a);
    const BLEvent bl = ks_to_bl(geometry, KSEvent{state.T, state.x, state.y, state.z});
    const Vec4 u_disc = ks_disc_four_velocity(geometry, state.x, state.y);
    const double k_u_obs = p_obs[0] * observer.u[0] + p_obs[1] * observer.u[1] + p_obs[2] * observer.u[2]
        + p_obs[3] * observer.u[3];
    const Vec4 p_cov{state.p_T, state.p_x, state.p_y, state.p_z};
    const double k_u_disc =
        p_cov[0] * u_disc[0] + p_cov[1] * u_disc[1] + p_cov[2] * u_disc[2] + p_cov[3] * u_disc[3];
    if (k_u_disc == 0.0) {
        throw std::runtime_error("disc emission energy vanished");
    }
    DiscHit hit;
    hit.hit = true;
    hit.r = radius;
    hit.phi = bl.phi;
    hit.g = k_u_obs / k_u_disc;
    const double e_em = -k_u_disc;
    // Asymptotic Killing redshift g_inf = E / e_em with E = -p_T conserved
    // along the full Kerr geodesic; no finite-r_o observer factor is removed.
    hit.g_inf = -p_cov[0] / e_em;
    double mu_em = std::fabs(p_cov[3]) / e_em;
    mu_em = std::min(1.0, std::max(0.0, mu_em));
    hit.mu_em = mu_em;
    hit.order = order;
    hit.status = "hit";
    return hit;
}

std::optional<double> edge_hit_radius(const ThinDisc& disc, const std::string& fired, double radius) {
    if (fired == "outer_edge" && std::fabs(radius - disc.r_out) <= kDiscEdgeAtol) {
        return disc.r_out;
    }
    if (fired == "inner_edge" && std::fabs(radius - disc.r_isco()) <= kDiscEdgeAtol) {
        return disc.r_isco();
    }
    return std::nullopt;
}

double future_radial_velocity(const Geometry& geometry, const HamiltonianState& state) {
    const Mat4 ginv = inverse_metric(geometry, state.x, state.y, state.z);
    const Vec4 p{state.p_T, state.p_x, state.p_y, state.p_z};
    const Vec4 velocity = matvec(ginv, p);
    const double radius = kerr_radius(state.x, state.y, state.z, geometry.a);
    double drx;
    double dry;
    double drz;
    if (geometry.a == 0.0) {
        drx = state.x / radius;
        dry = state.y / radius;
        drz = state.z / radius;
    } else {
        const double tmp = state.x * state.x + state.y * state.y + state.z * state.z
            - geometry.a * geometry.a;
        const double scale = std::hypot(tmp, 2.0 * geometry.a * state.z);
        drx = state.x * radius / scale;
        dry = state.y * radius / scale;
        drz = state.z * (scale + state.x * state.x + state.y * state.y + state.z * state.z
                         + geometry.a * geometry.a)
            / (2.0 * radius * scale);
    }
    return drx * velocity[1] + dry * velocity[2] + drz * velocity[3];
}

DiscHit equatorial_radial_hit(
    const CartesianObserver& observer,
    const ThinDisc& disc,
    const HamiltonianState& state0,
    const DiscTraceOptions& options,
    DiscTraceHistory* history
) {
    const Geometry geometry = observer.geometry;
    const double radius0 = kerr_radius_of(geometry, state0);
    if (on_disc(disc, radius0)) {
        const Vec4 p_obs{state0.p_T, state0.p_x, state0.p_y, state0.p_z};
        return hit_from_state(observer, disc, state0, 0, p_obs);
    }

    const double r_inner = inner_stop_radius(disc);
    const double r_outer = outer_stop_radius(disc, radius0, options.handoff_r);
    (void)future_radial_velocity(geometry, state0);
    std::vector<EventSpec> events = {
        named_radius_event(geometry, r_inner, -1.0, "inner"),
        named_radius_event(geometry, r_outer, 1.0, "outer"),
    };
    if (radius0 <= geometry.outer_horizon()) {
        events.push_back(named_radius_event(geometry, *observer.interior_stop, -1.0, "interior"));
    }
    if (radius0 > disc.r_out) {
        events.push_back(named_radius_event(geometry, disc.r_out, -1.0, "outer_edge"));
    } else if (radius0 < disc.r_isco()) {
        events.push_back(named_radius_event(geometry, disc.r_isco(), 1.0, "inner_edge"));
    }

    const SegmentResult sol =
        integrate_segment(geometry, state0, 0.0, options.lam_max, events, options, history);
    if (!sol.success || sol.event.empty()) {
        return unresolved_segment(0, sol, options.lam_max);
    }
    const double radius = kerr_radius_of(geometry, sol.state);
    const auto edge = edge_hit_radius(disc, sol.event, radius);
    if (edge.has_value()) {
        HamiltonianState state = sol.state;
        state.z = 0.0;
        const Vec4 p_obs{state0.p_T, state0.p_x, state0.p_y, state0.p_z};
        DiscHit hit = hit_from_state(observer, disc, state, 0, p_obs);
        hit.r = *edge;
        return hit;
    }
    return miss(0);
}

void require_disc_observer(const CartesianObserver& observer, const ThinDisc& disc) {
    require_uncharged_kerr(observer.geometry.charge);
    require_uncharged_kerr(disc.charge);
    if (observer.geometry.flat()) {
        throw std::invalid_argument("thin disc requires a black hole");
    }
    if (observer.geometry.M != disc.M || observer.geometry.a != disc.a()) {
        throw std::invalid_argument("observer and disc must share mass and spin");
    }
}

}  // namespace

double inner_stop_radius(const ThinDisc& disc) {
    const Geometry geometry = disc.geometry();
    const double r_plus = geometry.outer_horizon();
    const double r_photon = std::min(
        equatorial_photon_radius(disc.M, disc.a(), true),
        equatorial_photon_radius(disc.M, disc.a(), false)
    );
    const double photon_gap = r_photon - r_plus;
    if (photon_gap <= 0.0 || disc.r_isco() <= r_plus) {
        throw std::invalid_argument("photon orbit and ISCO must lie outside the outer horizon");
    }
    const double horizon_gap = std::min(0.05 * disc.M, 0.25 * photon_gap);
    const double stop = r_plus + horizon_gap;
    if (!(r_plus < stop && stop < r_photon)) {
        throw std::runtime_error("inner stop must lie between the horizon and the photon orbit");
    }
    return stop;
}

double outer_stop_radius(const ThinDisc& disc, double r_o, std::optional<double> handoff_r) {
    const double handoff = handoff_r.has_value() ? *handoff_r : default_handoff(r_o);
    return std::max(handoff, disc.r_out) + disc.M;
}

static DiscHit trace_disc_hit_impl(
    const CartesianObserver& observer,
    const Vec4& p_cov,
    const ThinDisc& disc,
    const DiscTraceOptions& options,
    DiscTraceHistory* history
) {
    require_disc_observer(observer, disc);
    const Geometry geometry = observer.geometry;
    HamiltonianState state = pack_state(
        observer.event.T, observer.event.x, observer.event.y, observer.event.z, p_cov
    );
    append_history(history, 0.0, state);
    const bool interior = observer.r <= geometry.outer_horizon();
    if (interior) {
        const auto inv = invariants_from_ks(geometry, state.x, state.y, state.z, p_cov);
        if (!crosses_future_horizon(geometry, inv)) return miss(0);
        const auto turns = exterior_roots(geometry.M, geometry.a, inv.E, inv.L, inv.Q, geometry.outer_horizon(), geometry.charge);
        if (!turns.empty() && turns.front() < disc.r_isco()) return miss(0);
    }
    const double z0 = state.z;
    const double pz0 = state.p_z;
    if (std::fabs(z0) <= kDiscZAtol && std::fabs(pz0) <= kDiscPzAtol) {
        return equatorial_radial_hit(observer, disc, state, options, history);
    }

    const double r_o = observer.r;
    const double r_inner = inner_stop_radius(disc);
    const double r_outer = outer_stop_radius(disc, r_o, options.handoff_r);
    int order = 0;
    double lam = 0.0;
    bool ignore_launch_plane = std::fabs(z0) <= kDiscZAtol;

    if (ignore_launch_plane) {
        auto stepped = step_off_equator(geometry, state, lam, options, history);
        state = stepped.first;
        lam = stepped.second;
    }

    try {
        const CartesianConstants constants =
            constants_from_ks(geometry, state.x, state.y, state.z, Vec4{state.p_T, state.p_x, state.p_y, state.p_z});
        if (constants.r >= r_outer && constants.p_r < 0.0) {
            return miss(order);
        }
    } catch (const std::exception&) {
    }

    EventSpec equator = z_event(disc);
    // Always stop at z = 0 so a miss can increment order and step off, matching
    // the Python reference. The on-disc test is applied after the root is known.
    equator.terminal_if = {};

    for (int crossing = 0; crossing < kDiscMaxCrossings; ++crossing) {
        std::vector<EventSpec> events = {
            equator,
            named_radius_event(geometry, r_inner, -1.0, "inner"),
            named_radius_event(geometry, r_outer, 1.0, "outer"),
        };
        if (interior) events.push_back(named_radius_event(geometry, *observer.interior_stop, -1.0, "interior"));
        const SegmentResult sol =
            integrate_segment(geometry, state, lam, options.lam_max, events, options, history);
        if (!sol.success) {
            return miss(order, "solver_failure");
        }

        const double lam_end = sol.lam;
        const auto extra = dense_equator_crossings(sol.interpolants, lam, lam_end);
        std::string event_name = sol.event;
        HamiltonianState event_state = sol.state;
        double event_lam = lam_end;

        HamiltonianState chosen_state{};
        double chosen_lam = 0.0;
        bool have_chosen = false;
        if (!extra.empty()) {
            const double first_lam = extra.front().first;
            if (event_name != "equator" || first_lam < event_lam - 1e-14) {
                chosen_state = extra.front().second;
                chosen_lam = first_lam;
                have_chosen = true;
            }
        }
        if (!have_chosen && event_name == "equator") {
            chosen_state = event_state;
            chosen_lam = event_lam;
            have_chosen = true;
        }

        if (have_chosen) {
            clip_history(history, chosen_lam, chosen_state);
            if (chosen_lam <= kDiscLamAtol && ignore_launch_plane) {
                auto stepped = step_off_equator(geometry, chosen_state, chosen_lam, options, history);
                state = stepped.first;
                lam = stepped.second;
                ignore_launch_plane = false;
                continue;
            }
            const double radius = kerr_radius_of(geometry, chosen_state);
            if (on_disc(disc, radius)) {
                return hit_from_state(observer, disc, chosen_state, order, p_cov);
            }
            order += 1;
            auto stepped = step_off_equator(geometry, chosen_state, chosen_lam, options, history);
            state = stepped.first;
            lam = stepped.second;
            ignore_launch_plane = false;
            continue;
        }

        if (event_name == "inner" || event_name == "outer" || event_name == "interior") {
            return miss(order);
        }
        if (lam_end >= options.lam_max - 1e-12) {
            return miss(order, "affine_limit");
        }
        if (lam_end <= lam + 1e-15) {
            return miss(order, "stall");
        }
        state = event_state;
        lam = lam_end;
    }

    return miss(order, "crossing_limit");
}

DiscHit trace_disc_hit(
    const CartesianObserver& observer, const Vec4& p_cov,
    const ThinDisc& disc, const DiscTraceOptions& options
) {
    return trace_disc_hit_impl(observer, p_cov, disc, options, nullptr);
}

DiscTraceHistory trace_disc_observer_history(
    const CartesianObserver& observer, const Vec3& direction,
    const ThinDisc& disc, const DiscTraceOptions& options
) {
    DiscTraceHistory history;
    history.result = trace_disc_hit_impl(
        observer, observer.launch(direction).p_cov, disc, options, &history);
    return history;
}

DiscHit trace_disc_observer(
    const CartesianObserver& observer,
    const Vec3& direction,
    const ThinDisc& disc,
    const DiscTraceOptions& options
) {
    return trace_disc_hit(observer, observer.launch(direction).p_cov, disc, options);
}

std::vector<DiscHit> trace_disc_batch(
    const CartesianObserver& observer,
    const std::vector<Vec3>& directions,
    const ThinDisc& disc,
    const DiscTraceOptions& options,
    int workers
) {
    require_workers(workers);
    std::vector<DiscHit> hits(directions.size());
    parallel_for(directions.size(), workers, [&](std::size_t index) {
        hits[index] = trace_disc_observer(observer, directions[index], disc, options);
    });
    return hits;
}

}  // namespace simularity
