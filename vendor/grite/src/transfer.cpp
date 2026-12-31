#include "simularity/transfer.hpp"

#include "simularity/batch.hpp"
#include "simularity/constants.hpp"
#include "simularity/dop853.hpp"
#include "simularity/gold2020.hpp"
#include "simularity/grmhd.hpp"
#include "simularity/jet.hpp"
#include "simularity/riaf.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace simularity {
namespace {

void require_transfer_geometry(const Geometry& geometry, const TransferMedium& medium) {
    const auto require_match = [&geometry](const Geometry& declared) {
        if (geometry.M != declared.M || geometry.a != declared.a ||
            geometry.charge != declared.charge) {
            throw std::invalid_argument("transfer medium or emission and propagation geometry must match");
        }
    };
    if (const auto* gold = dynamic_cast<const GoldAnalyticMedium*>(&medium)) {
        require_match(gold->spec.geometry());
    } else if (const auto* riaf = dynamic_cast<const RiafMedium*>(&medium)) {
        require_match(riaf->plasma.geometry);
        require_match(riaf->emission.geometry);
        if (riaf->kappa_emission) {
            require_match(riaf->kappa_emission->geometry);
        }
    } else if (const auto* grmhd = dynamic_cast<const GrmhdMedium*>(&medium)) {
        require_match(grmhd->plasma.geometry);
        require_match(grmhd->emission.geometry);
        if (grmhd->kappa_emission) {
            require_match(grmhd->kappa_emission->geometry);
        }
    } else if (const auto* jet = dynamic_cast<const ParabolicJetMedium*>(&medium)) {
        require_match(jet->geometry());
    }
}

void require_finite(double value, const char* message) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(message);
    }
}

double clip_step_to_cutoff(double tau, double alpha_inv, double dlam_phys, double tau_cut) {
    if (alpha_inv <= 0.0 || tau >= tau_cut) {
        return tau >= tau_cut ? 0.0 : dlam_phys;
    }
    const double remaining = tau_cut - tau;
    const double max_step = remaining / alpha_inv;
    return std::min(dlam_phys, max_step);
}

double transfer_max_step(const Geometry& geometry, const HamiltonianState& state) {
    const double radius = kerr_radius_of(geometry, state);
    const double mass = geometry.M > 0.0 ? geometry.M : 1.0;
    if (geometry.flat()) {
        return 0.5 * std::max(radius, 1.0);
    }
    const double gap = radius - geometry.outer_horizon();
    if (gap < 0.2 * mass) {
        return std::max(1.0e-4 * mass, 0.25 * gap);
    }
    if (radius < 6.0 * mass) {
        return 0.05 * mass;
    }
    if (radius < 20.0 * mass) {
        return 0.15 * mass;
    }
    if (radius < 80.0 * mass) {
        return 0.4 * mass;
    }
    return std::min(8.0 * mass, 0.02 * radius);
}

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

double radius_of(const Geometry& geometry, const HamiltonianState& state) {
    return kerr_radius(state.x, state.y, state.z, geometry.a);
}

bool future_outward(const Geometry& geometry, const HamiltonianState& state) {
    try {
        const Vec4 p_cov{state.p_T, state.p_x, state.p_y, state.p_z};
        return constants_from_ks(geometry, state.x, state.y, state.z, p_cov).p_r < -1e-8;
    } catch (const std::exception&) {
        return false;
    }
}

bool has_escaped(
    const Geometry& geometry,
    const HamiltonianState& state,
    double lam,
    double r_escape,
    double start_radius,
    bool seen_inside
) {
    if (lam <= 0.0) {
        return false;
    }
    const double radius = radius_of(geometry, state);
    if (radius < r_escape) {
        return false;
    }
    if (seen_inside) {
        return future_outward(geometry, state);
    }
    return radius > start_radius + 1e-6 || radius >= r_escape;
}

HamiltonianState dense_state(const DenseSegment& segment, double t) {
    double y[8];
    segment.evaluate(t, y);
    return HamiltonianState::from_array(y);
}

double boundary_time(
    const Geometry& geometry, const DenseSegment& segment,
    double start, double end, double radius, bool inward
) {
    const auto crossed = [&](double t) {
        const double r = radius_of(geometry, dense_state(segment, t));
        return inward ? r <= radius : r >= radius;
    };
    if (crossed(start)) {
        return start;
    }
    double lo = start, hi = end;
    for (int i = 0; i < 48; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (crossed(mid)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

struct InvariantSample {
    double j_inv = 0.0;
    double alpha_inv = 0.0;
    double nu_em = 0.0;
};

InvariantSample sample_invariants(
    const TransferMedium& medium,
    const HamiltonianState& state,
    double nu_obs_hz
) {
    const FluidState fluid = medium.fluid_state(state.x, state.y, state.z);
    const Vec4 k_cov{state.p_T, state.p_x, state.p_y, state.p_z};
    const double nu_ratio = -dot4(k_cov, fluid.u_up);
    if (nu_ratio <= 0.0 || !std::isfinite(nu_ratio)) {
        return {};
    }
    const double nu_em = nu_obs_hz * nu_ratio;
    const TransferCoefficients coeffs = medium.coefficients(fluid, k_cov, nu_em);
    InvariantSample sample;
    sample.j_inv = coeffs.j_nu / (nu_em * nu_em);
    sample.alpha_inv = nu_em * coeffs.alpha_nu;
    sample.nu_em = nu_em;
    return sample;
}

Vec3 pinhole_view(double x, double y) {
    const double radial = -1.0;
    const double azimuthal = x;
    Vec3 direction{radial, -y, azimuthal};
    const double norm = std::sqrt(
        direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]
    );
    return Vec3{direction[0] / norm, direction[1] / norm, direction[2] / norm};
}

}  // namespace

std::pair<double, double> accumulate_invariant_step(
    double intensity, double tau, double j_inv, double alpha_inv, double dlam_phys
) {
    require_finite(intensity, "transfer parameters must be finite");
    require_finite(tau, "transfer parameters must be finite");
    require_finite(j_inv, "transfer parameters must be finite");
    require_finite(alpha_inv, "transfer parameters must be finite");
    require_finite(dlam_phys, "transfer parameters must be finite");
    if (dlam_phys < 0.0) {
        throw std::invalid_argument("affine step must be non-negative");
    }
    if (alpha_inv < 0.0) {
        throw std::invalid_argument("invariant absorptivity must be non-negative");
    }
    if (dlam_phys == 0.0) {
        return {intensity, tau};
    }
    const double dtau = alpha_inv * dlam_phys;
    const double atten = std::exp(-tau);
    if (alpha_inv > 0.0) {
        intensity += atten * (j_inv / alpha_inv) * (-std::expm1(-dtau));
    } else {
        intensity += atten * j_inv * dlam_phys;
    }
    return {intensity, tau + dtau};
}

std::pair<double, double> integrate_constant_slab(
    double j_nu,
    double alpha_nu,
    double nu_hz,
    double path_cm,
    double tau_cut,
    int n_steps
) {
    require_finite(j_nu, "transfer parameters must be finite");
    require_finite(alpha_nu, "transfer parameters must be finite");
    require_finite(nu_hz, "transfer parameters must be finite");
    require_finite(path_cm, "transfer parameters must be finite");
    require_finite(tau_cut, "transfer parameters must be finite");
    if (nu_hz <= 0.0 || path_cm < 0.0 || n_steps < 1) {
        throw std::invalid_argument("slab frequency, path and step count are invalid");
    }
    if (tau_cut <= 0.0) {
        throw std::invalid_argument("optical-depth cutoff must be positive");
    }
    double intensity = 0.0;
    double tau = 0.0;
    const double ds = path_cm / static_cast<double>(n_steps);
    const double dlam = ds / nu_hz;
    const double j_inv = j_nu / (nu_hz * nu_hz);
    const double alpha_inv = nu_hz * alpha_nu;
    for (int i = 0; i < n_steps; ++i) {
        if (tau >= tau_cut) {
            break;
        }
        const double step = clip_step_to_cutoff(tau, alpha_inv, dlam, tau_cut);
        const auto next = accumulate_invariant_step(intensity, tau, j_inv, alpha_inv, step);
        intensity = next.first;
        tau = next.second;
        if (step < dlam) {
            break;
        }
    }
    return {intensity, tau};
}

RayTransferResult integrate_ray(
    const Geometry& geometry,
    const HamiltonianState& state0,
    const Vec4& observer_u,
    const TransferMedium& medium,
    const TransferOptions& options
) {
    require_transfer_geometry(geometry, medium);
    require_finite(options.r_g_cm, "transfer parameters must be finite");
    require_finite(options.nu_obs_hz, "transfer parameters must be finite");
    require_finite(options.r_obs, "transfer parameters must be finite");
    require_finite(options.r_stop, "transfer parameters must be finite");
    require_finite(options.tau_cut, "transfer parameters must be finite");
    require_finite(options.rtol, "transfer parameters must be finite");
    require_finite(options.atol, "transfer parameters must be finite");
    require_finite(options.lam_max, "transfer parameters must be finite");
    if (options.tau_cut <= 0.0) {
        throw std::invalid_argument("optical-depth cutoff must be positive");
    }
    if (options.r_g_cm <= 0.0 || options.nu_obs_hz <= 0.0) {
        throw std::invalid_argument("gravitational radius and observed frequency must be positive");
    }
    if (options.n_sub < 1) {
        throw std::invalid_argument("substep count must be positive");
    }
    (void)observer_u;

    HamiltonianState state = state0;
    const double r_escape = options.r_escape.value_or(options.r_obs);
    double intensity = 0.0;
    double tau = 0.0;
    double lam = 0.0;
    int n_steps = 0;
    bool seen_inside = false;
    double r_min = radius_of(geometry, state);
    std::string stop = "affine_limit";
    const OdeRhs rhs = backward_rhs(geometry);
    const double start_radius = r_min;
    const double mass_geom = geometry.M > 0.0 ? geometry.M : 1.0;

    while (lam < options.lam_max - 1e-15) {
        const double radius = kerr_radius_of(geometry, state);
        r_min = std::min(r_min, radius);
        if (radius < start_radius - 1e-6 * mass_geom) {
            seen_inside = true;
        }
        if (!geometry.flat() && radius <= options.r_stop) {
            stop = "capture";
            break;
        }
        if (tau >= options.tau_cut) {
            stop = "tau_cut";
            break;
        }
        if (has_escaped(geometry, state, lam, r_escape, start_radius, seen_inside)) {
            stop = "escape";
            break;
        }

        const double chunk = transfer_max_step(geometry, state);
        const double t_end = std::min(options.lam_max, lam + chunk);
        Dop853Options dop;
        dop.rtol = options.rtol;
        dop.atol = options.atol;
        dop.t_bound = t_end;
        dop.max_step = chunk;
        dop.dense_output = true;
        dop.emit_initial = true;
        const auto packed = state.as_array();
        const std::vector<double> y0(packed.begin(), packed.end());
        std::vector<EventSpec> events;
        if (!geometry.flat()) {
            EventSpec capture;
            capture.fn = [&](double, const double* y) {
                return radius_of(geometry, HamiltonianState::from_array(y)) - options.r_stop;
            };
            capture.direction = -1.0;
            capture.terminal = true;
            capture.name = "capture";
            events.push_back(capture);
        }
        const Dop853Result solution = integrate_dop853(rhs, lam, y0, dop, events);
        if (solution.y.size() != 8) {
            stop = "solver_failure";
            break;
        }

        bool chunk_done = false;
        for (size_t index = 0; index + 1 < solution.t_history.size(); ++index) {
            const double t0 = solution.t_history[index];
            const double t1 = solution.t_history[index + 1];
            if (t1 <= t0) {
                continue;
            }
            const DenseSegment& dense = solution.interpolants.at(index);
            for (int sub = 0; sub < options.n_sub; ++sub) {
                const double a = static_cast<double>(sub) / static_cast<double>(options.n_sub);
                const double b = static_cast<double>(sub + 1) / static_cast<double>(options.n_sub);
                const double lam_start = t0 + a * (t1 - t0);
                double lam_end = t0 + b * (t1 - t0);
                HamiltonianState sb = dense_state(dense, lam_end);
                double r_end = radius_of(geometry, sb);
                const bool captured = (!geometry.flat()) && r_end <= options.r_stop;
                if (captured) {
                    lam_end = boundary_time(geometry, dense, lam_start, lam_end, options.r_stop, true);
                    sb = dense_state(dense, lam_end);
                    r_end = radius_of(geometry, sb);
                }
                const bool seen_end = seen_inside
                    || (r_end < start_radius - 1e-6 * mass_geom);
                const bool escaped = (!captured)
                    && has_escaped(geometry, sb, lam_end, r_escape, start_radius, seen_end);
                if (escaped) {
                    lam_end = boundary_time(geometry, dense, lam_start, lam_end, r_escape, false);
                    sb = dense_state(dense, lam_end);
                }
                const double physical_per_geom = affine_step_cgs(
                    1.0, options.r_g_cm, mass_geom, options.nu_obs_hz
                );
                // Relative midpoint vs composite-midpoint opacity estimate,
                // used only after this subinterval predicts a cutoff.
                constexpr double cutoff_quadrature_rtol = 1e-4;
                const auto sample_at = [&](double t) {
                    const HamiltonianState mid = dense_state(dense, lam_start + t);
                    if (options.r_emit.has_value() && radius_of(geometry, mid) > *options.r_emit) {
                        return InvariantSample{};
                    }
                    return sample_invariants(medium, mid, options.nu_obs_hz);
                };
                // Accumulate physical path length in a local affine coordinate.
                // A near-cutoff increment can be smaller than one ULP of
                // the global affine time even though it still changes tau.
                // Only state sampling/final event reporting use absolute time.
                const double interval_length = lam_end - lam_start;
                double cursor = 0.0;
                bool refining = false;
                double step_limit = std::numeric_limits<double>::infinity();
                while (cursor < interval_length && tau < options.tau_cut) {
                    const double full_step = (interval_length - cursor) * physical_per_geom;
                    double step = std::min(full_step, step_limit);
                    bool clipped_before = false;
                    bool accepted = false;
                    for (int iteration = 0; iteration < 64; ++iteration) {
                        const double midpoint = cursor + 0.5 * (step / physical_per_geom);
                        const InvariantSample sample = sample_at(midpoint);
                        const double clipped = clip_step_to_cutoff(tau, sample.alpha_inv, step, options.tau_cut);
                        if (clipped < step && step - clipped > 1e-12 * step) {
                            refining = true;
                            if (options.r_emit.has_value()
                                && radius_of(geometry, dense_state(dense, lam_start + cursor)) > *options.r_emit) {
                                const double entry = boundary_time(
                                    geometry, dense, lam_start + cursor, lam_start + midpoint,
                                    *options.r_emit, true) - lam_start;
                                if (entry <= cursor || entry > interval_length) {
                                    throw std::runtime_error("optical-depth cutoff cannot be resolved");
                                }
                                cursor = entry;
                                ++n_steps;
                                accepted = true;
                                break;
                            }
                            step = clipped_before ? std::min(clipped, 0.5 * step) : clipped;
                            clipped_before = true;
                            continue;
                        }
                        if (refining && step > 0.0) {
                            const double quarter = 0.25 * (step / physical_per_geom);
                            const double a_left = sample_at(cursor + quarter).alpha_inv;
                            const double a_right = sample_at(cursor + 3.0 * quarter).alpha_inv;
                            const double average = 0.5 * a_left + 0.5 * a_right;
                            if (std::abs(average - sample.alpha_inv)
                                > cutoff_quadrature_rtol * std::max(average, sample.alpha_inv)) {
                                step *= 0.5;
                                continue;
                            }
                        }
                        const auto next = accumulate_invariant_step(
                            intensity, tau, sample.j_inv, sample.alpha_inv, clipped
                        );
                        intensity = next.first;
                        tau = next.second;
                        if (clipped < step) {
                            tau = options.tau_cut;
                        }
                        double next_cursor = std::min(interval_length, cursor + clipped / physical_per_geom);
                        if (step == full_step && clipped >= step) {
                            next_cursor = interval_length;
                        }
                        if (options.tau_cut - tau <= 8 * std::numeric_limits<double>::epsilon() * options.tau_cut) {
                            tau = options.tau_cut;
                        }
                        if (next_cursor <= cursor && tau < options.tau_cut) {
                            throw std::runtime_error("optical-depth cutoff cannot be resolved");
                        }
                        cursor = next_cursor;
                        ++n_steps;
                        if (refining) {
                            step_limit = 2.0 * step;
                        }
                        accepted = true;
                        break;
                    }
                    if (!accepted) {
                        throw std::runtime_error("optical-depth cutoff did not converge");
                    }
                }
                if (tau >= options.tau_cut) {
                    lam_end = lam_start + cursor;
                    sb = dense_state(dense, lam_end);
                }
                const double r_here = radius_of(geometry, sb);
                r_min = std::min(r_min, r_here);
                if (r_here < start_radius - 1e-6 * mass_geom) {
                    seen_inside = true;
                }
                if (tau >= options.tau_cut) {
                    stop = "tau_cut";
                    state = sb;
                    lam = lam_end;
                    chunk_done = true;
                    break;
                }
                if (captured || (!geometry.flat() && r_here <= options.r_stop)) {
                    stop = "capture";
                    state = sb;
                    lam = lam_end;
                    chunk_done = true;
                    break;
                }
                if (escaped) {
                    stop = "escape";
                    state = sb;
                    lam = lam_end;
                    chunk_done = true;
                    break;
                }
            }
            if (chunk_done) {
                break;
            }
        }
        if (chunk_done) {
            break;
        }
        state = HamiltonianState::from_array(solution.y.data());
        lam = solution.t;
        if (!solution.success) {
            stop = "solver_failure";
            break;
        }
        if (solution.event == "capture") {
            stop = "capture";
            break;
        }
    }

    RayTransferResult result;
    result.intensity_invariant = intensity;
    result.optical_depth = tau;
    result.intensity_nu = (options.nu_obs_hz * options.nu_obs_hz * options.nu_obs_hz) * intensity;
    result.stop = stop;
    result.n_steps = n_steps;
    result.r_min = r_min;
    return result;
}

HamiltonianState launch_state(const CartesianObserver& observer, const Vec3& direction) {
    const LocalLaunch launch = observer.launch(direction);
    return pack_state(observer.event.T, observer.event.x, observer.event.y, observer.event.z, launch.p_cov);
}

TransferBatchResult integrate_camera_batch(
    const CartesianObserver& observer,
    const std::vector<std::pair<double, double>>& pixels,
    const TransferMedium& medium,
    const TransferOptions& options,
    int workers
) {
    require_transfer_geometry(observer.geometry, medium);
    require_workers(workers);
    TransferBatchResult result;
    result.intensity_nu.assign(pixels.size(), 0.0);
    result.optical_depth.assign(pixels.size(), 0.0);
    result.stop.assign(pixels.size(), "affine_limit");
    const Geometry& geometry = observer.geometry;
    TransferOptions local = options;
    if (!local.r_emit.has_value()) {
        if (const auto r_max = medium.r_max(); r_max.has_value()) {
            const double mass_geom = geometry.M > 0.0 ? geometry.M : 1.0;
            local.r_emit = *r_max * mass_geom;
        }
    }
    if (local.r_obs <= 0.0) {
        local.r_obs = observer.r;
    }
    if (!local.r_escape.has_value()) {
        local.r_escape = observer.r;
    }
    local.lam_max = std::max(local.lam_max, 4.0 * observer.r);
    parallel_for(pixels.size(), workers, [&](std::size_t i) {
        const Vec3 direction = pinhole_view(pixels[i].first, pixels[i].second);
        const HamiltonianState state0 = launch_state(observer, direction);
        const RayTransferResult ray =
            integrate_ray(geometry, state0, observer.u, medium, local);
        if (ray.stop == "affine_limit" || ray.stop == "solver_failure") {
            throw std::runtime_error(
                "camera ray stopped with " + ray.stop + " before capture or escape"
            );
        }
        result.intensity_nu[i] = ray.intensity_nu;
        result.optical_depth[i] = ray.optical_depth;
        result.stop[i] = ray.stop;
    });
    return result;
}

}  // namespace simularity
