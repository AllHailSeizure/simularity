#include "simularity/transfer.hpp"

#include "simularity/batch.hpp"
#include "simularity/constants.hpp"
#include "simularity/dop853.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace simularity {
namespace {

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
    const double mass = std::max(geometry.M, 1.0);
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

HamiltonianState lerp_state(const HamiltonianState& a, const HamiltonianState& b, double t) {
    const auto aa = a.as_array();
    const auto bb = b.as_array();
    double out[8];
    for (int i = 0; i < 8; ++i) {
        out[i] = (1.0 - t) * aa[static_cast<size_t>(i)] + t * bb[static_cast<size_t>(i)];
    }
    return HamiltonianState::from_array(out);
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

double escape_fraction(
    const Geometry& geometry,
    const HamiltonianState& start,
    const HamiltonianState& end,
    double r_escape
) {
    if (radius_of(geometry, start) >= r_escape) {
        return 0.0;
    }
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 40; ++i) {
        const double mid = 0.5 * (lo + hi);
        const HamiltonianState sample = lerp_state(start, end, mid);
        if (radius_of(geometry, sample) >= r_escape) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

double inner_fraction(
    const Geometry& geometry,
    const HamiltonianState& start,
    const HamiltonianState& end,
    double r_stop
) {
    if (radius_of(geometry, start) <= r_stop) {
        return 0.0;
    }
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 40; ++i) {
        const double mid = 0.5 * (lo + hi);
        const HamiltonianState sample = lerp_state(start, end, mid);
        if (radius_of(geometry, sample) <= r_stop) {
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
        if (radius < start_radius - 1e-6 * std::max(geometry.M, 1.0)) {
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
        const double t_end = std::min(options.lam_max, lam + std::max(chunk, 1e-6));
        Dop853Options dop;
        dop.rtol = options.rtol;
        dop.atol = options.atol;
        dop.t_bound = t_end;
        dop.max_step = chunk;
        dop.dense_output = true;
        dop.emit_initial = true;
        const auto packed = state.as_array();
        const std::vector<double> y0(packed.begin(), packed.end());
        const Dop853Result solution = integrate_dop853(rhs, lam, y0, dop, {});
        if (!solution.success || solution.y.size() != 8) {
            HamiltonianState last_state = state;
            if (solution.y.size() == 8) {
                last_state = HamiltonianState::from_array(solution.y.data());
            }
            const double last_radius = kerr_radius_of(geometry, last_state);
            if (!geometry.flat()
                && last_radius <= options.r_stop + 1.0e-3 * std::max(geometry.M, 1.0)) {
                stop = "capture";
            } else {
                stop = "solver_failure";
            }
            break;
        }

        bool chunk_done = false;
        for (size_t index = 0; index + 1 < solution.t_history.size(); ++index) {
            const double t0 = solution.t_history[index];
            const double t1 = solution.t_history[index + 1];
            if (t1 <= t0) {
                continue;
            }
            const HamiltonianState y_a = HamiltonianState::from_array(solution.y_history[index].data());
            const HamiltonianState y_b =
                HamiltonianState::from_array(solution.y_history[index + 1].data());
            for (int sub = 0; sub < options.n_sub; ++sub) {
                const double a = static_cast<double>(sub) / static_cast<double>(options.n_sub);
                const double b = static_cast<double>(sub + 1) / static_cast<double>(options.n_sub);
                HamiltonianState sa = lerp_state(y_a, y_b, a);
                HamiltonianState sb = lerp_state(y_a, y_b, b);
                double dlam_geom = (b - a) * (t1 - t0);
                double lam_end = t0 + b * (t1 - t0);
                double r_end = radius_of(geometry, sb);
                const bool captured = (!geometry.flat()) && r_end <= options.r_stop;
                if (captured) {
                    const double frac = inner_fraction(geometry, sa, sb, options.r_stop);
                    sb = lerp_state(sa, sb, frac);
                    dlam_geom *= frac;
                    lam_end = t0 + (a + frac * (b - a)) * (t1 - t0);
                    r_end = radius_of(geometry, sb);
                }
                const bool seen_end = seen_inside
                    || (r_end < start_radius - 1e-6 * std::max(geometry.M, 1.0));
                const bool escaped = (!captured)
                    && has_escaped(geometry, sb, lam_end, r_escape, start_radius, seen_end);
                if (escaped) {
                    const double frac = escape_fraction(geometry, sa, sb, r_escape);
                    sb = lerp_state(sa, sb, frac);
                    dlam_geom *= frac;
                    lam_end = t0 + (a + frac * (b - a)) * (t1 - t0);
                }
                HamiltonianState mid = lerp_state(sa, sb, 0.5);
                double r_mid = radius_of(geometry, mid);
                if (captured && r_mid <= options.r_stop) {
                    mid = sa;
                    r_mid = radius_of(geometry, mid);
                }
                double j_inv = 0.0;
                double alpha_inv = 0.0;
                if (!(options.r_emit.has_value() && r_mid > *options.r_emit)) {
                    const InvariantSample sample =
                        sample_invariants(medium, mid, options.nu_obs_hz);
                    j_inv = sample.j_inv;
                    alpha_inv = sample.alpha_inv;
                }
                double dlam_phys = affine_step_cgs(
                    dlam_geom, options.r_g_cm, mass_geom, options.nu_obs_hz
                );
                dlam_phys = clip_step_to_cutoff(tau, alpha_inv, dlam_phys, options.tau_cut);
                const auto next =
                    accumulate_invariant_step(intensity, tau, j_inv, alpha_inv, dlam_phys);
                intensity = next.first;
                tau = next.second;
                ++n_steps;
                const double r_here = radius_of(geometry, sb);
                r_min = std::min(r_min, r_here);
                if (r_here < start_radius - 1e-6 * std::max(geometry.M, 1.0)) {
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
