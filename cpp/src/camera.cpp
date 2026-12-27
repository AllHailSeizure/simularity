#include "simularity/camera.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace simularity {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool is_on_axis(double x, double y) { return x == 0.0 && y == 0.0; }

bool known_model(const std::string& model) {
    return model == "zamo" || model == "static" || model == "infall" || model == "prograde"
        || model == "retrograde" || model == "boost";
}

Mat4 roll_frame(const Mat4& frame, double roll) {
    const double cosine = std::cos(roll);
    const double sine = std::sin(roll);
    Mat4 rolled = frame;
    const Vec4 e_theta = frame[2];
    const Vec4 e_phi = frame[3];
    for (int i = 0; i < 4; ++i) {
        rolled[2][i] = cosine * e_theta[i] + sine * e_phi[i];
        rolled[3][i] = -sine * e_theta[i] + cosine * e_phi[i];
    }
    return rolled;
}

Vec4 project_orthogonal(const Mat4& metric_cov, const Vec4& vector, const Vec4& axis) {
    const Vec4 g_axis = matvec(metric_cov, axis);
    const double denom = dot4(axis, g_axis);
    const double scale = dot4(vector, g_axis) / denom;
    Vec4 out{};
    for (int i = 0; i < 4; ++i) {
        out[i] = vector[i] - scale * axis[i];
    }
    return out;
}

std::array<Vec4, 3> orthonormalize_spatial(
    const Mat4& metric_cov, const Vec4& u, const std::array<Vec4, 3>& seeds
) {
    std::array<Vec4, 3> basis{};
    for (int s = 0; s < 3; ++s) {
        Vec4 vector = project_orthogonal(metric_cov, seeds[s], u);
        for (int p = 0; p < s; ++p) {
            const Vec4 g_prev = matvec(metric_cov, basis[p]);
            const double proj = dot4(vector, g_prev);
            for (int i = 0; i < 4; ++i) {
                vector[i] -= proj * basis[p][i];
            }
        }
        const double norm2 = dot4(vector, matvec(metric_cov, vector));
        if (norm2 <= 0.0) {
            throw std::runtime_error("spatial seed is not spacelike after projection");
        }
        const double norm = std::sqrt(norm2);
        for (int i = 0; i < 4; ++i) {
            basis[s][i] = vector[i] / norm;
        }
    }
    return basis;
}

std::array<Vec4, 3> axis_limit_seeds(const Geometry& geometry, double r, double z) {
    const double psi = geometry.flat() ? 0.0 : -delta_phi(geometry, r);
    const double dx = r * std::cos(psi) - geometry.a * std::sin(psi);
    const double dy = r * std::sin(psi) + geometry.a * std::cos(psi);
    if (z >= 0.0) {
        return {{
            Vec4{0.0, 0.0, 0.0, 1.0},
            Vec4{0.0, dx, dy, 0.0},
            Vec4{0.0, -dy, dx, 0.0},
        }};
    }
    return {{
        Vec4{0.0, 0.0, 0.0, -1.0},
        Vec4{0.0, -dx, -dy, 0.0},
        Vec4{0.0, -dy, dx, 0.0},
    }};
}

// Analytically cancel Δ in the BL→ingoing KS infall boost before
// floating point evaluation. B-D = DΔ/(B+D), A=B²+ΔΣ.
struct InfallFrame {
    Mat4 frame;
    Vec3 beta;
    double lapse;
};

InfallFrame regular_infall_frame(const Geometry& geometry, double r, double theta, double phi) {
    const double a = geometry.a;
    const double sine = exact_pole(theta) ? 0.0 : std::sin(theta);
    const double cosine = std::cos(theta);
    const auto emb = bl_embedding(geometry, r, theta, phi);
    const double cp = std::cos(emb.psi), sp = std::sin(emb.psi);
    const double p = r*r+a*a, d = 2.0*geometry.M*r-geometry.charge*geometry.charge;
    const double sigma = r*r+a*a*cosine*cosine;
    const double b = std::sqrt(d*p), delta = geometry.delta(r);
    const double w = std::sqrt(b*b+delta*sigma);
    const double ratio = d/(sigma*(b+d)), ut = 1.0+b*ratio;
    const Vec3 er{sine*cp, sine*sp, cosine};
    const Vec3 ep{-emb.y, emb.x, 0.0};
    const Vec3 et{(r*cp-a*sp)*cosine, (r*sp+a*cp)*cosine, -r*sine};
    const Vec3 ep_over_sin{-(r*sp+a*cp), r*cp-a*sp, 0.0};
    InfallFrame result{};
    result.frame[0][0] = ut;
    result.frame[1][0] = -w*ratio;
    for (int i=0; i<3; ++i) {
        result.frame[0][i+1] = -b/sigma*er[i]-a*ratio*ep[i];
        result.frame[1][i+1] = w/sigma*er[i]+a*ut/w*ep[i];
        result.frame[2][i+1] = et[i]/std::sqrt(sigma);
        result.frame[3][i+1] = ep_over_sin[i]*std::sqrt(sigma)/w;
    }
    result.beta = {-b/w, 0.0, 0.0};
    result.lapse = std::sqrt(delta*sigma)/w;
    return result;
}

struct AxisVelocity {
    Vec4 u_bl;
    double lapse;
    double omega;
};

AxisVelocity static_zamo_velocity(const Geometry& geometry, double r, double theta) {
    const double sin_th = std::sin(theta);
    const double cos_th = std::cos(theta);
    if (theta == 0.0 || theta == kPi || sin_th == 0.0) {
        const double sigma = r * r + geometry.a * geometry.a;
        if (geometry.flat()) {
            return AxisVelocity{Vec4{1.0, 0.0, 0.0, 0.0}, 1.0, 0.0};
        }
        const double delta = geometry.delta(r);
        const double lapse = std::sqrt(delta / sigma);
        return AxisVelocity{Vec4{1.0 / lapse, 0.0, 0.0, 0.0}, lapse, 0.0};
    }
    const BLMetric g = metric_at(geometry.M, geometry.a, r, sin_th, cos_th, geometry.charge);
    const double lapse = std::sqrt(-1.0 / g.gtt);
    const double omega = -g.g_tphi / g.g_phph;
    return AxisVelocity{Vec4{1.0 / lapse, 0.0, 0.0, omega / lapse}, lapse, omega};
}

struct BLObserver {
    Mat4 frame;
    Vec3 beta;
    double lapse;
    double omega;
    Vec3 scale;
};

BLObserver make_bl_observer(
    double M,
    double a,
    double r,
    double theta,
    double charge,
    const std::string& model,
    std::optional<Vec3> beta_in
) {
    check_exterior(M, a, r, charge);
    if (!(theta > 0.0 && theta < kPi)) {
        throw std::invalid_argument("observer must be off the axis");
    }
    if (model != "boost" && beta_in.has_value()) {
        throw std::invalid_argument("explicit beta requires model='boost'");
    }
    const double q2 = charge * charge;
    const BLMetric g = metric_at(M, a, r, std::sin(theta), std::cos(theta), charge);
    const double lapse = std::sqrt(-1.0 / g.gtt);
    const double omega = -g.g_tphi / g.g_phph;
    const Vec3 scale{std::sqrt(g.g_rr), std::sqrt(g.g_thth), std::sqrt(g.g_phph)};
    Mat4 zamo{};
    zamo[0][0] = 1.0 / lapse;
    zamo[1][1] = 1.0 / scale[0];
    zamo[2][2] = 1.0 / scale[1];
    zamo[3][3] = 1.0 / scale[2];
    zamo[0][3] = omega / lapse;
    Vec3 beta{0.0, 0.0, 0.0};
    if (model == "zamo") {
        beta = {0.0, 0.0, 0.0};
    } else if (model == "static") {
        if (g.g_tt >= 0.0) {
            throw std::invalid_argument("static observer requires timelike time coordinate");
        }
        beta = {0.0, 0.0, -omega * scale[2] / lapse};
    } else if (model == "infall") {
        const double speed2 =
            (2.0 * M * r - q2) * (r * r + a * a) / (g.sigma * g.delta) * lapse * lapse;
        const double speed = std::sqrt(lapse < 0.5 ? 1.0 - lapse * lapse : speed2);
        beta = {-speed, 0.0, 0.0};
    } else if (model == "prograde" || model == "retrograde") {
        if (M == 0.0 || theta != kPi / 2.0) {
            throw std::invalid_argument("circular orbit requires equatorial black hole event");
        }
        const double sign = ((a >= 0.0) ? 1.0 : -1.0) * ((model == "prograde") ? 1.0 : -1.0);
        const double photon = equatorial_photon_radius(M, a, model == "prograde", charge);
        if (r <= photon) {
            throw std::invalid_argument("orbit must be outside the photon orbit");
        }
        double angular = 0.0;
        if (q2 != 0.0) {
            const double rate = sign * std::sqrt(M * r - q2);
            angular = rate / (r * r + a * rate);
        } else {
            angular = sign / (M * std::pow(r / M, 1.5) + sign * a);
        }
        beta = {0.0, 0.0, (angular - omega) * scale[2] / lapse};
    } else if (model == "boost") {
        if (!beta_in.has_value()) {
            throw std::invalid_argument("boost model requires beta");
        }
        beta = *beta_in;
    } else {
        throw std::invalid_argument("unknown observer model");
    }
    const Mat4 transform =
        boost_matrix(beta, model == "infall" ? std::optional<double>(1.0 / lapse) : std::nullopt);
    BLObserver out;
    out.frame = matmul(transform, zamo);
    out.beta = beta;
    out.lapse = lapse;
    out.omega = omega;
    out.scale = scale;
    return out;
}

}  // namespace

Mat4 boost_matrix(const Vec3& beta, std::optional<double> gamma_in) {
    const double b2 = beta[0] * beta[0] + beta[1] * beta[1] + beta[2] * beta[2];
    if (!(b2 < 1.0 || (gamma_in.has_value() && b2 == 1.0))) {
        throw std::invalid_argument("expected three subluminal velocity components");
    }
    const double gamma = gamma_in.has_value() ? *gamma_in : 1.0 / std::sqrt(1.0 - b2);
    Mat4 matrix = identity4();
    matrix[0][0] = gamma;
    for (int i = 0; i < 3; ++i) {
        matrix[0][i + 1] = gamma * beta[i];
        matrix[i + 1][0] = gamma * beta[i];
    }
    const double factor = gamma * gamma / (1.0 + gamma);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            matrix[i + 1][j + 1] += factor * beta[i] * beta[j];
        }
    }
    return matrix;
}

Vec3 direction_in_unrolled_frame(const Vec3& direction, double roll) {
    if (roll == 0.0) {
        return direction;
    }
    const double cosine = std::cos(roll);
    const double sine = std::sin(roll);
    return Vec3{
        direction[0],
        direction[1] * cosine - direction[2] * sine,
        direction[1] * sine + direction[2] * cosine,
    };
}

CartesianObserver::CartesianObserver(
    Geometry geometry_,
    double x,
    double y,
    double z,
    std::string model_,
    std::optional<Vec3> beta_in,
    double T,
    double roll_,
    std::optional<BLEvent> bl_event_
)
    : geometry(std::move(geometry_)),
      model(std::move(model_)),
      roll(roll_),
      event{T, x, y, z},
      r(0.0),
      on_axis(false),
      bl_event(bl_event_) {
    if (!std::isfinite(roll)) {
        throw std::invalid_argument("camera roll must be finite");
    }
    r = kerr_radius(x, y, z, geometry.a);
    if (geometry.flat()) {
        if (r <= 0.0) {
            throw std::invalid_argument("observer must be exterior to the outer horizon");
        }
    } else {
        check_exterior(geometry.M, geometry.a, r, geometry.charge);
    }
    if (!known_model(model)) {
        throw std::invalid_argument("unknown observer model");
    }
    if (model != "boost" && beta_in.has_value()) {
        throw std::invalid_argument("explicit beta requires model='boost'");
    }
    metric = simularity::metric(geometry, x, y, z);
    inverse_metric = simularity::inverse_metric(geometry, x, y, z);
    if (is_on_axis(x, y)) {
        init_axis(model, beta_in);
    } else {
        if (model == "boost" && !beta_in.has_value()) {
            throw std::invalid_argument("boost model requires beta");
        }
        beta = beta_in.value_or(Vec3{0.0, 0.0, 0.0});
        init_from_bl();
    }
    if (roll != 0.0) {
        frame = roll_frame(frame, roll);
    }
    const Mat4 gram = matmul(matmul(frame, metric), transpose(frame));
    const Mat4 eta = ETA;
    double max_err = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            max_err = std::max(max_err, std::fabs(gram[i][j] - eta[i][j]));
        }
    }
    if (max_err > 1e-10) {
        throw std::runtime_error("Cartesian camera frame is not orthonormal");
    }
    u = frame[0];
}

CartesianObserver::CartesianObserver(
    Geometry geometry_, KSEvent event_, Mat4 frame_, std::optional<double> interior_margin
)
    : geometry(std::move(geometry_)), model("ks"), roll(0.0), event(event_), r(0.0),
      frame(frame_), beta{0.0, 0.0, 0.0}, on_axis(is_on_axis(event_.x, event_.y)) {
    require_finite({event.T, event.x, event.y, event.z});
    r = kerr_radius(event.x, event.y, event.z, geometry.a);
    if (geometry.flat()) {
        if (r <= 0.0) throw std::invalid_argument("stored camera requires a nonzero radius");
    } else {
        const auto [rp, rm] = geometry.horizons();
        const double gap = rp - rm;
        const double margin = interior_margin.value_or(std::min(1e-3 * geometry.M, 0.25 * gap));
        if (interior_margin && (!(margin > 0.0) || !std::isfinite(margin))) {
            throw std::invalid_argument("interior margin must be positive and finite");
        }
        interior_stop = rm + margin;
        if (r <= rp && (!(gap > 0.0) || !(*interior_stop > rm && *interior_stop < rp) || r <= *interior_stop)) {
            throw std::invalid_argument("stored camera must stay outside the inner-horizon stop radius");
        }
    }
    for (const auto& row : frame) for (double value : row) {
        if (!std::isfinite(value)) throw std::invalid_argument("stored Kerr-Schild tetrad must be finite");
    }
    metric = simularity::metric(geometry, event.x, event.y, event.z);
    inverse_metric = simularity::inverse_metric(geometry, event.x, event.y, event.z);
    const Mat4 gram = matmul(matmul(frame, metric), transpose(frame));
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        if (!std::isfinite(gram[i][j]) || std::fabs(gram[i][j] - ETA[i][j]) > 1e-10) {
            throw std::runtime_error("Cartesian camera frame is not orthonormal");
        }
    }
    u = frame[0];
    const double orientation = geometry.flat() ? u[0] : dot4(principal_null_covector(geometry, event.x, event.y, event.z), u);
    if (!std::isfinite(orientation) || orientation <= 0.0) {
        throw std::invalid_argument("stored Kerr-Schild four-velocity must be future-directed");
    }
}

CartesianObserver CartesianObserver::from_ks(
    Geometry geometry, double T, double x, double y, double z, const Mat4& frame,
    std::optional<double> interior_margin
) {
    return CartesianObserver(std::move(geometry), KSEvent{T, x, y, z}, frame, interior_margin);
}

CartesianObserver CartesianObserver::from_bl(
    double M,
    double a,
    double r,
    double theta,
    double phi,
    double charge,
    std::string model,
    std::optional<Vec3> beta,
    double t,
    double roll
) {
    Geometry geometry(M, a, charge);
    if (theta == 0.0 || theta == kPi) {
        const double z = theta == 0.0 ? r : -r;
        const double T = t + time_shift(geometry, r);
        CartesianObserver observer(
            geometry, 0.0, 0.0, z, model, beta, T, roll, BLEvent{t, r, theta, phi}
        );
        observer.bl_event = BLEvent{t, r, theta, phi};
        return observer;
    }
    const BLEvent event{t, r, theta, phi};
    const KSEvent ks = bl_to_ks(geometry, event);
    return CartesianObserver(geometry, ks.x, ks.y, ks.z, model, beta, ks.T, roll, event);
}

void CartesianObserver::init_from_bl() {
    BLEvent bl{};
    if (bl_event.has_value()) {
        bl = *bl_event;
    } else {
        bl = ks_to_bl(geometry, event);
        bl_event = bl;
    }
    if (model == "infall" && !geometry.flat()) {
        const auto regular = regular_infall_frame(geometry, bl.r, bl.theta, bl.phi);
        frame = regular.frame;
        beta = regular.beta;
        lapse = regular.lapse;
        jacobian = jacobian_bl_to_ks(geometry, bl.r, bl.theta, bl.phi);
        on_axis = false;
        return;
    }
    const BLObserver source = make_bl_observer(
        geometry.M, geometry.a, bl.r, bl.theta, geometry.charge, model, 
        model == "boost" ? std::optional<Vec3>(beta) : std::nullopt
    );
    const Mat4 jac = jacobian_bl_to_ks(geometry, bl.r, bl.theta, bl.phi);
    jacobian = jac;
    beta = source.beta;
    for (int i = 0; i < 4; ++i) {
        frame[i] = transform_vector_bl_to_ks(jac, source.frame[i]);
    }
    on_axis = false;
    lapse = source.lapse;
}

void CartesianObserver::init_axis(const std::string& model_name, std::optional<Vec3> beta_in) {
    if (model_name == "prograde" || model_name == "retrograde") {
        throw std::invalid_argument(
            "prograde and retrograde circular orbits do not exist on the spin axis"
        );
    }
    const double theta = event.z >= 0.0 ? 0.0 : kPi;
    if (model_name == "infall" && !geometry.flat()) {
        const auto regular = regular_infall_frame(geometry, r, theta, 0.0);
        frame = regular.frame;
        beta = regular.beta;
        lapse = regular.lapse;
        jacobian = std::nullopt;
        bl_event = std::nullopt;
        on_axis = true;
        return;
    }
    const AxisVelocity zamo_bl = static_zamo_velocity(geometry, r, theta);
    if (zamo_bl.omega != 0.0) {
        throw std::runtime_error("axisymmetric frame dragging must vanish on the spin axis");
    }
    const Vec4 u_axis{zamo_bl.u_bl[0], 0.0, 0.0, 0.0};
    const auto spatial = orthonormalize_spatial(metric, u_axis, axis_limit_seeds(geometry, r, event.z));
    Mat4 zamo{};
    zamo[0] = u_axis;
    zamo[1] = spatial[0];
    zamo[2] = spatial[1];
    zamo[3] = spatial[2];
    Vec3 beta_local{0.0, 0.0, 0.0};
    if (model_name == "static" || model_name == "zamo") {
        beta_local = {0.0, 0.0, 0.0};
    } else if (model_name == "infall") {
        if (geometry.flat()) {
            throw std::invalid_argument("infall requires a black hole");
        }
    } else if (model_name == "boost") {
        if (!beta_in.has_value()) {
            throw std::invalid_argument("boost model requires beta");
        }
        beta_local = *beta_in;
    }
    beta = beta_local;
    frame = matmul(boost_matrix(beta), zamo);
    on_axis = true;
    jacobian = std::nullopt;
    bl_event = std::nullopt;
    lapse = zamo_bl.lapse;
}

LocalLaunch CartesianObserver::launch(const Vec3& direction) const {
    const double n2 = direction[0] * direction[0] + direction[1] * direction[1]
        + direction[2] * direction[2];
    if (std::fabs(n2 - 1.0) > 1e-12) {
        throw std::invalid_argument("expected unit viewing direction");
    }
    Vec4 p_up = u;
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 4; ++i) {
            p_up[i] -= direction[k] * frame[k + 1][i];
        }
    }
    Vec4 p_cov = matvec(metric, p_up);
    if (std::fabs(dot4(p_cov, u) + 1.0) > 1e-12) {
        const double scale = -dot4(p_cov, u);
        for (int i = 0; i < 4; ++i) {
            p_cov[i] /= scale;
        }
        p_up = matvec(inverse_metric, p_cov);
    }
    LocalLaunch launch{};
    launch.p_cov = p_cov;
    launch.p_up = p_up;
    launch.E = killing_energy(p_cov);
    launch.Lz = axial_angular_momentum(p_cov, event.x, event.y);
    if (jacobian.has_value()) {
        launch.bl_momentum = matvec(transpose(*jacobian), p_cov);
    }
    return launch;
}

Vec3 CartesianObserver::pointing(bool outward) const {
    return Vec3{outward ? 1.0 : -1.0, 0.0, 0.0};
}

}  // namespace simularity
