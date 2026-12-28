#include <grite/version.hpp>
#include <simularity/camera.hpp>
#include <simularity/gold2020.hpp>
#include <simularity/trace.hpp>
#include <simularity/transfer.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace simularity;

constexpr std::string_view help = R"HELP(GRITE: standalone C++ radiative transfer and ray tracing
Usage:
  grite --version
  grite --help
  grite trace --r R [--mass M --a A --charge Q --theta-deg T --phi-deg P]
                    [--observer static|zamo|infall|prograde|retrograde]
                    [--pointing outward|inward OR --dx X --dy Y --dz Z]
                    [--rtol R --atol A --lam-max L --nfev-max N]
  grite slab --j-nu J --alpha-nu A --nu-hz F --path-cm L [--tau-cut T --steps N]
  grite gold --test 1..5 --size N [--camera-radius-m R --fov-m F --workers W]
                    [--tau-cut T --rtol R --atol A --n-sub N]

trace: geometric units G=c=1; M, A, Q and R are in the same geometric units.
       Angles are degrees, local dx/dy/dz is a finite nonzero direction.
       Defaults M=1, a=Q=0, theta=90, phi=0, static, outward.
slab: comoving cgs emission/absorption, observer frequency in Hz and path in cm.
gold: published analytic Gold model and observing frequency/scale; explicit
      grid size; output is incident intensity and optical depth, not flux or
      an instrument-convolved image.
Output: one schema-versioned JSON object on stdout for successful commands,
        or an unresolved trace object with nonzero exit code.
Exit: 0 success, 2 invalid arguments/input, 3 numerical/solver failure.
)HELP";

class Arguments {
public:
    Arguments(int argc, char** argv) {
        for (int i = 2; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (!flag.starts_with("--") || i + 1 == argc ||
                std::string_view(argv[i + 1]).starts_with("--")) {
                throw std::invalid_argument("expected --name value pairs");
            }
            if (!values_.emplace(flag, argv[i + 1]).second) {
                throw std::invalid_argument("duplicate option: " + flag);
            }
        }
    }

    bool has(const std::string& name) const { return values_.contains(name); }

    std::string text(const std::string& name, const std::optional<std::string>& fallback = {}) {
        auto it = values_.find(name);
        if (it == values_.end()) {
            if (fallback) return *fallback;
            throw std::invalid_argument("missing required option: " + name);
        }
        auto value = std::move(it->second);
        values_.erase(it);
        return value;
    }

    double number(const std::string& name, std::optional<double> fallback = {}) {
        if (!has(name) && fallback) return *fallback;
        const std::string value = text(name);
        std::istringstream input(value);
        input.imbue(std::locale::classic());
        double parsed{};
        if (!(input >> std::noskipws >> parsed) || !input.eof() || !std::isfinite(parsed)) {
            throw std::invalid_argument("expected finite number for " + name);
        }
        return parsed;
    }

    int integer(const std::string& name, std::optional<int> fallback = {}) {
        if (!has(name) && fallback) return *fallback;
        const std::string value = text(name);
        int parsed{};
        const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (ec != std::errc{} || end != value.data() + value.size()) {
            throw std::invalid_argument("expected integer for " + name);
        }
        return parsed;
    }

    void finish() const {
        if (!values_.empty()) throw std::invalid_argument("unknown option: " + values_.begin()->first);
    }

private:
    std::map<std::string, std::string> values_;
};

void positive(double value, std::string_view name) {
    if (!(value > 0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite and positive");
    }
}

void nonnegative(double value, std::string_view name) {
    if (value < 0 || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite and nonnegative");
    }
}

void json_string(std::ostream& out, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 32) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else out << static_cast<char>(c);
    }
    out << '"';
}

void json_number(std::ostream& out, double x) {
    if (std::isfinite(x)) out << x;
    else out << "null";
}

void json_number(std::ostream& out, const std::optional<double>& x) {
    if (x) json_number(out, *x);
    else out << "null";
}

void header(std::ostream& out, std::string_view command) {
    out << "{\"schema_version\":1,\"engine\":\"GRITE\",\"engine_version\":";
    json_string(out, grite::version);
    out << ",\"engine_revision\":";
    json_string(out, grite::revision);
    out << ",\"command\":";
    json_string(out, command);
}

int trace_command(Arguments& args, std::ostream& out) {
    const double mass = args.number("--mass", 1.0);
    const double a = args.number("--a", 0.0);
    const double charge = args.number("--charge", 0.0);
    const double radius = args.number("--r");
    const double theta_deg = args.number("--theta-deg", 90.0);
    const double phi_deg = args.number("--phi-deg", 0.0);
    const std::string model = args.text("--observer", "static");
    nonnegative(mass, "mass");
    positive(radius, "radius");
    if (theta_deg < 0.0 || theta_deg > 180.0) {
        throw std::invalid_argument("theta-deg must be in [0,180]");
    }
    if (model != "static" && model != "zamo" && model != "infall" &&
        model != "prograde" && model != "retrograde") {
        throw std::invalid_argument("unsupported CLI observer model");
    }
    const bool custom = args.has("--dx") || args.has("--dy") || args.has("--dz");
    if (custom && args.has("--pointing")) {
        throw std::invalid_argument("use --pointing or all three --dx/--dy/--dz, not both");
    }
    Vec3 direction{};
    const std::string pointing = custom ? "custom" : args.text("--pointing", "outward");
    if (custom) {
        direction = {args.number("--dx"), args.number("--dy"), args.number("--dz")};
        // Normalize safely before passing the direction to the existing camera.
        const double norm = std::hypot(direction[0], direction[1], direction[2]);
        positive(norm, "direction norm");
        for (double& v : direction) v /= norm;
    } else if (pointing != "outward" && pointing != "inward") {
        throw std::invalid_argument("pointing must be outward or inward");
    }

    TraceOptions opt;
    opt.rtol = args.number("--rtol", opt.rtol);
    opt.atol = args.number("--atol", opt.atol);
    opt.lam_max = args.number("--lam-max", opt.lam_max);
    opt.nfev_max = args.integer("--nfev-max", opt.nfev_max);
    positive(opt.rtol, "rtol");
    positive(opt.atol, "atol");
    positive(opt.lam_max, "lam-max");
    positive(opt.nfev_max, "nfev-max");
    args.finish();

    const double radians = std::numbers::pi / 180.0;
    const auto camera = CartesianObserver::from_bl(mass, a, radius,
        theta_deg * radians, phi_deg * radians, charge, model);
    if (!custom) direction = camera.pointing(pointing == "outward");
    const auto ray = trace_observer(camera, direction, opt);
    const bool escaped_valid = ray.ray_class == "escaped" && std::isfinite(ray.frequency)
        && ray.frequency > 0 && ray.theta && ray.phi
        && std::isfinite(*ray.theta) && std::isfinite(*ray.phi);
    const bool success = !ray.failure && (escaped_valid || ray.ray_class == "captured");

    header(out, "trace");
    out << ",\"input\":{\"mass\":" << mass << ",\"a\":" << a << ",\"charge\":" << charge
        << ",\"r\":" << radius << ",\"theta_deg\":" << theta_deg << ",\"phi_deg\":" << phi_deg
        << ",\"observer\":";
    json_string(out, model);
    out << ",\"pointing\":";
    json_string(out, pointing);
    out << ",\"direction\":[" << direction[0] << ',' << direction[1] << ',' << direction[2]
        << "],\"rtol\":" << opt.rtol << ",\"atol\":" << opt.atol
        << ",\"lam_max\":" << opt.lam_max << ",\"nfev_max\":" << opt.nfev_max << '}';
    out << ",\"resolved\":" << (success ? "true" : "false") << ",\"ray_class\":";
    json_string(out, ray.ray_class);
    out << ",\"frequency_ratio\":"; json_number(out, ray.frequency);
    out << ",\"sky_theta_rad\":"; json_number(out, ray.theta);
    out << ",\"sky_phi_rad\":"; json_number(out, ray.phi);
    out << ",\"E\":"; json_number(out, ray.E);
    out << ",\"L\":"; json_number(out, ray.L);
    out << ",\"Q\":"; json_number(out, ray.Q);
    out << ",\"K\":"; json_number(out, ray.K);
    out << ",\"r_min\":"; json_number(out, ray.r_min);
    out << ",\"failure\":";
    if (ray.failure) json_string(out, *ray.failure);
    else if (!success) json_string(out, "unresolved or invalid trace result");
    else out << "null";
    out << ",\"diagnostics\":";
    if (ray.diagnostics) {
        const auto& d = *ray.diagnostics;
        out << "{\"n_eval\":" << d.n_eval << ",\"n_steps\":" << d.n_steps
            << ",\"rtol_effective\":"; json_number(out, d.rtol_effective);
        out << ",\"null_max\":"; json_number(out, d.null_max);
        out << '}';
    } else out << "null";
    out << "}\n";
    if (!success) {
        std::cerr << "GRITE trace unresolved: "
                  << ray.failure.value_or("invalid trace result") << '\n';
    }
    return success ? 0 : 3;
}

int slab_command(Arguments& args, std::ostream& out) {
    const double j = args.number("--j-nu"), alpha = args.number("--alpha-nu");
    const double nu = args.number("--nu-hz"), length = args.number("--path-cm");
    const double cutoff = args.number("--tau-cut", kDefaultTauCut);
    const int steps = args.integer("--steps", 64);
    nonnegative(j, "j-nu");
    nonnegative(alpha, "alpha-nu");
    positive(nu, "nu-hz");
    nonnegative(length, "path-cm");
    positive(cutoff, "tau-cut");
    positive(steps, "steps");
    args.finish();
    const auto [intensity, tau] = integrate_constant_slab(j, alpha, nu, length, cutoff, steps);
    if (!std::isfinite(intensity) || intensity < 0 || !std::isfinite(tau) || tau < 0) {
        throw std::runtime_error("slab returned an invalid result");
    }
    // The constant slab's requested total depth is alpha * length.
    // A clipped last step can round tau a ULP below cutoff; report the
    // analytic path termination rather than round/comparing the raw result.
    const bool cutoff_reached = tau >= cutoff || alpha * length >= cutoff;
    header(out, "slab");
    out << ",\"input\":{\"j_nu_cgs\":" << j << ",\"alpha_nu_cm_inv\":" << alpha
        << ",\"nu_hz\":" << nu << ",\"path_cm\":" << length
        << ",\"tau_cut\":" << cutoff << ",\"steps\":" << steps
        << "},\"intensity_invariant\":" << intensity << ",\"optical_depth\":" << tau
        << ",\"cutoff_reached\":" << (cutoff_reached ? "true" : "false") << "}\n";
    return 0;
}

int gold_command(Arguments& args, std::ostream& out) {
    const int index = args.integer("--test");
    const int size = args.integer("--size");
    const double radius = args.number("--camera-radius-m", kGoldCameraRadiusM);
    const double fov = args.number("--fov-m", kGoldFovM);
    const int workers = args.integer("--workers", 1);
    TransferOptions opt;
    opt.tau_cut = args.number("--tau-cut", opt.tau_cut);
    opt.rtol = args.number("--rtol", opt.rtol);
    opt.atol = args.number("--atol", opt.atol);
    opt.n_sub = args.integer("--n-sub", opt.n_sub);
    positive(size, "size");
    positive(fov, "fov-m");
    positive(workers, "workers");
    positive(opt.tau_cut, "tau-cut");
    positive(opt.rtol, "rtol");
    positive(opt.atol, "atol");
    positive(opt.n_sub, "n-sub");
    if (radius < 100.0) throw std::invalid_argument("Gold camera radius must be at least 100 M");
    args.finish();

    const auto spec = gold_test(index);
    const auto geometry = spec.geometry();
    const auto camera = CartesianObserver::from_bl(geometry.M, geometry.a, radius,
        kGoldSpinInclinationDeg * std::numbers::pi / 180.0, 0.0, 0.0, "static");
    const auto medium = gold_medium(index);
    opt.r_g_cm = kGoldMassCm;
    opt.nu_obs_hz = kGoldNuObsHz;
    opt.r_obs = radius;
    opt.r_stop = geometry.outer_horizon() + kGoldHorizonGapM * geometry.M;
    opt.r_escape = radius;
    opt.r_emit = *medium.r_max() * geometry.M;
    opt.lam_max = std::max(opt.lam_max, 4.0 * radius);

    const auto n = static_cast<std::size_t>(size);
    std::vector<std::pair<double, double>> pixels;
    if (n > pixels.max_size() / n) throw std::invalid_argument("image dimensions overflow");
    pixels.reserve(n * n);
    const double step = fov / size, half = fov * 0.5;
    positive(step / radius, "pinhole grid spacing");
    for (int row = 0; row < size; ++row) {
        const double y = (half - (row + 0.5) * step) / radius;
        for (int col = 0; col < size; ++col) {
            const double x = (-half + (col + 0.5) * step) / radius;
            pixels.emplace_back(x, y);
        }
    }
    const auto result = integrate_camera_batch(camera, pixels, medium, opt, workers);
    if (result.intensity_nu.size() != pixels.size() ||
        result.optical_depth.size() != pixels.size() || result.stop.size() != pixels.size()) {
        throw std::runtime_error("unexpected native transfer output dimensions");
    }
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        if (!std::isfinite(result.intensity_nu[i]) || result.intensity_nu[i] < 0 ||
            !std::isfinite(result.optical_depth[i]) || result.optical_depth[i] < 0 ||
            (result.stop[i] != "capture" && result.stop[i] != "escape" && result.stop[i] != "tau_cut")) {
            throw std::runtime_error("invalid or unresolved native transfer pixel");
        }
    }
    header(out, "gold");
    out << ",\"input\":{\"test\":" << index << ",\"size\":" << size
        << ",\"mass_geom\":" << geometry.M << ",\"a_geom\":" << geometry.a
        << ",\"charge_geom\":" << geometry.charge
        << ",\"camera_radius_m\":" << radius << ",\"inclination_deg\":" << kGoldSpinInclinationDeg
        << ",\"phi_deg\":0,\"observer\":\"static\""
        << ",\"fov_m\":" << fov << ",\"nu_obs_hz\":" << opt.nu_obs_hz
        << ",\"r_g_cm\":" << opt.r_g_cm << ",\"r_stop\":" << opt.r_stop
        << ",\"r_emit\":" << *opt.r_emit << ",\"r_escape\":" << *opt.r_escape
        << ",\"lam_max\":" << opt.lam_max << ",\"tau_cut\":" << opt.tau_cut
        << ",\"rtol\":" << opt.rtol << ",\"atol\":" << opt.atol
        << ",\"n_sub\":" << opt.n_sub << ",\"workers\":" << workers
        << "},\"shape\":[" << size << ',' << size << "],\"pixel_order\":\"row-major; beta decreasing, alpha increasing\""
        << ",\"intensity_unit\":\"erg s^-1 cm^-2 Hz^-1 sr^-1\",\"intensity_nu\":[";
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        if (i) out << ',';
        out << result.intensity_nu[i];
    }
    out << "],\"optical_depth\":[";
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        if (i) out << ',';
        out << result.optical_depth[i];
    }
    out << "],\"stop\":[";
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        if (i) out << ',';
        json_string(out, result.stop[i]);
    }
    out << "]}\n";
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::cout.imbue(std::locale::classic());
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << "GRITE " << grite::version << " (" << grite::revision << ")\n";
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << help;
        return 0;
    }
    if (argc < 2) {
        std::cerr << help;
        return 2;
    }
    const std::string_view cmd = argv[1];
    if (argc == 3 && std::string_view(argv[2]) == "--help" &&
        (cmd == "trace" || cmd == "slab" || cmd == "gold")) {
        std::cout << help;
        return 0;
    }
    try {
        Arguments args(argc, argv);
        if (cmd == "trace") return trace_command(args, std::cout);
        if (cmd == "slab") return slab_command(args, std::cout);
        if (cmd == "gold") return gold_command(args, std::cout);
        throw std::invalid_argument("unknown command");
    } catch (const std::invalid_argument& exc) {
        std::cerr << "GRITE input error: " << exc.what() << '\n';
        return 2;
    } catch (const std::exception& exc) {
        std::cerr << "GRITE solver error: " << exc.what() << '\n';
        return 3;
    }
}
