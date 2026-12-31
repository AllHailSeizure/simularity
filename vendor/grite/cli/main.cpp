#include <grite/version.hpp>
#include "runfile.hpp"
#include <simularity/camera.hpp>
#include <simularity/batch.hpp>
#include <simularity/disc_trace.hpp>
#include <simularity/riaf.hpp>
#include <simularity/jet.hpp>
#include <simularity/grmhd.hpp>
#include <fstream>
#include <simularity/gold2020.hpp>
#include <simularity/trace.hpp>
#include <simularity/transfer.hpp>
#include <simularity/polarized_transfer.hpp>
#include <simularity/polarized_synchrotron.hpp>
#include <simularity/polarized_imaging.hpp>
#include <simularity/polarized_disc.hpp>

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
  grite run FILE   (versioned portable JSON experiment)
  grite geometry --x X --y Y --z Z [--mass M --a A --charge Q]
  grite observer --r R [--mass M --a A --charge Q --theta-deg T --phi-deg P --observer MODEL]
  grite trace-history [trace options]
  grite trace-batch --directions FILE --r R [observer options --workers W]
  grite disc [trace options] --r-out R
  grite trace-batch: whitespace-separated local dx dy dz, one ray per line.
  grite trace-history: finite accepted Kerr-Schild states only.
  grite polarized-thin-disc [--size N --a A --r-out R --camera-radius-m R --theta-deg T --fov-m F --mass-msun M --mdot-edd-rest R --nu-hz F --color-factor C --max-step L --workers W]
  grite polarized-riaf|polarized-grmhd [corresponding scalar input options; --max-step instead of --tau-cut]
  grite riaf|jet --size N --r-g-cm LENGTH --nu-hz F --camera-radius-m R --fov-m F [--a A --theta-deg T --workers W]
  grite grmhd --snapshot FILE --size N --nu-hz F --camera-radius-m R --fov-m F [--theta-deg T --workers W]
  Image options: --phi-deg --rtol --atol --tau-cut --n-sub --lam-max --horizon-gap
  RIAF options: --r-max --r-ref --n-e0 --n-index --theta-e0 --theta-index
                --scale-height --kappa-k --kappa-ff --b-geometry --b-norm --b0
                --b-index --plasma-beta --ion-temperature-ratio --helical-pitch
  Jet options: --kappa (required) --r-max --z-min --r-ref --n-e0 --n-index
               --theta-e0 --theta-index --b0 --field-rotation-fraction
               --parallel-beta --sheath-inner-flux
  GRMHD options: --r-high --r-low --sigma-cut --gamma-electron --gamma-proton
                 snapshot format GRITE-SNAPSHOT-1, documented in README.
  grite --version
  grite --help
  grite trace --r R [--mass M --a A --charge Q --theta-deg T --phi-deg P]
                    [--observer static|zamo|infall|prograde|retrograde]
                    [--pointing outward|inward OR --dx X --dy Y --dz Z]
                    [--rtol R --atol A --lam-max L --nfev-max N]
  grite polarized-coefficients --nu-hz F --n-e N --theta-e T --b-gauss B --cos-pitch C
  grite polarized-slab --j-i J --alpha-i A --path-cm L [--j-q --j-u --j-v --alpha-q --alpha-u --alpha-v --rho-q --rho-u --rho-v --incident-i --incident-q --incident-u --incident-v --domain passive|formal-benchmark]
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
    explicit Arguments(std::map<std::string,std::string> values): values_(std::move(values)) {}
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

const grite_run::RunFile* active_run = nullptr; // Single-command CLI, not a library global.

void header(std::ostream& out, std::string_view command) {
    out << "{\"schema_version\":1,\"engine\":\"GRITE\",\"engine_version\":";
    json_string(out, grite::version);
    out << ",\"engine_revision\":";
    json_string(out, grite::revision);
    out << ",\"command\":";
    json_string(out, command);
    if (active_run) grite_run::write_provenance(out, *active_run);
}

int trace_command(Arguments& args, std::ostream& out, bool history = false) {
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
    const auto path = history ? std::optional(trace_observer_history(camera, direction, opt)) : std::nullopt;
    const auto ray = path ? path->result : trace_observer(camera, direction, opt);
    const bool escaped_valid = ray.ray_class == "escaped" && std::isfinite(ray.frequency)
        && ray.frequency > 0 && ray.theta && ray.phi
        && std::isfinite(*ray.theta) && std::isfinite(*ray.phi);
    const bool success = !ray.failure && (escaped_valid || ray.ray_class == "captured");

    header(out, history ? "trace-history" : "trace");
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
    if (path) {
        out << ",\"asymptotic_tail_not_sampled\":" << (path->asymptotic_tail_not_sampled ? "true" : "false")
            << ",\"history_columns\":[\"affine\",\"T\",\"x\",\"y\",\"z\",\"p_T\",\"p_x\",\"p_y\",\"p_z\"],\"history\":[";
        bool first = true;
        for (const auto& sample : path->samples) {
            if (!first) out << ',';
            first = false;
            out << '['; json_number(out, sample.affine);
            for (double value : sample.state.as_array()) { out << ','; json_number(out, value); }
            out << ']';
        }
        out << ']';
    }
    out << "}\n";
    if (!success) {
        std::cerr << "GRITE trace unresolved: "
                  << ray.failure.value_or("invalid trace result") << '\n';
    }
    return success ? 0 : 3;
}

int polarized_coefficients_command(Arguments& args,std::ostream& out){
    const double nu=args.number("--nu-hz"),ne=args.number("--n-e"),
        theta=args.number("--theta-e"),b=args.number("--b-gauss"),cosine=args.number("--cos-pitch");
    args.finish();
    const auto c=polarized_thermal_fit(nu,ne,theta,b,cosine);
    const auto array=[&out](const auto& values){
        out << '[';
        for(size_t i=0;i<values.size();++i){if(i)out<<',';json_number(out,values[i]);}
        out<<']';
    };
    header(out,"polarized-coefficients");
    out<<",\"input\":{\"nu_hz\":"<<nu<<",\"n_e_cm_inv3\":"<<ne<<",\"theta_e\":"<<theta
       <<",\"b_gauss\":"<<b<<",\"cos_pitch\":"<<cosine<<"},\"model\":\"published_fit_provisional\",\"j_nu_cgs\":";
    array(c.j);out<<",\"alpha_cm_inv\":";array(c.alpha);out<<",\"rho_cm_inv\":";array(c.rho);out<<"}\n";
    return 0;
}


int polarized_slab_command(Arguments& args, std::ostream& out) {
    PolarizedCoefficients c;
    c.j = {args.number("--j-i"),args.number("--j-q",0.0),args.number("--j-u",0.0),args.number("--j-v",0.0)};
    c.alpha = {args.number("--alpha-i"),args.number("--alpha-q",0.0),args.number("--alpha-u",0.0),args.number("--alpha-v",0.0)};
    c.rho = {args.number("--rho-q",0.0),args.number("--rho-u",0.0),args.number("--rho-v",0.0)};
    const Vec4 incident{args.number("--incident-i",0.),args.number("--incident-q",0.),args.number("--incident-u",0.),args.number("--incident-v",0.)};
    const double path = args.number("--path-cm");
    const std::string domain = args.text("--domain", "passive");
    if (domain != "passive" && domain != "formal-benchmark")
        throw std::invalid_argument("domain must be passive or formal-benchmark");
    args.finish();
    const Vec4 result = integrate_polarized_slab(c,path,incident,
        domain=="passive" ? PolarizedDomain::passive_physical : PolarizedDomain::formal_benchmark);
    const auto array = [&out](const auto& values){
        out << '[';
        for (size_t i=0;i<values.size();++i) { if (i) out << ','; json_number(out,values[i]); }
        out << ']';
    };
    header(out,"polarized-slab");
    out << ",\"input\":{\"j\":"; array(c.j);
    out << ",\"alpha\":"; array(c.alpha);
    out << ",\"rho\":"; array(c.rho);
    out << ",\"incident\":"; array(incident);
    out << ",\"path_cm\":" << path << ",\"domain\":"; json_string(out,domain);
    out << "},\"stokes_order\":[\"I\",\"Q\",\"U\",\"V\"],\"stokes_nu_cgs\":";
    array(result);
    out << "}\n";
    return 0;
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

template<class Range>
void json_array(std::ostream& out, const Range& values) {
    out << '[';
    bool first=true;
    for (const auto& v : values) {
        if (!first) out << ',';
        first=false;
        json_number(out, v);
    }
    out << ']';
}

void json_matrix(std::ostream& out, const Mat4& matrix) {
    out << '[';
    for (std::size_t i=0; i<4; ++i) {
        if (i) out << ',';
        json_array(out,matrix[i]);
    }
    out << ']';
}

Geometry geometry_args(Arguments& args) {
    const double mass=args.number("--mass",1.0), a=args.number("--a",0.0), q=args.number("--charge",0.0);
    return Geometry(mass,a,q);
}

CartesianObserver observer_args(Arguments& args, const Geometry& g) {
    const double r=args.number("--r"), th=args.number("--theta-deg",90.), ph=args.number("--phi-deg",0.);
    positive(r,"r");
    if (th<0 || th>180) throw std::invalid_argument("theta-deg must be in [0,180]");
    const auto model=args.text("--observer","static");
    if (model!="static" && model!="zamo" && model!="infall" && model!="prograde" && model!="retrograde")
        throw std::invalid_argument("unsupported CLI observer model");
    return CartesianObserver::from_bl(g.M,g.a,r,th*std::numbers::pi/180.,ph*std::numbers::pi/180.,g.charge,model);
}

void require_finite_matrix(const Mat4& matrix) {
    for (const auto& row : matrix) for (double value : row)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite metric or frame");
}

void check_camera(const CartesianObserver& camera) {
    require_finite_matrix(camera.frame);
    for (double value : {camera.event.T,camera.event.x,camera.event.y,camera.event.z,camera.r})
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite observer event");
    for (double value : camera.u)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite observer velocity");
}

void camera_json(std::ostream& out, const CartesianObserver& camera) {
    out << "{\"mass\":" << camera.geometry.M << ",\"a\":" << camera.geometry.a << ",\"charge\":" << camera.geometry.charge
        << ",\"r\":" << camera.r << ",\"observer\":";
    json_string(out,camera.model);
    out << ",\"event_ks\":[";
    json_number(out,camera.event.T); out << ','; json_number(out,camera.event.x);
    out << ','; json_number(out,camera.event.y); out << ','; json_number(out,camera.event.z);
    out << "],\"u\":"; json_array(out,camera.u); out << ",\"frame\":"; json_matrix(out,camera.frame); out << '}';
}

int geometry_command(Arguments& args,std::ostream& out) {
    const auto g=geometry_args(args);
    const double x=args.number("--x"), y=args.number("--y"), z=args.number("--z");
    args.finish();
    const auto cov=metric(g,x,y,z), con=inverse_metric(g,x,y,z);
    require_finite_matrix(cov); require_finite_matrix(con);
    const double radius=kerr_radius(x,y,z,g.a);
    if (!std::isfinite(radius)) throw std::runtime_error("nonfinite KS radius");
    header(out,"geometry");
    out << ",\"input\":{\"mass\":" << g.M << ",\"a\":" << g.a << ",\"charge\":" << g.charge
        << ",\"x\":" << x << ",\"y\":" << y << ",\"z\":" << z << "},\"radius\":";
    json_number(out,radius); out << ",\"metric\":"; json_matrix(out,cov);
    out << ",\"inverse_metric\":"; json_matrix(out,con); out << "}\n"; return 0;
}

int observer_command(Arguments& args,std::ostream& out) {
    const auto g=geometry_args(args);
    const auto camera=observer_args(args,g); args.finish(); check_camera(camera);
    header(out,"observer"); out << ",\"observer\":"; camera_json(out,camera); out << "}\n"; return 0;
}

template<class Opt>
void trace_options(Arguments& args,Opt& opt) {
    opt.rtol=args.number("--rtol",opt.rtol); opt.atol=args.number("--atol",opt.atol);
    opt.lam_max=args.number("--lam-max",opt.lam_max); opt.nfev_max=args.integer("--nfev-max",opt.nfev_max);
    positive(opt.rtol,"rtol"); positive(opt.atol,"atol"); positive(opt.lam_max,"lam-max"); positive(opt.nfev_max,"nfev-max");
}

Vec3 read_direction(Arguments& args,const CartesianObserver& camera) {
    if (args.has("--dx") || args.has("--dy") || args.has("--dz")) {
        if (args.has("--pointing")) throw std::invalid_argument("choose pointing or direction");
        Vec3 d{args.number("--dx"),args.number("--dy"),args.number("--dz")};
        const double norm=std::hypot(d[0],d[1],d[2]); positive(norm,"direction norm");
        for (auto& v:d) v/=norm;
        return d;
    }
    const auto pointing=args.text("--pointing","outward");
    if (pointing!="outward" && pointing!="inward") throw std::invalid_argument("invalid pointing");
    return camera.pointing(pointing=="outward");
}

int disc_command(Arguments& args,std::ostream& out) {
    const auto g=geometry_args(args);
    positive(g.M,"mass");
    const auto camera=observer_args(args,g); check_camera(camera);
    const auto direction=read_direction(args,camera);
    const ThinDisc disc(g.M,g.a/g.M,args.number("--r-out"),g.charge);
    DiscTraceOptions opt; trace_options(args,opt); args.finish();
    const auto hit=trace_disc_observer(camera,direction,disc,opt);
    header(out,"disc"); out << ",\"observer\":"; camera_json(out,camera);
    out << ",\"direction\":"; json_array(out,direction);
    out << ",\"rtol\":" << opt.rtol << ",\"atol\":" << opt.atol << ",\"lam_max\":" << opt.lam_max << ",\"nfev_max\":" << opt.nfev_max << ",\"r_out\":" << disc.r_out << ",\"r_isco\":" << disc.r_isco()
        << ",\"hit\":" << (hit.hit?"true":"false") << ",\"status\":"; json_string(out,hit.status);
    out << ",\"order\":" << hit.order << ",\"r\":"; json_number(out,hit.r);
    out << ",\"phi_rad\":"; json_number(out,hit.phi);
    out << ",\"g\":"; json_number(out,hit.g); out << ",\"g_inf\":"; json_number(out,hit.g_inf);
    out << ",\"mu_em\":"; json_number(out,hit.mu_em); out << "}\n";
    const bool ok=hit.hit || hit.status=="miss" || hit.status=="capture" || hit.status=="escape";
    if (!ok) std::cerr << "GRITE disc unresolved: " << hit.status << '\n';
    return ok?0:3;
}

int batch_command(Arguments& args,std::ostream& out) {
    const auto g=geometry_args(args); const auto camera=observer_args(args,g); check_camera(camera);
    BatchTraceOptions opt; trace_options(args,opt.trace); opt.workers=args.integer("--workers",1);
    positive(opt.workers,"workers");
    if(opt.workers>256)throw std::invalid_argument("workers limit 256");
    const auto path=args.text("--directions");
    std::ifstream direct;
    std::unique_ptr<grite_run::VerifiedAsset> asset;
    if(active_run) asset=std::make_unique<grite_run::VerifiedAsset>(active_run->assets.at("directions"));
    else direct.open(path);
    std::istream& file=asset?asset->stream():direct;
    file.imbue(std::locale::classic());
    args.finish(); if (!file) throw std::invalid_argument("cannot open direction file");
    std::vector<Vec3> directions; std::string line;
    while (std::getline(file,line)) {
        std::istringstream row(line); row.imbue(std::locale::classic());
        Vec3 d{}; std::string extra;
        if (!(row>>d[0]>>d[1]>>d[2]) || row>>extra) throw std::invalid_argument("expected exactly three direction components per line");
        const auto norm=std::hypot(d[0],d[1],d[2]); positive(norm,"direction norm");
        for (auto& v:d) v/=norm;
        if (directions.size()==1000000) throw std::invalid_argument("direction file exceeds 1000000 rows");
        directions.push_back(d);
    }
    if (!file.eof()) throw std::invalid_argument("direction file read failed");
    if(asset) asset->verify();
    const auto batch=trace_directions_batch(camera,directions,opt);
    header(out,"trace-batch"); out << ",\"observer\":"; camera_json(out,camera);
    out << ",\"workers\":" << opt.workers << ",\"rtol\":" << opt.trace.rtol << ",\"atol\":" << opt.trace.atol << ",\"lam_max\":" << opt.trace.lam_max << ",\"nfev_max\":" << opt.trace.nfev_max << ",\"rays\":[";
    bool ok=true;
    for (std::size_t i=0;i<batch.rays.size();++i) {
        if (i) out << ',';
        const auto& ray=batch.rays[i];
        const bool resolved=!ray.failure && (ray.ray_class=="captured" || (ray.ray_class=="escaped" && ray.theta && ray.phi && std::isfinite(*ray.theta) && std::isfinite(*ray.phi) && std::isfinite(ray.frequency) && ray.frequency>0));
        ok=ok&&resolved;
        out << "{\"direction\":"; json_array(out,directions[i]); out << ",\"resolved\":" << (resolved?"true":"false") << ",\"ray_class\":"; json_string(out,ray.ray_class);
        out << ",\"frequency_ratio\":"; json_number(out,ray.frequency); out << ",\"sky_theta_rad\":"; json_number(out,ray.theta);
        out << ",\"sky_phi_rad\":"; json_number(out,ray.phi); out << ",\"failure\":";
        if (ray.failure) json_string(out,*ray.failure); else if (!resolved) json_string(out,"unresolved trace"); else out << "null";
        out << '}';
    }
    out << "]}\n"; if (!ok) std::cerr << "GRITE batch contains unresolved rays\n"; return ok?0:3;
}


// All image commands use M=1 geometric length units and an explicit physical scale.
struct ImageRequest {
    int size, workers;
    double radius, fov, theta_deg, phi_deg;
    double polarized_max_step=.25;
    TransferOptions opt;
};

ImageRequest image_request(Arguments& args, const Geometry& g, double r_g_cm, double r_stop, double r_emit, bool polarized=false) {
    ImageRequest req{};
    req.size=args.integer("--size"); req.workers=args.integer("--workers",1);
    req.radius=args.number("--camera-radius-m"); req.fov=args.number("--fov-m");
    req.theta_deg=args.number("--theta-deg",90.); req.phi_deg=args.number("--phi-deg",0.);
    positive(req.size,"size"); positive(req.workers,"workers"); positive(req.radius,"camera-radius-m"); positive(req.fov,"fov-m");
    if(req.size>2048 || req.workers>256) throw std::invalid_argument("image size limit 2048; workers limit 256");
    if(req.theta_deg<0 || req.theta_deg>180 || req.radius<=r_emit || r_stop<=g.outer_horizon() || r_stop>=r_emit)
        throw std::invalid_argument("camera must be outside emitting medium; invalid angle or stop radius");
    req.opt.r_g_cm=r_g_cm; req.opt.nu_obs_hz=args.number("--nu-hz"); req.opt.r_obs=req.radius;
    req.opt.r_stop=r_stop; req.opt.r_emit=r_emit; req.opt.r_escape=req.radius;
    req.opt.lam_max=args.number("--lam-max",std::max(req.opt.lam_max,4*req.radius));
    if (!std::isfinite(4*req.radius) || req.opt.lam_max < 4*req.radius)
        throw std::invalid_argument("image lam-max must be at least four times camera radius");
    req.opt.rtol=args.number("--rtol",polarized ? 1e-10 : req.opt.rtol); req.opt.atol=args.number("--atol",polarized ? 1e-12 : req.opt.atol);
    if(polarized){req.polarized_max_step=args.number("--max-step",req.polarized_max_step);positive(req.polarized_max_step,"max-step");}
    else req.opt.tau_cut=args.number("--tau-cut",req.opt.tau_cut);
    req.opt.n_sub=args.integer("--n-sub",req.opt.n_sub);
    positive(r_g_cm,"r-g-cm"); positive(req.opt.nu_obs_hz,"nu-hz"); positive(req.opt.lam_max,"lam-max");
    positive(req.opt.rtol,"rtol"); positive(req.opt.atol,"atol"); positive(req.opt.tau_cut,"tau-cut"); positive(req.opt.n_sub,"n-sub");
    args.finish(); return req;
}

int render_image(std::string_view command,const Geometry& g,const TransferMedium& medium,
                 const ImageRequest& req,const std::string& model_json,std::ostream& out) {
    const auto camera=CartesianObserver::from_bl(g.M,g.a,req.radius,req.theta_deg*std::numbers::pi/180.,
                                                 req.phi_deg*std::numbers::pi/180.,g.charge,"static");
    const double step=req.fov/req.size, half=req.fov*0.5;
    positive(step/req.radius,"pinhole spacing");
    std::vector<std::pair<double,double>> pixels;
    pixels.reserve(static_cast<std::size_t>(req.size)*req.size);
    for(int row=0; row<req.size; ++row)
        for(int col=0;col<req.size;++col)
            pixels.emplace_back((-half+(col+0.5)*step)/req.radius,(half-(row+0.5)*step)/req.radius);
    const auto result=integrate_camera_batch(camera,pixels,medium,req.opt,req.workers);
    if(result.intensity_nu.size()!=pixels.size() || result.optical_depth.size()!=pixels.size() || result.stop.size()!=pixels.size())
        throw std::runtime_error("unexpected native transfer dimensions");
    for(std::size_t i=0;i<pixels.size();++i)
        if(!std::isfinite(result.intensity_nu[i]) || result.intensity_nu[i]<0 ||
           !std::isfinite(result.optical_depth[i]) || result.optical_depth[i]<0 ||
           (result.stop[i]!="capture" && result.stop[i]!="escape" && result.stop[i]!="tau_cut"))
            throw std::runtime_error("invalid or unresolved native transfer pixel");
    header(out,command);
    const auto& opt=req.opt;
    out << ",\"input\":{\"mass_geom\":1,\"a_geom\":" << g.a << ",\"charge_geom\":0,\"camera_radius_m\":" << req.radius
        << ",\"theta_deg\":" << req.theta_deg << ",\"phi_deg\":" << req.phi_deg << ",\"observer\":\"static\",\"fov_m\":" << req.fov
        << ",\"workers\":" << req.workers << ",\"size\":" << req.size << ",\"r_g_cm\":" << opt.r_g_cm
        << ",\"nu_obs_hz\":" << opt.nu_obs_hz << ",\"r_stop\":" << opt.r_stop << ",\"r_emit\":" << *opt.r_emit
        << ",\"r_escape\":" << *opt.r_escape << ",\"lam_max\":" << opt.lam_max << ",\"rtol\":" << opt.rtol
        << ",\"atol\":" << opt.atol << ",\"tau_cut\":" << opt.tau_cut << ",\"n_sub\":" << opt.n_sub
        << ",\"model\":" << model_json << "},\"shape\":[" << req.size << ',' << req.size
        << "],\"pixel_order\":\"row-major; beta decreasing, alpha increasing\",\"intensity_unit\":\"erg s^-1 cm^-2 Hz^-1 sr^-1\",\"intensity_nu\":";
    json_array(out,result.intensity_nu); out << ",\"optical_depth\":"; json_array(out,result.optical_depth); out << ",\"stop\":[";
    for(std::size_t i=0;i<pixels.size();++i){if(i)out<<',';json_string(out,result.stop[i]);}
    out << "]}\n"; return 0;
}

int polarized_disc_command(Arguments& args,std::ostream& out){
    const double spin=args.number("--a",.99),r_out=args.number("--r-out",100.);
    const double radius=args.number("--camera-radius-m",10000.);
    const double inclination=args.number("--theta-deg",75.),phi=args.number("--phi-deg",0.);
    const double fov=args.number("--fov-m",40.);
    const int size=args.integer("--size",80),workers=args.integer("--workers",1);
    const ThinDisc disc(1.,spin,r_out);
    PolarizedDiscOptions opt;
    opt.mass_msun=args.number("--mass-msun",opt.mass_msun);
    opt.mdot_edd_rest=args.number("--mdot-edd-rest",opt.mdot_edd_rest);
    opt.nu_obs_hz=args.number("--nu-hz",opt.nu_obs_hz);
    opt.color_factor=args.number("--color-factor",opt.color_factor);
    opt.r_stop=disc.geometry().outer_horizon()+args.number("--horizon-gap",.01);
    opt.r_escape=radius*(1.+1e-6);
    opt.lam_max=args.number("--lam-max",4*radius);
    opt.max_step=args.number("--max-step",opt.max_step);
    opt.rtol=args.number("--rtol",opt.rtol);opt.atol=args.number("--atol",opt.atol);
    if(size<1||size>2048||workers<1||workers>256||radius<=r_out||fov<=0||
       inclination<0||inclination>180||inclination==90||opt.lam_max<4*radius)
        throw std::invalid_argument("invalid polarized thin-disc image options");
    args.finish();
    const auto camera=CartesianObserver::from_bl(1.,spin,radius,inclination*std::numbers::pi/180.,
        phi*std::numbers::pi/180.,0.,"static");
    const double step=fov/size,half=fov*.5;
    std::vector<PolarizedDiscRay> rays(static_cast<size_t>(size)*size);
    parallel_for(rays.size(),workers,[&](size_t i){
        const int row=static_cast<int>(i/size),col=static_cast<int>(i%size);
        const double x=(-half+(col+.5)*step)/radius,y=(half-(row+.5)*step)/radius;
        const double norm=std::hypot(1.,x,y);
        try {rays[i]=polarized_thin_disc_ray(camera,{-1/norm,-y/norm,x/norm},disc,opt);}
        catch(const std::exception& e){throw std::runtime_error("thin-disc pixel ("+std::to_string(row)+","+std::to_string(col)+"): "+e.what());}
    });
    header(out,"polarized-thin-disc");
    out<<",\"input\":{\"a\":"<<spin<<",\"r_out_m\":"<<r_out<<",\"camera_radius_m\":"<<radius
       <<",\"theta_deg\":"<<inclination<<",\"phi_deg\":"<<phi<<",\"fov_m\":"<<fov
       <<",\"size\":"<<size<<",\"workers\":"<<workers<<",\"mass_msun\":"<<opt.mass_msun
       <<",\"mdot_over_Ledd_c2\":"<<opt.mdot_edd_rest<<",\"nu_obs_hz\":"<<opt.nu_obs_hz
       <<",\"color_factor\":"<<opt.color_factor<<",\"r_stop\":"<<opt.r_stop<<",\"r_escape\":"<<opt.r_escape
       <<",\"lam_max\":"<<opt.lam_max<<",\"max_step\":"<<opt.max_step<<",\"rtol\":"<<opt.rtol<<",\"atol\":"<<opt.atol
       <<"},\"shape\":["<<size<<','<<size<<"],\"pixel_order\":\"row-major; beta decreasing, alpha increasing\","
       <<"\"stokes_order\":[\"I\",\"Q\",\"U\",\"V\"],\"basis\":\"projected observer azimuthal e1; right-handed with future photon direction\","
       <<"\"intensity_unit\":\"erg s^-1 cm^-2 Hz^-1 sr^-1\",\"stokes_nu_cgs\":[";
    for(size_t i=0;i<rays.size();++i){if(i)out<<',';json_array(out,rays[i].stokes_nu_cgs);}
    out<<"],\"stop\":[";
    for(size_t i=0;i<rays.size();++i){if(i)out<<',';json_string(out,rays[i].stop);}
    out<<"],\"r_hit_m\":[";
    for(size_t i=0;i<rays.size();++i){if(i)out<<',';json_number(out,rays[i].r_hit);}
    out<<"]}\n";return 0;
}


int render_polarized_image(std::string_view command,const Geometry& g,const TransferMedium& medium,
    const ImageRequest& req,const std::string& model_json,std::ostream& out) {
    const auto camera=CartesianObserver::from_bl(g.M,g.a,req.radius,req.theta_deg*std::numbers::pi/180.,
        req.phi_deg*std::numbers::pi/180.,g.charge,"static");
    PolarizedImageOptions opt;opt.r_g_cm=req.opt.r_g_cm;opt.nu_obs_hz=req.opt.nu_obs_hz;
    opt.r_stop=req.opt.r_stop;opt.r_escape=req.radius+1e-6*req.radius;opt.r_emit=req.opt.r_emit;
    if(const auto* grmhd=dynamic_cast<const GrmhdMedium*>(&medium))
        if(grmhd->plasma.grid.r_in>opt.r_stop)opt.r_emit_inner=grmhd->plasma.grid.r_in;
    opt.lam_max=req.opt.lam_max;opt.rtol=req.opt.rtol;opt.atol=req.opt.atol;opt.n_sub=req.opt.n_sub;opt.max_step=req.polarized_max_step;
    const double step=req.fov/req.size,half=req.fov*.5;
    positive(step/req.radius,"pinhole spacing");
    std::vector<std::pair<double,double>> pixels;
    pixels.reserve(static_cast<std::size_t>(req.size)*req.size);
    for(int row=0;row<req.size;++row)for(int col=0;col<req.size;++col)
        pixels.emplace_back((-half+(col+.5)*step)/req.radius,(half-(row+.5)*step)/req.radius);
    const auto result=integrate_polarized_camera_batch(camera,pixels,thermal_polarized_sampler(g,medium),opt,req.workers);
    header(out,command);
    out<<",\"input\":{\"mass_geom\":1,\"a_geom\":"<<g.a<<",\"charge_geom\":0,\"camera_radius_m\":"<<req.radius
       <<",\"theta_deg\":"<<req.theta_deg<<",\"phi_deg\":"<<req.phi_deg<<",\"fov_m\":"<<req.fov
       <<",\"workers\":"<<req.workers<<",\"size\":"<<req.size<<",\"r_g_cm\":"<<opt.r_g_cm<<",\"nu_obs_hz\":"<<opt.nu_obs_hz
       <<",\"r_stop\":"<<opt.r_stop<<",\"r_escape\":"<<opt.r_escape<<",\"r_emit\":"<<*opt.r_emit<<",\"r_emit_inner\":";
    if(opt.r_emit_inner)out<<*opt.r_emit_inner;else out<<"null";
    out<<",\"lam_max\":"<<opt.lam_max<<",\"max_step\":"<<opt.max_step<<",\"rtol\":"<<opt.rtol<<",\"atol\":"<<opt.atol
       <<",\"n_sub\":"<<opt.n_sub<<",\"model\":"<<model_json<<"},\"shape\":["<<req.size<<','<<req.size
       <<"],\"pixel_order\":\"row-major; beta decreasing, alpha increasing\",\"stokes_order\":[\"I\",\"Q\",\"U\",\"V\"],"
       <<"\"basis\":\"projected observer azimuthal e1; right-handed with future photon direction\","
       <<"\"coefficient_model\":\"published_fit_provisional\",\"intensity_unit\":\"erg s^-1 cm^-2 Hz^-1 sr^-1\",\"stokes_nu_cgs\":[";
    for(size_t i=0;i<result.size();++i){if(i)out<<',';json_array(out,result[i].stokes_nu_cgs);}
    out<<"],\"optical_depth_I\":[";
    for(size_t i=0;i<result.size();++i){if(i)out<<',';out<<result[i].optical_depth_I;}
    out<<"],\"stop\":[";
    for(size_t i=0;i<result.size();++i){if(i)out<<',';json_string(out,result[i].stop);}
    out<<"],\"transfer_steps\":[";
    for(size_t i=0;i<result.size();++i){if(i)out<<',';out<<result[i].transfer_steps;}
    out<<"]}\n";return 0;
}


int analytic_image_command(Arguments& args,std::ostream& out,bool jet,bool polarized=false) {
    Geometry g(1.,args.number("--a",0.),0.);
    const double rg=args.number("--r-g-cm");
    std::ostringstream model; model.imbue(std::locale::classic()); model << std::setprecision(std::numeric_limits<double>::max_digits10) << '{';
    if(jet) {
        ParabolicJetPlasma p(g);
        p.r_max=args.number("--r-max",p.r_max); p.z_min=args.number("--z-min",p.z_min);
        p.r_ref=args.number("--r-ref",p.r_ref); p.n_e0=args.number("--n-e0",p.n_e0);
        p.n_index=args.number("--n-index",p.n_index); p.theta_e0=args.number("--theta-e0",p.theta_e0);
        p.theta_index=args.number("--theta-index",p.theta_index); p.b0=args.number("--b0",p.b0);
        p.field_rotation_fraction=args.number("--field-rotation-fraction",p.field_rotation_fraction);
        p.parallel_beta=args.number("--parallel-beta",p.parallel_beta); p.sheath_inner_flux=args.number("--sheath-inner-flux",p.sheath_inner_flux);
        const double kappa=args.number("--kappa");
        const double gap=args.number("--horizon-gap",kRiafHorizonGapM); positive(gap,"horizon-gap");
        model << "\"r_max\":"<<p.r_max<<",\"z_min\":"<<p.z_min<<",\"r_ref\":"<<p.r_ref<<",\"n_e0\":"<<p.n_e0
            <<",\"n_index\":"<<p.n_index<<",\"theta_e0\":"<<p.theta_e0<<",\"theta_index\":"<<p.theta_index<<",\"b0\":"<<p.b0
            <<",\"field_rotation_fraction\":"<<p.field_rotation_fraction<<",\"parallel_beta\":"<<p.parallel_beta
            <<",\"sheath_inner_flux\":"<<p.sheath_inner_flux<<",\"kappa\":"<<kappa<<'}';
        const auto req=image_request(args,g,rg,g.outer_horizon()+gap,p.r_max);
        return render_image("jet",g,ParabolicJetMedium(p,kappa),req,model.str(),out);
    }
    RiafPlasma p(g);
    p.r_max=args.number("--r-max",p.r_max); p.r_ref=args.number("--r-ref",p.r_ref); p.n_e0=args.number("--n-e0",p.n_e0);
    p.n_index=args.number("--n-index",p.n_index); p.theta_e0=args.number("--theta-e0",p.theta_e0); p.theta_index=args.number("--theta-index",p.theta_index);
    p.scale_height=args.number("--scale-height",p.scale_height); p.kappa_k=args.number("--kappa-k",p.kappa_k); p.kappa_ff=args.number("--kappa-ff",p.kappa_ff);
    p.b_geometry=args.text("--b-geometry",p.b_geometry); p.b_norm=args.text("--b-norm",p.b_norm);
    p.b0=args.number("--b0",p.b0); p.b_index=args.number("--b-index",p.b_index); p.plasma_beta=args.number("--plasma-beta",p.plasma_beta);
    p.ion_temperature_ratio=args.number("--ion-temperature-ratio",p.ion_temperature_ratio); p.helical_pitch=args.number("--helical-pitch",p.helical_pitch);
    p.horizon_gap=args.number("--horizon-gap",p.horizon_gap);
    p.validate();
    model << "\"r_max\":"<<p.r_max<<",\"r_ref\":"<<p.r_ref<<",\"n_e0\":"<<p.n_e0<<",\"n_index\":"<<p.n_index
        <<",\"theta_e0\":"<<p.theta_e0<<",\"theta_index\":"<<p.theta_index<<",\"scale_height\":"<<p.scale_height
        <<",\"kappa_k\":"<<p.kappa_k<<",\"kappa_ff\":"<<p.kappa_ff<<",\"b_geometry\":"; json_string(model,p.b_geometry);
    model << ",\"b_norm\":"; json_string(model,p.b_norm);
    model << ",\"b0\":"<<p.b0<<",\"b_index\":"<<p.b_index<<",\"plasma_beta\":"<<p.plasma_beta
        <<",\"ion_temperature_ratio\":"<<p.ion_temperature_ratio<<",\"helical_pitch\":"<<p.helical_pitch<<",\"horizon_gap\":"<<p.horizon_gap<<'}';
    const auto req=image_request(args,g,rg,p.r_stop(),p.r_max,polarized);
    if(polarized)return render_polarized_image("polarized-riaf",g,RiafMedium(p),req,model.str(),out);
    return render_image("riaf",g,RiafMedium(p),req,model.str(),out);
}

// Versioned, dependency-free, whitespace-separated decimal snapshot format.
// Coordinates are native code coordinates; primitive order is rho,u,U1,U2,U3,B1,B2,B3.
int snapshot_command(Arguments& args,std::ostream& out,bool polarized=false) {
    const auto path=args.text("--snapshot");
    std::ifstream direct;
    std::unique_ptr<grite_run::VerifiedAsset> asset;
    if(active_run) asset=std::make_unique<grite_run::VerifiedAsset>(active_run->assets.at("snapshot"));
    else direct.open(path);
    std::istream& f=asset?asset->stream():direct;
    f.imbue(std::locale::classic());
    if(!f) throw std::invalid_argument("cannot open snapshot");
    auto word=[&](){std::string v;if(!(f>>v))throw std::invalid_argument("truncated snapshot");return v;};
    auto num=[&](){double v;if(!(f>>v)||!std::isfinite(v))throw std::invalid_argument("invalid snapshot number");return v;};
    auto integer=[&](){int v; if(!(f>>v)||v<1)throw std::invalid_argument("invalid snapshot dimension");return v;};
    if(word()!="GRITE-SNAPSHOT-1")throw std::invalid_argument("unsupported snapshot format");
    const auto system=word(); const double spin=num(),hslope=num(),r0=num(),polyxt=num(),polyalpha=num(),smooth=num();
    const double mass=num(),munit=num();
    positive(mass,"mass_msun"); positive(munit,"m_unit_g");
    GrmhdGrid grid; grid.n1=integer(); grid.n2=integer(); grid.n3=integer(); grid.nprim=8;
    std::size_t count=8; constexpr std::size_t limit=50000000;
    for(int n:{grid.n1,grid.n2,grid.n3}) {if(static_cast<std::size_t>(n)>limit/count)throw std::invalid_argument("snapshot exceeds 50000000 values");count*=n;}
    for(auto& x:grid.startx)x=num();
    for(auto& x:grid.dx){x=num();positive(x,"grid spacing");}
    grid.r_in=num(); grid.r_out=num(); grid.gamma=num();
    if(!(grid.r_in>0 && grid.r_out>grid.r_in && grid.gamma>1))throw std::invalid_argument("invalid snapshot radial bounds or gamma");
    const auto stop=grid.stopx();
    for(auto x:stop)if(!std::isfinite(x))throw std::invalid_argument("nonfinite grid bound");
    if(grid.startx[1]<0 || stop[1]>1.0+1e-12 || std::abs(grid.startx[2])>1e-12 || std::abs(stop[2]-2*std::numbers::pi)>1e-12)
        throw std::invalid_argument("snapshot angular bounds outside native domain");
    GrmhdCoordinateMap coords(system,spin,hslope,r0,grid.startx[0],polyxt,polyalpha,smooth,1.);
    Geometry g(1.,spin);
    const auto lo=grmhd_native_to_ks(coords,grid.startx[0],0.5,0.);
    const auto hi=grmhd_native_to_ks(coords,stop[0],0.5,0.);
    if(std::abs(lo[0]-grid.r_in)>1e-8*grid.r_in || std::abs(hi[0]-grid.r_out)>1e-8*grid.r_out)
        throw std::invalid_argument("snapshot radial bounds disagree with coordinate grid");
    std::vector<double> data; data.reserve(count);
    for(std::size_t i=0;i<count;++i){const auto v=num();if(i%8<2&&v<0)throw std::invalid_argument("negative density/internal energy");data.push_back(v);}
    std::string extra;if(f>>extra || !f.eof())throw std::invalid_argument("unexpected trailing snapshot data");
    if(asset) asset->verify();
    grid.bind_owned(std::move(data));
    const double rh=args.number("--r-high",kDefaultRHigh),rl=args.number("--r-low",kDefaultRLow),
        sigma=args.number("--sigma-cut",kDefaultSigmaCut),ge=args.number("--gamma-electron",kGammaElectron),gp=args.number("--gamma-proton",kGammaProton);
    GrmhdMedium medium(GrmhdPlasma(coords,std::move(grid),g,mass,munit,rh,rl,sigma,ge,std::nullopt,gp));
    const double gap=args.number("--horizon-gap",kRiafHorizonGapM); positive(gap,"horizon-gap");
    const auto req=image_request(args,g,medium.plasma.units.r_g_cm,g.outer_horizon()+gap,medium.plasma.grid.r_out,polarized);
    const auto& gr=medium.plasma.grid;
    std::ostringstream model; model.imbue(std::locale::classic());model<<std::setprecision(std::numeric_limits<double>::max_digits10);
    model<<"{\"snapshot\":";json_string(model,path);model<<",\"format\":\"GRITE-SNAPSHOT-1\",\"coordinate_system\":";json_string(model,system);
    model<<",\"mass_msun\":"<<mass<<",\"m_unit_g\":"<<munit<<",\"hslope\":"<<hslope<<",\"r0\":"<<r0<<",\"poly_xt\":"<<polyxt
        <<",\"poly_alpha\":"<<polyalpha<<",\"mks_smooth\":"<<smooth<<",\"shape\":["<<gr.n1<<','<<gr.n2<<','<<gr.n3<<",8],\"startx\":";json_array(model,gr.startx);
    model<<",\"dx\":";json_array(model,gr.dx);model<<",\"r_in\":"<<gr.r_in<<",\"r_out\":"<<gr.r_out<<",\"gamma\":"<<gr.gamma
        <<",\"r_high\":"<<rh<<",\"r_low\":"<<rl<<",\"sigma_cut\":"<<sigma<<",\"gamma_electron\":"<<ge<<",\"gamma_proton\":"<<gp<<'}';
    if(polarized)return render_polarized_image("polarized-grmhd",g,medium,req,model.str(),out);
    return render_image("grmhd",g,medium,req,model.str(),out);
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
    std::string_view cmd = argv[1];
    if (argc == 3 && std::string_view(argv[2]) == "--help" &&
        (cmd == "run" || cmd == "trace" || cmd == "polarized-coefficients" || cmd == "polarized-slab" || cmd == "slab" || cmd == "gold" || cmd == "geometry" || cmd == "observer" || cmd == "trace-history" || cmd == "trace-batch" || cmd == "disc" || cmd == "riaf" || cmd == "jet" || cmd == "grmhd" || cmd == "polarized-thin-disc" || cmd == "polarized-riaf" || cmd == "polarized-grmhd")) {
        std::cout << help;
        return 0;
    }
    try {
        std::optional<grite_run::RunFile> run;
        if (cmd == "run") {
            if (argc != 3) throw std::invalid_argument("run expects exactly one file path");
            run = grite_run::load(argv[2]);
            active_run = &*run;
            cmd = run->command;
        }
        Arguments args = run ? Arguments(run->arguments) : Arguments(argc, argv);
        if (cmd == "trace") return trace_command(args, std::cout);
        if (cmd == "polarized-coefficients") return polarized_coefficients_command(args,std::cout);
        if (cmd == "polarized-slab") return polarized_slab_command(args, std::cout);
        if (cmd == "slab") return slab_command(args, std::cout);
        if (cmd == "gold") return gold_command(args, std::cout);
        if (cmd == "geometry") return geometry_command(args, std::cout);
        if (cmd == "observer") return observer_command(args, std::cout);
        if (cmd == "trace-history") return trace_command(args, std::cout, true);
        if (cmd == "trace-batch") return batch_command(args, std::cout);
        if (cmd == "disc") return disc_command(args, std::cout);
        if (cmd == "riaf" || cmd == "jet") return analytic_image_command(args, std::cout,cmd=="jet");
        if (cmd == "polarized-thin-disc") return polarized_disc_command(args,std::cout);
        if (cmd == "polarized-riaf") return analytic_image_command(args,std::cout,false,true);
        if (cmd == "polarized-grmhd") return snapshot_command(args,std::cout,true);
        if (cmd == "grmhd") return snapshot_command(args,std::cout);
        throw std::invalid_argument("unknown command");
    } catch (const std::invalid_argument& exc) {
        std::cerr << "GRITE input error: " << exc.what() << '\n';
        return 2;
    } catch (const std::exception& exc) {
        std::cerr << "GRITE solver error: " << exc.what() << '\n';
        return 3;
    }
}
