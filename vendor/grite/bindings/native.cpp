#include "grite/version.hpp"
#include "simularity/batch.hpp"
#include "simularity/camera.hpp"
#include "simularity/charts.hpp"
#include "simularity/classify.hpp"
#include "simularity/constants.hpp"
#include "simularity/disc.hpp"
#include "simularity/disc_trace.hpp"
#include "simularity/exact.hpp"
#include "simularity/fluid.hpp"
#include "simularity/geometry.hpp"
#include "simularity/gold2020.hpp"
#include "simularity/grmhd.hpp"
#include "simularity/hamiltonian.hpp"
#include "simularity/jet.hpp"
#include "simularity/riaf.hpp"
#include "simularity/sky.hpp"
#include "simularity/synchrotron.hpp"
#include "simularity/thermal_table.hpp"
#include "simularity/tail.hpp"
#include "simularity/trace.hpp"
#include "simularity/transfer.hpp"
#include "simularity/polarized_transfer.hpp"
#include "simularity/polarization_transport.hpp"
#include "simularity/polarized_synchrotron.hpp"
#include "simularity/worldline.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;
using namespace simularity;

namespace {

py::array_t<double> vec4_to_numpy(const Vec4& v) {
    py::array_t<double> out(4);
    auto r = out.mutable_unchecked<1>();
    for (int i = 0; i < 4; ++i) {
        r(i) = v[i];
    }
    return out;
}

py::array_t<double> vec3_to_numpy(const Vec3& v) {
    py::array_t<double> out(3);
    auto r = out.mutable_unchecked<1>();
    for (int i = 0; i < 3; ++i) {
        r(i) = v[i];
    }
    return out;
}

py::array_t<double> mat4_to_numpy(const Mat4& m) {
    py::array_t<double> out({4, 4});
    auto r = out.mutable_unchecked<2>();
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            r(i, j) = m[i][j];
        }
    }
    return out;
}

py::array_t<double> tensor_to_numpy(const Tensor3& t) {
    py::array_t<double> out({4, 4, 4});
    auto r = out.mutable_unchecked<3>();
    for (int a = 0; a < 4; ++a) {
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                r(a, i, j) = t[a][i][j];
            }
        }
    }
    return out;
}

using ContiguousArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

ContiguousArray as_contiguous(const py::array& array) {
    ContiguousArray converted = ContiguousArray::ensure(array);
    if (!converted) {
        throw std::invalid_argument("expected a numeric array");
    }
    return converted;
}

void require_finite_buffer(const double* ptr, py::ssize_t n, const char* what) {
    for (py::ssize_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument(std::string(what) + " must be finite");
        }
    }
}

Vec4 numpy_to_vec4(const py::array& array) {
    const ContiguousArray converted = as_contiguous(array);
    auto buf = converted.request();
    if (buf.ndim != 1 || buf.shape[0] != 4) {
        throw std::invalid_argument("expected a length-4 vector");
    }
    const auto* ptr = static_cast<const double*>(buf.ptr);
    require_finite_buffer(ptr, 4, "vector");
    return Vec4{ptr[0], ptr[1], ptr[2], ptr[3]};
}

std::array<double, 8> numpy_to_state(const py::array& array) {
    const ContiguousArray converted = as_contiguous(array);
    auto buf = converted.request();
    if (buf.ndim != 1 || buf.shape[0] != 8) {
        throw std::invalid_argument("state must be (T, x, y, z, p_T, p_x, p_y, p_z)");
    }
    const auto* ptr = static_cast<const double*>(buf.ptr);
    require_finite_buffer(ptr, 8, "state");
    std::array<double, 8> state{};
    for (int i = 0; i < 8; ++i) {
        state[static_cast<size_t>(i)] = ptr[i];
    }
    return state;
}

Vec3 numpy_to_vec3_or_seq(const py::object& obj) {
    if (py::isinstance<py::array>(obj)) {
        const ContiguousArray converted = as_contiguous(py::cast<py::array>(obj));
        auto buf = converted.request();
        if (buf.ndim != 1 || buf.shape[0] != 3) {
            throw std::invalid_argument("expected a three-component local direction");
        }
        const auto* ptr = static_cast<const double*>(buf.ptr);
        require_finite_buffer(ptr, 3, "direction");
        return Vec3{ptr[0], ptr[1], ptr[2]};
    }
    auto seq = py::cast<std::vector<double>>(obj);
    if (seq.size() != 3) {
        throw std::invalid_argument("expected a three-component local direction");
    }
    require_finite_buffer(seq.data(), 3, "direction");
    return Vec3{seq[0], seq[1], seq[2]};
}

Mat4 numpy_to_mat4(const py::array& array) {
    const ContiguousArray converted = as_contiguous(array);
    auto buf = converted.request();
    if (buf.ndim != 2 || buf.shape[0] != 4 || buf.shape[1] != 4) {
        throw std::invalid_argument("expected a 4x4 matrix");
    }
    const auto* ptr = static_cast<const double*>(buf.ptr);
    Mat4 matrix{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            matrix[i][j] = ptr[i * 4 + j];
        }
    }
    return matrix;
}

std::optional<Vec3> optional_beta(const py::object& beta) {
    if (beta.is_none()) {
        return std::nullopt;
    }
    return numpy_to_vec3_or_seq(beta);
}

std::vector<Vec3> numpy_to_directions(const py::array& array) {
    const ContiguousArray converted = as_contiguous(array);
    auto buf = converted.request();
    const auto* ptr = static_cast<const double*>(buf.ptr);
    if (buf.ndim == 1 && buf.shape[0] == 3) {
        require_finite_buffer(ptr, 3, "direction");
        return {Vec3{ptr[0], ptr[1], ptr[2]}};
    }
    if (buf.ndim != 2 || buf.shape[1] != 3) {
        throw std::invalid_argument("directions must have shape (N, 3)");
    }
    const py::ssize_t n = buf.shape[0];
    require_finite_buffer(ptr, n * 3, "directions");
    std::vector<Vec3> directions(static_cast<size_t>(n));
    for (py::ssize_t i = 0; i < n; ++i) {
        directions[static_cast<size_t>(i)] = Vec3{ptr[i * 3], ptr[i * 3 + 1], ptr[i * 3 + 2]};
    }
    return directions;
}

std::vector<Vec4> numpy_to_launches(const py::array& array) {
    const ContiguousArray converted = as_contiguous(array);
    auto buf = converted.request();
    const auto* ptr = static_cast<const double*>(buf.ptr);
    if (buf.ndim == 1 && buf.shape[0] == 4) {
        require_finite_buffer(ptr, 4, "launch");
        return {Vec4{ptr[0], ptr[1], ptr[2], ptr[3]}};
    }
    if (buf.ndim != 2 || buf.shape[1] != 4) {
        throw std::invalid_argument("launches must have shape (N, 4)");
    }
    const py::ssize_t n = buf.shape[0];
    require_finite_buffer(ptr, n * 4, "launches");
    std::vector<Vec4> launches(static_cast<size_t>(n));
    for (py::ssize_t i = 0; i < n; ++i) {
        launches[static_cast<size_t>(i)] = Vec4{ptr[i * 4], ptr[i * 4 + 1], ptr[i * 4 + 2], ptr[i * 4 + 3]};
    }
    return launches;
}

class PyTransferMedium : public TransferMedium {
public:
    PyTransferMedium(py::object medium, py::object fluid_factory)
        : medium_(std::move(medium)), fluid_factory_(std::move(fluid_factory)) {
        if (!PyCallable_Check(fluid_factory_.ptr())) {
            throw py::type_error("fluid_factory must be callable");
        }
        if (py::hasattr(medium_, "r_max")) {
            py::object value = medium_.attr("r_max");
            if (!value.is_none()) {
                r_max_ = py::cast<double>(value);
            }
        }
    }

    FluidState fluid_state(double x, double y, double z) const override {
        py::gil_scoped_acquire gil;
        py::object sample = medium_.attr("fluid_state")(x, y, z);
        FluidState fluid;
        fluid.x = x;
        fluid.y = y;
        fluid.z = z;
        fluid.u_up = numpy_to_vec4(py::cast<py::array>(sample.attr("u_up")));
        fluid.n_e = py::cast<double>(sample.attr("n_e"));
        if (py::hasattr(sample, "theta_e")) {
            fluid.theta_e = py::cast<double>(sample.attr("theta_e"));
        }
        if (py::hasattr(sample, "b_up")) {
            fluid.b_up = numpy_to_vec4(py::cast<py::array>(sample.attr("b_up")));
        }
        return fluid;
    }

    TransferCoefficients coefficients(
        const FluidState& fluid, const Vec4& k_cov, double nu_hz
    ) const override {
        py::gil_scoped_acquire gil;
        py::object sample = fluid_factory_(
            fluid.x,
            fluid.y,
            fluid.z,
            vec4_to_numpy(fluid.u_up),
            fluid.n_e,
            fluid.theta_e,
            vec4_to_numpy(fluid.b_up)
        );
        py::object coeffs = medium_.attr("coefficients")(sample, vec4_to_numpy(k_cov), nu_hz);
        return TransferCoefficients{
            py::cast<double>(coeffs.attr("j_nu")), py::cast<double>(coeffs.attr("alpha_nu"))
        };
    }

    std::optional<double> r_max() const override { return r_max_; }

private:
    py::object medium_;
    py::object fluid_factory_;
    std::optional<double> r_max_;
};

class PyGrmhdMedium : public GrmhdMedium {
public:
    PyGrmhdMedium(GrmhdPlasma plasma, py::array keepalive, bool zero_copy,
                  std::optional<KappaSynchrotronEmission> kappa)
        : GrmhdMedium(std::move(plasma), std::move(kappa)),
          keepalive_(std::move(keepalive)), zero_copy_(zero_copy) {}

    bool primitives_zero_copy() const { return zero_copy_; }

private:
    py::array keepalive_;
    bool zero_copy_ = false;
};

py::array_t<double> primitives_to_numpy(const std::vector<double>& values) {
    py::array_t<double> out(static_cast<py::ssize_t>(values.size()));
    auto r = out.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < r.shape(0); ++i) {
        r(i) = values[static_cast<size_t>(i)];
    }
    return out;
}

std::shared_ptr<PyGrmhdMedium> make_native_grmhd_medium(
    const py::array& primitives,
    const std::string& system,
    double spin,
    double hslope,
    double r0,
    double startx1,
    double poly_xt,
    double poly_alpha,
    double mks_smooth,
    double coord_mass,
    int n1,
    int n2,
    int n3,
    double startx1_grid,
    double startx2,
    double startx3,
    double dx1,
    double dx2,
    double dx3,
    double r_in,
    double r_out,
    double gamma,
    const Geometry& geometry,
    double mass_msun,
    double m_unit_g,
    double r_high,
    double r_low,
    double sigma_cut,
    double gamma_electron,
    std::optional<GrmhdSheathCuts> sheath,
    std::optional<double> kappa,
    std::optional<double> kappa_width,
    double gamma_proton
) {
    py::array keepalive = primitives;
    bool zero_copy = py::isinstance<py::array_t<double>>(primitives)
        && (primitives.flags() & py::array::c_style) != 0
        && primitives.dtype().equal(py::dtype::of<double>());
    if (!zero_copy) {
        keepalive = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(primitives);
        if (!keepalive) {
            throw std::invalid_argument("primitives must be a numeric array");
        }
        zero_copy = false;
    }
    auto buf = keepalive.request();
    if (buf.ndim != 4 || buf.shape[3] < 8) {
        throw std::invalid_argument("primitives must have shape (n1, n2, n3, n_prim>=8)");
    }
    if (buf.shape[0] != n1 || buf.shape[1] != n2 || buf.shape[2] != n3) {
        throw std::invalid_argument("primitive grid shape does not match n1, n2, n3");
    }
    GrmhdCoordinateMap coords(
        system, spin, hslope, r0, startx1, poly_xt, poly_alpha, mks_smooth, coord_mass
    );
    GrmhdGrid grid;
    grid.n1 = n1;
    grid.n2 = n2;
    grid.n3 = n3;
    grid.nprim = static_cast<int>(buf.shape[3]);
    grid.startx = {startx1_grid, startx2, startx3};
    grid.dx = {dx1, dx2, dx3};
    grid.r_in = r_in;
    grid.r_out = r_out;
    grid.gamma = gamma;
    grid.bind_view(
        static_cast<const double*>(buf.ptr), n1, n2, n3, static_cast<int>(buf.shape[3])
    );
    GrmhdPlasma plasma(
        coords, grid, geometry, mass_msun, m_unit_g, r_high, r_low, sigma_cut, gamma_electron, sheath, gamma_proton
    );
    std::optional<KappaSynchrotronEmission> emission;
    if (kappa) {
        emission.emplace(geometry, *kappa, kappa_width.value_or(std::numeric_limits<double>::quiet_NaN()));
    } else if (kappa_width) {
        throw std::invalid_argument("kappa_width requires kappa emission");
    }
    return std::make_shared<PyGrmhdMedium>(std::move(plasma), keepalive, zero_copy, std::move(emission));
}

py::dict disc_hit_to_dict(const DiscHit& hit) {
    py::dict out;
    out["hit"] = hit.hit;
    out["r"] = hit.r.has_value() ? py::cast(*hit.r) : py::none();
    out["phi"] = hit.phi.has_value() ? py::cast(*hit.phi) : py::none();
    out["g"] = hit.g.has_value() ? py::cast(*hit.g) : py::none();
    out["g_inf"] = hit.g_inf.has_value() ? py::cast(*hit.g_inf) : py::none();
    out["mu_em"] = hit.mu_em.has_value() ? py::cast(*hit.mu_em) : py::none();
    out["order"] = hit.order;
    out["status"] = hit.status;
    return out;
}

py::dict disc_batch_to_arrays(const std::vector<DiscHit>& hits) {
    const py::ssize_t n = static_cast<py::ssize_t>(hits.size());
    py::array_t<bool> hit(n);
    py::array_t<double> radius(n);
    py::array_t<double> phi(n);
    py::array_t<double> redshift(n);
    py::array_t<double> redshift_inf(n);
    py::array_t<double> mu_em(n);
    py::array_t<int> order(n);
    py::list status;
    auto h = hit.mutable_unchecked<1>();
    auto r = radius.mutable_unchecked<1>();
    auto p = phi.mutable_unchecked<1>();
    auto g = redshift.mutable_unchecked<1>();
    auto gi = redshift_inf.mutable_unchecked<1>();
    auto m = mu_em.mutable_unchecked<1>();
    auto o = order.mutable_unchecked<1>();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (py::ssize_t i = 0; i < n; ++i) {
        const DiscHit& record = hits[static_cast<size_t>(i)];
        h(i) = record.hit;
        r(i) = record.r.has_value() ? *record.r : nan;
        p(i) = record.phi.has_value() ? *record.phi : nan;
        g(i) = record.g.has_value() ? *record.g : nan;
        gi(i) = record.g_inf.has_value() ? *record.g_inf : nan;
        m(i) = record.mu_em.has_value() ? *record.mu_em : nan;
        o(i) = record.order;
        status.append(record.status);
    }
    py::dict out;
    out["hit"] = hit;
    out["r"] = radius;
    out["phi"] = phi;
    out["g"] = redshift;
    out["g_inf"] = redshift_inf;
    out["mu_em"] = mu_em;
    out["order"] = order;
    out["status"] = status;
    return out;
}

DiscTraceOptions disc_trace_options(
    double rtol, double atol, const py::object& handoff_r, double lam_max, int nfev_max
) {
    DiscTraceOptions options;
    options.rtol = rtol;
    options.atol = atol;
    if (!handoff_r.is_none()) {
        options.handoff_r = py::cast<double>(handoff_r);
    }
    options.lam_max = lam_max;
    options.nfev_max = nfev_max;
    return options;
}

py::dict batch_to_arrays(const BatchTraceResult& batch) {
    const auto& rays = batch.rays;
    const py::ssize_t n = static_cast<py::ssize_t>(rays.size());
    py::array_t<double> theta(n);
    py::array_t<double> phi(n);
    py::array_t<double> frequency(n);
    py::array_t<double> r_min(n);
    py::array_t<double> turn(n);
    py::array_t<double> energy(n);
    py::array_t<double> angular(n);
    py::array_t<double> carter_q(n);
    py::array_t<double> carter_k(n);
    py::array_t<double> null_max(n);
    py::array_t<double> e_max(n);
    py::array_t<double> l_max(n);
    py::array_t<double> q_max(n);
    py::array_t<int> n_eval(n);
    py::array_t<int> n_steps(n);
    py::list ray_class;
    py::list failure;
    auto th = theta.mutable_unchecked<1>();
    auto ph = phi.mutable_unchecked<1>();
    auto g = frequency.mutable_unchecked<1>();
    auto rm = r_min.mutable_unchecked<1>();
    auto tn = turn.mutable_unchecked<1>();
    auto ee = energy.mutable_unchecked<1>();
    auto ll = angular.mutable_unchecked<1>();
    auto qq = carter_q.mutable_unchecked<1>();
    auto kk = carter_k.mutable_unchecked<1>();
    auto nm = null_max.mutable_unchecked<1>();
    auto em = e_max.mutable_unchecked<1>();
    auto lm = l_max.mutable_unchecked<1>();
    auto qm = q_max.mutable_unchecked<1>();
    auto ne = n_eval.mutable_unchecked<1>();
    auto ns = n_steps.mutable_unchecked<1>();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (py::ssize_t i = 0; i < n; ++i) {
        const CartesianTraceResult& ray = rays[static_cast<size_t>(i)];
        ray_class.append(ray.ray_class);
        failure.append(ray.failure.has_value() ? py::cast(*ray.failure) : py::none());
        th(i) = ray.theta.has_value() ? *ray.theta : nan;
        ph(i) = ray.phi.has_value() ? *ray.phi : nan;
        g(i) = ray.frequency;
        rm(i) = ray.r_min.has_value() ? *ray.r_min : nan;
        tn(i) = ray.turn.has_value() ? *ray.turn : nan;
        ee(i) = ray.E;
        ll(i) = ray.L;
        qq(i) = ray.Q;
        kk(i) = ray.K;
        if (ray.diagnostics.has_value()) {
            nm(i) = ray.diagnostics->null_max;
            em(i) = ray.diagnostics->e_max_abs;
            lm(i) = ray.diagnostics->l_max_abs;
            qm(i) = ray.diagnostics->q_max_abs;
            ne(i) = ray.diagnostics->n_eval;
            ns(i) = ray.diagnostics->n_steps;
        } else {
            nm(i) = 0.0;
            em(i) = 0.0;
            lm(i) = 0.0;
            qm(i) = 0.0;
            ne(i) = 0;
            ns(i) = 0;
        }
    }
    py::dict out;
    out["ray_class"] = py::array(ray_class);
    out["theta"] = theta;
    out["phi"] = phi;
    out["frequency"] = frequency;
    out["r_min"] = r_min;
    out["turn"] = turn;
    out["E"] = energy;
    out["L"] = angular;
    out["Q"] = carter_q;
    out["K"] = carter_k;
    out["null_max"] = null_max;
    out["e_max_abs"] = e_max;
    out["l_max_abs"] = l_max;
    out["q_max_abs"] = q_max;
    out["n_eval"] = n_eval;
    out["n_steps"] = n_steps;
    out["failure"] = failure;
    out["workers"] = py::none();
    return out;
}

TraceOptions batch_trace_options(
    double rtol,
    double atol,
    const py::object& handoff_r,
    bool sample_captured,
    double lam_max,
    int nfev_max
) {
    TraceOptions options;
    options.rtol = rtol;
    options.atol = atol;
    if (!handoff_r.is_none()) {
        options.handoff_r = py::cast<double>(handoff_r);
    }
    options.sample_captured = sample_captured;
    options.lam_max = lam_max;
    options.nfev_max = nfev_max;
    return options;
}

py::dict launch_to_dict(const LocalLaunch& launch) {
    py::dict out;
    out["p_cov"] = vec4_to_numpy(launch.p_cov);
    out["p_up"] = vec4_to_numpy(launch.p_up);
    out["E"] = launch.E;
    out["Lz"] = launch.Lz;
    if (launch.bl_momentum.has_value()) {
        out["bl_momentum"] = vec4_to_numpy(*launch.bl_momentum);
    } else {
        out["bl_momentum"] = py::none();
    }
    return out;
}

py::dict constants_to_dict(const CartesianConstants& c) {
    py::dict out;
    out["r"] = c.r;
    out["theta"] = c.theta;
    if (c.phi.has_value()) {
        out["phi"] = *c.phi;
    } else {
        out["phi"] = py::none();
    }
    out["E"] = c.E;
    out["L"] = c.L;
    out["Q"] = c.Q;
    out["K"] = c.K;
    out["p_r"] = c.p_r;
    out["p_theta"] = c.p_theta;
    out["on_axis"] = c.on_axis;
    out["null_residual"] = c.null_residual;
    return out;
}

}  // namespace

PYBIND11_MODULE(_native, m) {
    m.def("polarized_thermal_fit", [](double nu,double ne,double theta,double b,double cosine){
        const auto c=polarized_thermal_fit(nu,ne,theta,b,cosine);
        return py::make_tuple(c.j,c.alpha,c.rho);
    });
    m.def("transport_polarization", [](double mass,double spin,double r,double theta,double phi,const Vec3& look,double length,double rtol,double atol){
        const auto camera=CartesianObserver::from_bl(mass,spin,r,theta,phi);
        const auto state=launch_polarized_ray(camera,look);
        Dop853Options options;options.t_bound=length;options.rtol=rtol;options.atol=atol;
        auto result=integrate_polarization_segment(camera.geometry,state,0.,options,true);
        if(!result.success)throw std::runtime_error(result.failure);
        return std::make_pair(state.as_array(),result.y);
    });
    m.def("integrate_polarized_slab", [](const Vec4& j,const Vec4& alpha,const Vec3& rho,double path,const Vec4& incident,bool formal){
        return integrate_polarized_slab({j,alpha,rho},path,incident,formal ? PolarizedDomain::formal_benchmark : PolarizedDomain::passive_physical);
    });
    m.attr("grite_version") = py::str(grite::version.data(), grite::version.size());
    m.attr("grite_revision") = py::str(grite::revision.data(), grite::revision.size());
    m.doc() = "C++20 Kerr-Schild geometry, charts, conserved quantities and camera initialization";

    py::class_<Geometry>(m, "Geometry")
        .def(py::init<double, double, double>(), py::arg("M"), py::arg("a") = 0.0, py::arg("charge") = 0.0)
        .def_readonly("M", &Geometry::M)
        .def_readonly("a", &Geometry::a)
        .def_readonly("charge", &Geometry::charge)
        .def_property_readonly("flat", &Geometry::flat)
        .def_property_readonly("q", &Geometry::q)
        .def("discriminant", &Geometry::discriminant)
        .def("horizons", &Geometry::horizons)
        .def("outer_horizon", &Geometry::outer_horizon)
        .def("delta", &Geometry::delta)
        .def("extremal", &Geometry::extremal);

    m.def("horizon_discriminant", &horizon_discriminant, py::arg("M"), py::arg("a"), py::arg("charge") = 0.0);
    m.def("cartesian_distance", &cartesian_distance);
    m.def("kerr_radius", &kerr_radius, py::arg("x"), py::arg("y"), py::arg("z"), py::arg("a") = 0.0);
    m.def("metric", [](const Geometry& g, double x, double y, double z) {
        return mat4_to_numpy(metric(g, x, y, z));
    });
    m.def("inverse_metric", [](const Geometry& g, double x, double y, double z) {
        return mat4_to_numpy(inverse_metric(g, x, y, z));
    });
    m.def("metric_and_derivatives", [](const Geometry& g, double x, double y, double z) {
        Mat4 metric_cov{};
        Tensor3 dg{};
        metric_and_derivatives(g, x, y, z, metric_cov, dg);
        return py::make_tuple(mat4_to_numpy(metric_cov), tensor_to_numpy(dg));
    });
    m.def("inverse_metric_and_derivatives", [](const Geometry& g, double x, double y, double z) {
        Mat4 ginv{};
        Tensor3 dginv{};
        inverse_metric_and_derivatives(g, x, y, z, ginv, dginv);
        return py::make_tuple(mat4_to_numpy(ginv), tensor_to_numpy(dginv));
    });
    m.def("principal_null_covector", [](const Geometry& g, double x, double y, double z) {
        return vec4_to_numpy(principal_null_covector(g, x, y, z));
    });
    m.def("principal_null_vector", [](const Geometry& g, double x, double y, double z) {
        return vec4_to_numpy(principal_null_vector(g, x, y, z));
    });
    m.def("kerr_schild_h", &kerr_schild_h);
    m.def("delta_phi", &delta_phi);
    m.def("time_shift", &time_shift);
    m.def("time_shift_derivative", &time_shift_derivative);
    m.def("killing_energy", [](const py::array& p) { return killing_energy(numpy_to_vec4(p)); });
    m.def("axial_angular_momentum", [](const py::array& p, double x, double y) {
        return axial_angular_momentum(numpy_to_vec4(p), x, y);
    });
    m.def("null_residual", [](const Geometry& g, double x, double y, double z, const py::array& p) {
        return null_residual(g, x, y, z, numpy_to_vec4(p));
    });

    py::class_<BLEvent>(m, "BLEvent")
        .def(py::init<double, double, double, double>())
        .def_readwrite("t", &BLEvent::t)
        .def_readwrite("r", &BLEvent::r)
        .def_readwrite("theta", &BLEvent::theta)
        .def_readwrite("phi", &BLEvent::phi);
    py::class_<KSEvent>(m, "KSEvent")
        .def(py::init<double, double, double, double>())
        .def_readwrite("T", &KSEvent::T)
        .def_readwrite("x", &KSEvent::x)
        .def_readwrite("y", &KSEvent::y)
        .def_readwrite("z", &KSEvent::z);

    m.def("bl_to_ks", [](const Geometry& g, const BLEvent& event) { return bl_to_ks(g, event); });
    m.def(
        "bl_to_ks",
        [](const Geometry& g, double t, double r, double theta, double phi) {
            return bl_to_ks(g, BLEvent{t, r, theta, phi});
        }
    );
    m.def("ks_to_bl", [](const Geometry& g, const KSEvent& event) { return ks_to_bl(g, event); });
    m.def(
        "ks_to_bl",
        [](const Geometry& g, double T, double x, double y, double z) {
            return ks_to_bl(g, KSEvent{T, x, y, z});
        }
    );
    m.def("jacobian_bl_to_ks", [](const Geometry& g, double r, double theta, double phi) {
        return mat4_to_numpy(jacobian_bl_to_ks(g, r, theta, phi));
    });
    m.def("jacobian_ks_to_bl", [](const Geometry& g, const KSEvent& event) {
        return mat4_to_numpy(jacobian_ks_to_bl(g, event));
    });
    m.def(
        "jacobian_ks_to_bl",
        [](const Geometry& g, double T, double x, double y, double z) {
            return mat4_to_numpy(jacobian_ks_to_bl(g, KSEvent{T, x, y, z}));
        }
    );
    m.def("transform_vector_bl_to_ks", [](const py::array& jac, const py::array& v) {
        return vec4_to_numpy(transform_vector_bl_to_ks(numpy_to_mat4(jac), numpy_to_vec4(v)));
    });
    m.def("transform_vector_ks_to_bl", [](const py::array& jac, const py::array& v) {
        return vec4_to_numpy(transform_vector_ks_to_bl(numpy_to_mat4(jac), numpy_to_vec4(v)));
    });
    m.def("transform_covector_bl_to_ks", [](const py::array& jac, const py::array& v) {
        return vec4_to_numpy(transform_covector_bl_to_ks(numpy_to_mat4(jac), numpy_to_vec4(v)));
    });
    m.def("transform_covector_ks_to_bl", [](const py::array& jac, const py::array& v) {
        return vec4_to_numpy(transform_covector_ks_to_bl(numpy_to_mat4(jac), numpy_to_vec4(v)));
    });
    m.def("chart_is_ill_conditioned", &chart_is_ill_conditioned);

    m.def(
        "constants_from_ks",
        [](const Geometry& g, double x, double y, double z, const py::array& p) {
            return constants_to_dict(constants_from_ks(g, x, y, z, numpy_to_vec4(p)));
        }
    );

    py::class_<CartesianObserver>(m, "CartesianObserver")
        .def(
            py::init([](const Geometry& geometry,
                        double x,
                        double y,
                        double z,
                        const std::string& model,
                        const py::object& beta,
                        double T,
                        double roll) {
                return CartesianObserver(geometry, x, y, z, model, optional_beta(beta), T, roll);
            }),
            py::arg("geometry"),
            py::arg("x"),
            py::arg("y"),
            py::arg("z"),
            py::arg("model") = "zamo",
            py::arg("beta") = py::none(),
            py::arg("T") = 0.0,
            py::arg("roll") = 0.0
        )
        .def_static(
            "from_bl",
            [](double M,
               double a,
               double r,
               double theta,
               double phi,
               double charge,
               const std::string& model,
               const py::object& beta,
               double t,
               double roll) {
                return CartesianObserver::from_bl(
                    M, a, r, theta, phi, charge, model, optional_beta(beta), t, roll
                );
            },
            py::arg("M"),
            py::arg("a"),
            py::arg("r"),
            py::arg("theta") = 1.5707963267948966,
            py::arg("phi") = 0.0,
            py::arg("charge") = 0.0,
            py::arg("model") = "zamo",
            py::arg("beta") = py::none(),
            py::arg("t") = 0.0,
            py::arg("roll") = 0.0
        )
        .def_static(
            "from_ks",
            [](const Geometry& geometry,
               double T,
               double x,
               double y,
               double z,
               const py::array& frame, std::optional<double> interior_margin) {
                return CartesianObserver::from_ks(geometry, T, x, y, z, numpy_to_mat4(frame), interior_margin);
            },
            py::arg("geometry"),
            py::arg("T"),
            py::arg("x"),
            py::arg("y"),
            py::arg("z"),
            py::arg("frame"), py::arg("interior_margin") = std::nullopt
        )
        .def_readonly("interior_stop", &CartesianObserver::interior_stop)
        .def_readonly("geometry", &CartesianObserver::geometry)
        .def_readonly("model", &CartesianObserver::model)
        .def_readonly("roll", &CartesianObserver::roll)
        .def_readonly("event", &CartesianObserver::event)
        .def_readonly("r", &CartesianObserver::r)
        .def_property_readonly("metric", [](const CartesianObserver& o) { return mat4_to_numpy(o.metric); })
        .def_property_readonly(
            "inverse_metric", [](const CartesianObserver& o) { return mat4_to_numpy(o.inverse_metric); }
        )
        .def_property_readonly("frame", [](const CartesianObserver& o) { return mat4_to_numpy(o.frame); })
        .def_property_readonly("u", [](const CartesianObserver& o) { return vec4_to_numpy(o.u); })
        .def_property_readonly("beta", [](const CartesianObserver& o) { return vec3_to_numpy(o.beta); })
        .def_readonly("on_axis", &CartesianObserver::on_axis)
        .def("launch", [](const CartesianObserver& o, const py::object& direction) {
            return launch_to_dict(o.launch(numpy_to_vec3_or_seq(direction)));
        })
        .def("pointing", &CartesianObserver::pointing, py::arg("outward") = false);

    py::class_<Dop853Result>(m, "_WorldlineSegment")
        .def_readonly("t", &Dop853Result::t)
        .def_readonly("success", &Dop853Result::success)
        .def_readonly("failure", &Dop853Result::failure)
        .def_readonly("event", &Dop853Result::event)
        .def("evaluate", [](const Dop853Result& segment, double tau) {
            const auto sample = evaluate_worldline_segment(segment, tau);
            py::array_t<double> out(sample.size());
            std::copy(sample.begin(), sample.end(), out.mutable_data());
            return out;
        });
    m.def("integrate_worldline_segment",
        [](const Geometry& geometry, const py::array& state, double tau0, double tau_max,
           double stop_radius, const py::object& acceleration, bool watch_activation,
           double rtol, double atol, double max_step) {
            const auto packed = as_contiguous(state);
            auto info = packed.request();
            if (info.ndim != 1 || info.shape[0] != kWorldlineStateSize) throw std::invalid_argument("expected 20-component worldline state");
            const double* ptr = static_cast<const double*>(info.ptr);
            std::vector<double> initial(ptr, ptr+kWorldlineStateSize);
            ProperAcceleration callback;
            std::exception_ptr callback_error;
            if (!acceleration.is_none()) {
                if (py::isinstance<py::function>(acceleration)) {
                    callback = [&acceleration, &callback_error](double tau, const Vec4& pos, const Vec4& u) {
                        py::gil_scoped_acquire acquire;
                        try {
                            const auto value = acceleration(tau, vec4_to_numpy(pos), vec4_to_numpy(u));
                            return numpy_to_vec4(py::cast<py::array>(value));
                        } catch (...) {
                            callback_error = std::current_exception();
                            throw;
                        }
                    };
                } else {
                    const auto constant = numpy_to_vec4(py::cast<py::array>(acceleration));
                    callback = [constant](double, const Vec4&, const Vec4&){return constant;};
                }
            }
            Dop853Result result;
            {
                py::gil_scoped_release release;
                result = integrate_worldline_segment(geometry, initial, tau0, tau_max, stop_radius,
                    callback, watch_activation, rtol, atol, max_step);
            }
            // The numerical solver reports integration failures as results.
            // A user callback exception is different: restore it under the
            // GIL so Python and SciPy share the same failure/exception path.
            if (callback_error) std::rethrow_exception(callback_error);
            return result;
        }, py::arg("geometry"), py::arg("state"), py::arg("tau0"), py::arg("tau_max"),
        py::arg("stop_radius"), py::arg("acceleration"), py::arg("watch_activation"),
        py::arg("rtol"), py::arg("atol"), py::arg("max_step"));

    m.def(
        "hamiltonian_rhs",
        [](const Geometry& g, double x, double y, double z, const py::array& p) {
            const Vec4 momentum = numpy_to_vec4(p);
            const HamiltonianRhs rhs =
                hamiltonian_rhs(g, x, y, z, momentum[0], momentum[1], momentum[2], momentum[3]);
            py::array_t<double> out(8);
            auto r = out.mutable_unchecked<1>();
            r(0) = rhs.dT;
            r(1) = rhs.dx;
            r(2) = rhs.dy;
            r(3) = rhs.dz;
            r(4) = rhs.dp_T;
            r(5) = rhs.dp_x;
            r(6) = rhs.dp_y;
            r(7) = rhs.dp_z;
            return out;
        }
    );
    m.def(
        "classify_radial",
        [](double M, double a, double r_o, double p_r, double E, double L, double Q, double charge) {
            const Classification classified = classify_radial(M, a, r_o, p_r, E, L, Q, charge);
            py::dict out;
            out["ray_class"] = ray_class_name(classified.kind);
            if (classified.turn.has_value()) {
                out["turn"] = *classified.turn;
            } else {
                out["turn"] = py::none();
            }
            return out;
        },
        py::arg("M"),
        py::arg("a"),
        py::arg("r_o"),
        py::arg("p_r"),
        py::arg("E"),
        py::arg("L"),
        py::arg("Q"),
        py::arg("charge") = 0.0
    );

    auto diagnostics_to_dict = [](const CartesianDiagnostics& d) {
        py::dict out;
        out["rtol_requested"] = d.rtol_requested;
        out["rtol_effective"] = d.rtol_effective;
        out["atol"] = d.atol;
        out["orientation"] = d.orientation;
        out["n_steps"] = d.n_steps;
        out["n_eval"] = d.n_eval;
        out["samples"] = d.samples;
        out["null_max"] = d.null_max;
        out["e_max_abs"] = d.e_max_abs;
        out["l_max_abs"] = d.l_max_abs;
        out["q_max_abs"] = d.q_max_abs;
        out["e0"] = d.e0;
        out["l0"] = d.l0;
        out["q0"] = d.q0;
        out["r_min"] = d.r_min;
        return out;
    };

    m.def(
        "integrate_hamiltonian",
        [diagnostics_to_dict](
            const Geometry& g,
            const py::array& state,
            const std::string& orientation,
            double rtol,
            double atol,
            double lam_max,
            int nfev_max,
            double max_step
        ) {
            const auto packed = numpy_to_state(state);
            IntegrateOptions options;
            options.orientation = orientation;
            options.rtol = rtol;
            options.atol = atol;
            options.lam_max = lam_max;
            options.nfev_max = nfev_max;
            options.max_step = max_step;
            const IntegrationResult integrated =
                integrate_hamiltonian(g, HamiltonianState::from_array(packed.data()), options, {});
            py::dict out;
            out["success"] = integrated.success;
            py::array_t<double> y(8);
            auto r = y.mutable_unchecked<1>();
            const auto values = integrated.state.as_array();
            for (int i = 0; i < 8; ++i) {
                r(i) = values[static_cast<size_t>(i)];
            }
            out["state"] = y;
            out["lam"] = integrated.lam;
            out["diagnostics"] = diagnostics_to_dict(integrated.diagnostics);
            out["event"] = integrated.event.has_value() ? py::cast(*integrated.event) : py::none();
            out["failure"] = integrated.failure.has_value() ? py::cast(*integrated.failure) : py::none();
            out["r"] = integrated.r.has_value() ? py::cast(*integrated.r) : py::none();
            return out;
        },
        py::arg("geometry"),
        py::arg("state"),
        py::arg("orientation") = "forward",
        py::arg("rtol") = 1e-10,
        py::arg("atol") = 1e-12,
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000,
        py::arg("max_step") = std::numeric_limits<double>::infinity()
    );

    auto optional_float = [](const std::optional<double>& value) -> py::object {
        return value.has_value() ? py::cast(*value) : py::none();
    };
    auto trace_to_dict = [diagnostics_to_dict, optional_float](const CartesianTraceResult& ray) {
        py::dict out;
        out["ray_class"] = ray.ray_class;
        out["theta"] = optional_float(ray.theta);
        out["phi"] = optional_float(ray.phi);
        out["turn"] = optional_float(ray.turn);
        out["handoff_r"] = optional_float(ray.handoff_r);
        out["handoff_theta"] = optional_float(ray.handoff_theta);
        out["handoff_phi"] = optional_float(ray.handoff_phi);
        out["handoff_p_theta"] = optional_float(ray.handoff_p_theta);
        out["failure"] = ray.failure.has_value() ? py::cast(*ray.failure) : py::none();
        out["diagnostics"] = ray.diagnostics.has_value()
            ? py::object(diagnostics_to_dict(*ray.diagnostics))
            : py::object(py::none());
        out["E"] = ray.E;
        out["L"] = ray.L;
        out["Q"] = ray.Q;
        out["K"] = ray.K;
        out["chart"] = ray.chart;
        out["sample_r"] = optional_float(ray.sample_r);
        out["r_min"] = optional_float(ray.r_min);
        out["frequency"] = ray.frequency;
        if (ray.sample_state.has_value()) {
            py::array_t<double> sample(8);
            auto r = sample.mutable_unchecked<1>();
            const auto values = ray.sample_state->as_array();
            for (int i = 0; i < 8; ++i) {
                r(i) = values[static_cast<size_t>(i)];
            }
            out["sample_state"] = sample;
        } else {
            out["sample_state"] = py::none();
        }
        return out;
    };

    m.def(
        "trace_launch",
        [trace_to_dict](
            const CartesianObserver& observer,
            const py::array& p_cov,
            double rtol,
            double atol,
            const py::object& handoff_r,
            bool sample_captured,
            double lam_max,
            int nfev_max
        ) {
            TraceOptions options;
            options.rtol = rtol;
            options.atol = atol;
            if (!handoff_r.is_none()) {
                options.handoff_r = py::cast<double>(handoff_r);
            }
            options.sample_captured = sample_captured;
            options.lam_max = lam_max;
            options.nfev_max = nfev_max;
            return trace_to_dict(trace_launch(observer, numpy_to_vec4(p_cov), options));
        },
        py::arg("observer"),
        py::arg("p_cov"),
        py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(),
        py::arg("sample_captured") = false,
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );
    m.def(
        "trace_observer",
        [trace_to_dict](
            const CartesianObserver& observer,
            const py::object& direction,
            double rtol,
            double atol,
            const py::object& handoff_r,
            bool sample_captured,
            double lam_max,
            int nfev_max
        ) {
            TraceOptions options;
            options.rtol = rtol;
            options.atol = atol;
            if (!handoff_r.is_none()) {
                options.handoff_r = py::cast<double>(handoff_r);
            }
            options.sample_captured = sample_captured;
            options.lam_max = lam_max;
            options.nfev_max = nfev_max;
            return trace_to_dict(trace_observer(observer, numpy_to_vec3_or_seq(direction), options));
        },
        py::arg("observer"),
        py::arg("direction"),
        py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(),
        py::arg("sample_captured") = false,
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );

    m.def(
        "trace_observer_history",
        [trace_to_dict](
            const CartesianObserver& observer, const py::object& direction,
            double rtol, double atol, const py::object& handoff_r,
            bool sample_captured, double lam_max, int nfev_max
        ) {
            TraceOptions options = batch_trace_options(
                rtol, atol, handoff_r, sample_captured, lam_max, nfev_max);
            const auto history = trace_observer_history(
                observer, numpy_to_vec3_or_seq(direction), options);
            const py::ssize_t n = static_cast<py::ssize_t>(history.samples.size());
            py::array_t<double> affine(n);
            py::array_t<double> states({n, py::ssize_t{8}});
            auto t = affine.mutable_unchecked<1>();
            auto y = states.mutable_unchecked<2>();
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& sample = history.samples[static_cast<size_t>(i)];
                t(i) = sample.affine;
                const auto packed = sample.state.as_array();
                for (py::ssize_t j = 0; j < 8; ++j) y(i, j) = packed[static_cast<size_t>(j)];
            }
            py::dict out;
            out["result"] = trace_to_dict(history.result);
            out["affine"] = std::move(affine);
            out["states"] = std::move(states);
            out["asymptotic_tail_not_sampled"] = history.asymptotic_tail_not_sampled;
            return out;
        },
        py::arg("observer"), py::arg("direction"), py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14, py::arg("handoff_r") = py::none(),
        py::arg("sample_captured") = false, py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );

    m.def(
        "hardware_workers",
        []() {
            const unsigned int count = std::thread::hardware_concurrency();
            return count == 0 ? 1 : static_cast<int>(count);
        }
    );
    m.def(
        "trace_batch",
        [](const CartesianObserver& observer,
           const py::array& directions,
           int workers,
           double rtol,
           double atol,
           const py::object& handoff_r,
           bool sample_captured,
           double lam_max,
           int nfev_max) {
            const std::vector<Vec3> packed = numpy_to_directions(directions);
            BatchTraceOptions options;
            options.workers = workers;
            options.trace = batch_trace_options(rtol, atol, handoff_r, sample_captured, lam_max, nfev_max);
            BatchTraceResult traced;
            {
                py::gil_scoped_release release;
                traced = trace_directions_batch(observer, packed, options);
            }
            py::dict out = batch_to_arrays(traced);
            out["workers"] = workers;
            return out;
        },
        py::arg("observer"),
        py::arg("directions"),
        py::arg("workers") = 1,
        py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(),
        py::arg("sample_captured") = false,
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );
    m.def(
        "trace_launch_batch",
        [](const CartesianObserver& observer,
           const py::array& launches,
           int workers,
           double rtol,
           double atol,
           const py::object& handoff_r,
           bool sample_captured,
           double lam_max,
           int nfev_max) {
            const std::vector<Vec4> packed = numpy_to_launches(launches);
            BatchTraceOptions options;
            options.workers = workers;
            options.trace = batch_trace_options(rtol, atol, handoff_r, sample_captured, lam_max, nfev_max);
            BatchTraceResult traced;
            {
                py::gil_scoped_release release;
                traced = trace_launches_batch(observer, packed, options);
            }
            py::dict out = batch_to_arrays(traced);
            out["workers"] = workers;
            return out;
        },
        py::arg("observer"),
        py::arg("launches"),
        py::arg("workers") = 1,
        py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(),
        py::arg("sample_captured") = false,
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );

    m.def("r_isco", &r_isco, py::arg("M"), py::arg("a_star"));
    m.def(
        "inner_stop_radius",
        [](double M, double a_star, double r_out) { return inner_stop_radius(ThinDisc(M, a_star, r_out)); },
        py::arg("M"),
        py::arg("a_star"),
        py::arg("r_out")
    );
    m.def(
        "outer_stop_radius",
        [](double M, double a_star, double r_out, double r_o, const py::object& handoff_r) {
            std::optional<double> handoff;
            if (!handoff_r.is_none()) {
                handoff = py::cast<double>(handoff_r);
            }
            return outer_stop_radius(ThinDisc(M, a_star, r_out), r_o, handoff);
        },
        py::arg("M"),
        py::arg("a_star"),
        py::arg("r_out"),
        py::arg("r_o"),
        py::arg("handoff_r") = py::none()
    );
    m.def(
        "trace_disc_hit",
        [](const CartesianObserver& observer,
           const py::array& p_cov,
           double M,
           double a_star,
           double r_out,
           double rtol,
           double atol,
           const py::object& handoff_r,
           double lam_max,
           int nfev_max) {
            const ThinDisc disc(M, a_star, r_out);
            const DiscTraceOptions options = disc_trace_options(rtol, atol, handoff_r, lam_max, nfev_max);
            return disc_hit_to_dict(trace_disc_hit(observer, numpy_to_vec4(p_cov), disc, options));
        },
        py::arg("observer"),
        py::arg("p_cov"),
        py::arg("M"),
        py::arg("a_star"),
        py::arg("r_out"),
        py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(),
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );
    m.def(
        "trace_disc_observer",
        [](const CartesianObserver& observer,
           const py::object& direction,
           double M,
           double a_star,
           double r_out,
           double rtol,
           double atol,
           const py::object& handoff_r,
           double lam_max,
           int nfev_max) {
            const ThinDisc disc(M, a_star, r_out);
            const DiscTraceOptions options = disc_trace_options(rtol, atol, handoff_r, lam_max, nfev_max);
            return disc_hit_to_dict(
                trace_disc_observer(observer, numpy_to_vec3_or_seq(direction), disc, options)
            );
        },
        py::arg("observer"),
        py::arg("direction"),
        py::arg("M"),
        py::arg("a_star"),
        py::arg("r_out"),
        py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(),
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );
    m.def(
        "trace_disc_observer_history",
        [](const CartesianObserver& observer, const py::object& direction,
           double M, double a_star, double r_out, double rtol, double atol,
           const py::object& handoff_r, double lam_max, int nfev_max) {
            const ThinDisc disc(M, a_star, r_out);
            const DiscTraceOptions options = disc_trace_options(rtol, atol, handoff_r, lam_max, nfev_max);
            const auto history = trace_disc_observer_history(
                observer, numpy_to_vec3_or_seq(direction), disc, options);
            const py::ssize_t n = static_cast<py::ssize_t>(history.samples.size());
            py::array_t<double> affine(n);
            py::array_t<double> states({n, py::ssize_t{8}});
            auto t = affine.mutable_unchecked<1>();
            auto y = states.mutable_unchecked<2>();
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& sample = history.samples[static_cast<size_t>(i)];
                t(i) = sample.affine;
                const auto packed = sample.state.as_array();
                for (py::ssize_t j = 0; j < 8; ++j) y(i, j) = packed[static_cast<size_t>(j)];
            }
            py::dict out;
            out["result"] = disc_hit_to_dict(history.result);
            out["affine"] = std::move(affine);
            out["states"] = std::move(states);
            out["contains_artificial_nudge"] = history.contains_artificial_nudge;
            return out;
        },
        py::arg("observer"), py::arg("direction"), py::arg("M"), py::arg("a_star"),
        py::arg("r_out"), py::arg("rtol") = 1e-13, py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(), py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );
    m.def(
        "trace_disc_batch",
        [](const CartesianObserver& observer,
           const py::array& directions,
           double M,
           double a_star,
           double r_out,
           int workers,
           double rtol,
           double atol,
           const py::object& handoff_r,
           double lam_max,
           int nfev_max) {
            const ThinDisc disc(M, a_star, r_out);
            const DiscTraceOptions options = disc_trace_options(rtol, atol, handoff_r, lam_max, nfev_max);
            const std::vector<Vec3> packed = numpy_to_directions(directions);
            std::vector<DiscHit> hits;
            {
                py::gil_scoped_release release;
                hits = trace_disc_batch(observer, packed, disc, options, workers);
            }
            py::dict out = disc_batch_to_arrays(hits);
            out["workers"] = workers;
            return out;
        },
        py::arg("observer"),
        py::arg("directions"),
        py::arg("M"),
        py::arg("a_star"),
        py::arg("r_out"),
        py::arg("workers") = 1,
        py::arg("rtol") = 1e-13,
        py::arg("atol") = 1e-14,
        py::arg("handoff_r") = py::none(),
        py::arg("lam_max") = 1.0e6,
        py::arg("nfev_max") = 250000
    );

    m.def("thermal_fit_status", &thermal_fit_status, py::arg("theta_e"), py::arg("ratio"), py::arg("sin_theta_b"));
    m.def("thermal_table_log_coefficient", &thermal_table_log_coefficient,
          py::arg("theta_e"), py::arg("ratio"), py::arg("sin_theta_b"));
    m.def("thermal_table_coefficients", &thermal_table_coefficients,
          py::arg("nu_hz"), py::arg("n_e"), py::arg("theta_e"), py::arg("b_gauss"), py::arg("sin_theta_b"));
    m.def("scaled_bessel_k2", &scaled_bessel_k2, py::arg("x"));
    m.def("thermal_synchrotron_coefficients", &thermal_synchrotron_coefficients,
          py::arg("nu_hz"), py::arg("n_e"), py::arg("theta_e"), py::arg("b_gauss"), py::arg("sin_theta_b"));
    m.def("leung_thermal_fit_emissivity", &leung_thermal_fit_emissivity,
          py::arg("nu_hz"), py::arg("n_e"), py::arg("theta_e"), py::arg("b_gauss"), py::arg("sin_theta_b"));
    m.def("leung_thermal_fit_absorptivity", &leung_thermal_fit_absorptivity,
          py::arg("nu_hz"), py::arg("n_e"), py::arg("theta_e"), py::arg("b_gauss"), py::arg("sin_theta_b"));
    m.def(
        "thermal_synchrotron_emissivity",
        &thermal_synchrotron_emissivity,
        py::arg("nu_hz"),
        py::arg("n_e"),
        py::arg("theta_e"),
        py::arg("b_gauss"),
        py::arg("sin_theta_b")
    );
    m.def(
        "thermal_synchrotron_absorptivity",
        &thermal_synchrotron_absorptivity,
        py::arg("nu_hz"),
        py::arg("n_e"),
        py::arg("theta_e"),
        py::arg("b_gauss"),
        py::arg("sin_theta_b")
    );
    m.def(
        "kappa_synchrotron_emissivity",
        [](double nu_hz,
           double n_e,
           double theta_e,
           double b_gauss,
           double sin_theta_b,
           double kappa,
           const py::object& kappa_width) {
            const double width = kappa_width.is_none()
                ? std::numeric_limits<double>::quiet_NaN()
                : py::cast<double>(kappa_width);
            return kappa_synchrotron_emissivity(
                nu_hz, n_e, theta_e, b_gauss, sin_theta_b, kappa, width
            );
        },
        py::arg("nu_hz"),
        py::arg("n_e"),
        py::arg("theta_e"),
        py::arg("b_gauss"),
        py::arg("sin_theta_b"),
        py::arg("kappa"),
        py::arg("kappa_width") = py::none()
    );
    m.def(
        "kappa_synchrotron_absorptivity",
        [](double nu_hz,
           double n_e,
           double theta_e,
           double b_gauss,
           double sin_theta_b,
           double kappa,
           const py::object& kappa_width) {
            const double width = kappa_width.is_none()
                ? std::numeric_limits<double>::quiet_NaN()
                : py::cast<double>(kappa_width);
            return kappa_synchrotron_absorptivity(
                nu_hz, n_e, theta_e, b_gauss, sin_theta_b, kappa, width
            );
        },
        py::arg("nu_hz"),
        py::arg("n_e"),
        py::arg("theta_e"),
        py::arg("b_gauss"),
        py::arg("sin_theta_b"),
        py::arg("kappa"),
        py::arg("kappa_width") = py::none()
    );
    m.def(
        "pitch_angle_sine",
        [](const Geometry& geometry,
           double x,
           double y,
           double z,
           const py::array& k_cov,
           const py::array& u_up,
           const py::array& b_up) {
            return pitch_angle_sine(
                geometry, x, y, z, numpy_to_vec4(k_cov), numpy_to_vec4(u_up), numpy_to_vec4(b_up)
            );
        },
        py::arg("geometry"),
        py::arg("x"),
        py::arg("y"),
        py::arg("z"),
        py::arg("k_cov"),
        py::arg("u_up"),
        py::arg("b_up")
    );
    m.def(
        "accumulate_invariant_step",
        [](double intensity, double tau, double j_inv, double alpha_inv, double dlam_phys) {
            const auto next = accumulate_invariant_step(intensity, tau, j_inv, alpha_inv, dlam_phys);
            return py::make_tuple(next.first, next.second);
        },
        py::arg("intensity"),
        py::arg("tau"),
        py::arg("j_inv"),
        py::arg("alpha_inv"),
        py::arg("dlam_phys")
    );
    m.def(
        "integrate_constant_slab",
        [](double j_nu, double alpha_nu, double nu_hz, double path_cm, double tau_cut, int n_steps) {
            const auto next = integrate_constant_slab(j_nu, alpha_nu, nu_hz, path_cm, tau_cut, n_steps);
            return py::make_tuple(next.first, next.second);
        },
        py::arg("j_nu"),
        py::arg("alpha_nu"),
        py::arg("nu_hz"),
        py::arg("path_cm"),
        py::arg("tau_cut") = kDefaultTauCut,
        py::arg("n_steps") = 64
    );

    py::class_<TransferMedium, std::shared_ptr<TransferMedium>>(m, "TransferMedium");
    py::class_<PyTransferMedium, TransferMedium, std::shared_ptr<PyTransferMedium>>(m, "PyTransferMedium")
        .def(py::init<py::object, py::object>(), py::arg("medium"), py::arg("fluid_factory"));

    py::class_<GoldAnalyticMedium, TransferMedium, std::shared_ptr<GoldAnalyticMedium>>(
        m, "GoldAnalyticMedium"
    )
        .def(
            py::init([](int index,
                        double absorption,
                        double spectral_index,
                        double scale_height,
                        double ell0,
                        double spin,
                        double r_max,
                        double cn0,
                        double nu_pivot_hz) {
                GoldTestSpec spec{index, absorption, spectral_index, scale_height, ell0, spin};
                return std::make_shared<GoldAnalyticMedium>(spec, r_max, cn0, nu_pivot_hz);
            }),
            py::arg("index"),
            py::arg("absorption"),
            py::arg("spectral_index"),
            py::arg("scale_height"),
            py::arg("ell0"),
            py::arg("spin"),
            py::arg("r_max") = kGoldRMaxM,
            py::arg("cn0") = kGoldCn0,
            py::arg("nu_pivot_hz") = kGoldNuPivotHz
        );

    py::class_<RiafPlasma>(m, "RiafPlasma")
        .def(py::init<Geometry>(), py::arg("geometry"))
        .def_readwrite("n_e0", &RiafPlasma::n_e0)
        .def_readwrite("n_index", &RiafPlasma::n_index)
        .def_readwrite("theta_e0", &RiafPlasma::theta_e0)
        .def_readwrite("theta_index", &RiafPlasma::theta_index)
        .def_readwrite("scale_height", &RiafPlasma::scale_height)
        .def_readwrite("r_ref", &RiafPlasma::r_ref)
        .def_readwrite("r_max", &RiafPlasma::r_max)
        .def_readwrite("kappa_k", &RiafPlasma::kappa_k)
        .def_readwrite("kappa_ff", &RiafPlasma::kappa_ff)
        .def_readwrite("b_geometry", &RiafPlasma::b_geometry)
        .def_readwrite("b_norm", &RiafPlasma::b_norm)
        .def_readwrite("b0", &RiafPlasma::b0)
        .def_readwrite("b_index", &RiafPlasma::b_index)
        .def_readwrite("plasma_beta", &RiafPlasma::plasma_beta)
        .def_readwrite("ion_temperature_ratio", &RiafPlasma::ion_temperature_ratio)
        .def_readwrite("helical_pitch", &RiafPlasma::helical_pitch)
        .def_readwrite("horizon_gap", &RiafPlasma::horizon_gap)
        .def("validate", &RiafPlasma::validate)
        .def("fluid_state", [](const RiafPlasma& plasma, double x, double y, double z) {
            const FluidState fluid = plasma.fluid_state(x, y, z);
            py::dict out;
            out["u_up"] = vec4_to_numpy(fluid.u_up);
            out["b_up"] = vec4_to_numpy(fluid.b_up);
            out["n_e"] = fluid.n_e;
            out["theta_e"] = fluid.theta_e;
            return out;
        });

    py::class_<ParabolicJetPlasma>(m, "ParabolicJetPlasma")
        .def(py::init<Geometry>())
        .def("validate", &ParabolicJetPlasma::validate)
        .def_readwrite("r_max", &ParabolicJetPlasma::r_max)
        .def_readwrite("z_min", &ParabolicJetPlasma::z_min)
        .def_readwrite("r_ref", &ParabolicJetPlasma::r_ref)
        .def_readwrite("n_e0", &ParabolicJetPlasma::n_e0)
        .def_readwrite("n_index", &ParabolicJetPlasma::n_index)
        .def_readwrite("theta_e0", &ParabolicJetPlasma::theta_e0)
        .def_readwrite("theta_index", &ParabolicJetPlasma::theta_index)
        .def_readwrite("b0", &ParabolicJetPlasma::b0)
        .def_readwrite("field_rotation_fraction", &ParabolicJetPlasma::field_rotation_fraction)
        .def_readwrite("parallel_beta", &ParabolicJetPlasma::parallel_beta)
        .def_readwrite("sheath_inner_flux", &ParabolicJetPlasma::sheath_inner_flux)
        .def("electron_density", [](const ParabolicJetPlasma& plasma, double x, double y, double z) {
            plasma.validate();
            return plasma.electron_density(x, y, z);
        });

    py::class_<ParabolicJetMedium, TransferMedium, std::shared_ptr<ParabolicJetMedium>>(m, "ParabolicJetMedium")
        .def(py::init<ParabolicJetPlasma, double>(), py::arg("plasma"), py::arg("kappa"))
        .def("fluid_state", [](const ParabolicJetMedium& medium, double x, double y, double z) {
            const FluidState fluid = medium.fluid_state(x, y, z);
            py::dict out;
            out["u_up"] = vec4_to_numpy(fluid.u_up);
            out["b_up"] = vec4_to_numpy(fluid.b_up);
            out["n_e"] = fluid.n_e;
            out["theta_e"] = fluid.theta_e;
            return out;
        });

    py::class_<RiafMedium, TransferMedium, std::shared_ptr<RiafMedium>>(m, "RiafMedium")
        .def(
            py::init([](const RiafPlasma& plasma) {
                RiafPlasma copy = plasma;
                copy.validate();
                return std::make_shared<RiafMedium>(copy);
            }),
            py::arg("plasma")
        )
        .def(
            py::init([](const RiafPlasma& plasma, double kappa, const py::object& kappa_width) {
                RiafPlasma copy = plasma;
                copy.validate();
                const double width = kappa_width.is_none()
                    ? std::numeric_limits<double>::quiet_NaN()
                    : py::cast<double>(kappa_width);
                return std::make_shared<RiafMedium>(
                    copy, KappaSynchrotronEmission(copy.geometry, kappa, width)
                );
            }),
            py::arg("plasma"),
            py::arg("kappa"),
            py::arg("kappa_width") = py::none()
        );

    py::class_<GrmhdSheathCuts>(m, "GrmhdSheathCuts")
        .def(py::init([](double sigma_min, double sigma_max, double polar_axis_min_rad,
                        double density_floor_factor, double energy_floor_factor) {
            return GrmhdSheathCuts{sigma_min, sigma_max, polar_axis_min_rad,
                                   density_floor_factor, energy_floor_factor};
        }), py::arg("sigma_min"), py::arg("sigma_max"), py::arg("polar_axis_min_rad"),
            py::arg("density_floor_factor"), py::arg("energy_floor_factor"));

    py::class_<PyGrmhdMedium, TransferMedium, std::shared_ptr<PyGrmhdMedium>>(m, "GrmhdMedium")
        .def(
            py::init([](const py::array& primitives,
                        const std::string& system,
                        double spin,
                        double hslope,
                        double r0,
                        double startx1,
                        double poly_xt,
                        double poly_alpha,
                        double mks_smooth,
                        double coord_mass,
                        int n1,
                        int n2,
                        int n3,
                        double startx1_grid,
                        double startx2,
                        double startx3,
                        double dx1,
                        double dx2,
                        double dx3,
                        double r_in,
                        double r_out,
                        double gamma,
                        const Geometry& geometry,
                        double mass_msun,
                        double m_unit_g,
                        double r_high,
                        double r_low,
                        double sigma_cut,
                        double gamma_electron,
                        std::optional<GrmhdSheathCuts> sheath,
                        std::optional<double> kappa,
                        std::optional<double> kappa_width,
                        double gamma_proton) {
                return make_native_grmhd_medium(
                    primitives,
                    system,
                    spin,
                    hslope,
                    r0,
                    startx1,
                    poly_xt,
                    poly_alpha,
                    mks_smooth,
                    coord_mass,
                    n1,
                    n2,
                    n3,
                    startx1_grid,
                    startx2,
                    startx3,
                    dx1,
                    dx2,
                    dx3,
                    r_in,
                    r_out,
                    gamma,
                    geometry,
                    mass_msun,
                    m_unit_g,
                    r_high,
                    r_low,
                    sigma_cut,
                    gamma_electron,
                    sheath,
                    kappa,
                    kappa_width,
                    gamma_proton
                );
            }),
            py::arg("primitives"),
            py::arg("system"),
            py::arg("spin"),
            py::arg("hslope"),
            py::arg("r0"),
            py::arg("startx1"),
            py::arg("poly_xt"),
            py::arg("poly_alpha"),
            py::arg("mks_smooth"),
            py::arg("coord_mass"),
            py::arg("n1"),
            py::arg("n2"),
            py::arg("n3"),
            py::arg("startx1_grid"),
            py::arg("startx2"),
            py::arg("startx3"),
            py::arg("dx1"),
            py::arg("dx2"),
            py::arg("dx3"),
            py::arg("r_in"),
            py::arg("r_out"),
            py::arg("gamma"),
            py::arg("geometry"),
            py::arg("mass_msun"),
            py::arg("m_unit_g"),
            py::arg("r_high"),
            py::arg("r_low"),
            py::arg("sigma_cut"),
            py::arg("gamma_electron") = kGammaElectron,
            py::arg("sheath") = py::none(),
            py::arg("kappa") = py::none(),
            py::arg("kappa_width") = py::none(),
            py::arg("gamma_proton") = kGammaProton
        )
        .def_property_readonly("primitives_zero_copy", &PyGrmhdMedium::primitives_zero_copy)
        .def(
            "fluid_state",
            [](const PyGrmhdMedium& medium, double x, double y, double z) {
                const FluidState fluid = medium.fluid_state(x, y, z);
                py::dict out;
                out["u_up"] = vec4_to_numpy(fluid.u_up);
                out["b_up"] = vec4_to_numpy(fluid.b_up);
                out["n_e"] = fluid.n_e;
                out["theta_e"] = fluid.theta_e;
                return out;
            },
            py::arg("x"),
            py::arg("y"),
            py::arg("z")
        );

    m.def(
        "grmhd_ks_to_native",
        [](const std::string& system,
           double spin,
           double hslope,
           double r0,
           double startx1,
           double poly_xt,
           double poly_alpha,
           double mks_smooth,
           double coord_mass,
           double r,
           double theta,
           double phi) {
            const GrmhdCoordinateMap coords(
                system, spin, hslope, r0, startx1, poly_xt, poly_alpha, mks_smooth, coord_mass
            );
            const Vec3 native = grmhd_ks_to_native(coords, r, theta, phi);
            return py::make_tuple(native[0], native[1], native[2]);
        },
        py::arg("system"),
        py::arg("spin"),
        py::arg("hslope"),
        py::arg("r0"),
        py::arg("startx1"),
        py::arg("poly_xt"),
        py::arg("poly_alpha"),
        py::arg("mks_smooth"),
        py::arg("coord_mass"),
        py::arg("r"),
        py::arg("theta"),
        py::arg("phi")
    );
    m.def(
        "grmhd_cartesian_to_native",
        [](const std::string& system,
           double spin,
           double hslope,
           double r0,
           double startx1,
           double poly_xt,
           double poly_alpha,
           double mks_smooth,
           double coord_mass,
           const Geometry& geometry,
           double x,
           double y,
           double z) {
            const GrmhdCoordinateMap coords(
                system, spin, hslope, r0, startx1, poly_xt, poly_alpha, mks_smooth, coord_mass
            );
            const Vec3 native = grmhd_cartesian_to_native(coords, geometry, x, y, z);
            return py::make_tuple(native[0], native[1], native[2]);
        },
        py::arg("system"),
        py::arg("spin"),
        py::arg("hslope"),
        py::arg("r0"),
        py::arg("startx1"),
        py::arg("poly_xt"),
        py::arg("poly_alpha"),
        py::arg("mks_smooth"),
        py::arg("coord_mass"),
        py::arg("geometry"),
        py::arg("x"),
        py::arg("y"),
        py::arg("z")
    );
    m.def(
        "grmhd_interpolate_primitives",
        [](const py::array& primitives,
           double startx1,
           double startx2,
           double startx3,
           double dx1,
           double dx2,
           double dx3,
           double x1,
           double x2,
           double x3) {
            py::array keepalive = primitives;
            const bool contiguous = py::isinstance<py::array_t<double>>(primitives)
                && (primitives.flags() & py::array::c_style) != 0
                && primitives.dtype().equal(py::dtype::of<double>());
            if (!contiguous) {
                keepalive =
                    py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(primitives);
                if (!keepalive) {
                    throw std::invalid_argument("primitives must be a numeric array");
                }
            }
            auto buf = keepalive.request();
            if (buf.ndim != 4 || buf.shape[3] < 8) {
                throw std::invalid_argument("primitives must have shape (n1, n2, n3, n_prim>=8)");
            }
            GrmhdGrid grid;
            grid.startx = {startx1, startx2, startx3};
            grid.dx = {dx1, dx2, dx3};
            grid.bind_view(
                static_cast<const double*>(buf.ptr),
                static_cast<int>(buf.shape[0]),
                static_cast<int>(buf.shape[1]),
                static_cast<int>(buf.shape[2]),
                static_cast<int>(buf.shape[3])
            );
            return primitives_to_numpy(grmhd_interpolate_primitives(grid, x1, x2, x3));
        },
        py::arg("primitives"),
        py::arg("startx1"),
        py::arg("startx2"),
        py::arg("startx3"),
        py::arg("dx1"),
        py::arg("dx2"),
        py::arg("dx3"),
        py::arg("x1"),
        py::arg("x2"),
        py::arg("x3")
    );
    m.def(
        "grmhd_pitch_angle_sine",
        [](const Geometry& geometry,
           double x,
           double y,
           double z,
           const py::array& k_cov,
           const py::array& u_up,
           const py::array& b_up) {
            return grmhd_pitch_angle_sine(
                geometry, x, y, z, numpy_to_vec4(k_cov), numpy_to_vec4(u_up), numpy_to_vec4(b_up)
            );
        },
        py::arg("geometry"),
        py::arg("x"),
        py::arg("y"),
        py::arg("z"),
        py::arg("k_cov"),
        py::arg("u_up"),
        py::arg("b_up")
    );

    m.def(
        "integrate_transfer_ray",
        [](const CartesianObserver& observer,
           const py::array& state0,
           const TransferMedium& medium,
           double r_g_cm,
           double nu_obs_hz,
           double r_obs,
           double r_stop,
           const py::object& r_escape,
           double tau_cut,
           double rtol,
           double atol,
           double lam_max,
           int n_sub,
           const py::object& r_emit) {
            TransferOptions options;
            options.r_g_cm = r_g_cm;
            options.nu_obs_hz = nu_obs_hz;
            options.r_obs = r_obs;
            options.r_stop = r_stop;
            if (!r_escape.is_none()) {
                options.r_escape = py::cast<double>(r_escape);
            }
            options.tau_cut = tau_cut;
            options.rtol = rtol;
            options.atol = atol;
            options.lam_max = lam_max;
            options.n_sub = n_sub;
            if (!r_emit.is_none()) {
                options.r_emit = py::cast<double>(r_emit);
            }
            const auto packed = numpy_to_state(state0);
            const HamiltonianState state = HamiltonianState::from_array(packed.data());
            RayTransferResult ray;
            {
                py::gil_scoped_release release;
                ray = integrate_ray(observer.geometry, state, observer.u, medium, options);
            }
            py::dict out;
            out["intensity_invariant"] = ray.intensity_invariant;
            out["optical_depth"] = ray.optical_depth;
            out["intensity_nu"] = ray.intensity_nu;
            out["stop"] = ray.stop;
            out["n_steps"] = ray.n_steps;
            out["r_min"] = ray.r_min;
            return out;
        },
        py::arg("observer"),
        py::arg("state0"),
        py::arg("medium"),
        py::arg("r_g_cm"),
        py::arg("nu_obs_hz"),
        py::arg("r_obs"),
        py::arg("r_stop"),
        py::arg("r_escape") = py::none(),
        py::arg("tau_cut") = kDefaultTauCut,
        py::arg("rtol") = kDefaultTransferRtol,
        py::arg("atol") = kDefaultTransferAtol,
        py::arg("lam_max") = 2.0e4,
        py::arg("n_sub") = 1,
        py::arg("r_emit") = py::none()
    );

    m.def(
        "integrate_transfer_ray_state",
        [](const Geometry& geometry,
           const py::array& state0,
           const py::array& observer_u,
           const TransferMedium& medium,
           double r_g_cm,
           double nu_obs_hz,
           double r_obs,
           double r_stop,
           const py::object& r_escape,
           double tau_cut,
           double rtol,
           double atol,
           double lam_max,
           int n_sub,
           const py::object& r_emit) {
            TransferOptions options;
            options.r_g_cm = r_g_cm;
            options.nu_obs_hz = nu_obs_hz;
            options.r_obs = r_obs;
            options.r_stop = r_stop;
            if (!r_escape.is_none()) {
                options.r_escape = py::cast<double>(r_escape);
            }
            options.tau_cut = tau_cut;
            options.rtol = rtol;
            options.atol = atol;
            options.lam_max = lam_max;
            options.n_sub = n_sub;
            if (!r_emit.is_none()) {
                options.r_emit = py::cast<double>(r_emit);
            }
            const auto packed = numpy_to_state(state0);
            const HamiltonianState state = HamiltonianState::from_array(packed.data());
            const Vec4 velocity = numpy_to_vec4(observer_u);
            RayTransferResult ray;
            {
                py::gil_scoped_release release;
                ray = integrate_ray(geometry, state, velocity, medium, options);
            }
            py::dict out;
            out["intensity_invariant"] = ray.intensity_invariant;
            out["optical_depth"] = ray.optical_depth;
            out["intensity_nu"] = ray.intensity_nu;
            out["stop"] = ray.stop;
            out["n_steps"] = ray.n_steps;
            out["r_min"] = ray.r_min;
            return out;
        },
        py::arg("geometry"),
        py::arg("state0"),
        py::arg("observer_u"),
        py::arg("medium"),
        py::arg("r_g_cm"),
        py::arg("nu_obs_hz"),
        py::arg("r_obs"),
        py::arg("r_stop"),
        py::arg("r_escape") = py::none(),
        py::arg("tau_cut") = kDefaultTauCut,
        py::arg("rtol") = kDefaultTransferRtol,
        py::arg("atol") = kDefaultTransferAtol,
        py::arg("lam_max") = 2.0e4,
        py::arg("n_sub") = 1,
        py::arg("r_emit") = py::none()
    );

    m.def(
        "render_transfer_batch",
        [](const CartesianObserver& observer,
           const py::array& xs,
           const py::array& ys,
           const TransferMedium& medium,
           double r_g_cm,
           double nu_obs_hz,
           double tau_cut,
           double rtol,
           double atol,
           int workers,
           double r_stop,
           const py::object& r_emit,
           int n_sub) {
            const ContiguousArray xarr = as_contiguous(xs);
            const ContiguousArray yarr = as_contiguous(ys);
            auto xbuf = xarr.request();
            auto ybuf = yarr.request();
            if (xbuf.size != ybuf.size) {
                throw std::invalid_argument("pixel coordinate arrays must have the same size");
            }
            const auto* xptr = static_cast<const double*>(xbuf.ptr);
            const auto* yptr = static_cast<const double*>(ybuf.ptr);
            std::vector<std::pair<double, double>> pixels(static_cast<size_t>(xbuf.size));
            for (py::ssize_t i = 0; i < xbuf.size; ++i) {
                pixels[static_cast<size_t>(i)] = {xptr[i], yptr[i]};
            }
            TransferOptions options;
            options.r_g_cm = r_g_cm;
            options.nu_obs_hz = nu_obs_hz;
            options.r_obs = observer.r;
            options.r_stop = r_stop;
            options.r_escape = observer.r;
            options.tau_cut = tau_cut;
            options.rtol = rtol;
            options.atol = atol;
            options.lam_max = std::max(2.0e4, 4.0 * observer.r);
            options.n_sub = n_sub;
            if (!r_emit.is_none()) {
                options.r_emit = py::cast<double>(r_emit);
            }
            TransferBatchResult batch;
            {
                py::gil_scoped_release release;
                batch = integrate_camera_batch(observer, pixels, medium, options, workers);
            }
            py::array_t<double> intensity(static_cast<py::ssize_t>(batch.intensity_nu.size()));
            py::array_t<double> tau(static_cast<py::ssize_t>(batch.optical_depth.size()));
            auto iout = intensity.mutable_unchecked<1>();
            auto tout = tau.mutable_unchecked<1>();
            for (py::ssize_t i = 0; i < iout.shape(0); ++i) {
                iout(i) = batch.intensity_nu[static_cast<size_t>(i)];
                tout(i) = batch.optical_depth[static_cast<size_t>(i)];
            }
            py::dict out;
            out["intensity_nu"] = intensity;
            out["optical_depth"] = tau;
            return out;
        },
        py::arg("observer"),
        py::arg("xs"),
        py::arg("ys"),
        py::arg("medium"),
        py::arg("r_g_cm"),
        py::arg("nu_obs_hz"),
        py::arg("tau_cut") = kDefaultTauCut,
        py::arg("rtol") = kDefaultTransferRtol,
        py::arg("atol") = kDefaultTransferAtol,
        py::arg("workers") = 1,
        py::arg("r_stop") = 0.0,
        py::arg("r_emit") = py::none(),
        py::arg("n_sub") = 1
    );

    m.def(
        "sample_sky_xyz",
        [](const py::array& pixels,
           const py::array& ra_deg,
           const py::array& dec_deg,
           bool ra_increases_left,
           int workers) {
            const ContiguousArray map = as_contiguous(pixels);
            const ContiguousArray ra = as_contiguous(ra_deg);
            const ContiguousArray dec = as_contiguous(dec_deg);
            auto map_buf = map.request();
            auto ra_buf = ra.request();
            auto dec_buf = dec.request();
            if (map_buf.ndim != 3 || map_buf.shape[2] != 3) {
                throw std::invalid_argument("sky map pixels must have shape (H, W, 3)");
            }
            if (ra_buf.size != dec_buf.size) {
                throw std::invalid_argument("ra_deg and dec_deg must have the same size");
            }
            py::array_t<double> out(std::vector<py::ssize_t>{ra_buf.size, 3});
            auto out_buf = out.request();
            {
                py::gil_scoped_release release;
                sample_equirectangular_xyz(
                    static_cast<const double*>(map_buf.ptr),
                    static_cast<int>(map_buf.shape[0]),
                    static_cast<int>(map_buf.shape[1]),
                    ra_increases_left,
                    static_cast<const double*>(ra_buf.ptr),
                    static_cast<const double*>(dec_buf.ptr),
                    static_cast<int>(ra_buf.size),
                    static_cast<double*>(out_buf.ptr),
                    workers
                );
            }
            return out;
        },
        py::arg("pixels"),
        py::arg("ra_deg"),
        py::arg("dec_deg"),
        py::arg("ra_increases_left") = true,
        py::arg("workers") = 1
    );

    m.def(
        "sample_sky_vectors",
        [](const py::array& pixels,
           const py::array& vectors,
           bool ra_increases_left,
           int workers) {
            const ContiguousArray map = as_contiguous(pixels);
            const ContiguousArray vec = as_contiguous(vectors);
            auto map_buf = map.request();
            auto vec_buf = vec.request();
            if (map_buf.ndim != 3 || map_buf.shape[2] != 3) {
                throw std::invalid_argument("sky map pixels must have shape (H, W, 3)");
            }
            if (vec_buf.ndim < 1 || vec_buf.shape[vec_buf.ndim - 1] != 3) {
                throw std::invalid_argument("vectors must end with three components");
            }
            const py::ssize_t n = vec_buf.size / 3;
            py::array_t<double> out(std::vector<py::ssize_t>{n, 3});
            auto out_buf = out.request();
            {
                py::gil_scoped_release release;
                sample_equirectangular_vectors(
                    static_cast<const double*>(map_buf.ptr),
                    static_cast<int>(map_buf.shape[0]),
                    static_cast<int>(map_buf.shape[1]),
                    ra_increases_left,
                    static_cast<const double*>(vec_buf.ptr),
                    static_cast<int>(n),
                    static_cast<double*>(out_buf.ptr),
                    workers
                );
            }
            return out;
        },
        py::arg("pixels"),
        py::arg("vectors"),
        py::arg("ra_increases_left") = true,
        py::arg("workers") = 1
    );

    m.def(
        "scale_sky_xyz",
        [](const py::array& xyz, const py::array& g, const py::object& background_teff_k, int workers) {
            const ContiguousArray xyz_arr = as_contiguous(xyz);
            const ContiguousArray g_arr = as_contiguous(g);
            auto xyz_buf = xyz_arr.request();
            auto g_buf = g_arr.request();
            if (xyz_buf.ndim < 1 || xyz_buf.shape[xyz_buf.ndim - 1] != 3) {
                throw std::invalid_argument("xyz must end with three CIE components");
            }
            const py::ssize_t n = xyz_buf.size / 3;
            if (g_buf.size != n && g_buf.size != 1) {
                throw std::invalid_argument("g_sky must be scalar or match the xyz grid");
            }
            std::vector<double> g_full(static_cast<size_t>(n), 0.0);
            const auto* g_ptr = static_cast<const double*>(g_buf.ptr);
            if (g_buf.size == 1) {
                std::fill(g_full.begin(), g_full.end(), g_ptr[0]);
            } else {
                std::copy(g_ptr, g_ptr + n, g_full.begin());
            }
            std::vector<double> teff_full;
            const double* teff_ptr = nullptr;
            if (!background_teff_k.is_none()) {
                const ContiguousArray teff_arr = as_contiguous(py::cast<py::array>(background_teff_k));
                auto teff_buf = teff_arr.request();
                teff_full.resize(static_cast<size_t>(n));
                const auto* src = static_cast<const double*>(teff_buf.ptr);
                if (teff_buf.size == 1) {
                    std::fill(teff_full.begin(), teff_full.end(), src[0]);
                } else if (teff_buf.size == n) {
                    std::copy(src, src + n, teff_full.begin());
                } else {
                    throw std::invalid_argument("background_teff_k must be scalar or match the xyz grid");
                }
                teff_ptr = teff_full.data();
            }
            py::array_t<double> out(xyz_buf.shape);
            auto out_buf = out.request();
            {
                py::gil_scoped_release release;
                scale_sky_xyz_batch(
                    static_cast<const double*>(xyz_buf.ptr),
                    g_full.data(),
                    static_cast<int>(n),
                    teff_ptr,
                    static_cast<double*>(out_buf.ptr),
                    workers
                );
            }
            return out;
        },
        py::arg("xyz"),
        py::arg("g"),
        py::arg("background_teff_k") = py::none(),
        py::arg("workers") = 1
    );

    m.def(
        "quad_solid_angle_grid",
        [](const py::array& corner_sky, int workers, const py::object& valid_pixels) {
            const ContiguousArray corners = as_contiguous(corner_sky);
            auto corner_buf = corners.request();
            if (corner_buf.ndim != 3 || corner_buf.shape[2] != 3) {
                throw std::invalid_argument("corner directions must have shape (H+1, W+1, 3)");
            }
            const int height = static_cast<int>(corner_buf.shape[0] - 1);
            const int width = static_cast<int>(corner_buf.shape[1] - 1);
            if (height < 1 || width < 1) {
                throw std::invalid_argument("corner directions must describe at least one pixel");
            }
            ContiguousArray mask;
            const double* mask_ptr = nullptr;
            if (!valid_pixels.is_none()) {
                mask = as_contiguous(py::cast<py::array>(valid_pixels));
                const auto mask_buf = mask.request();
                if (mask_buf.ndim != 2 || mask_buf.shape[0] != height || mask_buf.shape[1] != width) {
                    throw std::invalid_argument("valid_pixels must match the pixel grid");
                }
                mask_ptr = static_cast<const double*>(mask_buf.ptr);
                for (int i = 0; i < height * width; ++i) {
                    if (mask_ptr[i] != 0.0 && mask_ptr[i] != 1.0) {
                        throw std::invalid_argument("valid_pixels must contain only zeros and ones");
                    }
                }
            }
            py::array_t<double> omega({height, width});
            auto out_buf = omega.request();
            {
                py::gil_scoped_release release;
                quad_solid_angle_grid(
                    static_cast<const double*>(corner_buf.ptr),
                    height,
                    width,
                    static_cast<double*>(out_buf.ptr),
                    workers, mask_ptr
                );
            }
            return omega;
        },
        py::arg("corner_sky"),
        py::arg("workers") = 1, py::arg("valid_pixels") = py::none()
    );

    m.def(
        "project_stars_quads",
        [](const py::array& star_vectors,
           const py::array& star_flux,
           const py::array& corner_sky,
           int workers, const py::object& valid_pixels) {
            const ContiguousArray stars = as_contiguous(star_vectors);
            const ContiguousArray flux = as_contiguous(star_flux);
            const ContiguousArray corners = as_contiguous(corner_sky);
            auto star_buf = stars.request();
            auto flux_buf = flux.request();
            auto corner_buf = corners.request();
            if (star_buf.ndim != 2 || star_buf.shape[1] != 3) {
                throw std::invalid_argument("star_vectors must have shape (N, 3)");
            }
            if (flux_buf.ndim != 1 || flux_buf.shape[0] != star_buf.shape[0]) {
                throw std::invalid_argument("star_flux must have shape (N,)");
            }
            if (corner_buf.ndim != 3 || corner_buf.shape[2] != 3) {
                throw std::invalid_argument("corner_sky must have shape (H+1, W+1, 3)");
            }
            const int height = static_cast<int>(corner_buf.shape[0] - 1);
            const int width = static_cast<int>(corner_buf.shape[1] - 1);
            if (height < 1 || width < 1) {
                throw std::invalid_argument("corner_sky must describe at least one pixel");
            }
            ContiguousArray mask;
            const double* mask_ptr = nullptr;
            if (!valid_pixels.is_none()) {
                mask = as_contiguous(py::cast<py::array>(valid_pixels));
                const auto mask_buf = mask.request();
                if (mask_buf.ndim != 2 || mask_buf.shape[0] != height || mask_buf.shape[1] != width) {
                    throw std::invalid_argument("valid_pixels must match the pixel grid");
                }
                mask_ptr = static_cast<const double*>(mask_buf.ptr);
                for (int i = 0; i < height * width; ++i) {
                    if (mask_ptr[i] != 0.0 && mask_ptr[i] != 1.0) {
                        throw std::invalid_argument("valid_pixels must contain only zeros and ones");
                    }
                }
            }
            py::array_t<double> intensity({height, width});
            auto out_buf = intensity.request();
            {
                py::gil_scoped_release release;
                project_stars_quads(
                    static_cast<const double*>(star_buf.ptr),
                    static_cast<const double*>(flux_buf.ptr),
                    static_cast<int>(star_buf.shape[0]),
                    static_cast<const double*>(corner_buf.ptr),
                    height,
                    width,
                    static_cast<double*>(out_buf.ptr),
                    workers, mask_ptr
                );
            }
            return intensity;
        },
        py::arg("star_vectors"),
        py::arg("star_flux"),
        py::arg("corner_sky"),
        py::arg("workers") = 1, py::arg("valid_pixels") = py::none()
    );

    m.def(
        "shifted_blackbody_xyz",
        [](double temperature_k, double g) {
            py::array_t<double> out(3);
            auto buf = out.mutable_unchecked<1>();
            double xyz[3];
            shifted_blackbody_xyz(temperature_k, g, xyz);
            buf(0) = xyz[0];
            buf(1) = xyz[1];
            buf(2) = xyz[2];
            return out;
        },
        py::arg("temperature_k"),
        py::arg("g")
    );

    m.def(
        "star_observed_xyz",
        [](double temperature_k, double g, double flux, double delta_omega_sr) {
            py::array_t<double> out(3);
            auto buf = out.mutable_unchecked<1>();
            double xyz[3];
            star_observed_xyz(temperature_k, g, flux, delta_omega_sr, xyz);
            buf(0) = xyz[0];
            buf(1) = xyz[1];
            buf(2) = xyz[2];
            return out;
        },
        py::arg("temperature_k"),
        py::arg("g"),
        py::arg("flux"),
        py::arg("delta_omega_sr")
    );
}
