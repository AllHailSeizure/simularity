#include "simularity/camera.hpp"
#include "simularity/charts.hpp"
#include "simularity/constants.hpp"
#include "simularity/exact.hpp"
#include "simularity/geometry.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <optional>
#include <stdexcept>
#include <string>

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

Vec4 numpy_to_vec4(const py::array& array) {
    const ContiguousArray converted = as_contiguous(array);
    auto buf = converted.request();
    if (buf.ndim != 1 || buf.shape[0] != 4) {
        throw std::invalid_argument("expected a length-4 vector");
    }
    const auto* ptr = static_cast<const double*>(buf.ptr);
    return Vec4{ptr[0], ptr[1], ptr[2], ptr[3]};
}

Vec3 numpy_to_vec3_or_seq(const py::object& obj) {
    if (py::isinstance<py::array>(obj)) {
        const ContiguousArray converted = as_contiguous(py::cast<py::array>(obj));
        auto buf = converted.request();
        if (buf.ndim != 1 || buf.shape[0] != 3) {
            throw std::invalid_argument("expected a three-component local direction");
        }
        const auto* ptr = static_cast<const double*>(buf.ptr);
        return Vec3{ptr[0], ptr[1], ptr[2]};
    }
    auto seq = py::cast<std::vector<double>>(obj);
    if (seq.size() != 3) {
        throw std::invalid_argument("expected a three-component local direction");
    }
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
}
