#include "simularity/sky.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace simularity {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kHPlanck = 6.62607015e-34;
constexpr double kCSi = 2.99792458e8;
constexpr double kBoltzmann = 1.380649e-23;
constexpr double kKmLmPerW = 683.0;
constexpr double kJohnsonV0Lux = 2.54e-6;
constexpr double kPlanckTMinK = 800.0;
constexpr double kPlanckTMaxK = 60000.0;
constexpr int kCieCount = 81;
constexpr int kPlanckGrid = 4096;
constexpr double kContainEps = 1e-15;
constexpr double kBoundaryEps = 1e-10;

constexpr double kCieX[kCieCount] = {
    0.001368, 0.002236, 0.004243, 0.007650, 0.014310, 0.023190, 0.043510, 0.077630,
    0.134380, 0.214770, 0.283900, 0.328500, 0.348280, 0.348060, 0.336200, 0.318700,
    0.290800, 0.251100, 0.195360, 0.142100, 0.095640, 0.057950, 0.032010, 0.014700,
    0.004900, 0.002400, 0.009300, 0.029100, 0.063270, 0.109600, 0.165500, 0.225750,
    0.290400, 0.359700, 0.433450, 0.512050, 0.594500, 0.678400, 0.762100, 0.842500,
    0.916300, 0.978600, 1.026300, 1.056700, 1.062200, 1.045600, 1.002600, 0.938400,
    0.854450, 0.751400, 0.642400, 0.541900, 0.447900, 0.360800, 0.283500, 0.218700,
    0.164900, 0.121200, 0.087400, 0.063600, 0.046770, 0.032900, 0.022700, 0.015840,
    0.011359, 0.008111, 0.005790, 0.004109, 0.002899, 0.002049, 0.001440, 0.001000,
    0.000690, 0.000476, 0.000332, 0.000235, 0.000166, 0.000117, 0.000083, 0.000059,
    0.000042,
};
constexpr double kCieY[kCieCount] = {
    0.000039, 0.000064, 0.000120, 0.000217, 0.000396, 0.000640, 0.001210, 0.002180,
    0.004000, 0.007300, 0.011600, 0.016840, 0.023000, 0.029800, 0.038000, 0.048000,
    0.060000, 0.073900, 0.090980, 0.112600, 0.139020, 0.169300, 0.208020, 0.258600,
    0.323000, 0.407300, 0.503000, 0.608200, 0.710000, 0.793200, 0.862000, 0.914850,
    0.954000, 0.980300, 0.994950, 1.000000, 0.995000, 0.978600, 0.952000, 0.915400,
    0.870000, 0.816300, 0.757000, 0.694900, 0.631000, 0.566800, 0.503000, 0.441200,
    0.381000, 0.321000, 0.265000, 0.217000, 0.175000, 0.138200, 0.107000, 0.081600,
    0.061000, 0.044580, 0.032000, 0.023200, 0.017000, 0.011920, 0.008210, 0.005723,
    0.004102, 0.002929, 0.002091, 0.001484, 0.001047, 0.000740, 0.000520, 0.000361,
    0.000249, 0.000172, 0.000120, 0.000085, 0.000060, 0.000042, 0.000030, 0.000021,
    0.000015,
};
constexpr double kCieZ[kCieCount] = {
    0.006450, 0.010550, 0.020050, 0.036210, 0.067850, 0.110200, 0.207400, 0.371300,
    0.645600, 1.039050, 1.385600, 1.622960, 1.747060, 1.782600, 1.772110, 1.744100,
    1.669200, 1.528100, 1.287640, 1.041900, 0.812950, 0.616200, 0.465180, 0.353300,
    0.272000, 0.212300, 0.158200, 0.111700, 0.078250, 0.057250, 0.042160, 0.029840,
    0.020300, 0.013400, 0.008750, 0.005750, 0.003900, 0.002750, 0.002100, 0.001800,
    0.001650, 0.001400, 0.001100, 0.001000, 0.000800, 0.000600, 0.000340, 0.000240,
    0.000190, 0.000100, 0.000050, 0.000030, 0.000020, 0.000010, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000,
};

struct Vec3 {
    double x;
    double y;
    double z;
};

inline Vec3 load3(const double* p) { return Vec3{p[0], p[1], p[2]}; }

inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

inline Vec3 normalized(const Vec3& a) {
    const double n = norm(a);
    if (!(n > 0.0) || !std::isfinite(n)) {
        throw std::invalid_argument("sky direction must be a finite nonzero vector");
    }
    return Vec3{a.x / n, a.y / n, a.z / n};
}

inline double clip(double v, double lo, double hi) { return std::min(hi, std::max(lo, v)); }

int worker_count(int workers, int n) {
    if (workers < 1) {
        workers = 1;
    }
    if (n <= 1) {
        return 1;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw > 0) {
        workers = std::min(workers, static_cast<int>(hw));
    }
    return std::max(1, std::min(workers, n));
}

template <typename Fn>
void parallel_for(int n, int workers, Fn&& fn) {
    const int nthreads = worker_count(workers, n);
    if (nthreads == 1) {
        for (int i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nthreads));
    std::exception_ptr error;
    std::mutex error_mutex;
    std::atomic<bool> failed{false};
    const int chunk = (n + nthreads - 1) / nthreads;
    for (int t = 0; t < nthreads; ++t) {
        const int begin = t * chunk;
        const int end = std::min(n, begin + chunk);
        if (begin >= end) {
            break;
        }
        threads.emplace_back([begin, end, &fn, &error, &error_mutex, &failed]() {
            try {
                for (int i = begin; i < end; ++i) {
                    if (failed.load(std::memory_order_relaxed)) {
                        return;
                    }
                    fn(i);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) {
                    error = std::current_exception();
                }
                failed.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

double wrap_deg(double ra) {
    double wrapped = std::fmod(ra, 360.0);
    if (wrapped < 0.0) {
        wrapped += 360.0;
    }
    return wrapped;
}

void pixel_coordinates(
    double ra_deg, double dec_deg, int width, int height, bool ra_increases_left, double& x, double& y
) {
    if (!std::isfinite(ra_deg) || !std::isfinite(dec_deg)) {
        throw std::invalid_argument("sky RA and Dec must be finite");
    }
    const double ra = wrap_deg(ra_deg);
    const double dec = clip(dec_deg, -90.0, 90.0);
    if (ra_increases_left) {
        x = (0.5 - ra / 360.0) * static_cast<double>(width) - 0.5;
    } else {
        x = (ra / 360.0) * static_cast<double>(width) - 0.5;
    }
    y = ((90.0 - dec) / 180.0) * static_cast<double>(height) - 0.5;
}

void bilinear_sample(
    const double* pixels, int height, int width, double x, double y, double out[3]
) {
    x = std::fmod(x, static_cast<double>(width));
    if (x < 0.0) {
        x += static_cast<double>(width);
    }
    // Adding width to a tiny negative x can round exactly to width.
    // The periodic pixel at that coordinate is column zero, not one-past-end.
    if (x >= static_cast<double>(width)) {
        x = 0.0;
    }
    y = clip(y, 0.0, static_cast<double>(height - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = (x0 + 1) % width;
    const int y1 = std::min(y0 + 1, height - 1);
    const double wx = x - static_cast<double>(x0);
    const double wy = y - static_cast<double>(y0);
    const double* ia = pixels + (static_cast<size_t>(y0) * width + x0) * 3;
    const double* ib = pixels + (static_cast<size_t>(y0) * width + x1) * 3;
    const double* ic = pixels + (static_cast<size_t>(y1) * width + x0) * 3;
    const double* id = pixels + (static_cast<size_t>(y1) * width + x1) * 3;
    for (int c = 0; c < 3; ++c) {
        const double top = ia[c] * (1.0 - wx) + ib[c] * wx;
        const double bot = ic[c] * (1.0 - wx) + id[c] * wx;
        out[c] = top * (1.0 - wy) + bot * wy;
    }
}

void radec_from_vector(const Vec3& raw, double& ra_deg, double& dec_deg) {
    const Vec3 v = normalized(raw);
    ra_deg = wrap_deg(std::atan2(v.y, v.x) * (180.0 / kPi));
    dec_deg = std::asin(clip(v.z, -1.0, 1.0)) * (180.0 / kPi);
}

double cie_wavelength_nm(int i) { return 380.0 + 5.0 * static_cast<double>(i); }

double planck_lambda(double wavelength_m, double temperature_k) {
    if (!(wavelength_m > 0.0) || !(temperature_k > 0.0) || !std::isfinite(wavelength_m)
        || !std::isfinite(temperature_k)) {
        return 0.0;
    }
    const double exponent = (kHPlanck * kCSi) / (wavelength_m * kBoltzmann * temperature_k);
    if (!(exponent < 80.0)) {
        return 0.0;
    }
    const double pref = 2.0 * kHPlanck * kCSi * kCSi / std::pow(wavelength_m, 5);
    return pref / std::expm1(exponent);
}

void cie_xyz_from_cie_grid(const double radiance[kCieCount], double out[3]) {
    double acc[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < kCieCount - 1; ++i) {
        const double w0 = cie_wavelength_nm(i) * 1.0e-9;
        const double w1 = cie_wavelength_nm(i + 1) * 1.0e-9;
        const double dw = w1 - w0;
        acc[0] += 0.5 * (radiance[i] * kCieX[i] + radiance[i + 1] * kCieX[i + 1]) * dw;
        acc[1] += 0.5 * (radiance[i] * kCieY[i] + radiance[i + 1] * kCieY[i + 1]) * dw;
        acc[2] += 0.5 * (radiance[i] * kCieZ[i] + radiance[i + 1] * kCieZ[i + 1]) * dw;
    }
    out[0] = acc[0];
    out[1] = acc[1];
    out[2] = acc[2];
}

void blackbody_xyz_unnormalised(double temperature_k, double out[3]) {
    if (!(temperature_k > 0.0) || !std::isfinite(temperature_k)) {
        out[0] = out[1] = out[2] = 0.0;
        return;
    }
    double radiance[kCieCount];
    for (int i = 0; i < kCieCount; ++i) {
        radiance[i] = planck_lambda(cie_wavelength_nm(i) * 1.0e-9, temperature_k);
    }
    cie_xyz_from_cie_grid(radiance, out);
}

double planck_grid_temperature(int index) {
    const double log_min = std::log(kPlanckTMinK);
    const double log_max = std::log(kPlanckTMaxK);
    const double t = static_cast<double>(index) / static_cast<double>(kPlanckGrid - 1);
    return std::exp(log_min + (log_max - log_min) * t);
}

struct PlanckChromaTable {
    double temperature[kPlanckGrid];
    double chroma[kPlanckGrid][2];
};

const PlanckChromaTable& planck_chroma_table() {
    static PlanckChromaTable table;
    static std::once_flag once;
    std::call_once(once, []() {
        for (int i = 0; i < kPlanckGrid; ++i) {
            table.temperature[i] = planck_grid_temperature(i);
            double xyz[3];
            blackbody_xyz_unnormalised(table.temperature[i], xyz);
            const double total = xyz[0] + xyz[1] + xyz[2];
            table.chroma[i][0] = xyz[0] / total;
            table.chroma[i][1] = xyz[1] / total;
        }
    });
    return table;
}

double planck_temperature_from_xyz(const double xyz[3]) {
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) {
        return 5772.0;
    }
    const double total = xyz[0] + xyz[1] + xyz[2];
    if (!(total > 0.0) || !(xyz[1] > 0.0)) {
        return 5772.0;
    }
    const double cx = xyz[0] / total;
    const double cy = xyz[1] / total;
    const PlanckChromaTable& table = planck_chroma_table();
    int best = 0;
    double best_d = std::numeric_limits<double>::infinity();
    for (int i = 0; i < kPlanckGrid; ++i) {
        const double dx = table.chroma[i][0] - cx;
        const double dy = table.chroma[i][1] - cy;
        const double d = dx * dx + dy * dy;
        if (d < best_d) {
            best_d = d;
            best = i;
        }
    }
    return clip(table.temperature[best], kPlanckTMinK, kPlanckTMaxK);
}

void shift_one_xyz(const double xyz[3], double g, const double* temperature_k, double out[3]) {
    if (g == 1.0) {
        out[0] = xyz[0];
        out[1] = xyz[1];
        out[2] = xyz[2];
        return;
    }
    const double total = xyz[0] + xyz[1] + xyz[2];
    if (!(g > 0.0) || !std::isfinite(g) || !std::isfinite(xyz[0]) || !std::isfinite(xyz[1])
        || !std::isfinite(xyz[2]) || !(total > 0.0)) {
        out[0] = out[1] = out[2] = 0.0;
        return;
    }
    double teff = temperature_k == nullptr ? planck_temperature_from_xyz(xyz) : *temperature_k;
    if (!std::isfinite(teff) || !(teff > 0.0)) {
        teff = 5772.0;
    }
    teff = clip(teff, kPlanckTMinK, kPlanckTMaxK);
    double emitted[3];
    double shifted[3];
    shifted_blackbody_xyz(teff, 1.0, emitted);
    shifted_blackbody_xyz(teff, g, shifted);
    if (!(emitted[0] > 0.0) || !(emitted[1] > 0.0) || !(emitted[2] > 0.0)) {
        out[0] = out[1] = out[2] = 0.0;
        return;
    }
    out[0] = xyz[0] * (shifted[0] / emitted[0]);
    out[1] = xyz[1] * (shifted[1] / emitted[1]);
    out[2] = xyz[2] * (shifted[2] / emitted[2]);
}

double triangle_area_vec(const Vec3& a, const Vec3& b, const Vec3& c) {
    const Vec3 ba{b.x-a.x, b.y-a.y, b.z-a.z};
    const Vec3 ca{c.x-a.x, c.y-a.y, c.z-a.z};
    const double numerator = std::fabs(dot(a, cross(ba, ca)));
    const double denominator = 1.0 + dot(a, b) + dot(b, c) + dot(c, a);
    // The negative-denominator quadrant represents valid areas above pi.
    const auto antipodal = [](const Vec3& p, const Vec3& q) {
        return p.x == -q.x && p.y == -q.y && p.z == -q.z;
    };
    if (numerator == 0.0 ||
        (denominator <= 8.0 * std::numeric_limits<double>::epsilon() &&
         (antipodal(a, b) || antipodal(b, c) || antipodal(c, a)))) {
        return 0.0;
    }
    return 2.0 * std::atan2(numerator, denominator);
}

bool triangle_contains(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& point) {
    const Vec3 n_ab = cross(a, b);
    const Vec3 n_bc = cross(b, c);
    const Vec3 n_ca = cross(c, a);
    double s_ab = dot(n_ab, point);
    double s_bc = dot(n_bc, point);
    double s_ca = dot(n_ca, point);
    if (dot(n_ab, c) < 0.0) {
        s_ab = -s_ab;
    }
    if (dot(n_bc, a) < 0.0) {
        s_bc = -s_bc;
    }
    if (dot(n_ca, b) < 0.0) {
        s_ca = -s_ca;
    }
    return s_ab >= -kContainEps && s_bc >= -kContainEps && s_ca >= -kContainEps;
}

bool point_in_quad(const Vec3& point, const Vec3 corners[4]) {
    return triangle_contains(corners[0], corners[1], corners[2], point)
        || triangle_contains(corners[0], corners[2], corners[3], point);
}

int quad_winding(const Vec3 corners[4]) {
    const double signed_area =
        dot(corners[0], cross(corners[1], corners[2])) + dot(corners[0], cross(corners[2], corners[3]));
    return signed_area >= 0.0 ? 1 : -1;
}

bool on_short_arc(const Vec3& a, const Vec3& b, const Vec3& point, double eps) {
    const double ab = std::acos(clip(dot(a, b), -1.0, 1.0));
    const double ap = std::acos(clip(dot(a, point), -1.0, 1.0));
    const double pb = std::acos(clip(dot(point, b), -1.0, 1.0));
    return ap + pb <= ab + eps;
}

bool point_strictly_inside_quad(const Vec3& point, const Vec3 corners[4]) {
    if (!point_in_quad(point, corners)) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        const Vec3& a = corners[k];
        const Vec3& b = corners[(k + 1) % 4];
        const Vec3 normal = cross(a, b);
        const double n = norm(normal);
        if (!(n > 0.0)) {
            continue;
        }
        if (std::fabs(dot(normal, point)) / n <= kBoundaryEps && on_short_arc(a, b, point, kBoundaryEps)) {
            return false;
        }
    }
    return true;
}

class KdTree3 {
public:
    explicit KdTree3(std::vector<Vec3> points) : points_(std::move(points)) {
        indices_.resize(points_.size());
        for (size_t i = 0; i < indices_.size(); ++i) {
            indices_[i] = static_cast<int>(i);
        }
        if (!indices_.empty()) {
            nodes_.reserve(indices_.size());
            root_ = build(0, static_cast<int>(indices_.size()), 0);
        }
    }

    void query_ball(const Vec3& query, double radius, std::vector<int>& out) const {
        out.clear();
        if (root_ < 0) {
            return;
        }
        query_ball_node(root_, query, radius * radius, out);
    }

private:
    struct Node {
        int index;
        int axis;
        int left;
        int right;
    };

    int build(int begin, int end, int depth) {
        if (begin >= end) {
            return -1;
        }
        const int axis = depth % 3;
        const int mid = begin + (end - begin) / 2;
        std::nth_element(
            indices_.begin() + begin,
            indices_.begin() + mid,
            indices_.begin() + end,
            [&](int lhs, int rhs) { return coord(points_[static_cast<size_t>(lhs)], axis)
                < coord(points_[static_cast<size_t>(rhs)], axis); }
        );
        const int node_index = static_cast<int>(nodes_.size());
        nodes_.push_back(Node{indices_[static_cast<size_t>(mid)], axis, -1, -1});
        nodes_[static_cast<size_t>(node_index)].left = build(begin, mid, depth + 1);
        nodes_[static_cast<size_t>(node_index)].right = build(mid + 1, end, depth + 1);
        return node_index;
    }

    static double coord(const Vec3& p, int axis) {
        return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
    }

    void query_ball_node(int node_index, const Vec3& query, double radius2, std::vector<int>& out) const {
        if (node_index < 0) {
            return;
        }
        const Node& node = nodes_[static_cast<size_t>(node_index)];
        const Vec3& point = points_[static_cast<size_t>(node.index)];
        const double dx = point.x - query.x;
        const double dy = point.y - query.y;
        const double dz = point.z - query.z;
        if (dx * dx + dy * dy + dz * dz <= radius2) {
            out.push_back(node.index);
        }
        const double delta = coord(query, node.axis) - coord(point, node.axis);
        const int first = delta < 0.0 ? node.left : node.right;
        const int second = delta < 0.0 ? node.right : node.left;
        query_ball_node(first, query, radius2, out);
        if (delta * delta <= radius2) {
            query_ball_node(second, query, radius2, out);
        }
    }

    std::vector<Vec3> points_;
    std::vector<int> indices_;
    std::vector<Node> nodes_;
    int root_ = -1;
};

void load_quad(const double* corner_sky, int width, int j, int i, Vec3 corners[4]) {
    const int stride = width + 1;
    corners[0] = load3(corner_sky + (static_cast<size_t>(j) * stride + i) * 3);
    corners[1] = load3(corner_sky + (static_cast<size_t>(j) * stride + i + 1) * 3);
    corners[2] = load3(corner_sky + (static_cast<size_t>(j + 1) * stride + i + 1) * 3);
    corners[3] = load3(corner_sky + (static_cast<size_t>(j + 1) * stride + i) * 3);
}

}  // namespace

void sample_equirectangular_xyz(
    const double* pixels,
    int height,
    int width,
    bool ra_increases_left,
    const double* ra_deg,
    const double* dec_deg,
    int n,
    double* out_xyz,
    int workers
) {
    if (pixels == nullptr || ra_deg == nullptr || dec_deg == nullptr || out_xyz == nullptr) {
        throw std::invalid_argument("sky sample buffers must be non-null");
    }
    if (height < 2 || width < 2) {
        throw std::invalid_argument("sky map must be at least 2 x 2");
    }
    if (n < 0) {
        throw std::invalid_argument("sample count must be non-negative");
    }
    parallel_for(n, workers, [&](int i) {
        double x = 0.0;
        double y = 0.0;
        pixel_coordinates(ra_deg[i], dec_deg[i], width, height, ra_increases_left, x, y);
        bilinear_sample(pixels, height, width, x, y, out_xyz + 3 * i);
    });
}

void sample_equirectangular_vectors(
    const double* pixels,
    int height,
    int width,
    bool ra_increases_left,
    const double* vectors,
    int n,
    double* out_xyz,
    int workers
) {
    if (pixels == nullptr || vectors == nullptr || out_xyz == nullptr) {
        throw std::invalid_argument("sky sample buffers must be non-null");
    }
    if (height < 2 || width < 2) {
        throw std::invalid_argument("sky map must be at least 2 x 2");
    }
    if (n < 0) {
        throw std::invalid_argument("sample count must be non-negative");
    }
    parallel_for(n, workers, [&](int i) {
        double ra = 0.0;
        double dec = 0.0;
        radec_from_vector(load3(vectors + 3 * i), ra, dec);
        double x = 0.0;
        double y = 0.0;
        pixel_coordinates(ra, dec, width, height, ra_increases_left, x, y);
        bilinear_sample(pixels, height, width, x, y, out_xyz + 3 * i);
    });
}

void shifted_blackbody_xyz(double temperature_k, double g, double out_xyz[3]) {
    temperature_k = static_cast<double>(temperature_k);
    g = static_cast<double>(g);
    if (!(temperature_k > 0.0) || !(g > 0.0)) {
        out_xyz[0] = out_xyz[1] = out_xyz[2] = 0.0;
        return;
    }
    double radiance[kCieCount];
    for (int i = 0; i < kCieCount; ++i) {
        const double wavelength_nm = cie_wavelength_nm(i);
        radiance[i] = std::pow(g, 5) * planck_lambda(wavelength_nm * g * 1.0e-9, temperature_k);
    }
    cie_xyz_from_cie_grid(radiance, out_xyz);
    out_xyz[0] *= kKmLmPerW;
    out_xyz[1] *= kKmLmPerW;
    out_xyz[2] *= kKmLmPerW;
}

void star_observed_xyz(
    double temperature_k, double g, double flux, double delta_omega_sr, double out_xyz[3]
) {
    if (!(delta_omega_sr > 0.0)) {
        throw std::invalid_argument("pixel solid angle must be positive");
    }
    if (!std::isfinite(temperature_k) || !(temperature_k > 0.0)) {
        temperature_k = 5772.0;
    }
    if (!(g > 0.0)) {
        out_xyz[0] = out_xyz[1] = out_xyz[2] = 0.0;
        return;
    }
    double emitted[kCieCount];
    for (int i = 0; i < kCieCount; ++i) {
        emitted[i] = planck_lambda(cie_wavelength_nm(i) * 1.0e-9, temperature_k);
    }
    double emitted_xyz[3];
    cie_xyz_from_cie_grid(emitted, emitted_xyz);
    emitted_xyz[0] *= kKmLmPerW;
    emitted_xyz[1] *= kKmLmPerW;
    emitted_xyz[2] *= kKmLmPerW;
    if (!(emitted_xyz[1] > 0.0)) {
        out_xyz[0] = out_xyz[1] = out_xyz[2] = 0.0;
        return;
    }
    const double target_y = kJohnsonV0Lux * flux / delta_omega_sr;
    const double scale = target_y / emitted_xyz[1];
    double observed[kCieCount];
    for (int i = 0; i < kCieCount; ++i) {
        observed[i] = std::pow(g, 5) * planck_lambda(cie_wavelength_nm(i) * g * 1.0e-9, temperature_k);
    }
    cie_xyz_from_cie_grid(observed, out_xyz);
    out_xyz[0] = kKmLmPerW * out_xyz[0] * scale;
    out_xyz[1] = kKmLmPerW * out_xyz[1] * scale;
    out_xyz[2] = kKmLmPerW * out_xyz[2] * scale;
}

void scale_sky_xyz_batch(
    const double* xyz,
    const double* g,
    int n,
    const double* background_teff_k,
    double* out_xyz,
    int workers
) {
    if (xyz == nullptr || g == nullptr || out_xyz == nullptr) {
        throw std::invalid_argument("sky shift buffers must be non-null");
    }
    if (n < 0) {
        throw std::invalid_argument("sample count must be non-negative");
    }
    // Touch the chroma table on the caller thread before workers start.
    (void)planck_chroma_table();
    parallel_for(n, workers, [&](int i) {
        const double* teff = background_teff_k == nullptr ? nullptr : background_teff_k + i;
        shift_one_xyz(xyz + 3 * i, g[i], teff, out_xyz + 3 * i);
    });
}

double spherical_triangle_area(const double a[3], const double b[3], const double c[3]) {
    return triangle_area_vec(load3(a), load3(b), load3(c));
}

double spherical_quad_area(const double corners[4][3]) {
    const Vec3 c0 = load3(corners[0]);
    const Vec3 c1 = load3(corners[1]);
    const Vec3 c2 = load3(corners[2]);
    const Vec3 c3 = load3(corners[3]);
    return triangle_area_vec(c0, c1, c2) + triangle_area_vec(c0, c2, c3);
}

void quad_solid_angle_grid(
    const double* corner_sky, int height, int width, double* omega, int workers, const double* valid_pixels
) {
    if (corner_sky == nullptr || omega == nullptr) {
        throw std::invalid_argument("quad solid-angle buffers must be non-null");
    }
    if (height < 1 || width < 1) {
        throw std::invalid_argument("pixel grid must be positive");
    }
    parallel_for(height * width, workers, [&](int pix) {
        if (valid_pixels != nullptr && valid_pixels[pix] == 0.0) { omega[pix] = 0.0; return; }
        const int j = pix / width;
        const int i = pix % width;
        Vec3 corners[4];
        load_quad(corner_sky, width, j, i, corners);
        const double cflat[4][3] = {
            {corners[0].x, corners[0].y, corners[0].z},
            {corners[1].x, corners[1].y, corners[1].z},
            {corners[2].x, corners[2].y, corners[2].z},
            {corners[3].x, corners[3].y, corners[3].z},
        };
        omega[pix] = spherical_quad_area(cflat);
    });
}

void project_stars_quads(
    const double* star_vectors,
    const double* star_flux,
    int n_stars,
    const double* corner_sky,
    int height,
    int width,
    double* intensity,
    int workers,
    const double* valid_pixels
) {
    if (corner_sky == nullptr || intensity == nullptr) {
        throw std::invalid_argument("star projection buffers must be non-null");
    }
    if (height < 1 || width < 1) {
        throw std::invalid_argument("pixel grid must be positive");
    }
    if (n_stars < 0) {
        throw std::invalid_argument("star count must be non-negative");
    }
    if (n_stars > 0 && (star_vectors == nullptr || star_flux == nullptr)) {
        throw std::invalid_argument("star buffers must be non-null");
    }
    const int n_pixels = height * width;
    std::fill(intensity, intensity + n_pixels, 0.0);

    std::vector<Vec3> quads(static_cast<size_t>(n_pixels) * 4);
    std::vector<double> omega_src(static_cast<size_t>(n_pixels), 0.0);
    std::vector<Vec3> centres;
    std::vector<double> radii;
    std::vector<int> pixel_index;
    centres.reserve(static_cast<size_t>(n_pixels));
    radii.reserve(static_cast<size_t>(n_pixels));
    pixel_index.reserve(static_cast<size_t>(n_pixels));

    double max_radius = 0.0;
    for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
            const int pix = j * width + i;
            if (valid_pixels != nullptr && valid_pixels[pix] == 0.0) { continue; }
            Vec3 corners[4];
            load_quad(corner_sky, width, j, i, corners);
            for (int k = 0; k < 4; ++k) {
                quads[static_cast<size_t>(pix) * 4 + k] = corners[k];
            }
            const double cflat[4][3] = {
                {corners[0].x, corners[0].y, corners[0].z},
                {corners[1].x, corners[1].y, corners[1].z},
                {corners[2].x, corners[2].y, corners[2].z},
                {corners[3].x, corners[3].y, corners[3].z},
            };
            omega_src[static_cast<size_t>(pix)] = spherical_quad_area(cflat);
            if (!(omega_src[static_cast<size_t>(pix)] > 0.0)) {
                continue;
            }
            Vec3 centre{
                0.25 * (corners[0].x + corners[1].x + corners[2].x + corners[3].x),
                0.25 * (corners[0].y + corners[1].y + corners[2].y + corners[3].y),
                0.25 * (corners[0].z + corners[1].z + corners[2].z + corners[3].z),
            };
            const double nrm = norm(centre);
            if (!(nrm > 0.0)) {
                continue;
            }
            centre.x /= nrm;
            centre.y /= nrm;
            centre.z /= nrm;
            double radius = 0.0;
            for (int k = 0; k < 4; ++k) {
                radius = std::max(radius, std::acos(clip(dot(corners[k], centre), -1.0, 1.0)));
            }
            centres.push_back(centre);
            radii.push_back(radius);
            pixel_index.push_back(pix);
            max_radius = std::max(max_radius, radius);
        }
    }

    if (centres.empty() || n_stars == 0) {
        return;
    }

    const KdTree3 tree(centres);
    const double search_chord =
        2.0 * std::sin(0.5 * std::min(max_radius + 1e-6, kPi));

    std::vector<std::vector<int>> hits_by_star(static_cast<size_t>(n_stars));
    parallel_for(n_stars, workers, [&](int star_index) {
        const Vec3 unit = normalized(load3(star_vectors + 3 * star_index));
        std::vector<int> candidates;
        tree.query_ball(unit, search_chord, candidates);
        auto& hits = hits_by_star[static_cast<size_t>(star_index)];
        for (int candidate : candidates) {
            const int pix = pixel_index[static_cast<size_t>(candidate)];
            Vec3 corners[4] = {
                quads[static_cast<size_t>(pix) * 4 + 0],
                quads[static_cast<size_t>(pix) * 4 + 1],
                quads[static_cast<size_t>(pix) * 4 + 2],
                quads[static_cast<size_t>(pix) * 4 + 3],
            };
            if (point_in_quad(unit, corners)) {
                hits.push_back(pix);
            }
        }
        std::sort(hits.begin(), hits.end());
    });

    std::vector<int> winding(static_cast<size_t>(n_pixels), 1);
    for (int pix = 0; pix < n_pixels; ++pix) {
        if (!(omega_src[static_cast<size_t>(pix)] > 0.0)) { continue; }
        Vec3 corners[4] = {
            quads[static_cast<size_t>(pix) * 4 + 0],
            quads[static_cast<size_t>(pix) * 4 + 1],
            quads[static_cast<size_t>(pix) * 4 + 2],
            quads[static_cast<size_t>(pix) * 4 + 3],
        };
        winding[static_cast<size_t>(pix)] = quad_winding(corners);
    }

    for (int star_index = 0; star_index < n_stars; ++star_index) {
        const auto& hits = hits_by_star[static_cast<size_t>(star_index)];
        if (hits.empty()) {
            continue;
        }
        const Vec3 star = normalized(load3(star_vectors + 3 * star_index));
        std::vector<int> interior;
        std::vector<int> boundary;
        interior.reserve(hits.size());
        boundary.reserve(hits.size());
        for (int pix : hits) {
            Vec3 corners[4] = {
                quads[static_cast<size_t>(pix) * 4 + 0],
                quads[static_cast<size_t>(pix) * 4 + 1],
                quads[static_cast<size_t>(pix) * 4 + 2],
                quads[static_cast<size_t>(pix) * 4 + 3],
            };
            if (point_strictly_inside_quad(star, corners)) {
                interior.push_back(pix);
            } else {
                boundary.push_back(pix);
            }
        }
        auto deposit = [&](const std::vector<int>& component) {
            if (component.empty()) {
                return;
            }
            const double share = star_flux[star_index] / static_cast<double>(component.size());
            for (int pix : component) {
                intensity[pix] += share / omega_src[static_cast<size_t>(pix)];
            }
        };
        for (int pix : interior) {
            deposit(std::vector<int>{pix});
        }
        std::vector<char> remaining(static_cast<size_t>(n_pixels), 0);
        for (int pix : boundary) {
            remaining[static_cast<size_t>(pix)] = 1;
        }
        for (int pix : boundary) {
            if (!remaining[static_cast<size_t>(pix)]) {
                continue;
            }
            std::vector<int> stack{pix};
            std::vector<int> component{pix};
            remaining[static_cast<size_t>(pix)] = 0;
            while (!stack.empty()) {
                const int current = stack.back();
                stack.pop_back();
                const int cj = current / width;
                const int ci = current % width;
                for (int dj = -1; dj <= 1; ++dj) {
                    for (int di = -1; di <= 1; ++di) {
                        if (dj == 0 && di == 0) {
                            continue;
                        }
                        const int nj = cj + dj;
                        const int ni = ci + di;
                        if (nj < 0 || ni < 0 || nj >= height || ni >= width) {
                            continue;
                        }
                        const int neighbour = nj * width + ni;
                        if (!remaining[static_cast<size_t>(neighbour)]) {
                            continue;
                        }
                        if (winding[static_cast<size_t>(neighbour)] != winding[static_cast<size_t>(current)]) {
                            continue;
                        }
                        remaining[static_cast<size_t>(neighbour)] = 0;
                        stack.push_back(neighbour);
                        component.push_back(neighbour);
                    }
                }
            }
            deposit(component);
        }
    }
}

}  // namespace simularity
