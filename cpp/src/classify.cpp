#include "simularity/classify.hpp"

#include "simularity/exact.hpp"
#include "simularity/geometry.hpp"
#include "simularity/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace simularity {
namespace {

constexpr double kCriticalRel = 16.0 * std::numeric_limits<double>::epsilon();

struct Dyadic {
    bool neg = false;
    std::vector<uint32_t> mag;  // little-endian integer significand
    int exp = 0;                // value = (-1)^neg * mag * 2^exp
};

void trim(Dyadic& x) {
    while (!x.mag.empty() && x.mag.back() == 0) {
        x.mag.pop_back();
    }
    if (x.mag.empty()) {
        x.neg = false;
        x.exp = 0;
    }
}

Dyadic from_double(double value) {
    Dyadic out;
    if (value == 0.0 || !std::isfinite(value)) {
        return out;
    }
    out.neg = std::signbit(value);
    int exp = 0;
    const double frac = std::frexp(std::fabs(value), &exp);
    const uint64_t mantissa = static_cast<uint64_t>(std::ldexp(frac, 53));
    out.exp = exp - 53;
    out.mag.push_back(static_cast<uint32_t>(mantissa));
    out.mag.push_back(static_cast<uint32_t>(mantissa >> 32));
    trim(out);
    return out;
}

void shift_left(Dyadic& x, int bits) {
    if (bits <= 0 || x.mag.empty()) {
        return;
    }
    const int words = bits / 32;
    const int rest = bits % 32;
    if (words) {
        x.mag.insert(x.mag.begin(), static_cast<size_t>(words), 0);
    }
    if (rest) {
        uint32_t carry = 0;
        for (uint32_t& limb : x.mag) {
            const uint64_t v = (static_cast<uint64_t>(limb) << rest) | carry;
            limb = static_cast<uint32_t>(v);
            carry = static_cast<uint32_t>(v >> 32);
        }
        if (carry) {
            x.mag.push_back(carry);
        }
    }
}

int cmp_abs(const Dyadic& a, const Dyadic& b) {
    Dyadic aa = a;
    Dyadic bb = b;
    const int emin = std::min(aa.exp, bb.exp);
    shift_left(aa, aa.exp - emin);
    shift_left(bb, bb.exp - emin);
    if (aa.mag.size() != bb.mag.size()) {
        return aa.mag.size() < bb.mag.size() ? -1 : 1;
    }
    for (int i = static_cast<int>(aa.mag.size()) - 1; i >= 0; --i) {
        if (aa.mag[i] != bb.mag[i]) {
            return aa.mag[i] < bb.mag[i] ? -1 : 1;
        }
    }
    return 0;
}

Dyadic add_abs(const Dyadic& a, const Dyadic& b) {
    Dyadic aa = a;
    Dyadic bb = b;
    const int emin = std::min(aa.exp, bb.exp);
    shift_left(aa, aa.exp - emin);
    shift_left(bb, bb.exp - emin);
    Dyadic out;
    out.exp = emin;
    const size_t n = std::max(aa.mag.size(), bb.mag.size());
    out.mag.resize(n);
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t av = i < aa.mag.size() ? aa.mag[i] : 0;
        const uint64_t bv = i < bb.mag.size() ? bb.mag[i] : 0;
        const uint64_t sum = av + bv + carry;
        out.mag[i] = static_cast<uint32_t>(sum);
        carry = sum >> 32;
    }
    if (carry) {
        out.mag.push_back(static_cast<uint32_t>(carry));
    }
    trim(out);
    return out;
}

Dyadic sub_abs(const Dyadic& a, const Dyadic& b) {
    Dyadic aa = a;
    Dyadic bb = b;
    const int emin = std::min(aa.exp, bb.exp);
    shift_left(aa, aa.exp - emin);
    shift_left(bb, bb.exp - emin);
    Dyadic out;
    out.exp = emin;
    out.mag.resize(aa.mag.size());
    uint64_t borrow = 0;
    for (size_t i = 0; i < aa.mag.size(); ++i) {
        const uint64_t av = aa.mag[i];
        const uint64_t bv = (i < bb.mag.size() ? bb.mag[i] : 0) + borrow;
        if (av >= bv) {
            out.mag[i] = static_cast<uint32_t>(av - bv);
            borrow = 0;
        } else {
            out.mag[i] = static_cast<uint32_t>((av + (1ull << 32)) - bv);
            borrow = 1;
        }
    }
    trim(out);
    return out;
}

Dyadic mul(const Dyadic& a, const Dyadic& b) {
    Dyadic out;
    if (a.mag.empty() || b.mag.empty()) {
        return out;
    }
    out.neg = a.neg != b.neg;
    out.exp = a.exp + b.exp;
    out.mag.assign(a.mag.size() + b.mag.size(), 0);
    for (size_t i = 0; i < a.mag.size(); ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < b.mag.size(); ++j) {
            const uint64_t cur =
                static_cast<uint64_t>(out.mag[i + j]) + static_cast<uint64_t>(a.mag[i]) * b.mag[j] + carry;
            out.mag[i + j] = static_cast<uint32_t>(cur);
            carry = cur >> 32;
        }
        size_t k = i + b.mag.size();
        while (carry) {
            const uint64_t cur = static_cast<uint64_t>(out.mag[k]) + carry;
            out.mag[k] = static_cast<uint32_t>(cur);
            carry = cur >> 32;
            ++k;
            if (k == out.mag.size() && carry) {
                out.mag.push_back(0);
            }
        }
    }
    trim(out);
    return out;
}

Dyadic add(const Dyadic& a, const Dyadic& b) {
    if (a.mag.empty()) {
        return b;
    }
    if (b.mag.empty()) {
        return a;
    }
    if (a.neg == b.neg) {
        Dyadic out = add_abs(a, b);
        out.neg = a.neg;
        return out;
    }
    const int cmp = cmp_abs(a, b);
    if (cmp == 0) {
        return Dyadic{};
    }
    if (cmp > 0) {
        Dyadic out = sub_abs(a, b);
        out.neg = a.neg;
        return out;
    }
    Dyadic out = sub_abs(b, a);
    out.neg = b.neg;
    return out;
}

double to_double(const Dyadic& x) {
    if (x.mag.empty()) {
        return 0.0;
    }
    long double acc = 0.0;
    for (int i = static_cast<int>(x.mag.size()) - 1; i >= 0; --i) {
        acc = acc * 4294967296.0L + static_cast<long double>(x.mag[static_cast<size_t>(i)]);
    }
    acc = std::ldexp(acc, x.exp);
    const double value = static_cast<double>(acc);
    return x.neg ? -value : value;
}

double exact_radial_offset(double M, double a, double E, double L) {
    const Dyadic energy = from_double(E);
    const Dyadic mass = from_double(M);
    const Dyadic spin = from_double(a);
    const Dyadic angular = from_double(L);
    const Dyadic first = mul(energy, add(mul(mass, mass), mul(spin, spin)));
    Dyadic spin_l = mul(spin, angular);
    spin_l.neg = !spin_l.neg && !spin_l.mag.empty();
    if (spin_l.mag.empty()) {
        spin_l.neg = false;
    }
    return to_double(add(first, spin_l));
}

double outer_horizon_of(double M, double a, double charge) {
    if (M <= 0.0) {
        throw std::invalid_argument("a black hole requires positive mass");
    }
    const double disc = horizon_discriminant(M, a, charge);
    if (disc < 0.0) {
        throw std::invalid_argument("spin and charge exceed the extremal bound a² + charge² <= M²");
    }
    return M + std::sqrt(disc);
}

std::pair<std::optional<double>, std::vector<double>> extremal_roots(
    double M, double a, double E, double L, double Q
) {
    const double xi = L / E;
    const double eta = Q / (E * E);
    const double kappa = eta + (xi - a) * (xi - a);
    if (std::fabs(a * xi - (M * M + a * a)) <= kCriticalRel * std::max(1.0, std::fabs(M * M + a * a))) {
        // Python uses math.isclose(a*xi, M*M + a*a, rel_tol=CRITICAL_REL)
        const double target = M * M + a * a;
        const bool close =
            std::fabs(a * xi - target) <= kCriticalRel * std::max(std::fabs(a * xi), std::fabs(target));
        if (close) {
            if (kappa <= 4.0 * M * M * (1.0 + kCriticalRel)) {
                return {M, {}};
            }
            return {std::nullopt, {std::sqrt(kappa) - M}};
        }
    }
    const double k = std::sqrt(std::max(0.0, kappa));
    const double c = M * M + a * a - a * xi;
    std::vector<double> roots;
    for (double b : {2.0 * M - k, 2.0 * M + k}) {
        const double disc = b * b - 4.0 * c;
        const double scale = std::fabs(b) * (2.0 * M + k) + 4.0 * M * (2.0 * M + std::fabs(xi));
        if (b < 0.0 && c > 0.0 && std::fabs(disc) <= kCriticalRel * scale) {
            return {M - b / 2.0, {}};
        }
        if (disc > 0.0) {
            const double q = -0.5 * (b + std::copysign(std::sqrt(disc), b));
            if (q != 0.0) {
                if (q > 0.0) {
                    roots.push_back(M + q);
                }
                const double other = c / q;
                if (other > 0.0) {
                    roots.push_back(M + other);
                }
            }
        }
    }
    std::sort(roots.begin(), roots.end());
    return {std::nullopt, roots};
}

std::pair<std::optional<double>, std::vector<double>> black_hole_roots(
    double M, double a, double E, double L, double Q, double charge
) {
    const double disc = horizon_discriminant(M, a, charge);
    if (disc == 0.0) {
        return extremal_roots(M, a, E, L, Q);
    }
    const double h = std::sqrt(disc);
    const double xi = L / E;
    const double k = std::sqrt(std::max(0.0, Q / (E * E) + (xi - a) * (xi - a)));
    const double c = radial_offset(M, a, E, L) / E;

    auto sqrt_delta = [&](double y) { return std::sqrt((y - h) * (y + h)); };
    auto factor = [&](double y, int sign) {
        return y * (y + 2.0 * M) + c + static_cast<double>(sign) * k * sqrt_delta(y);
    };
    auto slope = [&](double y) { return 2.0 * (M + y) * (sqrt_delta(y) / y) - k; };

    if (k == 0.0) {
        return {std::nullopt, {}};
    }
    const double xtol = std::nextafter(h, std::numeric_limits<double>::infinity()) - h;
    if (h + k == h) {
        return {std::nullopt, {}};
    }
    const double minimum = brentq(slope, h, h + k, xtol, 4.0 * kEps);
    const double value = factor(minimum, -1);
    const double scale =
        (M + minimum) * (M + minimum) + a * a + std::fabs(a * xi) + k * sqrt_delta(minimum);
    if (std::fabs(value) <= kCriticalRel * scale) {
        return {M + minimum, {}};
    }
    if (value > 0.0) {
        return {std::nullopt, {}};
    }
    const double hi = minimum + k + std::sqrt(std::fabs(c));
    const double outer = brentq([&](double y) { return factor(y, -1); }, minimum, hi, xtol, 4.0 * kEps);
    std::vector<double> roots{M + outer};
    const double at_horizon = factor(h, -1);
    if (at_horizon != 0.0) {
        const int sign = at_horizon > 0.0 ? -1 : 1;
        const double end = sign < 0 ? minimum : outer;
        const double inner =
            brentq([&](double y) { return factor(y, sign); }, h, end, xtol, 4.0 * kEps);
        if (M + inner > M + h) {
            roots.insert(roots.begin(), M + inner);
        }
    }
    return {std::nullopt, roots};
}

std::vector<double> real_roots_from_black_hole(
    double M, double a, double E, double L, double Q, double charge
) {
    return black_hole_roots(M, a, E, L, Q, charge).second;
}

}  // namespace

double radial_offset(double M, double a, double E, double L) {
    const double first = E * (M * M + a * a);
    const double offset = first - a * L;
    if (std::fabs(offset) < 1e-5 * std::fabs(first)) {
        return exact_radial_offset(M, a, E, L);
    }
    return offset;
}

double radial_value(double M, double a, double E, double L, double Q, double r, double charge) {
    const double P = E * (r - M) * (r + M) + radial_offset(M, a, E, L);
    const double K = Q + (L - a * E) * (L - a * E);
    const double delta = delta_at(M, a, r, charge);
    return P * P - delta * K;
}

std::vector<double> exterior_roots(
    double M, double a, double E, double L, double Q, std::optional<double> r_plus, double charge
) {
    std::vector<double> roots;
    if (r_plus.has_value() && E > 0.0) {
        roots = real_roots_from_black_hole(M, a, E, L, Q, charge);
        std::vector<double> kept;
        for (double r : roots) {
            if (r > *r_plus) {
                kept.push_back(r);
            }
        }
        return kept;
    }
    // E == 0 or no horizon: fall back to the black-hole factoring when possible.
    if (E > 0.0 && M > 0.0) {
        roots = real_roots_from_black_hole(M, a, E, L, Q, charge);
    }
    std::vector<double> kept;
    for (double r : roots) {
        if (!r_plus.has_value()) {
            if (r > 0.0) {
                kept.push_back(r);
            }
        } else if (r > (*r_plus) * (1.0 + 1e-12) + 1e-12) {
            kept.push_back(r);
        }
    }
    std::sort(kept.begin(), kept.end());
    std::vector<double> dedup;
    for (double r : kept) {
        if (dedup.empty() || std::fabs(r - dedup.back()) > 1e-8 * std::max(1.0, std::fabs(r))) {
            dedup.push_back(r);
        }
    }
    return dedup;
}

bool root_indistinguishable(
    double M, double a, double E, double L, double Q, double root, double r_o, double charge
);

Classification classify_radial(
    double M, double a, double r_o, double p_r, double E, double L, double Q, double charge
) {
    if (M == 0.0 && a == 0.0 && charge == 0.0) {
        return Classification{RayClass::Escaped, std::nullopt};
    }
    outer_horizon_of(M, a, charge);
    if (E <= 0.0) {
        return Classification{RayClass::Captured, std::nullopt};
    }
    const auto [shell, roots] = black_hole_roots(M, a, E, L, Q, charge);
    if (shell.has_value()) {
        if ((r_o - *shell) * p_r > 0.0
            || (std::fabs(r_o - *shell) <= 1e-13 * std::max(1.0, std::fabs(*shell))
                && std::fabs(p_r) <= 1e-13 * E)) {
            return Classification{RayClass::Critical, shell};
        }
        return Classification{p_r < 0.0 ? RayClass::Escaped : RayClass::Captured, std::nullopt};
    }
    const bool tracing_inward = p_r > 0.0;
    const bool at_turning = p_r == 0.0 || std::fabs(p_r) <= 1e-14 * std::max(1.0, std::fabs(E));
    std::vector<double> near;
    std::vector<double> outer;
    std::vector<double> inner;
    for (double r : roots) {
        if (root_indistinguishable(M, a, E, L, Q, r, r_o, charge)) {
            near.push_back(r);
        } else if (r > r_o) {
            outer.push_back(r);
        } else if (r < r_o) {
            inner.push_back(r);
        }
    }
    if (at_turning || !near.empty()) {
        if (!outer.empty()) {
            return Classification{RayClass::Captured, *std::min_element(outer.begin(), outer.end())};
        }
        return Classification{RayClass::Escaped, r_o};
    }
    if (!tracing_inward) {
        if (outer.empty()) {
            return Classification{RayClass::Escaped, std::nullopt};
        }
        return Classification{RayClass::Captured, *std::min_element(outer.begin(), outer.end())};
    }
    if (inner.empty() || !outer.empty()) {
        return Classification{RayClass::Captured, std::nullopt};
    }
    return Classification{RayClass::Escaped, *std::max_element(inner.begin(), inner.end())};
}

bool root_indistinguishable(
    double M, double a, double E, double L, double Q, double root, double r_o, double charge
) {
    const double scale = std::max({1.0, std::fabs(r_o), std::fabs(root)});
    const double ulp = std::nextafter(scale, std::numeric_limits<double>::infinity()) - scale;
    const double gap = std::fabs(root - r_o);
    if (gap <= 64.0 * ulp) {
        return true;
    }
    const double residual = std::fabs(radial_value(M, a, E, L, Q, r_o, charge));
    const double slope = std::fabs(
        radial_value(M, a, E, L, Q, r_o + 64.0 * ulp, charge)
        - radial_value(M, a, E, L, Q, r_o - 64.0 * ulp, charge)
    );
    return slope > 0.0 && residual / slope <= 64.0 * ulp && gap <= 1.0e3 * ulp;
}

}  // namespace simularity
