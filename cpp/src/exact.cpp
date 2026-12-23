#include "simularity/exact.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace simularity {
namespace {

struct BigInt {
    bool neg = false;
    std::vector<uint32_t> d;  // little-endian base 2^32

    BigInt() = default;
    explicit BigInt(uint64_t v) {
        if (v == 0) {
            return;
        }
        d.push_back(static_cast<uint32_t>(v));
        if (v > 0xffffffffu) {
            d.push_back(static_cast<uint32_t>(v >> 32));
        }
    }

    bool is_zero() const { return d.empty(); }

    void trim() {
        while (!d.empty() && d.back() == 0) {
            d.pop_back();
        }
        if (d.empty()) {
            neg = false;
        }
    }
};

int cmp_abs(const BigInt& a, const BigInt& b) {
    if (a.d.size() != b.d.size()) {
        return a.d.size() < b.d.size() ? -1 : 1;
    }
    for (int i = static_cast<int>(a.d.size()) - 1; i >= 0; --i) {
        if (a.d[i] != b.d[i]) {
            return a.d[i] < b.d[i] ? -1 : 1;
        }
    }
    return 0;
}

BigInt add_abs(const BigInt& a, const BigInt& b) {
    BigInt out;
    const size_t n = std::max(a.d.size(), b.d.size());
    out.d.resize(n);
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t av = i < a.d.size() ? a.d[i] : 0;
        const uint64_t bv = i < b.d.size() ? b.d[i] : 0;
        const uint64_t sum = av + bv + carry;
        out.d[i] = static_cast<uint32_t>(sum);
        carry = sum >> 32;
    }
    if (carry) {
        out.d.push_back(static_cast<uint32_t>(carry));
    }
    return out;
}

BigInt sub_abs(const BigInt& a, const BigInt& b) {
    // |a| >= |b|
    BigInt out;
    out.d.resize(a.d.size());
    uint64_t borrow = 0;
    for (size_t i = 0; i < a.d.size(); ++i) {
        const uint64_t av = a.d[i];
        const uint64_t bv = i < b.d.size() ? b.d[i] : 0;
        const uint64_t sub = bv + borrow;
        if (av >= sub) {
            out.d[i] = static_cast<uint32_t>(av - sub);
            borrow = 0;
        } else {
            out.d[i] = static_cast<uint32_t>((av + (1ull << 32)) - sub);
            borrow = 1;
        }
    }
    out.trim();
    return out;
}

BigInt add(BigInt a, BigInt b) {
    if (a.is_zero()) {
        return b;
    }
    if (b.is_zero()) {
        return a;
    }
    if (a.neg == b.neg) {
        BigInt out = add_abs(a, b);
        out.neg = a.neg;
        return out;
    }
    const int cmp = cmp_abs(a, b);
    if (cmp == 0) {
        return BigInt();
    }
    if (cmp > 0) {
        BigInt out = sub_abs(a, b);
        out.neg = a.neg;
        return out;
    }
    BigInt out = sub_abs(b, a);
    out.neg = b.neg;
    return out;
}

BigInt neg(BigInt a) {
    if (!a.is_zero()) {
        a.neg = !a.neg;
    }
    return a;
}

BigInt sub(const BigInt& a, const BigInt& b) { return add(a, neg(b)); }

BigInt mul_u32(const BigInt& a, uint32_t m) {
    if (a.is_zero() || m == 0) {
        return BigInt();
    }
    BigInt out;
    out.neg = a.neg;
    out.d.resize(a.d.size());
    uint64_t carry = 0;
    for (size_t i = 0; i < a.d.size(); ++i) {
        const uint64_t prod = static_cast<uint64_t>(a.d[i]) * m + carry;
        out.d[i] = static_cast<uint32_t>(prod);
        carry = prod >> 32;
    }
    if (carry) {
        out.d.push_back(static_cast<uint32_t>(carry));
    }
    return out;
}

BigInt mul(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) {
        return BigInt();
    }
    BigInt out;
    out.neg = a.neg != b.neg;
    out.d.assign(a.d.size() + b.d.size(), 0);
    for (size_t i = 0; i < a.d.size(); ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < b.d.size(); ++j) {
            const uint64_t cur =
                static_cast<uint64_t>(out.d[i + j]) + static_cast<uint64_t>(a.d[i]) * b.d[j] + carry;
            out.d[i + j] = static_cast<uint32_t>(cur);
            carry = cur >> 32;
        }
        size_t k = i + b.d.size();
        while (carry) {
            const uint64_t cur = static_cast<uint64_t>(out.d[k]) + carry;
            out.d[k] = static_cast<uint32_t>(cur);
            carry = cur >> 32;
            ++k;
            if (k == out.d.size() && carry) {
                out.d.push_back(0);
            }
        }
    }
    out.trim();
    return out;
}

BigInt shl(const BigInt& a, int bits) {
    if (a.is_zero() || bits == 0) {
        return a;
    }
    if (bits < 0) {
        throw std::runtime_error("negative shift");
    }
    const int words = bits / 32;
    const int rest = bits % 32;
    BigInt out;
    out.neg = a.neg;
    out.d.assign(a.d.size() + words + 1, 0);
    for (size_t i = 0; i < a.d.size(); ++i) {
        const uint64_t v = static_cast<uint64_t>(a.d[i]) << rest;
        out.d[i + words] |= static_cast<uint32_t>(v);
        out.d[i + words + 1] |= static_cast<uint32_t>(v >> 32);
    }
    out.trim();
    return out;
}

int bit_length(const BigInt& a) {
    if (a.is_zero()) {
        return 0;
    }
    uint32_t hi = a.d.back();
    int bits = static_cast<int>((a.d.size() - 1) * 32);
    while (hi) {
        ++bits;
        hi >>= 1;
    }
    return bits;
}

bool bit_at(const BigInt& a, int index) {
    if (index < 0) {
        return false;
    }
    const size_t word = static_cast<size_t>(index / 32);
    if (word >= a.d.size()) {
        return false;
    }
    return ((a.d[word] >> (index % 32)) & 1u) != 0;
}

BigInt shr(const BigInt& a, int bits) {
    if (a.is_zero() || bits == 0) {
        return a;
    }
    const int words = bits / 32;
    const int rest = bits % 32;
    if (words >= static_cast<int>(a.d.size())) {
        return BigInt();
    }
    BigInt out;
    out.neg = a.neg;
    out.d.resize(a.d.size() - words);
    for (size_t i = 0; i < out.d.size(); ++i) {
        uint64_t v = a.d[i + words];
        if (rest) {
            const uint64_t hi = (i + words + 1 < a.d.size()) ? a.d[i + words + 1] : 0;
            v = (v >> rest) | (hi << (32 - rest));
        }
        out.d[i] = static_cast<uint32_t>(v);
    }
    out.trim();
    return out;
}

BigInt abs_of(BigInt a) {
    a.neg = false;
    return a;
}

uint32_t divmod_u32(BigInt& a, uint32_t divisor) {
    uint64_t rem = 0;
    for (int i = static_cast<int>(a.d.size()) - 1; i >= 0; --i) {
        const uint64_t cur = (rem << 32) | a.d[i];
        a.d[i] = static_cast<uint32_t>(cur / divisor);
        rem = cur % divisor;
    }
    a.trim();
    return static_cast<uint32_t>(rem);
}

BigInt gcd(BigInt a, BigInt b) {
    a = abs_of(a);
    b = abs_of(b);
    while (!b.is_zero()) {
        // binary-ish Euclidean via repeated subtraction of shifted values is slow;
        // use a simple long division remainder.
        // remainder = a - b * floor(a/b). Implement via bit shifts.
        if (cmp_abs(a, b) < 0) {
            std::swap(a, b);
            continue;
        }
        BigInt bb = b;
        int shift = bit_length(a) - bit_length(b);
        bb = shl(bb, shift);
        if (cmp_abs(bb, a) > 0) {
            bb = shr(bb, 1);
            --shift;
        }
        while (shift >= 0) {
            if (cmp_abs(a, bb) >= 0) {
                a = sub_abs(a, bb);
            }
            if (shift == 0) {
                break;
            }
            bb = shr(bb, 1);
            --shift;
        }
        std::swap(a, b);
    }
    return a;
}

struct Dyadic {
    BigInt mant;  // signed integer
    int exp = 0;  // value = mant * 2^exp
};

Dyadic from_double(double x) {
    if (!std::isfinite(x)) {
        throw std::invalid_argument("mass, spin and charge must be finite");
    }
    Dyadic out;
    if (x == 0.0) {
        return out;
    }
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const bool negative = (bits >> 63) != 0;
    const int raw_exp = static_cast<int>((bits >> 52) & 0x7ff);
    uint64_t frac = bits & ((1ull << 52) - 1);
    uint64_t mant = 0;
    int exp = 0;
    if (raw_exp == 0) {
        mant = frac;
        exp = 1 - 1023 - 52;
    } else {
        mant = frac | (1ull << 52);
        exp = raw_exp - 1023 - 52;
    }
    out.mant = BigInt(mant);
    out.mant.neg = negative;
    out.exp = exp;
    return out;
}

Dyadic square(const Dyadic& x) {
    Dyadic out;
    out.mant = mul(x.mant, x.mant);
    out.exp = 2 * x.exp;
    return out;
}

void align(Dyadic& a, Dyadic& b) {
    if (a.exp == b.exp) {
        return;
    }
    if (a.exp > b.exp) {
        a.mant = shl(a.mant, a.exp - b.exp);
        a.exp = b.exp;
    } else {
        b.mant = shl(b.mant, b.exp - a.exp);
        b.exp = a.exp;
    }
}

Dyadic add_dyadic(Dyadic a, Dyadic b) {
    align(a, b);
    Dyadic out;
    out.mant = add(a.mant, b.mant);
    out.exp = a.exp;
    return out;
}

Dyadic sub_dyadic(Dyadic a, Dyadic b) {
    b.mant = neg(b.mant);
    return add_dyadic(a, b);
}

uint64_t bigint_to_u64(const BigInt& a) {
    if (bit_length(a) > 64) {
        throw std::runtime_error("dyadic conversion overflow");
    }
    uint64_t value = 0;
    if (!a.d.empty()) {
        value = a.d[0];
    }
    if (a.d.size() > 1) {
        value |= static_cast<uint64_t>(a.d[1]) << 32;
    }
    return value;
}

uint64_t round_shift_to_u64(const BigInt& mag, int shift) {
    // Round mag * 2^{-shift} to nearest even. A non-positive shift is exact.
    if (shift <= 0) {
        return bigint_to_u64(shl(mag, -shift));
    }
    const bool round_bit = bit_at(mag, shift - 1);
    bool sticky = false;
    for (int i = 0; i < shift - 1; ++i) {
        if (bit_at(mag, i)) {
            sticky = true;
            break;
        }
    }
    uint64_t mantissa = bigint_to_u64(shr(mag, shift));
    if (round_bit && (sticky || (mantissa & 1ull))) {
        ++mantissa;
    }
    return mantissa;
}

double dyadic_to_double(const Dyadic& x) {
    if (x.mant.is_zero()) {
        return 0.0;
    }
    const bool negative = x.mant.neg;
    const BigInt mag = abs_of(x.mant);
    const int bits = bit_length(mag);
    int exp = x.exp + bits - 1;  // unbiased exponent of the leading bit
    if (exp > 1023) {
        return negative ? -INFINITY : INFINITY;
    }

    uint64_t bits_out = 0;
    if (exp >= -1022) {
        // Normal: one round-to-nearest-even step onto a 53-bit significand.
        uint64_t mantissa = round_shift_to_u64(mag, bits - 53);
        if (mantissa == (1ull << 53)) {
            mantissa >>= 1;
            ++exp;
        }
        if (exp > 1023) {
            return negative ? -INFINITY : INFINITY;
        }
        const uint64_t frac = mantissa & ((1ull << 52) - 1);
        const uint64_t raw_exp = static_cast<uint64_t>(exp + 1023);
        bits_out = (raw_exp << 52) | frac;
    } else {
        // Subnormal: round once onto the 2^-1074 grid. A prior 53-bit round
        // would double-round values just above the halfway point 2^-1075.
        // Values strictly greater than 2^-1075 become ±denorm_min; exact
        // 2^-1075 ties to even ±0; smaller magnitudes flush to ±0.
        const int shift = -(x.exp + 1074);
        uint64_t sub = round_shift_to_u64(mag, shift);
        if (sub >= (1ull << 52)) {
            bits_out = 1ull << 52;  // smallest normal, 2^-1022
        } else {
            bits_out = sub;
        }
    }
    if (negative) {
        bits_out |= (1ull << 63);
    }
    double out = 0.0;
    std::memcpy(&out, &bits_out, sizeof(out));
    return out;
}

int cmp_dyadic_abs_to_double(const Dyadic& value, double bound) {
    Dyadic b = from_double(std::fabs(bound));
    Dyadic v = value;
    v.mant = abs_of(v.mant);
    align(v, b);
    return cmp_abs(v.mant, b.mant);
}

struct Rational {
    BigInt num;
    BigInt den;  // always positive
};

Rational normalize(Rational r) {
    if (r.num.is_zero()) {
        r.den = BigInt(1);
        r.num.neg = false;
        return r;
    }
    if (r.den.neg) {
        r.den.neg = false;
        r.num = neg(r.num);
    }
    BigInt g = gcd(r.num, r.den);
    // Divide by gcd using repeated... implement division by gcd via binary search? 
    // For decimal inputs the gcd is small-ish. Use a simple division.
    auto div_exact = [](BigInt n, const BigInt& d) {
        n = abs_of(n);
        BigInt q;
        BigInt rem;
        for (int i = bit_length(n) - 1; i >= 0; --i) {
            rem = shl(rem, 1);
            if (bit_at(n, i)) {
                if (rem.d.empty()) {
                    rem.d.push_back(1);
                } else {
                    rem.d[0] |= 1u;
                }
            }
            if (cmp_abs(rem, d) >= 0) {
                rem = sub_abs(rem, d);
                const int word = i / 32;
                if (static_cast<int>(q.d.size()) <= word) {
                    q.d.resize(word + 1, 0);
                }
                q.d[word] |= (1u << (i % 32));
            }
        }
        q.trim();
        return q;
    };
    const bool nneg = r.num.neg;
    r.num = div_exact(r.num, g);
    r.num.neg = nneg && !r.num.is_zero();
    r.den = div_exact(r.den, g);
    return r;
}

Rational parse_decimal(const std::string& text) {
    // Parse Python-like shortest float strings: optional sign, digits, optional
    // fraction, optional exponent.
    size_t i = 0;
    bool neg = false;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
        neg = text[i] == '-';
        ++i;
    }
    BigInt digits;
    int frac_digits = 0;
    bool seen_digit = false;
    bool seen_dot = false;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '.') {
            seen_dot = true;
            continue;
        }
        if (c == 'e' || c == 'E') {
            break;
        }
        if (c < '0' || c > '9') {
            throw std::invalid_argument("invalid decimal float");
        }
        seen_digit = true;
        digits = add(mul_u32(digits, 10), BigInt(static_cast<uint64_t>(c - '0')));
        if (seen_dot) {
            ++frac_digits;
        }
    }
    if (!seen_digit) {
        throw std::invalid_argument("invalid decimal float");
    }
    int exp10 = 0;
    if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        ++i;
        bool eneg = false;
        if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
            eneg = text[i] == '-';
            ++i;
        }
        if (i >= text.size()) {
            throw std::invalid_argument("invalid decimal float");
        }
        for (; i < text.size(); ++i) {
            if (text[i] < '0' || text[i] > '9') {
                throw std::invalid_argument("invalid decimal float");
            }
            exp10 = exp10 * 10 + (text[i] - '0');
        }
        if (eneg) {
            exp10 = -exp10;
        }
    }
    exp10 -= frac_digits;
    Rational r;
    r.num = digits;
    r.num.neg = neg && !digits.is_zero();
    r.den = BigInt(1);
    if (exp10 > 0) {
        for (int k = 0; k < exp10; ++k) {
            r.num = mul_u32(r.num, 10);
        }
    } else if (exp10 < 0) {
        for (int k = 0; k < -exp10; ++k) {
            r.den = mul_u32(r.den, 10);
        }
    }
    return normalize(r);
}

std::string shortest_float(double x) {
    // Match Python Decimal(str(float)): shortest scientific round-trip.
    // libc++ floating std::to_chars is unavailable before macOS 13.3, and
    // cibuildwheel's default deployment target is older than that. Classic
    // locale iostreams keep this portable and thread-safe.
    for (int digits = 1; digits <= 17; ++digits) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::scientific << std::setprecision(digits - 1) << x;
        const std::string text = out.str();
        std::istringstream in(text);
        in.imbue(std::locale::classic());
        double parsed = 0.0;
        in >> parsed;
        if (in && parsed == x && std::signbit(parsed) == std::signbit(x)) {
            return text;
        }
    }
    throw std::runtime_error("failed to format float");
}

Rational mul_rat(const Rational& a, const Rational& b) {
    Rational r;
    r.num = mul(a.num, b.num);
    r.den = mul(a.den, b.den);
    return normalize(r);
}

Rational sub_rat(const Rational& a, const Rational& b) {
    Rational r;
    r.num = sub(mul(a.num, b.den), mul(b.num, a.den));
    r.den = mul(a.den, b.den);
    return normalize(r);
}

bool decimal_extremal(double M, double a, double charge) {
    const Rational md = parse_decimal(shortest_float(M));
    const Rational sd = parse_decimal(shortest_float(a));
    const Rational qd = parse_decimal(shortest_float(charge));
    const Rational disc = sub_rat(sub_rat(mul_rat(md, md), mul_rat(sd, sd)), mul_rat(qd, qd));
    return disc.num.is_zero();
}

double ulp_positive(double x) {
    x = std::fabs(x);
    if (x == 0.0) {
        return std::numeric_limits<double>::denorm_min();
    }
    return std::nextafter(x, INFINITY) - x;
}

}  // namespace

double horizon_discriminant(double M, double a, double charge) {
    if (!std::isfinite(M) || !std::isfinite(a) || !std::isfinite(charge)) {
        throw std::invalid_argument("mass, spin and charge must be finite");
    }
    const Dyadic m = from_double(M);
    const Dyadic s = from_double(a);
    const Dyadic q = from_double(charge);
    const Dyadic mm = square(m);
    Dyadic disc = sub_dyadic(sub_dyadic(mm, square(s)), square(q));
    if (!disc.mant.is_zero()) {
        const double mm_float = dyadic_to_double(mm);
        const double bound = 8.0 * ulp_positive(mm_float);
        if (cmp_dyadic_abs_to_double(disc, bound) <= 0 && decimal_extremal(M, a, charge)) {
            return 0.0;
        }
    }
    return dyadic_to_double(disc);
}

}  // namespace simularity
