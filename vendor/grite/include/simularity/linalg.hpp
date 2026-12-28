#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

namespace simularity {

using Vec3 = std::array<double, 3>;
using Vec4 = std::array<double, 4>;
using Mat4 = std::array<std::array<double, 4>, 4>;
using Tensor3 = std::array<Mat4, 4>;

inline constexpr Mat4 ETA{{
    {{-1.0, 0.0, 0.0, 0.0}},
    {{0.0, 1.0, 0.0, 0.0}},
    {{0.0, 0.0, 1.0, 0.0}},
    {{0.0, 0.0, 0.0, 1.0}},
}};

inline double dot4(const Vec4& a, const Vec4& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

inline Vec4 matvec(const Mat4& a, const Vec4& x) {
    Vec4 y{};
    for (int i = 0; i < 4; ++i) {
        y[i] = a[i][0] * x[0] + a[i][1] * x[1] + a[i][2] * x[2] + a[i][3] * x[3];
    }
    return y;
}

inline Mat4 matmul(const Mat4& a, const Mat4& b) {
    Mat4 c{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    return c;
}

inline Mat4 transpose(const Mat4& a) {
    Mat4 t{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            t[i][j] = a[j][i];
        }
    }
    return t;
}

inline Mat4 outer(const Vec4& u, const Vec4& v) {
    Mat4 m{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            m[i][j] = u[i] * v[j];
        }
    }
    return m;
}

inline Mat4 identity4() {
    Mat4 i{};
    i[0][0] = i[1][1] = i[2][2] = i[3][3] = 1.0;
    return i;
}

inline void require_finite(std::initializer_list<double> values) {
    for (double v : values) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("geometry parameters and coordinates must be finite");
        }
    }
}

Mat4 invert4(const Mat4& a);
Vec4 solve4(const Mat4& a, const Vec4& b);

}  // namespace simularity
