#include "simularity/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace simularity {

Mat4 invert4(const Mat4& a) {
    double m[4][8]{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            m[i][j] = a[i][j];
        }
        m[i][4 + i] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        double best = std::fabs(m[col][col]);
        for (int row = col + 1; row < 4; ++row) {
            const double candidate = std::fabs(m[row][col]);
            if (candidate > best) {
                best = candidate;
                pivot = row;
            }
        }
        if (best == 0.0) {
            throw std::invalid_argument("matrix is singular");
        }
        if (pivot != col) {
            for (int j = 0; j < 8; ++j) {
                std::swap(m[col][j], m[pivot][j]);
            }
        }
        const double diag = m[col][col];
        for (int j = 0; j < 8; ++j) {
            m[col][j] /= diag;
        }
        for (int row = 0; row < 4; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = m[row][col];
            for (int j = 0; j < 8; ++j) {
                m[row][j] -= factor * m[col][j];
            }
        }
    }
    Mat4 inv{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            inv[i][j] = m[i][4 + j];
        }
    }
    return inv;
}

Vec4 solve4(const Mat4& a, const Vec4& b) {
    return matvec(invert4(a), b);
}

}  // namespace simularity
