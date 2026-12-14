#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace hnswlib {

// A reproducible random *orthogonal* rotation, not PCA.  Modified
// Gram-Schmidt with a second orthogonalization pass avoids the loss of
// orthogonality typical of classical Gram-Schmidt at embedding dimensions.
// The matrix is persisted with the quantizer; cross-library RNG bit-for-bit
// reproducibility is not required for loading an existing index.
template <typename T>
void generate_random_rotation(size_t dim, std::vector<T>& matrix) {
    matrix.assign(dim * dim, T(0));
    std::mt19937 rng(42);
    std::normal_distribution<T> gaussian(T(0), T(1));
    std::vector<T> vec(dim);

    for (size_t row = 0; row < dim; ++row) {
        for (T& value : vec) value = gaussian(rng);

        const auto orthogonalize = [&]() {
            for (size_t k = 0; k < row; ++k) {
                T projection = 0;
                for (size_t j = 0; j < dim; ++j)
                    projection += vec[j] * matrix[k * dim + j];
                for (size_t j = 0; j < dim; ++j)
                    vec[j] -= projection * matrix[k * dim + j];
            }
        };

        // Twice-through MGS: retain orthogonality in float32 at high dim.
        orthogonalize();
        orthogonalize();
        const auto norm = [&]() {
            T squared = 0;
            for (T value : vec) squared += value * value;
            return std::sqrt(squared);
        };

        T magnitude = norm();
        if (!(magnitude > T(1e-6))) {
            // Recover from a nearly dependent random row with a basis vector,
            // but orthogonalize that basis vector too.
            std::fill(vec.begin(), vec.end(), T(0));
            vec[row] = T(1);
            orthogonalize();
            orthogonalize();
            magnitude = norm();
            if (!(magnitude > T(1e-6)))
                throw std::runtime_error("Cannot construct orthogonal rotation");
        }

        for (size_t j = 0; j < dim; ++j)
            matrix[row * dim + j] = vec[j] / magnitude;
    }
}

}  // namespace hnswlib
