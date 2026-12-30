#pragma once
// Independent scalar QU8/error-bound audit; never part of the library.
#include "hnswlib/hare/hare_lut4_u8.h"
#include <random>

namespace hare_probe {

inline size_t self_test_coarse_u8() {
    // Includes partial groups, all 256 byte patterns, 1024D, large
    // dimensions, unequal group ranges and all-zero queries.
    std::mt19937 rng(20261227);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto put = [](uint8_t* p, float v) { std::memcpy(p, &v, sizeof(v)); };
    size_t checked = 0;
    for (size_t dim : {size_t(2), size_t(3), size_t(4), size_t(5),
                       size_t(8), size_t(16), size_t(1024), size_t(65535)}) {
        const size_t sign_bytes = (dim + 7) / 8;
        std::vector<uint8_t> q(8 + dim * sizeof(float));
        std::vector<uint8_t> data(16 + sign_bytes);
        std::vector<float> coords(dim);
        for (unsigned profile = 0; profile < 3; ++profile) {
            double norm = 0.0;
            for (size_t d = 0; d < dim; ++d) {
                const float v = profile == 0 ? 0.0f : profile == 1
                    ? dist(rng) : (d % 9 == 0 ? 1.0f : -0.003f);
                coords[d] = v;
                put(q.data() + 8 + d * sizeof(float), v);
                norm += double(v) * v;
            }
            const float norm_f = static_cast<float>(norm), alpha = 0.025f;
            put(q.data() + 4, norm_f);
            put(data.data() + 8 + sign_bytes, 1.0f);
            put(data.data() + 12 + sign_bytes, alpha);
            const CoarseLut4U8 integer(q.data(), dim);
            if (integer.table_bytes() != ((dim + 3) / 4) * 16)
                throw std::runtime_error("LUT4-U8 table size self-test failed");
            const unsigned cases = dim > 1024 ? 8u : 256u;
            for (unsigned p = 0; p < cases; ++p) {
                for (size_t b = 0; b < sign_bytes; ++b)
                    data[8 + b] = static_cast<uint8_t>(b == 0 ? p : rng() & 255u);
                double dot = 0.0;
                for (size_t d = 0; d < dim; ++d)
                    dot += (data[8 + d / 8] & (1u << (d % 8))) ? coords[d] : -coords[d];
                const double ref = static_cast<float>(1.0 + norm_f - 2.0 * (alpha * dot));
                const double value = integer.distance(data.data());
                const double tolerance = 1e-6 * (1.0 + std::abs(ref));
                if (!std::isfinite(value) ||
                    std::abs(value - ref) > integer.distance_error_bound(data.data()) + tolerance ||
                    (profile == 0 && value != ref))
                    throw std::runtime_error("LUT4-U8 reconstruction/error bound self-test failed");
                ++checked;
            }
        }
    }
    return checked;
}

} // namespace hare_probe
