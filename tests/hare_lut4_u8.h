#pragma once
// Probe-only quantized LUT4. No persisted configuration or codec changes.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace hare_probe {

class CoarseLut4U8 {
    size_t groups_, sign_bytes_;
    double query_norm_, offset_ = 0.0, step_ = 0.0, dot_error_bound_ = 0.0;
    std::vector<uint8_t> table_;
    static float read(const uint8_t* p) {
        float v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
    static size_t checked_groups(size_t dim) {
        if (dim < 2 || dim > 65535)
            throw std::invalid_argument("LUT4-U8 dimension must be in [2,65535]");
        return (dim + 3) / 4;
    }
public:
    CoarseLut4U8(const uint8_t* q, size_t dim)
        : groups_(checked_groups(dim)), sign_bytes_((dim + 7) / 8),
          query_norm_(read(q + 4)), table_(groups_ * 16) {
        // Use the SAME scale for every group; per-group independent scales
        // would make integer contributions incomparable.
        double max_range = 0.0;
        for (size_t g = 0; g < groups_; ++g) {
            double abs_sum = 0.0;
            for (size_t j = 0; j < 4 && g * 4 + j < dim; ++j) {
                const double x = read(q + 8 + (g * 4 + j) * sizeof(float));
                if (!std::isfinite(x)) throw std::invalid_argument("nonfinite LUT4-U8 query");
                abs_sum += std::abs(x);
            }
            max_range = std::max(max_range, 2.0 * abs_sum);
        }
        step_ = max_range / 255.0;
        for (size_t g = 0; g < groups_; ++g) {
            double values[4] = {}, min_value = 0.0;
            for (size_t j = 0; j < 4 && g * 4 + j < dim; ++j) {
                values[j] = read(q + 8 + (g * 4 + j) * sizeof(float));
                min_value -= std::abs(values[j]);
            }
            offset_ += min_value;
            double group_error = 0.0;
            for (unsigned m = 0; m < 16; ++m) {
                double value = 0.0;
                for (unsigned j = 0; j < 4; ++j)
                    value += (m & (1u << j)) ? values[j] : -values[j];
                const double shifted = value - min_value;
                const auto code = step_ > 0.0
                    ? static_cast<uint8_t>(std::clamp(std::round(shifted / step_), 0.0, 255.0))
                    : uint8_t(0);
                table_[g * 16 + m] = code;
                group_error = std::max(group_error,
                    std::abs(value - (min_value + step_ * code)));
            }
            dot_error_bound_ += group_error;
        }
    }
    size_t table_bytes() const { return table_.size(); }
    // Read-only view for separately compiled arithmetic research kernels.
    const uint8_t* entries() const { return table_.data(); }
    double offset() const { return offset_; }
    double step() const { return step_; }

    double distance_error_bound(const uint8_t* data) const {
        const double alpha = read(data + 8 + sign_bytes_ + sizeof(float));
        return 2.0 * std::abs(alpha) * dot_error_bound_;
    }
    float distance(const uint8_t* data) const {
        const uint8_t* signs = data + 8;
        // Two independent accumulators; a byte supplies its low/high nibbles.
        // uint32 safely covers ceil(65535/4)*255, including wider dimensions.
        uint32_t low = 0, high = 0;
        const size_t pairs = groups_ / 2;
        for (size_t b = 0; b < pairs; ++b) {
            const unsigned v = signs[b];
            const uint8_t* row = table_.data() + b * 32;
            low += row[v & 15u];
            high += row[16 + (v >> 4)];
        }
        if (groups_ % 2)
            low += table_[pairs * 32 + (signs[pairs] & 15u)];
        const double dot = offset_ + step_ * (low + high);
        const double norm = read(signs + sign_bytes_);
        const double alpha = read(signs + sign_bytes_ + sizeof(float));
        return static_cast<float>(norm + query_norm_ - 2.0 * (alpha * dot));
    }
};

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
