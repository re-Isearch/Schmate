#pragma once
// Internal quantized LUT4 builder and scalar score reference. No persisted codec changes.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

} // namespace hare_probe
