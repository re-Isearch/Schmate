#pragma once

// Experimental dimension-aware sparse residual refinement of SpaceRaBitQ.
//
// Stored record: [extended marker:u32][RBQ1 data code][residual scale:f32]
//                [64 or min(D,64) pairs of (dimension:u16, residual:i16)].
// Query record:  unchanged RBQ1 asymmetric FP32 query code.
//
// The base RaBitQ signed estimator is corrected with selected components of
// r = R*x - alpha*sign(R*x). Unlike the legacy RESIDUAL_BIN_EXTENDED code,
// residuals carry their original dimension IDs and match the query's
// rotated coordinates. Stored alignment is recalibrated after residual
// quantization so self similarity remains exact up to floating-point error.
//
// The data/data graph-construction proxy is inherited from SpaceRaBitQ; this
// codec deliberately does not claim that HNSW edges are built with FP32 L2.
// Distinct mode ID, data marker and parameter header prevent codec confusion.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "space_rabitq.h"

namespace hnswlib {

class SpaceRaBitQExtended final : public SpaceInterface<float> {
    static constexpr uint32_t kData = 0x31584452u;   // "RDX1"
    static constexpr uint32_t kQuery = 0x31514251u;  // "QBQ1" (RBQ1 query)
    static constexpr uint32_t kParams = 0x31505852u; // "RXP1"
    static constexpr uint32_t kVersion = 1u;
    static constexpr size_t kResiduals = 64;

    const size_t dim_;
    const bool ip_;
    const size_t sign_bytes_;
    const size_t retained_;
    mutable SpaceRaBitQ base_;

    static uint32_t read_u32(const uint8_t* src) {
        uint32_t value;
        std::memcpy(&value, src, sizeof(value));
        return value;
    }
    static uint16_t read_u16(const uint8_t* src) {
        uint16_t value;
        std::memcpy(&value, src, sizeof(value));
        return value;
    }
    static int16_t read_i16(const uint8_t* src) {
        int16_t value;
        std::memcpy(&value, src, sizeof(value));
        return value;
    }
    static float read_f32(const uint8_t* src) {
        float value;
        std::memcpy(&value, src, sizeof(value));
        return value;
    }
    static void write_u32(uint8_t* dst, uint32_t value) {
        std::memcpy(dst, &value, sizeof(value));
    }
    static void write_u16(uint8_t* dst, uint16_t value) {
        std::memcpy(dst, &value, sizeof(value));
    }
    static void write_i16(uint8_t* dst, int16_t value) {
        std::memcpy(dst, &value, sizeof(value));
    }
    static void write_f32(uint8_t* dst, float value) {
        std::memcpy(dst, &value, sizeof(value));
    }

    static float distance(const void* a, const void* b, const void* param) {
        const auto* self = static_cast<const SpaceRaBitQExtended*>(param);
        const auto* left = static_cast<const uint8_t*>(a);
        const auto* right = static_cast<const uint8_t*>(b);
        const auto la = read_u32(left);
        const auto rb = read_u32(right);
        const auto fn = self->base_.get_dist_func();
        const void* fn_param = self->base_.get_dist_func_param();

        if (la == kData && rb == kData)
            return fn(left + sizeof(uint32_t), right + sizeof(uint32_t), fn_param);
        if (la == kQuery && rb == kData)
            return self->estimate(left, right);
        if (la == kData && rb == kQuery)
            return self->estimate(right, left);
        throw std::runtime_error("RaBitQ-Extended received an invalid code marker");
    }

    float estimate(const uint8_t* query, const uint8_t* data) const {
        const uint8_t* rbq = data + sizeof(uint32_t);
        const auto fn = base_.get_dist_func();
        const float base_distance = fn(query, rbq, base_.get_dist_func_param());
        const uint8_t* residuals = rbq + base_.get_data_size();
        const float step = read_f32(residuals);
        const uint8_t* entries = residuals + sizeof(float);
        const uint8_t* rotated_q = query + 2 * sizeof(uint32_t);

        double correction = 0.0;
        for (size_t j = 0; j < retained_; ++j) {
            const uint8_t* entry = entries + j * 2 * sizeof(uint16_t);
            const size_t d = read_u16(entry);
            if (d >= dim_)
                throw std::runtime_error("RaBitQ-Extended residual dimension out of range");
            const double r = double(step) * read_i16(entry + sizeof(uint16_t));
            correction += r * read_f32(rotated_q + d * sizeof(float));
        }
        return static_cast<float>(double(base_distance) -
                                  (ip_ ? correction : 2.0 * correction));
    }

public:
    // The UnifiedIndex/HIX mode always uses the default 64 residuals.
    // Other counts are opt-in research configurations, instantiated only
    // through this constructor; RXP1 records the count and refuses a
    // mismatched decoder. Do not silently reinterpret saved HIX records.
    explicit SpaceRaBitQExtended(size_t dim, bool inner_product,
                                 size_t residual_count = kResiduals)
        : dim_(dim), ip_(inner_product), sign_bytes_((dim + 7) / 8),
          retained_(std::min(dim, residual_count)), base_(dim, inner_product) {
        if (dim_ > std::numeric_limits<uint16_t>::max())
            throw std::invalid_argument("RaBitQ-Extended requires D <= 65535");
    }

    size_t get_data_size() override {
        return sizeof(uint32_t) + base_.get_data_size() + sizeof(float) +
               retained_ * (sizeof(uint16_t) + sizeof(int16_t));
    }
    size_t get_query_data_size() override { return base_.get_query_data_size(); }
    DISTFUNC<float> get_dist_func() override { return &distance; }
    void* get_dist_func_param() override { return this; }

    void fit(const std::vector<std::vector<float>>& samples) override {
        base_.fit(samples);
    }

    void quantize(const float* input, uint8_t* output) const override {
        for (size_t d = 0; d < dim_; ++d)
            if (!std::isfinite(input[d]))
                throw std::invalid_argument("RaBitQ-Extended input must be finite");

        write_u32(output, kData);
        uint8_t* rbq = output + sizeof(uint32_t);
        std::vector<float> rx(dim_);
        base_.rotate_vector(input, rx.data());
        base_.quantize_from_rotated(input, rx.data(), rbq);
        const uint8_t* signs = rbq + sizeof(uint32_t);
        const size_t scale_offset = sizeof(uint32_t) + sign_bytes_ + sizeof(float);
        const double alpha = read_f32(rbq + scale_offset);
        const double squared_norm = read_f32(rbq + scale_offset - sizeof(float));

        std::vector<double> errors(dim_);
        std::vector<size_t> order(dim_);
        double l1 = 0.0;
        for (size_t d = 0; d < dim_; ++d) {
            l1 += std::abs(double(rx[d]));
            const double sign = (signs[d >> 3] & (1u << (d & 7))) ? 1.0 : -1.0;
            errors[d] = double(rx[d]) - alpha * sign;
            order[d] = d;
        }
        std::partial_sort(order.begin(), order.begin() + retained_, order.end(),
            [&errors](size_t a, size_t b) {
                const double ea = std::abs(errors[a]), eb = std::abs(errors[b]);
                return ea == eb ? a < b : ea > eb;
            });

        uint8_t* residuals = rbq + base_.get_data_size();
        const double max_error = retained_ ? std::abs(errors[order[0]]) : 0.0;
        const float step = max_error > 0.0
            ? static_cast<float>(max_error / 32767.0) : 0.0f;
        write_f32(residuals, step);
        uint8_t* entries = residuals + sizeof(float);
        double correction_at_self = 0.0;
        for (size_t j = 0; j < retained_; ++j) {
            const size_t d = order[j];
            const double scaled = step > 0.0f
                ? std::round(errors[d] / double(step)) : 0.0;
            const int16_t code = static_cast<int16_t>(
                std::max(-32767.0, std::min(32767.0, scaled)));
            uint8_t* entry = entries + j * (sizeof(uint16_t) + sizeof(int16_t));
            write_u16(entry, static_cast<uint16_t>(d));
            write_i16(entry + sizeof(uint16_t), code);
            correction_at_self += double(step) * code * rx[d];
        }

        // Calibrate the sign coefficient against the *stored* corrections:
        // alpha_new * <sign(Rx),Rx> + sum_j r_j*Rx_j = ||x||^2.
        // This is a query-independent per-data-vector scalar, not a query tweak.
        const float adjusted = l1 > 0.0
            ? static_cast<float>((squared_norm - correction_at_self) / l1)
            : 0.0f;
        if (!std::isfinite(adjusted))
            throw std::runtime_error("RaBitQ-Extended alignment overflow");
        write_f32(rbq + scale_offset, adjusted);
    }

    void quantize_query(const float* input, uint8_t* output) const override {
        base_.quantize_query(input, output);
    }

    bool save_quantization_params(std::ofstream& out) const override {
        const uint64_t dim = static_cast<uint64_t>(dim_);
        const uint32_t metric = ip_ ? 1u : 0u;
        const uint32_t count = static_cast<uint32_t>(retained_);
        out.write(reinterpret_cast<const char*>(&kParams), sizeof(kParams));
        out.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        return out.good() && base_.save_quantization_params(out);
    }

    bool load_quantization_params(std::ifstream& in) override {
        uint32_t magic = 0, version = 0, metric = 0, count = 0;
        uint64_t dim = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        in.read(reinterpret_cast<char*>(&metric), sizeof(metric));
        in.read(reinterpret_cast<char*>(&count), sizeof(count));
        if (!in || magic != kParams || version != kVersion ||
            dim != dim_ || metric != (ip_ ? 1u : 0u) || count != retained_)
            return false;
        return base_.load_quantization_params(in);
    }
};

} // namespace hnswlib
