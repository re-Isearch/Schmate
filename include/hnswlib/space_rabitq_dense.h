#pragma once

// Research-only dense low-bit residual refinement for zero-centroid RaBitQ.
//
// Stored data v2: [RBD2/RDH2:u32][original RBQ1 data]
//                 [step:f32][adjusted-alpha:f32]
//                 [D signed residuals, packed at 2..6 bits each].
// Query: existing asymmetric RBQ1 FP32 rotated query, unchanged.
//
// Quantization error is modeled in the *rotated coordinate system*:
//   Rx = alpha * sign(Rx) + residual.
// We quantize residuals densely, with no per-coordinate dimension IDs.
// RBQ1 retains its ORIGINAL sign-only coefficient for unbiased cheap
// candidate selection; the ADJUSTED alpha for residual refinement is stored
// separately, preserving the self-dot identity up to floating error.
// This 4-byte extra scalar is deliberate: otherwise coarse shortlist
// scoring uses a misleading coefficient and cannot reproduce base RaBitQ.
//
// IMPORTANT: This class is strictly an estimator/benchmark experiment.
// It is NOT wired into UnifiedIndex, any OptBinMode, or a production HIX
// version. Data/data distances reuse the existing symmetric RBQ1 graph
// proxy, not the asymmetric estimator or an FP32 build metric.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "space_rabitq.h"

namespace hnswlib {

class SpaceRaBitQDense final : public SpaceInterface<float> {
    static constexpr uint32_t kData = 0x32444252u;   // "RBD2", matrix research
    static constexpr uint32_t kHadData = 0x32484452u; // "RDH2", Hadamard
    static constexpr uint32_t kQuery = 0x31514251u;  // "QBQ1"
    static constexpr uint32_t kParams = 0x32504452u; // "RDP2"
    static constexpr uint32_t kHadParams = 0x32504852u; // "RHP2"
    static constexpr uint32_t kVersion = 2u;

    const size_t dim_;
    const bool ip_;
    const unsigned bits_;
    const size_t sign_bytes_;
    const size_t packed_bytes_;
    const bool hadamard_;
    mutable SpaceRaBitQ base_;

    uint32_t data_marker() const { return hadamard_ ? kHadData : kData; }
    uint32_t params_marker() const { return hadamard_ ? kHadParams : kParams; }

    static size_t calculate_packed_bytes(size_t dim, unsigned bits) {
        if (bits < 2 || bits > 6)
            throw std::invalid_argument(
                "Dense RaBitQ research codec supports 2..6 residual bits");
        if (dim > (std::numeric_limits<size_t>::max() - 7) / bits)
            throw std::length_error("Dense RaBitQ packed dimensions overflow");
        return (dim * bits + 7) / 8;
    }

    static uint32_t read_u32(const uint8_t* data) {
        uint32_t result;
        std::memcpy(&result, data, sizeof(result));
        return result;
    }

    static float read_f32(const uint8_t* data) {
        float result;
        std::memcpy(&result, data, sizeof(result));
        return result;
    }

    static void write_u32(uint8_t* data, uint32_t value) {
        std::memcpy(data, &value, sizeof(value));
    }

    static void write_f32(uint8_t* data, float value) {
        std::memcpy(data, &value, sizeof(value));
    }

    // Little-endian bit stream; two's complement within exactly bits_ bits.
    // The highest, unused bits in the last byte remain zero.
    void pack_one(uint8_t* output, size_t dimension, int code) const {
        const size_t bit = dimension * bits_;
        const size_t byte = bit / 8;
        const unsigned shift = static_cast<unsigned>(bit % 8);
        const uint32_t mask = (uint32_t(1) << bits_) - 1u;
        const uint32_t packed = static_cast<uint32_t>(code) & mask;
        output[byte] |= static_cast<uint8_t>(packed << shift);
        if (shift + bits_ > 8)
            output[byte + 1] |= static_cast<uint8_t>(packed >> (8 - shift));
    }

    // The bit depth is fixed for an entire code, never per dimension.
    // Templating the hot decoder avoids runtime div/mod/bitmask calculations
    // and removes the crossing-byte branch entirely at 2 and 4 bits.
    template <unsigned Bits>
    void score_rotated_query(const uint8_t* signs, const uint8_t* packed,
                             const uint8_t* rotated_query,
                             double& signed_dot,
                             double& residual_codes_dot) const {
        static_assert(Bits >= 2 && Bits <= 6, "unsupported dense bit depth");
        constexpr uint32_t mask = (1u << Bits) - 1u;
        constexpr uint32_t sign_bit = 1u << (Bits - 1);
        constexpr int mod = 1 << Bits;
        signed_dot = 0.0;
        residual_codes_dot = 0.0;

        for (size_t d = 0; d < dim_; ++d) {
            const size_t bit_offset = d * Bits;
            const size_t byte = bit_offset >> 3;
            const unsigned shift = static_cast<unsigned>(bit_offset & 7);
            uint32_t code = uint32_t(packed[byte]) >> shift;
            if constexpr (Bits != 2 && Bits != 4) {
                if (shift + Bits > 8)
                    code |= uint32_t(packed[byte + 1]) << (8 - shift);
            }
            code &= mask;
            const int signed_code = (code & sign_bit)
                ? static_cast<int>(code) - mod : static_cast<int>(code);

            const double q = read_f32(rotated_query + d * sizeof(float));
            signed_dot += ((signs[d >> 3] >> (d & 7)) & 1u) ? q : -q;
            residual_codes_dot += signed_code * q;
        }
    }

    static float distance(const void* a, const void* b, const void* param) {
        const auto* self = static_cast<const SpaceRaBitQDense*>(param);
        const auto* left = static_cast<const uint8_t*>(a);
        const auto* right = static_cast<const uint8_t*>(b);
        const uint32_t left_type = read_u32(left);
        const uint32_t right_type = read_u32(right);

        if (left_type == self->data_marker() &&
            right_type == self->data_marker()) {
            // Graph construction is deliberately unchanged from RBQ1.
            return self->base_.get_dist_func()(
                left + sizeof(uint32_t), right + sizeof(uint32_t),
                self->base_.get_dist_func_param());
        }
        if (left_type == kQuery && right_type == self->data_marker())
            return self->estimate(left, right);
        if (left_type == self->data_marker() && right_type == kQuery)
            return self->estimate(right, left);
        throw std::runtime_error("Dense RaBitQ received invalid code markers");
    }

    float estimate(const uint8_t* query, const uint8_t* data) const {
        return estimate_parts(query, data, data + coarse_data_size());
    }

    float estimate_parts(const uint8_t* query, const uint8_t* coarse,
                         const uint8_t* residuals) const {
        const uint8_t* signs = coarse + 2 * sizeof(uint32_t);
        const uint8_t* factors = signs + sign_bytes_;
        const double norm2 = read_f32(factors);
        const double query_norm2 = read_f32(query + sizeof(uint32_t));

        const double step = read_f32(residuals);
        const double alpha = read_f32(residuals + sizeof(float));
        const uint8_t* packed = residuals + 2 * sizeof(float);
        const uint8_t* rotated_query = query + 2 * sizeof(uint32_t);

        // A single query pass computes BOTH the sign estimator and dense
        // residual correction. Previous code called RBQ1 (D FP32 reads)
        // and then read the same query coordinates again for residuals.
        // Bit-depth dispatch is hoisted out of the hot coordinate loop.
        double signed_dot = 0.0, residual_codes_dot = 0.0;
        switch (bits_) {
            case 2: score_rotated_query<2>(signs, packed, rotated_query,
                                           signed_dot, residual_codes_dot); break;
            case 3: score_rotated_query<3>(signs, packed, rotated_query,
                                           signed_dot, residual_codes_dot); break;
            case 4: score_rotated_query<4>(signs, packed, rotated_query,
                                           signed_dot, residual_codes_dot); break;
            case 5: score_rotated_query<5>(signs, packed, rotated_query,
                                           signed_dot, residual_codes_dot); break;
            case 6: score_rotated_query<6>(signs, packed, rotated_query,
                                           signed_dot, residual_codes_dot); break;
            default: throw std::logic_error("Dense RaBitQ invalid bit depth");
        }
        const double dot = alpha * signed_dot + step * residual_codes_dot;
        return static_cast<float>(
            ip_ ? 1.0 - dot : norm2 + query_norm2 - 2.0 * dot);
    }

public:
    // Hadamard is opt-in, research-only, and never registered as an HIX mode.
    // The usual 3-argument constructor retains the original full FP32 matrix.
    explicit SpaceRaBitQDense(size_t dim, bool inner_product, unsigned bits,
                              bool hadamard = false,
                              uint32_t transform_seed = 20261223u)
        : dim_(dim), ip_(inner_product), bits_(bits),
          sign_bytes_((dim + 7) / 8),
          packed_bytes_(calculate_packed_bytes(dim, bits)),
          hadamard_(hadamard),
          base_(dim, inner_product,
                hadamard ? RaBitQRotation::SeededHadamard
                         : RaBitQRotation::DenseOrthogonal,
                transform_seed) {}

    size_t coarse_data_size() const { return 4 * sizeof(uint32_t) + sign_bytes_; }
    // Same estimator and byte representation, with independent prefix/suffix.
    float split_query_distance(const uint8_t* query, const uint8_t* coarse,
                               const uint8_t* residuals) const {
        if (read_u32(query) != kQuery || read_u32(coarse) != data_marker())
            throw std::runtime_error("Dense RaBitQ split score marker mismatch");
        return estimate_parts(query, coarse, residuals);
    }

    bool is_hadamard() const { return hadamard_; }
    size_t rotation_matrix_bytes() const { return base_.get_rotation_matrix_bytes(); }
    size_t cached_rotation_sign_bytes() const {
        return base_.get_rotation_cached_sign_bytes();
    }

    // True stage-1 distance: sign-only RBQ1 score from the embedded code,
    // with no unpacking/evaluation of any dense residual. Both inputs must
    // have been encoded with THIS codec instance's rotation/bit settings.
    float coarse_query_distance(const uint8_t* encoded_query,
                                const uint8_t* encoded_data) const {
        if (read_u32(encoded_query) != kQuery ||
            read_u32(encoded_data) != data_marker())
            throw std::runtime_error("Dense RaBitQ coarse score marker mismatch");
        return base_.get_dist_func()(
            encoded_query, encoded_data + sizeof(uint32_t),
            base_.get_dist_func_param());
    }

    size_t get_data_size() override {
        return sizeof(uint32_t) + base_.get_data_size() +
               2 * sizeof(float) + packed_bytes_;
    }

    size_t get_query_data_size() override {
        return base_.get_query_data_size();
    }

    DISTFUNC<float> get_dist_func() override { return &distance; }
    void* get_dist_func_param() override { return this; }

    void fit(const std::vector<std::vector<float>>& samples) override {
        base_.fit(samples);
    }

    void quantize(const float* input, uint8_t* output) const override {
        for (size_t d = 0; d < dim_; ++d)
            if (!std::isfinite(input[d]))
                throw std::invalid_argument(
                    "Dense RaBitQ requires finite input coordinates");

        write_u32(output, data_marker());
        uint8_t* rbq = output + sizeof(uint32_t);

        std::vector<float> rotated(dim_);
        base_.rotate_vector(input, rotated.data());
        base_.quantize_from_rotated(input, rotated.data(), rbq);

        const uint8_t* signs = rbq + sizeof(uint32_t);
        const size_t scale_offset =
            sizeof(uint32_t) + sign_bytes_ + sizeof(float);
        const float original_alpha = read_f32(rbq + scale_offset);
        const float norm2 = read_f32(rbq + scale_offset - sizeof(float));
        if (!std::isfinite(original_alpha) || !std::isfinite(norm2))
            throw std::invalid_argument("Dense RaBitQ norm/scale overflow");

        double max_abs = 0.0;
        double l1 = 0.0;
        for (size_t d = 0; d < dim_; ++d) {
            const double x = rotated[d];
            if (!std::isfinite(x))
                throw std::invalid_argument("Dense RaBitQ rotation overflow");
            l1 += std::abs(x);
            const double sign = (signs[d / 8] >> (d % 8)) & 1u ? 1.0 : -1.0;
            const double error = x - double(original_alpha) * sign;
            max_abs = std::max(max_abs, std::abs(error));
        }

        uint8_t* residuals = rbq + base_.get_data_size();
        const int max_code = (1 << (bits_ - 1)) - 1;
        const float step = max_abs > 0.0
            ? static_cast<float>(max_abs / max_code) : 0.0f;
        if (!std::isfinite(step))
            throw std::invalid_argument("Dense RaBitQ residual scale overflow");
        write_f32(residuals, step);
        uint8_t* packed = residuals + 2 * sizeof(float);
        std::memset(packed, 0, packed_bytes_);

        double correction_at_self = 0.0;
        for (size_t d = 0; d < dim_; ++d) {
            const double sign = (signs[d / 8] >> (d % 8)) & 1u ? 1.0 : -1.0;
            const double error = double(rotated[d]) -
                                 double(original_alpha) * sign;
            const double unbounded = step > 0.0f
                ? std::round(error / double(step)) : 0.0;
            const int code = static_cast<int>(std::max(
                -double(max_code), std::min(double(max_code), unbounded)));
            pack_one(packed, d, code);
            correction_at_self += double(step) * code * rotated[d];
        }

        // Recalibrate against *decoded* quantized corrections; this gives
        // alpha_new*<sign(Rx),Rx> + <r_quant,Rx> == ||x||².
        const float adjusted = l1 > 0.0
            ? static_cast<float>((double(norm2) - correction_at_self) / l1)
            : 0.0f;
        if (!std::isfinite(adjusted))
            throw std::invalid_argument("Dense RaBitQ adjusted scale overflow");
        // Keep RBQ1 alpha unchanged for true sign-only stage 1.
        // Store adjusted alpha separately for stage 2's dense dot estimator.
        write_f32(residuals + sizeof(float), adjusted);
    }

    void quantize_query(const float* input, uint8_t* output) const override {
        base_.quantize_query(input, output);
    }

    // A distinct versioned parameter wrapper protects against accidental
    // mode/bit-depth confusion, even though no HIX mode uses it today.
    bool save_quantization_params(std::ofstream& out) const override {
        const uint64_t dim = static_cast<uint64_t>(dim_);
        const uint32_t metric = ip_ ? 1u : 0u;
        const uint32_t bits = bits_;
        const uint32_t magic = params_marker();
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
        out.write(reinterpret_cast<const char*>(&bits), sizeof(bits));
        return out.good() && base_.save_quantization_params(out);
    }

    bool load_quantization_params(std::ifstream& in) override {
        uint32_t magic = 0, version = 0, metric = 0, bits = 0;
        uint64_t dim = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        in.read(reinterpret_cast<char*>(&metric), sizeof(metric));
        in.read(reinterpret_cast<char*>(&bits), sizeof(bits));
        if (!in || magic != params_marker() || version != kVersion ||
            dim != dim_ || metric != (ip_ ? 1u : 0u) || bits != bits_)
            return false;
        return base_.load_quantization_params(in);
    }
};

} // namespace hnswlib
