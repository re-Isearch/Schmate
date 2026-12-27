#pragma once

// One-bit RaBitQ with a zero centroid.
//
// Index payload: [data marker:4][rotated sign bits:ceil(D/8)]
//                [original squared norm:4][alignment scale:4]
// Query payload: [query marker:4][query squared norm:4][rotated FP32 query:D*4]
//
// The asymmetric query -> data estimator is the 1-bit zero-centroid special
// case of Gao & Long (SIGMOD 2024):
//   estimated(x.q) = ||x||^2 / sum(abs(R*x)) * dot(sign(R*x), R*q)
// It is valid for nonzero x with arbitrary norm.  L2 is
//   ||x||^2 + ||q||^2 - 2 * estimated(x.q).
// The query is NOT binarized.  One stored alignment scalar is essential.
//
// HNSW construction requires data-data comparisons, which are NOT covered by
// this asymmetric estimator. Here we use a symmetric random-hyperplane sign
// proxy for graph construction, not the paper's raw-vector graph construction.
// Benchmark the end-to-end search separately from the estimator fidelity.
//
// This is not a multi-bit RaBitQ implementation.  It has no learned centroids,
// probability-bound pruning or multi-bit refinement.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

#include "random_rotation.h"

namespace hnswlib {

// Research-only alternative; existing RBQ1 and all production UnifiedIndex
// instances continue to use DenseOrthogonal by default.
enum class RaBitQRotation : uint32_t { DenseOrthogonal = 0, SeededHadamard = 1 };

class SpaceRaBitQ final : public SpaceInterface<float> {
    static constexpr uint32_t kData = 0x31514244u;   // "DBQ1"
    static constexpr uint32_t kQuery = 0x31514251u;  // "QBQ1"
    static constexpr uint32_t kParams = 0x31514252u; // "RBQ1"
    static constexpr uint32_t kHadParams = 0x31484252u; // "RBH1", research only
    static constexpr uint32_t kVersion = 1u;

    const size_t dim_;
    const bool ip_;
    const size_t sign_bytes_;
    const RaBitQRotation kind_;
    const uint32_t seed_;
    std::vector<float> rotation_;   // empty for fast Hadamard
    std::vector<int8_t> hadamard_signs_; // 1 byte/dim cache, no D*D matrix

    static uint32_t load_u32(const uint8_t* src) {
        uint32_t value = 0;
        std::memcpy(&value, src, sizeof(value));
        return value;
    }

    static float load_f32(const uint8_t* src) {
        float value = 0;
        std::memcpy(&value, src, sizeof(value));
        return value;
    }

    static void store_u32(uint8_t* dst, uint32_t value) {
        std::memcpy(dst, &value, sizeof(value));
    }

    static void store_f32(uint8_t* dst, float value) {
        std::memcpy(dst, &value, sizeof(value));
    }

    void rotate(const float* input, float* output) const {
        if (kind_ == RaBitQRotation::SeededHadamard) {
            // Orthogonal normalized H * diag(random signs); D must be 2^k.
            // In-place Fast Walsh-Hadamard Transform: O(D log D), 0 matrix B.
            for (size_t d = 0; d < dim_; ++d)
                output[d] = hadamard_signs_[d] > 0 ? input[d] : -input[d];
            for (size_t len = 1; len < dim_; len *= 2) {
                for (size_t i = 0; i < dim_; i += 2 * len) {
                    for (size_t j = 0; j < len; ++j) {
                        const float a = output[i + j];
                        const float b = output[i + j + len];
                        output[i + j] = a + b;
                        output[i + j + len] = a - b;
                    }
                }
            }
            const float scale = static_cast<float>(1.0 / std::sqrt(double(dim_)));
            for (size_t d = 0; d < dim_; ++d)
                output[d] *= scale;
            return;
        }
        for (size_t i = 0; i < dim_; ++i) {
            double dot = 0.0;
            const float* row = rotation_.data() + i * dim_;
            for (size_t j = 0; j < dim_; ++j)
                dot += double(row[j]) * input[j];
            output[i] = static_cast<float>(dot);
        }
    }

    static float fstdist(const void* a, const void* b, const void* param) {
        const auto* space = static_cast<const SpaceRaBitQ*>(param);
        const auto* left = static_cast<const uint8_t*>(a);
        const auto* right = static_cast<const uint8_t*>(b);
        const uint32_t a_type = load_u32(left);
        const uint32_t b_type = load_u32(right);

        if (a_type == kQuery && b_type == kData)
            return space->estimate(left, right);
        if (a_type == kData && b_type == kQuery)
            return space->estimate(right, left);
        if (a_type == kData && b_type == kData)
            return space->symmetric_proxy(left, right);

        throw std::runtime_error("RaBitQ distance received an invalid code marker");
    }

    float estimate(const uint8_t* query, const uint8_t* data) const {
        const uint8_t* bits = data + sizeof(uint32_t);
        const size_t factor_offset = sizeof(uint32_t) + sign_bytes_;
        const float norm2 = load_f32(data + factor_offset);
        const float scale = load_f32(data + factor_offset + sizeof(float));
        const float query_norm2 = load_f32(query + sizeof(uint32_t));
        const uint8_t* rotated_q = query + 2 * sizeof(uint32_t);

        double signed_dot = 0.0;
        for (size_t d = 0; d < dim_; ++d) {
            const float value = load_f32(rotated_q + d * sizeof(float));
            signed_dot += ((bits[d >> 3] >> (d & 7)) & 1u) ? value : -value;
        }
        const double inner_product = double(scale) * signed_dot;
        const double distance = ip_ ? 1.0 - inner_product
                                    : double(norm2) + query_norm2 - 2.0 * inner_product;
        return static_cast<float>(distance);
    }

    float symmetric_proxy(const uint8_t* left, const uint8_t* right) const {
        const uint8_t* a = left + sizeof(uint32_t);
        const uint8_t* b = right + sizeof(uint32_t);
        size_t different = 0;
        for (size_t i = 0; i < sign_bytes_; ++i) {
            uint8_t delta = a[i] ^ b[i];
            if (i + 1 == sign_bytes_ && (dim_ & 7))
                delta &= static_cast<uint8_t>((1u << (dim_ & 7)) - 1u);
            different += static_cast<size_t>(__builtin_popcount(delta));
        }

        // Random hyperplane hashing gives E[sign-correlation] = 2/pi*asin(cos).
        // Invert it as a symmetric *proxy*, not as a RaBitQ estimator.
        const double sign_corr = 1.0 - 2.0 * double(different) / dim_;
        const double angular_corr = std::sin(1.5707963267948966192 * sign_corr);

        const float x2 = load_f32(left + sizeof(uint32_t) + sign_bytes_);
        const float y2 = load_f32(right + sizeof(uint32_t) + sign_bytes_);
        const double approx_dot = std::sqrt(double(x2) * y2) * angular_corr;
        return static_cast<float>(
            ip_ ? (1.0 - approx_dot) : (double(x2) + y2 - 2.0 * approx_dot));
    }

public:
    explicit SpaceRaBitQ(size_t dim, bool inner_product,
                          RaBitQRotation kind = RaBitQRotation::DenseOrthogonal,
                          uint32_t seed = 20261223u)
        : dim_(dim), ip_(inner_product), sign_bytes_((dim + 7) / 8),
          kind_(kind), seed_(seed) {
        if (dim_ < 2)
            throw std::invalid_argument("RaBitQ requires dimension >= 2");
        if (kind_ == RaBitQRotation::SeededHadamard) {
            if ((dim_ & (dim_ - 1)) != 0)
                throw std::invalid_argument(
                    "Seeded Hadamard requires a power-of-two dimension");
            std::mt19937 rng(seed_);
            hadamard_signs_.resize(dim_);
            for (size_t d = 0; d < dim_; ++d)
                hadamard_signs_[d] = (rng() & 1u) ? int8_t(1) : int8_t(-1);
        } else if (kind_ == RaBitQRotation::DenseOrthogonal) {
            if (dim_ > SIZE_MAX / dim_ / sizeof(float))
                throw std::length_error("RaBitQ rotation dimensions overflow");
            generate_random_rotation(dim_, rotation_);
        } else {
            throw std::invalid_argument("Unsupported RaBitQ rotation kind");
        }
    }

    size_t get_rotation_matrix_bytes() const { return rotation_.size() * sizeof(float); }
    size_t get_rotation_cached_sign_bytes() const { return hadamard_signs_.size(); }
    RaBitQRotation rotation_kind() const { return kind_; }

    size_t get_data_size() override {
        return sizeof(uint32_t) + sign_bytes_ + 2 * sizeof(float);
    }

    size_t get_query_data_size() override {
        return 2 * sizeof(uint32_t) + dim_ * sizeof(float);
    }

    DISTFUNC<float> get_dist_func() override { return &SpaceRaBitQ::fstdist; }
    void* get_dist_func_param() override { return this; }

    void fit(const std::vector<std::vector<float>>& samples) override {
        // With a zero centroid RaBitQ needs no training: the orthogonal basis
        // is already fixed by the constructor and persisted with the index.
        for (const auto& sample : samples)
            if (sample.size() != dim_)
                throw std::invalid_argument("RaBitQ sample dimension mismatch");
    }

    // Share an already rotated vector with refined codecs, avoiding a second
    // O(D^2) transform during index-time encoding. The RBQ1 data format and
    // original quantize() behavior are unchanged.
    void rotate_vector(const float* input, float* output) const {
        rotate(input, output);
    }

    void quantize_from_rotated(const float* input, const float* rotated,
                              uint8_t* output) const {
        store_u32(output, kData);
        uint8_t* bits = output + sizeof(uint32_t);
        std::memset(bits, 0, sign_bytes_);

        double norm2 = 0.0, l1 = 0.0;
        for (size_t d = 0; d < dim_; ++d) {
            const double x = input[d];
            norm2 += x * x;
            l1 += std::abs(double(rotated[d]));
            if (rotated[d] >= 0.0f)
                bits[d >> 3] |= static_cast<uint8_t>(1u << (d & 7));
        }
        const size_t offset = sizeof(uint32_t) + sign_bytes_;
        store_f32(output + offset, static_cast<float>(norm2));
        store_f32(output + offset + sizeof(float),
                  l1 > 0.0 ? static_cast<float>(norm2 / l1) : 0.0f);
    }

    void quantize(const float* input, uint8_t* output) const override {
        std::vector<float> rotated(dim_);
        rotate(input, rotated.data());
        quantize_from_rotated(input, rotated.data(), output);
    }

    void quantize_query(const float* input, uint8_t* output) const override {
        store_u32(output, kQuery);
        double norm2 = 0.0;
        for (size_t d = 0; d < dim_; ++d)
            norm2 += double(input[d]) * input[d];
        store_f32(output + sizeof(uint32_t), static_cast<float>(norm2));

        std::vector<float> rotated(dim_);
        rotate(input, rotated.data());
        std::memcpy(output + 2 * sizeof(uint32_t),
                    rotated.data(), dim_ * sizeof(float));
    }

    bool save_quantization_params(std::ofstream& out) const override {
        const uint32_t metric = ip_ ? 1u : 0u;
        const uint64_t dim = static_cast<uint64_t>(dim_);
        const uint32_t magic = kind_ == RaBitQRotation::SeededHadamard
            ? kHadParams : kParams;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
        if (kind_ == RaBitQRotation::SeededHadamard) {
            out.write(reinterpret_cast<const char*>(&seed_), sizeof(seed_));
        } else {
            out.write(reinterpret_cast<const char*>(rotation_.data()),
                      rotation_.size() * sizeof(float));
        }
        return out.good();
    }

    bool load_quantization_params(std::ifstream& in) override {
        uint32_t magic = 0, version = 0, metric = 0;
        uint64_t dim = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        in.read(reinterpret_cast<char*>(&metric), sizeof(metric));
        const uint32_t expected = kind_ == RaBitQRotation::SeededHadamard
            ? kHadParams : kParams;
        if (!in || magic != expected || version != kVersion ||
            dim != dim_ || metric != (ip_ ? 1u : 0u))
            return false;
        if (kind_ == RaBitQRotation::SeededHadamard) {
            uint32_t seed = 0;
            in.read(reinterpret_cast<char*>(&seed), sizeof(seed));
            // Reject a different transform rather than silently decoding
            // an index with the wrong seeded diagonal.
            return in.good() && seed == seed_;
        }
        in.read(reinterpret_cast<char*>(rotation_.data()),
                rotation_.size() * sizeof(float));
        if (!in) return false;
        // A corrupt saved transform must not be used to search existing codes.
        for (float value : rotation_)
            if (!std::isfinite(value)) return false;
        return true;
    }
};

}  // namespace hnswlib
