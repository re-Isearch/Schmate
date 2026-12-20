#pragma once

// Experimental learned-centroid RaBitQ space, deliberately separate from
// SpaceRaBitQ and its persisted zero-centroid RBQ1/HIX v4 contract.
//
// Stored record: [CRD2 marker:4][centroid ID:2][RBQ1 residual data code].
// Query record:  [CRQ2 marker:4][RBQ1 query code for each centroid].
//
// Data-query L2 is the *asymmetric* RaBitQ estimate of the two residuals
// relative to the stored vector's center; stored-stored distances use the
// graph construction proxy ||c_a-c_b||^2 + d_sym(r_a,r_b). In particular,
// this proxy omits the cross terms, and is not an exact L2 estimator.
// This class only supports L2: residual IP is NOT original-vector IP.
//
// Train before inserting any vector, persist codebook and rotation together,
// and never change either while a graph built from this space is live.

#include "hnswlib.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace hnswlib {

class SpaceCentroidRaBitQ final : public SpaceInterface<float> {
    static constexpr uint32_t kData = 0x32445243u;   // "CRD2"
    static constexpr uint32_t kQuery = 0x32515243u;  // "CRQ2"
    static constexpr uint32_t kParams = 0x32505243u; // "CRP2"
    static constexpr uint32_t kVersion = 1;
    static constexpr size_t kLloydIterations = 6;
    static constexpr size_t kMaxExperimentalK = 1024;

    const size_t dim_;
    const size_t k_;
    mutable SpaceRaBitQ residual_codec_;
    std::vector<std::vector<float>> centers_;
    std::vector<float> center_dist_sq_;
    bool fitted_ = false;

    static uint32_t read_u32(const uint8_t* bytes) {
        uint32_t v;
        std::memcpy(&v, bytes, sizeof(v));
        return v;
    }
    static uint16_t read_u16(const uint8_t* bytes) {
        uint16_t v;
        std::memcpy(&v, bytes, sizeof(v));
        return v;
    }
    static void write_u32(uint8_t* bytes, uint32_t v) {
        std::memcpy(bytes, &v, sizeof(v));
    }
    static void write_u16(uint8_t* bytes, uint16_t v) {
        std::memcpy(bytes, &v, sizeof(v));
    }

    double squared_distance(const float* a, const float* b) const {
        double d2 = 0;
        for (size_t d = 0; d < dim_; ++d) {
            const double delta = double(a[d]) - b[d];
            d2 += delta * delta;
        }
        return d2;
    }

    size_t nearest_center(const float* x) const {
        size_t best_id = 0;
        double best = squared_distance(x, centers_[0].data());
        for (size_t i = 1; i < k_; ++i) {
            const double d2 = squared_distance(x, centers_[i].data());
            if (d2 < best) {
                best = d2;
                best_id = i;
            }
        }
        return best_id;
    }

    void build_separations() {
        center_dist_sq_.assign(k_ * k_, 0.0f);
        for (size_t a = 0; a < k_; ++a)
            for (size_t b = a + 1; b < k_; ++b) {
                const float d2 = static_cast<float>(
                    squared_distance(centers_[a].data(), centers_[b].data()));
                center_dist_sq_[a * k_ + b] = d2;
                center_dist_sq_[b * k_ + a] = d2;
            }
    }

    void require_fitted() const {
        if (!fitted_)
            throw std::logic_error("Centroid RaBitQ requires fit() or load before use");
    }

    size_t checked_id(const uint8_t* code) const {
        const size_t id = read_u16(code + sizeof(uint32_t));
        if (id >= k_) throw std::runtime_error("Invalid RaBitQ centroid ID");
        return id;
    }

    static float distance(const void* a, const void* b, const void* param) {
        const auto* self = static_cast<const SpaceCentroidRaBitQ*>(param);
        self->require_fitted();
        const auto* left = static_cast<const uint8_t*>(a);
        const auto* right = static_cast<const uint8_t*>(b);
        const uint32_t a_type = read_u32(left);
        const uint32_t b_type = read_u32(right);
        const size_t data_offset = sizeof(uint32_t) + sizeof(uint16_t);
        const size_t query_offset = sizeof(uint32_t);
        const auto fn = self->residual_codec_.get_dist_func();
        const void* fn_param = self->residual_codec_.get_dist_func_param();

        if (a_type == kData && b_type == kData) {
            const size_t ca = self->checked_id(left);
            const size_t cb = self->checked_id(right);
            return self->center_dist_sq_[ca * self->k_ + cb]
                   + fn(left + data_offset, right + data_offset, fn_param);
        }
        if (a_type == kData && b_type == kQuery) {
            const size_t ca = self->checked_id(left);
            return fn(right + query_offset + ca * self->residual_codec_.get_query_data_size(),
                      left + data_offset, fn_param);
        }
        if (a_type == kQuery && b_type == kData) {
            const size_t cb = self->checked_id(right);
            return fn(left + query_offset + cb * self->residual_codec_.get_query_data_size(),
                      right + data_offset, fn_param);
        }
        throw std::runtime_error("Invalid centroid RaBitQ code marker");
    }

public:
    SpaceCentroidRaBitQ(size_t dim, size_t centroid_count)
        : dim_(dim), k_(centroid_count), residual_codec_(dim, false) {
        if (k_ == 0 || k_ > kMaxExperimentalK)
            throw std::invalid_argument("Centroid RaBitQ experimental K must be 1..1024");
        if (dim_ > SIZE_MAX / k_ || k_ > SIZE_MAX / k_)
            throw std::length_error("Centroid RaBitQ allocation overflow");
        if (k_ > (SIZE_MAX - sizeof(uint32_t)) /
                  residual_codec_.get_query_data_size())
            throw std::length_error("Centroid RaBitQ query payload overflow");
    }

    SpaceCentroidRaBitQ(const SpaceCentroidRaBitQ&) = delete;
    SpaceCentroidRaBitQ& operator=(const SpaceCentroidRaBitQ&) = delete;

    // Inspect only the CRP2 header, leaving the stream positioned at the
    // start of the parameters. HIX must know K before constructing this Space
    // (the HNSW graph records carry K-dependent query-code geometry).
    static size_t read_centroid_count(std::istream& input, size_t expected_dim) {
        const auto start = input.tellg();
        if (start == std::streampos(-1))
            throw std::runtime_error("Cannot locate centroid RaBitQ parameters");
        uint32_t magic = 0, version = 0, count = 0;
        uint64_t dim = 0;
        input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        input.read(reinterpret_cast<char*>(&version), sizeof(version));
        input.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        input.read(reinterpret_cast<char*>(&count), sizeof(count));
        const bool valid = bool(input) && magic == kParams &&
                           version == kVersion && dim == expected_dim &&
                           count > 0 && count <= kMaxExperimentalK;
        input.clear();
        input.seekg(start);
        if (!valid || !input)
            throw std::runtime_error("Invalid centroid RaBitQ parameter header");
        return count;
    }

    size_t centroid_count() const { return k_; }
    bool fitted() const { return fitted_; }
    const std::vector<std::vector<float>>& centroids() const { return centers_; }

    size_t get_data_size() override {
        return sizeof(uint32_t) + sizeof(uint16_t) + residual_codec_.get_data_size();
    }
    size_t get_query_data_size() override {
        return sizeof(uint32_t) + k_ * residual_codec_.get_query_data_size();
    }
    DISTFUNC<float> get_dist_func() override { return &distance; }
    void* get_dist_func_param() override { return this; }

    void fit(const std::vector<std::vector<float>>& samples) override {
        if (samples.size() < k_)
            throw std::invalid_argument("Centroid RaBitQ needs at least K training vectors");
        for (const auto& x : samples) {
            if (x.size() != dim_)
                throw std::invalid_argument("Centroid RaBitQ sample dimension mismatch");
            for (float v : x)
                if (!std::isfinite(v))
                    throw std::invalid_argument("Centroid RaBitQ sample is nonfinite");
        }
        if (fitted_)
            throw std::logic_error("Refitting a centroid RaBitQ space is forbidden");

        // Deterministic K-means++ followed by six Lloyd rounds. Training
        // samples are provided by the caller: reservoir selection and validation
        // belong to the separate per-index tuner, not this codebook class.
        std::mt19937 rng(112358);
        std::vector<std::vector<float>> learned(k_, std::vector<float>(dim_));
        std::uniform_int_distribution<size_t> first(0, samples.size() - 1);
        learned[0] = samples[first(rng)];
        std::vector<double> nearest_sq(samples.size(),
                                       std::numeric_limits<double>::infinity());
        for (size_t center = 1; center < k_; ++center) {
            double sum = 0.0;
            for (size_t s = 0; s < samples.size(); ++s) {
                const double dist = squared_distance(samples[s].data(),
                                                     learned[center - 1].data());
                nearest_sq[s] = std::min(nearest_sq[s], dist);
                sum += nearest_sq[s];
            }
            size_t selected = center % samples.size();
            if (sum > 0.0 && std::isfinite(sum)) {
                std::uniform_real_distribution<double> draw(0.0, sum);
                const double point = draw(rng);
                double prefix = 0.0;
                for (size_t s = 0; s < samples.size(); ++s) {
                    prefix += nearest_sq[s];
                    if (prefix >= point) {
                        selected = s;
                        break;
                    }
                }
            }
            learned[center] = samples[selected];
        }
        for (size_t round = 0; round < kLloydIterations; ++round) {
            std::vector<double> sums(k_ * dim_, 0.0);
            std::vector<size_t> counts(k_, 0);
            for (const auto& x : samples) {
                size_t id = 0;
                double best = squared_distance(x.data(), learned[0].data());
                for (size_t c = 1; c < k_; ++c) {
                    const double d2 = squared_distance(x.data(), learned[c].data());
                    if (d2 < best) { best = d2; id = c; }
                }
                ++counts[id];
                for (size_t d = 0; d < dim_; ++d)
                    sums[id * dim_ + d] += x[d];
            }
            for (size_t c = 0; c < k_; ++c) {
                if (!counts[c]) continue;
                for (size_t d = 0; d < dim_; ++d)
                    learned[c][d] = static_cast<float>(sums[c * dim_ + d] / counts[c]);
            }
        }
        centers_ = std::move(learned);
        build_separations();
        fitted_ = true;
    }

    void quantize(const float* input, uint8_t* output) const override {
        require_fitted();
        const size_t id = nearest_center(input);
        write_u32(output, kData);
        write_u16(output + sizeof(uint32_t), static_cast<uint16_t>(id));
        std::vector<float> residual(dim_);
        for (size_t d = 0; d < dim_; ++d)
            residual[d] = input[d] - centers_[id][d];
        residual_codec_.quantize(residual.data(), output + sizeof(uint32_t) + sizeof(uint16_t));
    }

    void quantize_query(const float* input, uint8_t* output) const override {
        require_fitted();
        write_u32(output, kQuery);
        std::vector<float> residual(dim_);
        const size_t query_size = residual_codec_.get_query_data_size();
        for (size_t c = 0; c < k_; ++c) {
            for (size_t d = 0; d < dim_; ++d)
                residual[d] = input[d] - centers_[c][d];
            residual_codec_.quantize_query(residual.data(),
                          output + sizeof(uint32_t) + c * query_size);
        }
    }

    bool save_quantization_params(std::ofstream& out) const override {
        if (!fitted_ || !out) return false;
        const uint64_t dim = static_cast<uint64_t>(dim_);
        const uint32_t count = static_cast<uint32_t>(k_);
        out.write(reinterpret_cast<const char*>(&kParams), sizeof(kParams));
        out.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (const auto& center : centers_)
            out.write(reinterpret_cast<const char*>(center.data()), dim_ * sizeof(float));
        return out.good() && residual_codec_.save_quantization_params(out);
    }

    bool load_quantization_params(std::ifstream& in) override {
        if (fitted_ || !in) return false;
        uint32_t magic = 0, version = 0, count = 0;
        uint64_t dim = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        in.read(reinterpret_cast<char*>(&count), sizeof(count));
        if (!in || magic != kParams || version != kVersion ||
            dim != dim_ || count != k_) return false;
        std::vector<std::vector<float>> loaded(k_, std::vector<float>(dim_));
        for (auto& center : loaded) {
            in.read(reinterpret_cast<char*>(center.data()), dim_ * sizeof(float));
            if (!in) return false;
            for (float v : center)
                if (!std::isfinite(v)) return false;
        }
        // RBQ1 has its own magic, version, dimension and metric validation.
        if (!residual_codec_.load_quantization_params(in)) return false;
        centers_ = std::move(loaded);
        build_separations();
        fitted_ = true;
        return true;
    }
};

} // namespace hnswlib
