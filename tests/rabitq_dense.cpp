// Research-only dense RaBitQ low-bit residual test.
// The codec is intentionally NOT registered as a production HIX mode.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "hnswlib/space_rabitq_dense.h"
#include "hnswlib/hare_storage.h"

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static bool near(double a, double b, double tol) {
    return std::abs(a - b) <= tol;
}

static double dot(const std::vector<float>& x,
                  const std::vector<float>& y) {
    double sum = 0.0;
    for (size_t d = 0; d < x.size(); ++d)
        sum += double(x[d]) * y[d];
    return sum;
}

static std::vector<uint8_t> encode_data(hnswlib::SpaceInterface<float>& space,
                                        const std::vector<float>& x) {
    std::vector<uint8_t> result(space.get_data_size());
    space.quantize(x.data(), result.data());
    return result;
}

static std::vector<uint8_t> encode_query(hnswlib::SpaceInterface<float>& space,
                                         const std::vector<float>& q) {
    std::vector<uint8_t> result(space.get_query_data_size());
    space.quantize_query(q.data(), result.data());
    return result;
}

static float distance(hnswlib::SpaceInterface<float>& space,
                      const std::vector<uint8_t>& a,
                      const std::vector<uint8_t>& b) {
    return space.get_dist_func()(a.data(), b.data(),
                                 space.get_dist_func_param());
}

// Deliberately independent bit-by-bit reference decoder. It must agree with
// the codec's packed stream even when signed codes span byte boundaries.
static int unpack_reference(const uint8_t* packed, size_t dim,
                            unsigned bits) {
    const size_t start = dim * bits;
    unsigned value = 0;
    for (unsigned j = 0; j < bits; ++j) {
        const size_t pos = start + j;
        const unsigned bit = (packed[pos / 8] >> (pos % 8)) & 1u;
        value |= bit << j;
    }
    const unsigned sign = 1u << (bits - 1);
    return (value & sign)
        ? int(value) - int(1u << bits) : int(value);
}

static void check_codec(size_t dim, unsigned bits, bool ip,
                        bool hadamard = false) {
    hnswlib::SpaceRaBitQDense space(dim, ip, bits, hadamard);
    hnswlib::SpaceRaBitQ original(dim, ip,
        hadamard ? hnswlib::RaBitQRotation::SeededHadamard
                 : hnswlib::RaBitQRotation::DenseOrthogonal);
    const size_t base_bytes = sizeof(uint32_t) + (dim + 7) / 8 +
                              2 * sizeof(float);
    const size_t correction_bytes = (dim * bits + 7) / 8;

    require(space.get_data_size() ==
            sizeof(uint32_t) + base_bytes + 2 * sizeof(float) + correction_bytes,
            "Dense RaBitQ payload width wrong");
    require(space.get_query_data_size() == original.get_query_data_size(),
            "Dense RaBitQ query width differs from RBQ1");
    require(space.rotation_matrix_bytes() ==
            (hadamard ? size_t(0) : dim * dim * sizeof(float)),
            "Dense RaBitQ transform matrix storage unexpected");
    require(space.cached_rotation_sign_bytes() ==
            (hadamard ? dim : size_t(0)),
            "Dense RaBitQ transform sign cache storage unexpected");

    std::vector<float> x(dim), y(dim);
    for (size_t d = 0; d < dim; ++d) {
        x[d] = float(0.7 * std::sin(0.23 * (d+1)) +
                     0.2 * std::cos(0.41 * (d+5)));
        y[d] = float(0.5 * std::cos(0.17 * (d+2)) +
                     0.3 * std::sin(0.31 * (d+9)));
    }
    const double squared = dot(x, x);
    if (hadamard) {
        std::vector<float> rx(dim);
        original.rotate_vector(x.data(), rx.data());
        require(near(dot(rx, rx), squared, 0.00002 * (1.0 + squared)),
                "Seeded Hadamard is not approximately orthogonal");
    }
    const auto stored = encode_data(space, x);

    // Check bitstream semantics against independently reconstructed original
    // residuals. Encoder/decoder agreeing with each other is not sufficient.
    std::vector<float> rotated(dim);
    original.rotate_vector(x.data(), rotated.data());
    double l1 = 0.0;
    for (float value : rotated) l1 += std::abs(double(value));
    const float alpha0 = l1 > 0.0
        ? static_cast<float>(dot(x, x) / l1) : 0.0f;
    const uint8_t* signs = stored.data() + 2 * sizeof(uint32_t);
    const size_t residual_offset = sizeof(uint32_t) + base_bytes;
    float step = 0.0f;
    std::memcpy(&step, stored.data() + residual_offset, sizeof(step));
    float adjusted_alpha = 0.0f;
    std::memcpy(&adjusted_alpha,
                stored.data() + residual_offset + sizeof(float),
                sizeof(adjusted_alpha));
    const uint8_t* packed =
        stored.data() + residual_offset + 2 * sizeof(float);
    const int limit = (1 << (bits - 1)) - 1;
    double max_error = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const double sign = (signs[d / 8] >> (d % 8)) & 1u ? 1.0 : -1.0;
        max_error = std::max(max_error,
            std::abs(double(rotated[d]) - alpha0 * sign));
    }
    const float expected_step = max_error > 0.0
        ? static_cast<float>(max_error / limit) : 0.0f;
    require(step == expected_step,
            "Dense RaBitQ scale does not match residual dynamic range");
    for (size_t d = 0; d < dim; ++d) {
        const double sign = (signs[d / 8] >> (d % 8)) & 1u ? 1.0 : -1.0;
        const double error = double(rotated[d]) - alpha0 * sign;
        const double scaled = step > 0.0f
            ? std::round(error / double(step)) : 0.0;
        const int expected = static_cast<int>(std::max(
            -double(limit), std::min(double(limit), scaled)));
        require(unpack_reference(packed, d, bits) == expected,
                "Dense RaBitQ signed packed residual disagrees with FP32");
    }
    const auto self = encode_query(space, x);
    require(self == encode_query(original, x),
            "Dense RaBitQ changed existing query encoding");

    const double tol = 0.001 * (1.0 + squared);
    require(near(distance(space, self, stored),
                 ip ? 1.0 - squared : 0.0, tol),
            "Dense RaBitQ self-dot identity failed");
    require(near(distance(space, stored, self),
                 ip ? 1.0 - squared : 0.0, tol),
            "Dense RaBitQ asymmetric argument order failed");
    require(near(distance(space, stored, stored),
                 ip ? 1.0 - squared : 0.0, tol),
            "Dense RaBitQ graph proxy self-distance failed");

    auto opposite = x;
    for (float& value : opposite) value = -value;
    require(near(distance(space, encode_query(space, opposite), stored),
                 ip ? 1.0 + squared : 4.0 * squared,
                 0.002 * (1.0 + squared)),
            "Dense RaBitQ antipodal query failed");

    auto doubled = x;
    for (float& value : doubled) value *= 2.0f;
    require(near(distance(space, encode_query(space, doubled), stored),
                 ip ? 1.0 - 2.0 * squared : squared,
                 0.002 * (1.0 + squared)),
            "Dense RaBitQ double-magnitude query failed");

    const auto other = encode_query(space, y);
    const float d1 = distance(space, other, stored);
    const float d2 = distance(space, stored, other);
    require(std::isfinite(d1) && near(d1, d2, 1e-5),
            "Dense RaBitQ independent query distance failed");

    // Independent reference for the PREVIOUS two-pass estimator:
    // use SpaceRaBitQ on the embedded RBQ1 data code, then correct it
    // using the bit-by-bit decoder above. This catches sign errors,
    // bit-boundary errors, incorrect scale offsets, and query orientation
    // in the optimized single-pass hot path. The result differs only by
    // the old base estimator's intermediate float rounding.
    const auto unmodified_rbq = encode_data(original, x);
    require(std::equal(unmodified_rbq.begin(), unmodified_rbq.end(),
                       stored.begin() + sizeof(uint32_t)),
            "Dense refinement must preserve original RBQ1 stage-1 payload");
    const float base_distance = original.get_dist_func()(
        other.data(), stored.data() + sizeof(uint32_t),
        original.get_dist_func_param());
    const float coarse_distance =
        space.coarse_query_distance(other.data(), stored.data());
    require(base_distance == coarse_distance,
            "Stage-1 score must equal original RBQ1 asymmetric estimate");

    // Stage 2 deliberately uses the separately stored adjusted alpha,
    // instead of the original RBQ1 coefficient retained for stage 1.
    std::vector<uint8_t> adjusted_rbq = unmodified_rbq;
    const size_t rbq_alpha_offset =
        sizeof(uint32_t) + (dim + 7) / 8 + sizeof(float);
    std::memcpy(adjusted_rbq.data() + rbq_alpha_offset,
                &adjusted_alpha, sizeof(adjusted_alpha));
    const float refined_base_distance = original.get_dist_func()(
        other.data(), adjusted_rbq.data(), original.get_dist_func_param());
    double correction = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        float rq = 0.0f;
        std::memcpy(&rq, other.data() + 2 * sizeof(uint32_t) +
                             d * sizeof(float), sizeof(rq));
        correction += double(step) * unpack_reference(packed, d, bits) * rq;
    }
    const double two_pass_reference = double(refined_base_distance) -
                                     (ip ? correction : 2.0 * correction);
    require(near(d1, two_pass_reference,
                 0.00001 * (1.0 + std::abs(two_pass_reference))),
            "Dense RaBitQ optimized distance differs from two-pass reference");

    // Validate last-byte padding for irregular bit counts/dimensions.
    if ((dim * bits) % 8) {
        const unsigned used_bits = static_cast<unsigned>((dim * bits) % 8);
        const uint8_t padding_mask =
            static_cast<uint8_t>(0xffu << used_bits);
        require((stored.back() & padding_mask) == 0,
                "Dense RaBitQ packed residual last byte not zero padded");
    }

    // Retaining one incompatible bit depth must never silently decode
    // codes from another, even in this benchmark-only format.
    const std::string file = "rabitq-dense-" + std::to_string(dim) + "-" +
                             std::to_string(bits) + (ip ? "-ip" : "-l2") +
                             (hadamard ? "-had" : "-matrix") + ".params";
    {
        std::ofstream out(file, std::ios::binary);
        require(space.save_quantization_params(out),
                "Dense RaBitQ parameter save failed");
    }
    {
        hnswlib::SpaceRaBitQDense reopened(dim, ip, bits, hadamard);
        std::ifstream in(file, std::ios::binary);
        require(reopened.load_quantization_params(in),
                "Dense RaBitQ parameter load failed");
        require(stored == encode_data(reopened, x),
                "Dense RaBitQ data changed after parameter reload");
    }
    {
        const unsigned wrong_bits = bits == 6 ? 4 : 6;
        hnswlib::SpaceRaBitQDense incompatible(dim, ip, wrong_bits, hadamard);
        std::ifstream in(file, std::ios::binary);
        require(!incompatible.load_quantization_params(in),
                "Dense RaBitQ accepted incompatible residual bit count");
    }
    // Both transform families must support the dimension for this check.
    if (dim != 0 && (dim & (dim - 1)) == 0) {
        hnswlib::SpaceRaBitQDense incompatible(dim, ip, bits, !hadamard);
        std::ifstream in(file, std::ios::binary);
        require(!incompatible.load_quantization_params(in),
                "Dense RaBitQ accepted incompatible transform family");
    }
    if (hadamard) {
        hnswlib::SpaceRaBitQDense incompatible(dim, ip, bits, true, 123456u);
        std::ifstream in(file, std::ios::binary);
        require(!incompatible.load_quantization_params(in),
                "Dense RaBitQ accepted different Hadamard seed");
    }
    std::remove(file.c_str());
}

static void check_hadamard_reference(size_t dim) {
    // Independent analytic Walsh-Hadamard reference. This verifies the
    // transform itself, not just that encoder and query use the same bug.
    hnswlib::SpaceRaBitQ space(dim, false,
        hnswlib::RaBitQRotation::SeededHadamard, 20261223u);
    std::vector<float> x(dim), rotated(dim);
    std::vector<double> signed_x(dim);
    std::mt19937 rng(20261223u);
    for (size_t d = 0; d < dim; ++d) {
        x[d] = float(0.65 * std::sin(d * 0.017 + 0.1) +
                     0.35 * std::cos(d * 0.091 - 0.5));
        signed_x[d] = double(x[d]) * ((rng() & 1u) ? 1.0 : -1.0);
    }
    space.rotate_vector(x.data(), rotated.data());
    for (size_t row = 0; row < dim; ++row) {
        double reference = 0.0;
        for (size_t col = 0; col < dim; ++col) {
            const unsigned intersection =
                static_cast<unsigned>(row & col);
            const double sign = (__builtin_popcount(intersection) & 1u)
                ? -1.0 : 1.0;
            reference += sign * signed_x[col];
        }
        reference /= std::sqrt(double(dim));
        require(near(rotated[row], reference,
                     0.00002 * (1.0 + std::abs(reference))),
                "Hadamard butterfly differs from independent analytic matrix");
    }
}

static void check_true_two_stage(bool hadamard) {
    constexpr size_t D = 32, N = 64, K = 5;
    hnswlib::SpaceRaBitQDense space(D, false, 5, hadamard);
    std::vector<std::vector<uint8_t>> codes;
    codes.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        std::vector<float> x(D);
        for (size_t d = 0; d < D; ++d)
            x[d] = float(0.7 * std::sin(i * 0.17 + d * 0.33) +
                         0.25 * std::cos(i * 0.21 - d * 0.16));
        codes.push_back(encode_data(space, x));
    }
    std::vector<float> q(D);
    for (size_t d = 0; d < D; ++d)
        q[d] = float(0.6 * std::cos(d * 0.17 + 1.8) +
                     0.3 * std::sin(d * 0.29 - 0.6));
    const auto query = encode_query(space, q);

    using Entry = std::pair<float, size_t>;
    std::vector<Entry> coarse, full;
    for (size_t i = 0; i < N; ++i) {
        coarse.emplace_back(
            space.coarse_query_distance(query.data(), codes[i].data()), i);
        full.emplace_back(distance(space, query, codes[i]), i);
    }
    std::partial_sort(full.begin(), full.begin() + K, full.end());

    for (size_t candidates : {size_t(K), size_t(12), size_t(32), size_t(N)}) {
        auto shortlisted = coarse;
        std::partial_sort(shortlisted.begin(),
                          shortlisted.begin() + candidates, shortlisted.end());
        std::vector<bool> selected(N, false);
        for (size_t i = 0; i < candidates; ++i)
            selected[shortlisted[i].second] = true;

        // Only selected candidates are passed through the refined scorer.
        for (size_t i = 0; i < candidates; ++i) {
            const size_t id = shortlisted[i].second;
            shortlisted[i].first = distance(space, query, codes[id]);
        }
        std::partial_sort(shortlisted.begin(), shortlisted.begin() + K,
                          shortlisted.begin() + candidates);
        for (size_t i = 0; i < K; ++i) {
            require(selected[shortlisted[i].second],
                    "Two-stage returned a vector outside the coarse shortlist");
            if (candidates == N)
                require(shortlisted[i] == full[i],
                    "Two-stage with C=N disagrees with exhaustive full scoring");
        }
    }

    // Transform markers distinguish the two research codecs on disk.
    hnswlib::SpaceRaBitQDense opposite(D, false, 5, !hadamard);
    const auto other_code = encode_data(opposite, q);
    bool rejected = false;
    try {
        (void)space.coarse_query_distance(query.data(), other_code.data());
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "Coarse stage accepted data from another transform");
}

// Independently allocated arrays, not two pointers into the same record.
static void check_split_equivalence(size_t dim, unsigned bits, bool ip,
                                    bool hadamard) {
    constexpr size_t N = 17, Q = 9;
    hnswlib::SpaceRaBitQDense space(dim, ip, bits, hadamard);
    const size_t width = space.get_data_size();
    const size_t prefix = space.coarse_data_size();
    const size_t suffix = width - prefix;
    require(prefix == 16 + (dim + 7) / 8, "Split prefix width mismatch");
    require(suffix == 8 + (dim * bits + 7) / 8, "Split suffix width mismatch");
    std::vector<uint8_t> coarse(N * prefix), residual(N * suffix);
    std::vector<std::vector<uint8_t>> reference;
    std::mt19937 rng(82119u);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    std::vector<float> x(dim);
    for (size_t i = 0; i < N; ++i) {
        for (auto& v : x) v = i == 0 ? 0.0f : random(rng);
        reference.push_back(encode_data(space, x));
        std::memcpy(coarse.data() + i * prefix, reference.back().data(), prefix);
        std::memcpy(residual.data() + i * suffix, reference.back().data() + prefix, suffix);
    }
    for (size_t q = 0; q < Q; ++q) {
        for (auto& v : x) v = q == 0 ? 0.0f : random(rng);
        const auto query = encode_query(space, x);
        for (size_t i = 0; i < N; ++i) {
            const auto* c = coarse.data() + i * prefix;
            const auto* r = residual.data() + i * suffix;
            const float expected = distance(space, query, reference[i]);
            const float actual = space.split_query_distance(query.data(), c, r);
            require(std::isfinite(expected) && std::isfinite(actual),
                    "Nonfinite split score");
            require(std::memcmp(&actual, &expected, sizeof(float)) == 0,
                    "Split refined score differs bitwise");
            const float expected_coarse = space.coarse_query_distance(query.data(), reference[i].data());
            const float actual_coarse = space.coarse_query_distance(query.data(), c);
            require(std::isfinite(actual_coarse) &&
                    std::memcmp(&actual_coarse, &expected_coarse, sizeof(float)) == 0,
                    "Split coarse score differs bitwise");
        }
        if (q == 0) {
            auto invalid = query;
            invalid[0] ^= 0xffu;
            bool rejected = false;
            try { (void)space.split_query_distance(invalid.data(), coarse.data(), residual.data()); }
            catch (const std::runtime_error&) { rejected = true; }
            require(rejected, "Split scorer accepted invalid query marker");
            auto invalid_coarse = coarse;
            invalid_coarse[0] ^= 0xffu;
            rejected = false;
            try { (void)space.split_query_distance(query.data(), invalid_coarse.data(), residual.data()); }
            catch (const std::runtime_error&) { rejected = true; }
            require(rejected, "Split scorer accepted invalid data marker");
        }
    }
}

static void check_native_transpose() {
    // Every full-block lane and every possible incomplete tail length
    // are exercised. Check bytes independently, then both score paths.
    for (size_t dim : {size_t(16), size_t(1024)})
    for (unsigned bits : {2u, 3u, 4u, 5u, 6u})
    for (bool ip : {false, true}) {
        hnswlib::SpaceRaBitQDense space(dim, ip, bits, true);
        const size_t width = space.get_data_size();
        const size_t prefix = space.coarse_data_size();
        const size_t suffix = width - prefix;
        constexpr size_t max_n = 47;
        std::vector<std::vector<uint8_t>> reference;
        std::vector<float> x(dim);
        std::mt19937 rng(17381u);
        std::uniform_real_distribution<float> random(-1.0f, 1.0f);
        for (size_t i = 0; i < max_n; ++i) {
            for (auto& f : x) f = i == 0 ? 0.0f : random(rng);
            reference.push_back(encode_data(space, x));
        }
        for (auto& f : x) f = random(rng);
        const auto query = encode_query(space, x);
        for (size_t b : {size_t(1), size_t(4), size_t(8), size_t(16)}) {
            for (size_t tail = 0; tail < b; ++tail) {
                for (size_t n : {tail, 2 * b + tail}) {
                    if (!n) continue;
                    std::vector<uint8_t> coarse(n * prefix, 0xA5);
                    std::vector<uint8_t> residual(n * suffix);
                    std::vector<uint8_t> scratch(prefix);
                    for (size_t i = 0; i < n; ++i) {
                        hnswlib::hare_store_coarse(coarse.data(), prefix, n, i, b,
                                                    reference[i].data());
                        std::memcpy(residual.data() + i * suffix,
                                    reference[i].data() + prefix, suffix);
                    }
                    const size_t signs = prefix - 16;
                    // Independent check of the actual physical layout.
                    for (size_t i = 0; i < n; ++i) {
                        const size_t start = i - i % b;
                        if (b == 1 || n - start < b) {
                            require(std::memcmp(coarse.data() + i * prefix,
                                                reference[i].data(), prefix) == 0,
                                    "Native transpose tail bytes differ");
                        } else {
                            const uint8_t* block = coarse.data() + start * prefix;
                            const size_t lane = i % b;
                            for (size_t g = 0; g < signs; ++g)
                                require(block[g * b + lane] == reference[i][8 + g],
                                        "Native transpose sign layout differs");
                            require(std::memcmp(block + signs * b + lane * 8,
                                                reference[i].data() + 8 + signs, 8) == 0,
                                    "Native transpose factors differ");
                            require(std::memcmp(block + (signs + 8) * b + lane * 8,
                                                reference[i].data(), 8) == 0,
                                    "Native transpose markers differ");
                        }
                        const auto* c = hnswlib::hare_coarse_record(
                            coarse.data(), prefix, n, i, b, scratch.data());
                        require(std::memcmp(c, reference[i].data(), prefix) == 0,
                                "Native transpose gathered prefix differs");
                        const float expected = distance(space, query, reference[i]);
                        const float actual = space.split_query_distance(
                            query.data(), c, residual.data() + i * suffix);
                        require(std::isfinite(expected) &&
                                std::memcmp(&actual, &expected, sizeof(float)) == 0,
                                "Native transpose refined score differs bitwise");
                        const float expected_coarse = space.coarse_query_distance(
                            query.data(), reference[i].data());
                        const float actual_coarse = space.coarse_query_distance(query.data(), c);
                        require(std::isfinite(expected_coarse) &&
                                std::memcmp(&actual_coarse, &expected_coarse, sizeof(float)) == 0,
                                "Native transpose coarse score differs bitwise");
                    }
                }
            }
        }
    }
}

static void check_zero() {
    const size_t dim = 13;
    std::vector<float> x(dim, 0.0f), q(dim, 1.0f);
    const double query_norm2 = dot(q, q);
    for (unsigned bits : {2u, 4u, 6u}) {
        hnswlib::SpaceRaBitQDense space(dim, false, bits);
        const auto stored = encode_data(space, x);
        require(near(distance(space, encode_query(space, q), stored),
                     query_norm2, 0.0001),
                "Dense RaBitQ zero-vector L2 failed");
    }
}

static void check_invalid() {
    bool rejected = false;
    try {
        hnswlib::SpaceRaBitQDense invalid(13, false, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Dense RaBitQ accepted unsupported 1-bit residuals");
    rejected = false;
    try {
        hnswlib::SpaceRaBitQDense invalid(13, false, 7);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Dense RaBitQ accepted unsupported 7-bit residuals");
    rejected = false;
    try {
        hnswlib::SpaceRaBitQDense invalid(384, false, 5, true);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Seeded Hadamard accepted non-power-of-two dimension");
}

int main() {
    try {
        for (size_t dim : {size_t(7), size_t(13), size_t(384)})
            for (unsigned bits : {2u, 3u, 4u, 5u, 6u})
                for (bool ip : {false, true})
                    check_codec(dim, bits, ip);
        for (size_t dim : {size_t(16), size_t(1024)})
            for (unsigned bits : {2u, 3u, 4u, 5u, 6u})
                for (bool ip : {false, true})
                    check_codec(dim, bits, ip, true);
        check_hadamard_reference(16);
        check_hadamard_reference(1024);
        check_true_two_stage(false);
        check_true_two_stage(true);
        for (unsigned bits : {2u, 3u, 4u, 5u, 6u})
            for (bool ip : {false, true}) {
                check_split_equivalence(7, bits, ip, false);
                check_split_equivalence(13, bits, ip, false);
                check_split_equivalence(16, bits, ip, true);
                check_split_equivalence(1024, bits, ip, true);
            }
        check_native_transpose();
        check_zero();
        check_invalid();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Dense RaBitQ test failed: %s\n", e.what());
        return 1;
    }
}
