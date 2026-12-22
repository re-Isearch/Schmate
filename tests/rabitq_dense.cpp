// Research-only dense RaBitQ low-bit residual test.
// The codec is intentionally NOT registered as a production HIX mode.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "hnswlib/space_rabitq_dense.h"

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

static void check_codec(size_t dim, unsigned bits, bool ip) {
    hnswlib::SpaceRaBitQDense space(dim, ip, bits);
    hnswlib::SpaceRaBitQ original(dim, ip);
    const size_t base_bytes = sizeof(uint32_t) + (dim + 7) / 8 +
                              2 * sizeof(float);
    const size_t correction_bytes = (dim * bits + 7) / 8;

    require(space.get_data_size() ==
            sizeof(uint32_t) + base_bytes + sizeof(float) + correction_bytes,
            "Dense RaBitQ payload width wrong");
    require(space.get_query_data_size() == original.get_query_data_size(),
            "Dense RaBitQ query width differs from RBQ1");

    std::vector<float> x(dim), y(dim);
    for (size_t d = 0; d < dim; ++d) {
        x[d] = float(0.7 * std::sin(0.23 * (d+1)) +
                     0.2 * std::cos(0.41 * (d+5)));
        y[d] = float(0.5 * std::cos(0.17 * (d+2)) +
                     0.3 * std::sin(0.31 * (d+9)));
    }
    const double squared = dot(x, x);
    const auto stored = encode_data(space, x);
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
                             ".params";
    {
        std::ofstream out(file, std::ios::binary);
        require(space.save_quantization_params(out),
                "Dense RaBitQ parameter save failed");
    }
    {
        hnswlib::SpaceRaBitQDense reopened(dim, ip, bits);
        std::ifstream in(file, std::ios::binary);
        require(reopened.load_quantization_params(in),
                "Dense RaBitQ parameter load failed");
        require(stored == encode_data(reopened, x),
                "Dense RaBitQ data changed after parameter reload");
    }
    {
        const unsigned wrong_bits = bits == 6 ? 4 : 6;
        hnswlib::SpaceRaBitQDense incompatible(dim, ip, wrong_bits);
        std::ifstream in(file, std::ios::binary);
        require(!incompatible.load_quantization_params(in),
                "Dense RaBitQ accepted incompatible residual bit count");
    }
    std::remove(file.c_str());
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
}

int main() {
    try {
        for (size_t dim : {size_t(7), size_t(13), size_t(384)})
            for (unsigned bits : {2u, 3u, 4u, 5u, 6u})
                for (bool ip : {false, true})
                    check_codec(dim, bits, ip);
        check_zero();
        check_invalid();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Dense RaBitQ test failed: %s\n", e.what());
        return 1;
    }
}
