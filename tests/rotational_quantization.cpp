// ROTATIONAL regression: training statistics must be computed in the same
// coordinate system as the embedding encoder, for L2 and IP alike.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "hnswlib/hnswlib.h"

namespace hnswlib {
// Keep quantizer inspection private.  Only this test helper can inspect the
// calibration state; no new public API or runtime behavior is introduced.
struct RotationalQuantizationTestAccess {
    template <typename Space>
    static const std::vector<float>& rotation(const Space& s) {
        return s.get_rotation_matrix();
    }
    template <typename Space>
    static const std::vector<float>& thresholds(const Space& s) {
        return s.get_thresholds();
    }
    template <typename Space>
    static const std::vector<float>& scale(const Space& s) {
        return s.get_scale();
    }
    template <typename Space>
    static const std::vector<float>& minval(const Space& s) {
        return s.get_minval();
    }
    template <typename Space>
    static const std::vector<float>& mean(const Space& s) {
        return s.get_mean();
    }
    template <typename Space>
    static const std::vector<float>& offset(const Space& s) {
        return s.get_offset();
    }
};
}  // namespace hnswlib

using namespace hnswlib;

static void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

static std::vector<std::vector<float>> samples(size_t dim) {
    std::vector<std::vector<float>> result(29, std::vector<float>(dim));
    for (size_t n = 0; n < result.size(); ++n)
        for (size_t d = 0; d < dim; ++d)
            result[n][d] = float(
                std::sin(0.41 * (n + 1) + 0.19 * (d + 2)) *
                    (1.0 + 0.1 * (d % 5)) +
                0.25 * std::cos(0.13 * (n + 7) * (d + 3)) +
                0.07 * d + 0.02 * n);
    return result;
}

static std::vector<float> rotate(const std::vector<float>& input,
                                 const std::vector<float>& r) {
    const size_t dim = input.size();
    std::vector<float> output(dim, 0.0f);
    for (size_t i = 0; i < dim; ++i)
        for (size_t j = 0; j < dim; ++j)
            output[i] += r[i * dim + j] * input[j];
    return output;
}

static void check_rotation(const std::vector<float>& matrix, size_t dim) {
    require(matrix.size() == dim * dim, "rotation matrix missing");
    for (size_t i = 0; i < dim; ++i)
        for (size_t j = 0; j < dim; ++j) {
            double dot = 0.0;
            for (size_t k = 0; k < dim; ++k)
                dot += double(matrix[i * dim + k]) * matrix[j * dim + k];
            require(std::abs(dot - (i == j ? 1.0 : 0.0)) < 0.0002,
                    "random rotation is not orthogonal");
        }
}

static std::vector<uint8_t> code(SpaceInterface<float>& space,
                                 const std::vector<float>& input) {
    std::vector<uint8_t> bytes(space.get_data_size());
    space.quantize(input.data(), bytes.data());
    return bytes;
}

static bool same_codes(const std::vector<uint8_t>& actual,
                       const std::vector<uint8_t>& reference,
                       size_t allowed_different_bytes = 1) {
    if (actual.size() != reference.size()) return false;
    size_t differences = 0;
    for (size_t i = 0; i < actual.size(); ++i)
        differences += actual[i] != reference[i];
    // Scalar reference rotation and SIMD rotation may differ at a rounding
    // boundary. A mismatched *coordinate system* differs in many positions.
    return differences <= allowed_different_bytes;
}

static bool near_vectors(const std::vector<float>& a,
                         const std::vector<float>& b, float tolerance = 0.00001f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::abs(a[i] - b[i]) > tolerance) return false;
    return true;
}

static void check_l2(QuantMode qmode) {
    constexpr size_t dim = 13;  // Also exercise a packed-vector tail.
    const auto training = samples(dim);
    const StorageType storage = toStorageType(qmode);
    SpaceQuantized<float> trained(dim, storage, qmode, OptBinMode::ROTATIONAL,
                                  &training);
    const auto matrix = RotationalQuantizationTestAccess::rotation(trained);
    check_rotation(matrix, dim);

    std::vector<std::vector<float>> rotated;
    for (const auto& vector : training)
        rotated.push_back(rotate(vector, matrix));
    SpaceQuantized<float> reference(dim, storage, qmode, OptBinMode::STANDARD,
                                    &rotated);
    SpaceQuantized<float> fitted(dim, storage, qmode, OptBinMode::ROTATIONAL);
    fitted.fit(training);
    require(RotationalQuantizationTestAccess::rotation(fitted) == matrix,
            "fit and constructor chose different rotations");

    // BIN1 ROTATIONAL must use median thresholds, not the BETTER heuristic.
    if (qmode == QuantMode::BIN1)
        require(near_vectors(RotationalQuantizationTestAccess::thresholds(trained), RotationalQuantizationTestAccess::thresholds(reference)),
                "ROTATIONAL L2 thresholds must be rotated medians");
    else if (qmode == QuantMode::INT4 || qmode == QuantMode::INT8) {
        require(near_vectors(RotationalQuantizationTestAccess::scale(trained), RotationalQuantizationTestAccess::scale(reference)),
                "ROTATIONAL L2 scale calibrated in wrong basis");
        require(near_vectors(RotationalQuantizationTestAccess::minval(trained), RotationalQuantizationTestAccess::minval(reference)),
                "ROTATIONAL L2 range calibrated in wrong basis");
    }

    for (size_t i = 0; i < training.size(); ++i) {
        const auto expected = code(reference, rotated[i]);
        require(same_codes(code(trained, training[i]), expected),
                "ROTATIONAL L2 disagrees with manually rotated reference");
        require(code(fitted, training[i]) == code(trained, training[i]),
                "ROTATIONAL L2 fit disagrees with constructor");
    }

    const std::string file = "rotation-l2-" + std::to_string(int(qmode)) + ".params";
    {
        std::ofstream out(file, std::ios::binary);
        require(static_cast<const SpaceInterface<float>&>(trained).save_quantization_params(out),
                "cannot write rotational L2 parameters");
    }
    SpaceQuantized<float> loaded(dim, storage, qmode, OptBinMode::ROTATIONAL);
    {
        std::ifstream in(file, std::ios::binary);
        require(static_cast<SpaceInterface<float>&>(loaded).load_quantization_params(in),
                "cannot read rotational L2 parameters");
    }
    std::filesystem::remove(file);
    require(code(loaded, training[5]) == code(trained, training[5]),
            "reloaded rotational L2 produces different codes");
}

static void check_ip(QuantMode qmode) {
    constexpr size_t dim = 13;
    const auto training = samples(dim);
    const StorageType storage = toStorageType(qmode);
    SpaceQuantizedIP<float> trained(dim, storage, qmode, OptBinMode::ROTATIONAL,
                                    &training);
    const auto matrix = RotationalQuantizationTestAccess::rotation(trained);
    check_rotation(matrix, dim);

    std::vector<std::vector<float>> rotated;
    for (const auto& vector : training)
        rotated.push_back(rotate(vector, matrix));
    SpaceQuantizedIP<float> reference(dim, storage, qmode, OptBinMode::STANDARD,
                                      &rotated);
    SpaceQuantizedIP<float> fitted(dim, storage, qmode, OptBinMode::ROTATIONAL);
    fitted.fit(training);
    require(RotationalQuantizationTestAccess::rotation(fitted) == matrix,
            "IP fit and constructor chose different rotations");

    for (size_t d = 0; d < dim; ++d)
        require(std::abs(double(RotationalQuantizationTestAccess::mean(trained)[d]) -
                         RotationalQuantizationTestAccess::mean(reference)[d]) < 0.00001,
                "IP mean belongs in rotated coordinate system");
    if (qmode == QuantMode::INT4 || qmode == QuantMode::INT8) {
        require(near_vectors(RotationalQuantizationTestAccess::scale(trained), RotationalQuantizationTestAccess::scale(reference)),
                "ROTATIONAL IP scale calibrated in wrong basis");
        require(near_vectors(RotationalQuantizationTestAccess::offset(trained), RotationalQuantizationTestAccess::offset(reference)),
                "ROTATIONAL IP offset calibrated in wrong basis");
    }
    for (size_t i = 0; i < training.size(); ++i) {
        const auto expected = code(reference, rotated[i]);
        require(same_codes(code(trained, training[i]), expected),
                "ROTATIONAL IP disagrees with manually rotated reference");
        require(code(fitted, training[i]) == code(trained, training[i]),
                "ROTATIONAL IP fit disagrees with constructor");
    }

    const std::string file = "rotation-ip-" + std::to_string(int(qmode)) + ".params";
    {
        std::ofstream out(file, std::ios::binary);
        require(static_cast<const SpaceInterface<float>&>(trained).save_quantization_params(out),
                "cannot write rotational IP parameters");
    }
    SpaceQuantizedIP<float> loaded(dim, storage, qmode, OptBinMode::ROTATIONAL);
    {
        std::ifstream in(file, std::ios::binary);
        require(static_cast<SpaceInterface<float>&>(loaded).load_quantization_params(in),
                "cannot read rotational IP parameters");
    }
    std::filesystem::remove(file);
    require(code(loaded, training[5]) == code(trained, training[5]),
            "reloaded rotational IP produces different codes");
}

int main() {
    try {
        for (QuantMode mode : {QuantMode::BIN1, QuantMode::INT158,
                               QuantMode::INT4, QuantMode::INT8}) {
            check_l2(mode);
            check_ip(mode);
        }
        std::cout << "ROTATIONAL quantization regression passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ROTATIONAL quantization failed: " << e.what() << '\n';
        return 1;
    }
}
