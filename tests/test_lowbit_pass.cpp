// Signed integer PASS regression for normalized SBERT embeddings.
// Exercises real packers, native distance callbacks, UnifiedIndex query-energy
// calibration, HIX persistence, and rejection of the obsolete codec version.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "unified_hnsw.hpp"

using namespace hnswlib;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static bool near(double a, double b, double eps = 0.0001) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

static std::vector<float> embedding(size_t dim) {
    std::vector<float> out(dim);
    for (size_t i = 0; i < dim; ++i)
        out[i] = std::sin(0.137 * double(i + 1)) +
                 0.57 * std::cos(0.071 * double(i + 5));
    normalize_l2(out.data(), dim);
    return out;
}

static std::vector<uint8_t> encode(StorageType type, const std::vector<float>& input) {
    const size_t bits = IntStorage::bits_per_element(type);
    const size_t bytes = (input.size() * bits + 7) / 8;
    std::vector<uint8_t> coded(bytes + 3, 0xa5);
    IntStorage::quantize(type, input.data(), coded.data(), input.size());
    require(coded[bytes] == 0xa5 && coded[bytes + 1] == 0xa5 &&
            coded[bytes + 2] == 0xa5, "packed vector buffer overrun");
    coded.resize(bytes);
    return coded;
}

// Independent bit-stream decoder (including byte-straddling components).
static int signed_component(const std::vector<uint8_t>& code, int bits, size_t i) {
    const size_t bit = i * size_t(bits), byte = bit / 8;
    const unsigned offset = unsigned(bit % 8);
    const uint32_t mask = (1u << bits) - 1;
    uint32_t value = uint32_t(code[byte]) >> offset;
    if (offset + unsigned(bits) > 8)
        value |= uint32_t(code[byte + 1]) << (8 - offset);
    value &= mask;
    return (value & (1u << (bits - 1)))
        ? int(value) - (1 << bits) : int(value);
}

static void test_encoding(StorageType type, size_t dim) {
    const int bits = int(IntStorage::bits_per_element(type));
    const auto a = embedding(dim);
    auto opposite = a;
    for (float& x : opposite) x = -x;
    const auto qa = encode(type, a);
    const auto qb = encode(type, opposite);

    std::vector<double> as_double(a.begin(), a.end());
    std::vector<uint8_t> from_double(qa.size());
    IntStorage::quantize(type, as_double.data(), from_double.data(), dim);
    require(from_double == qa, "float and double PASS encoding disagree");

    std::vector<float> unpacked(dim);
    IntStorage::unpack(type, qa.data(), unpacked.data(), dim);
    const double scale = IntStorage::signed_scale(bits, dim);
    const int max_code = (1 << (bits - 1)) - 1;
    const int min_code = (bits == 4) ? -8 : -max_code;
    double raw_energy = 0, raw_dot = 0, decoded_l2 = 0;
    size_t negatives = 0, positives = 0, nonzero = 0;

    for (size_t i = 0; i < dim; ++i) {
        const int x = signed_component(qa, bits, i);
        const int y = signed_component(qb, bits, i);
        const int expected = int(std::round(std::clamp(
            double(a[i]) * scale, double(min_code), double(max_code))));
        const int expected_opposite = int(std::round(std::clamp(
            double(opposite[i]) * scale, double(min_code), double(max_code))));
        require(x == expected && y == expected_opposite,
                "packed bits differ from signed fixed-point contract");
        if (bits != 4) require(y == -x, "sign inversion did not survive quantization");
        require(near(unpacked[i], double(x) / scale, 0.000001),
                "signed unpack has incorrect scale or sign");
        negatives += x < 0; positives += x > 0; nonzero += x != 0;
        raw_energy += double(x) * x;
        raw_dot += double(x) * y;
        const double delta = double(x - y) / scale;
        decoded_l2 += delta * delta;
    }
    require(nonzero > 0, "normalized embedding quantized entirely to zero");
    if (dim >= 65)
        require(negatives > 0 && positives > 0, "normalized embedding lost a sign");

    SpaceQuantizedIP<float> ip(dim, type, QuantMode::NONE, OptBinMode::PASS);
    SpaceQuantized<float> l2(dim, type, QuantMode::NONE, OptBinMode::PASS);
    require(ip.get_data_size() == qa.size() && l2.get_data_size() == qa.size(),
            "HNSW vector layout is not tightly packed");
    require(ip.supports_query_energy(), "low-bit PASS missing query-energy support");
    require(near(ip.query_energy(qa.data()), raw_energy, 0),
            "query energy differs from signed packed dot product");
    const auto ip_fn = ip.get_dist_func();
    const float native = ip_fn(qa.data(), qb.data(), ip.get_dist_func_param());
    require(near(native, 1.0 - raw_dot / ip.reference_energy, 0.0002),
            "native PASS inner product decoded incorrectly");
    const float l2_distance = l2.get_dist_func()(qa.data(), qb.data(),
                                                  l2.get_dist_func_param());
    require(near(l2_distance, decoded_l2, 0.0001),
            "PASS squared L2 uses wrong bit width or ignores fixed-point scale");

    if (dim == 384 || dim == 768) {
        UnifiedIndexMeta meta(dim, 8, Metric::IP, QuantMode::NONE, OptBinMode::PASS,
                              type, false, 4, 40);
        meta.storage_mode_ = VectorStorageMode::DISABLED;
        UnifiedIndex index(meta);
        index.addPoint(a.data(), 7);
        index.addPoint(opposite.data(), 8);
        index.setEf(8);
        const auto hits = index.searchKnnCloserFirst(a.data(), 2, false);
        require(hits.size() == 2 && hits[0].second == 7 && hits[1].second == 8,
                "signed PASS did not retrieve the matching vector first");
        const double expected_opposite_distance = 1.0 - raw_dot / raw_energy;
        require(near(hits[0].first, 0.0, 0.0002) &&
                near(hits[1].first, expected_opposite_distance, 0.0002),
                "query-energy scores differ from signed decoded dot products");

        const std::string filename = "lowbit-" + std::to_string(bits) +
                                     "-" + std::to_string(dim) + ".hix";
        require(index.saveIndex(filename), "cannot save low-bit HIX");
        UnifiedIndex reloaded(meta);
        require(reloaded.loadIndex(filename), "cannot reload low-bit HIX");
        const auto persisted = reloaded.searchKnnCloserFirst(a.data(), 2, false);
        require(persisted.size() == 2 && persisted[0].second == 7 &&
                persisted[1].second == 8 &&
                near(persisted[0].first, hits[0].first, 0.0002) &&
                near(persisted[1].first, hits[1].first, 0.0002),
                "reloaded low-bit HIX changed scores or ordering");
        std::filesystem::remove(filename);
    }
}

// Model-independent recall floor against exact FP32 dot products. The corpus
// and queries are unrelated, normalized pseudo-Gaussian vectors so this checks
// meaningful ranking beyond exact-match vs opposite-vector tests.
static void test_fp32_reference_recall() {
    constexpr size_t dim = 384, count = 96, query_count = 24, k = 5;
    uint32_t state = 0x9e3779b9u;
    const auto sample = [&]() {
        double sum = 0;
        for (int j = 0; j < 12; ++j) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            sum += double(state & 0xffffu) / 65536.0;
        }
        return float(sum - 6.0);
    };
    std::vector<std::vector<float>> corpus(count, std::vector<float>(dim));
    std::vector<std::vector<float>> queries(query_count, std::vector<float>(dim));
    for (auto& vector : corpus) {
        for (float& x : vector) x = sample();
        normalize_l2(vector.data(), dim);
    }
    for (auto& vector : queries) {
        for (float& x : vector) x = sample();
        normalize_l2(vector.data(), dim);
    }

    std::vector<std::vector<size_t>> reference(query_count);
    for (size_t qi = 0; qi < query_count; ++qi) {
        std::vector<std::pair<double, size_t>> ranks;
        for (size_t i = 0; i < count; ++i) {
            double dot = 0;
            for (size_t j = 0; j < dim; ++j)
                dot += double(queries[qi][j]) * corpus[i][j];
            ranks.emplace_back(-dot, i);
        }
        std::partial_sort(ranks.begin(), ranks.begin() + k, ranks.end());
        for (size_t j = 0; j < k; ++j) reference[qi].push_back(ranks[j].second);
    }

    for (auto type : {StorageType::INT2, StorageType::INT3, StorageType::INT4,
                      StorageType::INT5, StorageType::INT6, StorageType::INT8}) {
        const int bits = int(IntStorage::bits_per_element(type));
        std::vector<std::vector<uint8_t>> codes;
        for (const auto& vector : corpus) codes.push_back(encode(type, vector));
        size_t overlap = 0;
        for (size_t qi = 0; qi < query_count; ++qi) {
            const auto code = encode(type, queries[qi]);
            std::vector<std::pair<double, size_t>> ranks;
            for (size_t i = 0; i < count; ++i) {
                double dot = 0;
                for (size_t j = 0; j < dim; ++j)
                    dot += double(signed_component(code, bits, j)) *
                           signed_component(codes[i], bits, j);
                ranks.emplace_back(-dot, i);
            }
            std::partial_sort(ranks.begin(), ranks.begin() + k, ranks.end());
            for (size_t j = 0; j < k; ++j)
                overlap += std::find(reference[qi].begin(), reference[qi].end(),
                                     ranks[j].second) != reference[qi].end();
        }
        const double recall = double(overlap) / double(query_count * k);
        const double floor = bits == 2 ? 0.20 : bits == 3 ? 0.35 :
                             bits == 4 ? 0.45 : bits == 5 ? 0.65 :
                             bits == 6 ? 0.75 : 0.85;
        if (recall < floor)
            std::cerr << "Low-bit " << bits << " recall@5=" << recall
                      << " (minimum " << floor << ")\\n";
        require(recall >= floor, "low-bit PASS lost FP32-neighbor ranking signal");
    }
}

static void test_obsolete_hix_version() {
    UnifiedIndexMeta meta(16, 8, Metric::IP);
    std::ofstream out("version3.hix", std::ios::binary);
    require(meta.save(out), "cannot write HIX metadata");
    out.close();

    std::fstream file("version3.hix", std::ios::binary | std::ios::in | std::ios::out);
    file.seekg(sizeof(uint32_t));
    char version = 0;
    file.read(&version, 1);
    require(version == 3, "new indexes must use HIX v3");
    version = 2;
    file.seekp(sizeof(uint32_t));
    file.write(&version, 1);
    file.close();

    std::ifstream legacy("version3.hix", std::ios::binary);
    UnifiedIndexMeta check;
    bool rejected = false;
    try {
        check.load(legacy);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("Obsolete") != std::string::npos;
    }
    require(rejected, "obsolete HIX v2 was not rejected as requiring reindex");
    std::filesystem::remove("version3.hix");
}

int main() {
    try {
        for (auto type : {StorageType::INT2, StorageType::INT3, StorageType::INT4,
                          StorageType::INT5, StorageType::INT6, StorageType::INT8}) {
            for (size_t dim : {size_t(1), size_t(2), size_t(3), size_t(7),
                               size_t(9), size_t(65), size_t(383), size_t(384),
                               size_t(385), size_t(768), size_t(1024)})
                test_encoding(type, dim);
        }
        test_fp32_reference_recall();
        test_obsolete_hix_version();
        std::cout << "Signed PASS low-bit regressions passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Signed PASS low-bit regression failed: " << error.what() << '\n';
        return 1;
    }
}
