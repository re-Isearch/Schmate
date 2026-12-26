// RaBitQ-Extended: dimension-aware residual coding and HNSW smoke tests.
// No claim of recall superiority: benchmark against exact FP32 separately.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "unified_hnsw.hpp"

static void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

static bool near(double got, double expected, double tolerance) {
    return std::abs(got - expected) <= tolerance;
}

static double dot(const std::vector<float>& x, const std::vector<float>& y) {
    double sum = 0.0;
    for (size_t d = 0; d < x.size(); ++d)
        sum += double(x[d]) * y[d];
    return sum;
}

static std::vector<uint8_t> code_data(hnswlib::SpaceInterface<float>& space,
                                       const std::vector<float>& x) {
    std::vector<uint8_t> result(space.get_data_size());
    space.quantize(x.data(), result.data());
    return result;
}

static std::vector<uint8_t> code_query(hnswlib::SpaceInterface<float>& space,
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

static void check_contract(size_t dim, bool ip) {
    hnswlib::SpaceRaBitQExtended space(dim, ip);
    hnswlib::SpaceInterface<float>& base = space;
    const size_t count = std::min(dim, size_t(64));
    const size_t rbq_size = sizeof(uint32_t) + (dim + 7) / 8 + 2 * sizeof(float);
    require(base.get_data_size() ==
            sizeof(uint32_t) + rbq_size + sizeof(float) + count * 4,
            "RaBitQ-Extended data width mismatch");
    require(base.get_query_data_size() == 2 * sizeof(uint32_t) +
            dim * sizeof(float), "RaBitQ-Extended query width mismatch");

    std::vector<float> x(dim), y(dim);
    for (size_t d = 0; d < dim; ++d) {
        x[d] = float(0.7 * std::sin(0.23 * (d+1)) +
                     0.2 * std::cos(0.41 * (d+5)));
        y[d] = float(0.5 * std::cos(0.17 * (d+2)) +
                     0.3 * std::sin(0.31 * (d+9)));
    }
    const double squared = dot(x, x);
    auto stored = code_data(base, x);
    auto self = code_query(base, x);
    const double tolerance = 0.0005 * (1.0 + squared);
    require(near(distance(base, self, stored),
                 ip ? 1.0 - squared : 0.0, tolerance),
            "RaBitQ-Extended self similarity failed");
    require(near(distance(base, stored, self),
                 ip ? 1.0 - squared : 0.0, tolerance),
            "RaBitQ-Extended reversed query orientation failed");
    require(near(distance(base, stored, stored),
                 ip ? 1.0 - squared : 0.0, tolerance),
            "RaBitQ-Extended graph proxy self distance failed");

    auto opposite = x;
    for (auto& v : opposite) v = -v;
    require(near(distance(base, code_query(base, opposite), stored),
                 ip ? 1.0 + squared : 4.0 * squared,
                 0.001 * (1.0 + squared)),
            "RaBitQ-Extended antipodal similarity failed");
    auto doubled = x;
    for (auto& v : doubled) v *= 2.0f;
    require(near(distance(base, code_query(base, doubled), stored),
                 ip ? 1.0 - 2.0 * squared : squared,
                 0.001 * (1.0 + squared)),
            "RaBitQ-Extended query magnitude failed");

    // Exercise the data-query estimator against exact FP32 when all residual
    // coordinates fit (D <= 64). Larger D is deliberately not asserted to
    // have a specific error improvement before benchmark evidence exists.
    if (dim <= 64) {
        const double exact_dot = dot(x, y);
        const double exact = ip
            ? 1.0 - exact_dot
            : squared + dot(y, y) - 2.0 * exact_dot;
        const double allowed = 0.002 * (1.0 + squared + dot(y, y));
        require(near(distance(base, code_query(base, y), stored),
                     exact, allowed),
                "Full sparse residuals disagree with exact FP32 distance");
    }

    // Every residual has an actual dimension ID. In particular, IDs must be
    // distinct and in range, preventing the old position/coordinate bug.
    const size_t pair_start = sizeof(uint32_t) + rbq_size + sizeof(float);
    std::vector<bool> used(dim, false);
    for (size_t i = 0; i < count; ++i) {
        uint16_t index = 0;
        std::memcpy(&index, stored.data() + pair_start + i * 4, sizeof(index));
        require(index < dim, "RaBitQ-Extended residual dimension out of range");
        require(!used[index], "RaBitQ-Extended residual dimension repeated");
        used[index] = true;
    }
    // Invalid IDs in a corrupted code must be rejected, not read as query
    // coordinates or silently interpreted as residual positions.
    auto invalid = stored;
    const uint16_t bad_index = static_cast<uint16_t>(dim);
    std::memcpy(invalid.data() + pair_start, &bad_index, sizeof(bad_index));
    bool rejected = false;
    try {
        (void)distance(base, code_query(base, y), invalid);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "RaBitQ-Extended accepted an invalid residual dimension");

    const std::string file = ip ? "rabitq-extended-ip.params" :
                                 "rabitq-extended-l2.params";
    {
        std::ofstream out(file, std::ios::binary);
        require(base.save_quantization_params(out),
                "RaBitQ-Extended parameter save failed");
    }
    hnswlib::SpaceRaBitQExtended loaded(dim, ip);
    {
        std::ifstream in(file, std::ios::binary);
        require(loaded.load_quantization_params(in),
                "RaBitQ-Extended parameter load failed");
    }
    std::remove(file.c_str());
    require(stored == code_data(loaded, x),
            "RaBitQ-Extended data coding differs after reload");
    require(code_query(base, y) == code_query(loaded, y),
            "RaBitQ-Extended query coding differs after reload");

    // The existing RBQ1 params must never be treated as extended params.
    const std::string old_file = "rabitq-base.params";
    hnswlib::SpaceRaBitQ legacy(dim, ip);
    {
        std::ofstream out(old_file, std::ios::binary);
        require(legacy.save_quantization_params(out),
                "Base RaBitQ parameter save failed");
    }
    {
        std::ifstream in(old_file, std::ios::binary);
        hnswlib::SpaceRaBitQExtended incompatible(dim, ip);
        require(!incompatible.load_quantization_params(in),
                "RaBitQ-Extended accepted incompatible RBQ1 parameters");
    }
    std::remove(old_file.c_str());
}

static void check_research_residual_counts() {
    // Nondefault counts are explicit research-only codecs. Production HIX
    // mode 9 always constructs the default count 64 (or D if smaller).
    constexpr size_t D = 13;
    std::vector<float> x(D), y(D);
    for (size_t d = 0; d < D; ++d) {
        x[d] = float(0.7 * std::sin(0.23 * (d+1)) +
                     0.2 * std::cos(0.41 * (d+5)));
        y[d] = float(0.5 * std::cos(0.17 * (d+2)) +
                     0.3 * std::sin(0.31 * (d+9)));
    }
    const double squared = dot(x, x);
    const double exact = squared + dot(y, y) - 2.0 * dot(x, y);
    const size_t rbq_size = sizeof(uint32_t) + (D + 7) / 8 +
                            2 * sizeof(float);
    for (size_t count : {size_t(0), size_t(3), size_t(7),
                         size_t(13), size_t(64)}) {
        hnswlib::SpaceRaBitQExtended space(D, false, count);
        const size_t used = std::min(count, D);
        require(space.get_data_size() ==
                    sizeof(uint32_t) + rbq_size + sizeof(float) + used * 4,
                "Nondefault RaBitQEx residual width incorrect");
        const auto stored = code_data(space, x);
        const auto self = code_query(space, x);
        require(near(distance(space, self, stored), 0.0,
                     0.0005 * (1.0 + squared)),
                "Nondefault RaBitQEx self similarity failed");
        const auto query = code_query(space, y);
        const float got = distance(space, query, stored);
        require(std::isfinite(got), "Nondefault RaBitQEx distance nonfinite");
        if (used == D)
            require(near(got, exact, 0.002 * (1.0 + squared + dot(y, y))),
                    "Full residual-count estimator differs from exact FP32");
    }

    const std::string file = "rabitq-extended-count.params";
    hnswlib::SpaceRaBitQExtended original(D, false, 3);
    {
        std::ofstream out(file, std::ios::binary);
        require(original.save_quantization_params(out),
                "Nondefault RaBitQEx params could not be saved");
    }
    {
        hnswlib::SpaceRaBitQExtended compatible(D, false, 3);
        std::ifstream in(file, std::ios::binary);
        require(compatible.load_quantization_params(in),
                "Matching RaBitQEx residual count rejected");
    }
    {
        hnswlib::SpaceRaBitQExtended incompatible(D, false, 4);
        std::ifstream in(file, std::ios::binary);
        require(!incompatible.load_quantization_params(in),
                "RaBitQEx accepted incompatible stored residual count");
    }
    std::remove(file.c_str());
}

static void check_hnsw() {
    constexpr size_t dim = 32, n = 48;
    hnswlib::SpaceRaBitQExtended space(dim, false);
    hnswlib::HierarchicalNSW<float> index(&space, n, 12, 100);
    std::vector<std::vector<float>> values(n, std::vector<float>(dim));
    for (size_t i = 0; i < n; ++i) {
        for (size_t d = 0; d < dim; ++d)
            values[i][d] = float(0.1 * std::sin(double(i) + d * 0.41) +
                                 0.2 * std::cos(double(i) * 0.13 + d) +
                                 0.02 * i);
        const auto data = code_data(space, values[i]);
        index.addPoint(data.data(), i);
    }
    index.setEf(n);
    const auto query = code_query(space, values[13]);
    auto results = index.searchKnn(query.data(), 3);
    require(!results.empty(), "RaBitQ-Extended HNSW returned no results");
    bool found_self = false;
    while (!results.empty()) {
        found_self |= results.top().second == 13;
        results.pop();
    }
    require(found_self, "RaBitQ-Extended HNSW failed to retrieve itself");
}

static void check_unified_index() {
    using namespace hnswlib;
    constexpr size_t D = 24, N = 32;
    const std::string path = "rabitq_extended.hix";
    UnifiedIndexMeta meta(D, 64, Metric::L2, QuantMode::BIN1,
                          OptBinMode::RABITQ_EXTENDED, StorageType::BIN1,
                          false, 8, 80);
    meta.setIdentifer("rabitq-experiment");

    require(string_to_bin_mode("RaBitQEx") == OptBinMode::RABITQ_EXTENDED,
            "RaBitQEx mode name not recognized");
    require(bin_mode_to_string(OptBinMode::RABITQ_EXTENDED) == "RaBitQEx",
            "RaBitQEx string round-trip not stable");
    SpecificationString spec("L2-Binary-RaBitQEx");
    require(std::string(spec) == "L2-Binary-RaBitQEx",
            "RaBitQEx specification did not round-trip");
    require(spec.mode_ == OptBinMode::RABITQ_EXTENDED &&
            spec.quantization_ == QuantMode::BIN1 &&
            spec.storage_type_ == StorageType::BIN1,
            "RaBitQEx specification parsing failed");

    std::vector<std::vector<float>> values(N, std::vector<float>(D));
    for (size_t i = 0; i < N; ++i)
        for (size_t d = 0; d < D; ++d)
            values[i][d] = float(0.5 * std::sin(i * 0.3 + d * 0.2) +
                                 0.1 * std::cos(i + d));

    std::vector<uint8_t> saved;
    {
        UnifiedIndex index(meta);
        for (size_t i = 0; i < N; ++i)
            index.addPoint(values[i].data(), i);
        index.setEf(N);
        auto found = index.searchKnnCloserFirst(values[11].data(), 3);
        require(!found.empty() && found.front().second == 11,
                "live RaBitQEx index did not retrieve itself");
        saved = index.copy_packed_record(11);
        require(saved.size() == index.get_data_size(),
                "RaBitQEx packed-record width changed");
        require(index.saveIndex(path), "cannot save RaBitQEx HIX");
    }
    {
        UnifiedIndex reopened(meta);
        reopened.require_compatible_index(path);
        require(reopened.loadIndex(path, true), "cannot reload RaBitQEx HIX");
        require(reopened.getCurrentElementCount() == N,
                "RaBitQEx HIX lost elements");
        require(reopened.copy_packed_record(11) == saved,
                "RaBitQEx HIX changed stored payload");
        reopened.setEf(N);
        auto found = reopened.searchKnnCloserFirst(values[11].data(), 3);
        require(!found.empty() && found.front().second == 11,
                "reloaded RaBitQEx index did not retrieve itself");
    }
    // HIX metadata must never let a base RBQ1 index load extended records.
    {
        auto wrong = meta;
        wrong.bin_mode_ = OptBinMode::RABITQ;
        UnifiedIndex incompatible(wrong);
        bool rejected = false;
        try {
            incompatible.require_compatible_index(path);
        } catch (const std::exception&) {
            rejected = true;
        }
        require(rejected, "RaBitQEx HIX accepted an incompatible RBQ1 mode");
    }
    std::remove(path.c_str());
}

int main() {
    try {
        for (size_t dim : {size_t(13), size_t(32), size_t(384)})
            for (bool ip : {false,true})
                check_contract(dim, ip);
        check_hnsw();
        check_unified_index();
        check_research_residual_counts();
        std::cout << "RaBitQ-Extended codec, persistence and HNSW tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "RaBitQ-Extended test failure: " << e.what() << '\n';
        return 1;
    }
}
