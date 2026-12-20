// Regression tests for the separate, experimental learned-centroid RaBitQ
// codec. The existing RBQ1 zero-centroid format remains unchanged.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "hnswlib/hnswlib.h"

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Fn>
static void reject(Fn fn, const char* message) {
    bool threw = false;
    try { fn(); } catch (const std::exception&) { threw = true; }
    require(threw, message);
}

static std::vector<std::vector<float>> sample_data(size_t dim) {
    std::vector<std::vector<float>> data(32, std::vector<float>(dim));
    for (size_t i = 0; i < data.size(); ++i) {
        const float side = i < 16 ? -1.0f : 1.0f;
        data[i][0] = 0.96f * side;
        for (size_t d = 1; d < dim; ++d)
            data[i][d] = 0.018f * float(int((i * 7 + d * 11) % 17) - 8);
        double norm2 = 0;
        for (float v : data[i]) norm2 += double(v) * v;
        for (float& v : data[i]) v /= float(std::sqrt(norm2));
    }
    return data;
}

static std::vector<uint8_t> code_data(hnswlib::SpaceInterface<float>& space,
                                     const std::vector<float>& x) {
    std::vector<uint8_t> out(space.get_data_size());
    space.quantize(x.data(), out.data());
    return out;
}

static std::vector<uint8_t> code_query(hnswlib::SpaceInterface<float>& space,
                                      const std::vector<float>& q) {
    std::vector<uint8_t> out(space.get_query_data_size());
    space.quantize_query(q.data(), out.data());
    return out;
}

static float distance(hnswlib::SpaceInterface<float>& space,
                      const std::vector<uint8_t>& a,
                      const std::vector<uint8_t>& b) {
    return space.get_dist_func()(a.data(), b.data(), space.get_dist_func_param());
}

static void check_contract_and_fit() {
    using Space = hnswlib::SpaceCentroidRaBitQ;
    constexpr size_t D = 15, K = 2;
    Space space(D, K);
    require(space.get_data_size() == 4 + 2 + 4 + (D + 7) / 8 + 8,
            "centroid data bytes differ from benchmark record");
    require(space.get_query_data_size() == 4 + K * (8 + 4 * D),
            "one asymmetric query must be encoded per centroid");

    const auto sample = sample_data(D);
    reject([&] { (void)code_data(space, sample[0]); },
           "coding without fit must fail");
    reject([&] { (void)code_query(space, sample[0]); },
           "query without fit must fail");
    auto too_few = std::vector<std::vector<float>>{sample[0]};
    reject([&] { space.fit(too_few); }, "K centers need at least K samples");
    auto malformed = sample;
    malformed[0].pop_back();
    reject([&] { space.fit(malformed); }, "bad sample width must fail");
    malformed = sample;
    malformed[0][0] = std::numeric_limits<float>::quiet_NaN();
    reject([&] { space.fit(malformed); }, "nonfinite training data must fail");

    space.fit(sample);
    require(space.fitted() && space.centroid_count() == K,
            "K-means must return fitted centers");
    require(space.centroids().size() == K,
            "centroid count mismatch");
    const auto& a = space.centroids()[0];
    const auto& b = space.centroids()[1];
    require(std::abs(a[0] - b[0]) > 1.5f,
            "training should separate clearly disjoint clusters");
    reject([&] { space.fit(sample); }, "refitting live codebook must fail");

    auto x = code_data(space, sample[0]);
    auto y = code_data(space, sample[16]);
    auto q = code_query(space, sample[0]);
    const float own = distance(space, q, x);
    const float other = distance(space, q, y);
    require(std::isfinite(own) && std::isfinite(other) && other > own + 1.0f,
            "asymmetric centered distances must separate distant points");
    require(std::abs(distance(space, x, y) - distance(space, y, x)) < 1e-5f,
            "graph construction proxy must be symmetric");
    require(std::abs(distance(space, q, x) - distance(space, x, q)) < 1e-5f,
            "data/query argument order must not affect scoring");

    auto bad = x;
    bad[0] ^= 0x80;
    reject([&] { (void)distance(space, q, bad); },
           "invalid code marker must not silently score");
    bad = x;
    const uint16_t bad_id = 200;
    std::memcpy(bad.data() + sizeof(uint32_t), &bad_id, sizeof(bad_id));
    reject([&] { (void)distance(space, q, bad); },
           "out-of-range centroid id must be rejected");
}

static void check_persistence() {
    using Space = hnswlib::SpaceCentroidRaBitQ;
    constexpr size_t D = 15;
    const auto sample = sample_data(D);
    Space trained(D, 2);
    trained.fit(sample);
    auto original_data = code_data(trained, sample[0]);
    auto original_query = code_query(trained, sample[16]);
    const float before = distance(trained, original_query, original_data);
    const std::string path = "centroid_rabitq_params.bin";
    {
        std::ofstream out(path, std::ios::binary);
        require(trained.save_quantization_params(out), "saving codebook failed");
    }
    Space loaded(D, 2);
    {
        std::ifstream in(path, std::ios::binary);
        require(loaded.load_quantization_params(in), "loading codebook failed");
    }
    require(loaded.fitted(), "load must activate fitted codebook");
    require(original_data == code_data(loaded, sample[0]) &&
            original_query == code_query(loaded, sample[16]),
            "reopened codebook must produce byte-for-byte identical codes");
    require(std::abs(before - distance(loaded, original_query, original_data)) < 1e-6f,
            "save/load must preserve exact coded distance");

    Space wrong_count(D, 3);
    {
        std::ifstream in(path, std::ios::binary);
        require(!wrong_count.load_quantization_params(in),
                "different K must be rejected");
    }
    Space wrong_dimension(D + 1, 2);
    {
        std::ifstream in(path, std::ios::binary);
        require(!wrong_dimension.load_quantization_params(in),
                "different dimension must be rejected");
    }
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        const uint32_t invalid_magic = 0;
        f.write(reinterpret_cast<const char*>(&invalid_magic), sizeof(invalid_magic));
    }
    Space corrupted(D, 2);
    {
        std::ifstream in(path, std::ios::binary);
        require(!corrupted.load_quantization_params(in),
                "invalid format marker must be rejected");
    }
    std::remove(path.c_str());

    // RBQ1 and CRP2 are distinct even though both use the same residual codec.
    const std::string old_path = "legacy_rabitq_params.bin";
    hnswlib::SpaceRaBitQ old(D, false);
    {
        std::ofstream out(old_path, std::ios::binary);
        require(old.save_quantization_params(out), "legacy reference saving failed");
    }
    Space v2(D, 2);
    {
        std::ifstream in(old_path, std::ios::binary);
        require(!v2.load_quantization_params(in),
                "new codec must not silently interpret legacy RBQ1 parameters");
    }
    std::remove(old_path.c_str());
}

static void check_graph() {
    constexpr size_t D = 15;
    const auto sample = sample_data(D);
    hnswlib::SpaceCentroidRaBitQ space(D, 2);
    space.fit(sample);
    hnswlib::HierarchicalNSW<float> graph(&space, sample.size(), 8, 60);
    for (size_t i = 0; i < sample.size(); ++i) {
        auto coded = code_data(space, sample[i]);
        graph.addPoint(coded.data(), i);
    }
    for (size_t q_id : {size_t(0), size_t(16)}) {
        auto q = code_query(space, sample[q_id]);
        const auto top = graph.searchKnnCloserFirst(q.data(), 3);
        require(!top.empty(), "centroid graph returned zero results");
        const bool same_cluster = (top[0].second < 16) == (q_id < 16);
        require(same_cluster, "centroid graph failed to retrieve correct cluster");
    }
}

int main() {
    check_contract_and_fit();
    check_persistence();
    check_graph();
}
