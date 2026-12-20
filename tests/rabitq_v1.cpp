// One-bit RaBitQ correctness checks, independent of production retrieval.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hnswlib/hnswlib.h"

static void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

static bool near(float actual, double expected, double tolerance=1e-4) {
    return std::abs(double(actual) - expected) <= tolerance;
}

static double norm2(const std::vector<float>& x) {
    double sum = 0.0;
    for (float v : x) sum += double(v) * v;
    return sum;
}

static std::vector<uint8_t> data_code(hnswlib::SpaceInterface<float>& space,
                                      const std::vector<float>& data) {
    std::vector<uint8_t> bytes(space.get_data_size());
    space.quantize(data.data(), bytes.data());
    return bytes;
}

static std::vector<uint8_t> query_code(hnswlib::SpaceInterface<float>& space,
                                       const std::vector<float>& query) {
    std::vector<uint8_t> bytes(space.get_query_data_size());
    space.quantize_query(query.data(), bytes.data());
    return bytes;
}

static float distance(hnswlib::SpaceInterface<float>& space,
                      const std::vector<uint8_t>& query,
                      const std::vector<uint8_t>& data) {
    return space.get_dist_func()(query.data(), data.data(),
                                  space.get_dist_func_param());
}

static void check_contract(size_t dim, bool ip) {
    hnswlib::SpaceRaBitQ space(dim, ip);
    hnswlib::SpaceInterface<float>& base = space;

    require(base.get_data_size() ==
            sizeof(uint32_t) + (dim + 7) / 8 + 2 * sizeof(float),
            "incorrect RaBitQ data payload width");
    require(base.get_query_data_size() == 2 * sizeof(uint32_t) +
            dim * sizeof(float),
            "incorrect RaBitQ asymmetric query width");

    std::vector<float> x(dim);
    for (size_t d=0; d<dim; ++d)
        x[d] = float(0.7 * std::sin(0.23 * (d+1)) +
                     0.2 * std::cos(0.41 * (d+5)));
    const double squared = norm2(x);
    auto data = data_code(base, x);
    auto query = query_code(base, x);

    // Since <sign(Rx), Rx> = ||Rx||_1 and R is orthogonal, RaBitQ's
    // alignment correction must recover ||x||^2 for x against itself.
    require(near(distance(base, query, data),
                 ip ? (1.0 - squared) : 0.0, 0.0002 * (1.0+squared)),
            "RaBitQ must reproduce exact self similarity");

    // Also test non-unit vectors, a reversed vector, and query magnitudes.
    std::vector<float> neg = x;
    for (float& v : neg) v = -v;
    auto reverse_query = query_code(base, neg);
    require(near(distance(base, reverse_query, data),
                 ip ? 1.0+squared : 4.0*squared,
                 0.0003 * (1.0+squared)),
            "RaBitQ must reproduce antipodal similarity");

    std::vector<float> doubled = x;
    for (float& v : doubled) v *= 2.0f;
    auto doubled_query = query_code(base, doubled);
    require(near(distance(base, doubled_query, data),
                 ip ? 1.0 - 2.0*squared : squared,
                 0.0003 * (1.0+squared)),
            "RaBitQ query must retain its magnitude");

    // Graph construction invokes data-data distance; test the proxy path
    // and both call orientations (search sometimes reverses arguments).
    require(near(distance(base, data, data),
                 ip ? 1.0-squared : 0.0,
                 0.0002 * (1.0+squared)),
            "RaBitQ graph proxy must handle data/data");
    require(near(distance(base, data, query),
                 ip ? 1.0-squared : 0.0,
                 0.0003 * (1.0+squared)),
            "RaBitQ estimator must accept reversed argument orientation");

    const std::string file = ip ? "rabitq-ip.params" : "rabitq-l2.params";
    {
        std::ofstream out(file, std::ios::binary);
        require(base.save_quantization_params(out),
                "failed to save RaBitQ transform");
    }
    hnswlib::SpaceRaBitQ loaded(dim, ip);
    {
        std::ifstream in(file, std::ios::binary);
        require(loaded.load_quantization_params(in),
                "failed to reload RaBitQ transform");
    }
    std::remove(file.c_str());
    auto loaded_data = data_code(loaded, x);
    auto loaded_query = query_code(loaded, x);
    require(data == loaded_data && query == loaded_query,
            "RaBitQ reload changes encoded data/query");
}

static void check_hnsw() {
    constexpr size_t dim = 32;
    constexpr size_t n = 48;
    hnswlib::SpaceRaBitQ space(dim, false);
    hnswlib::HierarchicalNSW<float> index(&space, n, 12, 100);

    std::vector<std::vector<float>> values(n, std::vector<float>(dim));
    for (size_t i=0; i<n; ++i) {
        for (size_t j=0; j<dim; ++j)
            values[i][j] = float(0.1 * std::sin(double(i) + j * 0.41) +
                                 0.2 * std::cos(double(i) * 0.13 + j) +
                                 0.02 * i);
        const auto code = data_code(space, values[i]);
        index.addPoint(code.data(), i);
    }
    index.setEf(n);
    const auto query = query_code(space, values[13]);
    auto results = index.searchKnn(query.data(), 3);
    require(!results.empty(), "RaBitQ HNSW returned no results");
    bool found_self = false;
    while (!results.empty()) {
        found_self |= results.top().second == 13;
        results.pop();
    }
    require(found_self, "RaBitQ HNSW failed to retrieve exact stored vector");
}

int main() {
    try {
        for (const size_t dim : {size_t(13), size_t(32), size_t(384)})
            for (const bool ip : {false,true})
                check_contract(dim, ip);
        check_hnsw();
        std::cout << "RaBitQ v1 estimator, persistence and HNSW tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "RaBitQ v1 test failure: " << e.what() << '\n';
        return 1;
    }
}
