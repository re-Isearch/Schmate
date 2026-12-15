// Controlled comparison of the historical quantizers.
// Deliberately separate from CTest: this is a timing/recall experiment, not a
// correctness assertion. Queries are held out, not copies of indexed vectors.
//
// Usage: ./rotation_comparison [corpus=5000] [queries=100] [k=10] [ef=200] [l2|ip]
// Metrics:
//   oracle/F32: exhaustive search in this codec versus exact FP32 top-k
//   HNSW/F32:   HNSW in this codec versus exact FP32 top-k
//   HNSW/oracle: HNSW versus exhaustive search in this codec (ties matter)
// Times exclude generation and exhaustive-oracle evaluation. Index payload
// bytes exclude HNSW links/metadata, stored FP32, model weights, and mmap.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "hnswlib/hnswlib.h"

using Clock = std::chrono::steady_clock;
using Space = hnswlib::SpaceInterface<float>;
using Neighbors = std::vector<std::vector<size_t>>;

struct Dataset {
    std::vector<std::vector<float>> corpus;
    std::vector<std::vector<float>> queries;
};

static void normalize(std::vector<float>& vector) {
    double squared = 0.0;
    for (float x : vector) squared += double(x) * x;
    const double inv = 1.0 / std::sqrt(squared);
    for (float& x : vector) x = float(x * inv);
}

static Dataset make_dataset(size_t count, size_t nq, size_t dim) {
    std::mt19937 rng(42);
    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    std::uniform_int_distribution<int> cluster_pick(0, 9);
    std::vector<std::vector<float>> centers(10, std::vector<float>(dim));
    for (auto& center : centers)
        for (auto& coordinate : center)
            coordinate = gaussian(rng);

    const auto draw = [&]() {
        const auto& center = centers[size_t(cluster_pick(rng))];
        std::vector<float> result(dim);
        for (size_t j = 0; j < dim; ++j)
            result[j] = center[j] + 0.45f * gaussian(rng);
        normalize(result);
        return result;
    };

    Dataset dataset;
    dataset.corpus.reserve(count);
    dataset.queries.reserve(nq);
    for (size_t i = 0; i < count; ++i) dataset.corpus.push_back(draw());
    // Separate draws, from the same distribution but *not* in the index.
    for (size_t i = 0; i < nq; ++i) dataset.queries.push_back(draw());
    return dataset;
}

static float fp32_distance(const float* a, const float* b,
                           size_t dim, bool ip) {
    double sum = 0;
    if (ip) {
        for (size_t j = 0; j < dim; ++j) sum += double(a[j]) * b[j];
        return float(1.0 - sum); // Normalized vectors: cosine/IP.
    }
    for (size_t j = 0; j < dim; ++j) {
        const double diff = double(a[j]) - b[j];
        sum += diff * diff;
    }
    return float(sum);
}

template <class Distance>
static Neighbors exhaustive(size_t nq, size_t count, size_t k,
                            Distance distance, size_t* kth_ties = nullptr) {
    Neighbors neighbors(nq);
    for (size_t q = 0; q < nq; ++q) {
        std::vector<std::pair<float, size_t>> ranks;
        ranks.reserve(count);
        for (size_t i = 0; i < count; ++i)
            ranks.emplace_back(distance(q, i), i);
        const size_t limit = std::min(count, k + (kth_ties ? 1 : 0));
        std::partial_sort(ranks.begin(), ranks.begin() + limit, ranks.end());
        neighbors[q].reserve(k);
        for (size_t i = 0; i < k; ++i)
            neighbors[q].push_back(ranks[i].second);
        if (kth_ties && ranks[k - 1].first == ranks[k].first)
            ++*kth_ties;
    }
    return neighbors;
}

static double recall(const Neighbors& hits, const Neighbors& truth) {
    size_t matches = 0, expected = 0;
    for (size_t q = 0; q < hits.size(); ++q) {
        for (size_t id : hits[q])
            matches += std::find(truth[q].begin(), truth[q].end(), id)
                       != truth[q].end();
        expected += truth[q].size();
    }
    return expected ? double(matches) / expected : 0.0;
}

// Extract the first depth neighbors of an exhaustive ranking without
// reevaluating distances for every diagnostic candidate-pool size.
static Neighbors prefix(const Neighbors& ranked, size_t depth) {
    Neighbors selected;
    selected.reserve(ranked.size());
    for (const auto& neighbors : ranked) {
        const size_t count = std::min(depth, neighbors.size());
        selected.emplace_back(neighbors.begin(), neighbors.begin() + count);
    }
    return selected;
}

static Neighbors search(hnswlib::HierarchicalNSW<float>& index,
                        const std::vector<std::vector<uint8_t>>& query_codes,
                        size_t k) {
    Neighbors hits(query_codes.size());
    for (size_t q = 0; q < query_codes.size(); ++q) {
        auto queue = index.searchKnn(query_codes[q].data(), k);
        hits[q].resize(queue.size());
        for (size_t pos = queue.size(); pos-- > 0;) {
            hits[q][pos] = size_t(queue.top().second);
            queue.pop();
        }
    }
    return hits;
}

static Neighbors search_fp32(hnswlib::HierarchicalNSW<float>& index,
                             const Dataset& data, size_t k) {
    Neighbors hits(data.queries.size());
    for (size_t q = 0; q < data.queries.size(); ++q) {
        auto queue = index.searchKnn(data.queries[q].data(), k);
        hits[q].resize(queue.size());
        for (size_t pos = queue.size(); pos-- > 0;) {
            hits[q][pos] = size_t(queue.top().second);
            queue.pop();
        }
    }
    return hits;
}

static double millis(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Result {
    std::string name;
    size_t bytes = 0;
    double train_ms = 0, corpus_encode_ms = 0, build_ms = 0;
    double query_encode_us = 0, search_us = 0;
    double oracle_fp32 = 0, hnsw_fp32 = 0, hnsw_oracle = 0;
    double boundary_tie_percent = 0;
    // FP32 top-k coverage within the codec's HNSW top 50/100/200.
    // These are also the recall@k values *after exact FP32 reranking*
    // of the retrieved candidates, provided the original vectors exist.
    double candidate_50 = 0, candidate_100 = 0, candidate_200 = 0;
    // Exhaustive ranking by codec distance, without any graph traversal.
    double exhaustive_50 = 0, exhaustive_100 = 0, exhaustive_200 = 0;
};

struct Mode {
    const char* name;
    hnswlib::QuantMode quant;
    hnswlib::OptBinMode bin;
    hnswlib::StorageType storage;
};

static Result run_fp32(const Dataset& dataset, const Neighbors& exact,
                       size_t dim, size_t k, size_t ef, bool ip) {
    Result r;
    r.name = "FP32 baseline";
    r.bytes = dim * sizeof(float);
    std::unique_ptr<Space> space;
    if (ip) space = std::make_unique<hnswlib::InnerProductSpace>(dim);
    else    space = std::make_unique<hnswlib::L2Space>(dim);
    hnswlib::HierarchicalNSW<float> index(space.get(), dataset.corpus.size(),
                                          16, 200);
    const auto t0 = Clock::now();
    for (size_t i = 0; i < dataset.corpus.size(); ++i)
        index.addPoint(dataset.corpus[i].data(), i);
    const auto t1 = Clock::now();
    index.setEf(std::max(k, ef));
    const auto t2 = Clock::now();
    const auto hits = search_fp32(index, dataset, k);
    const auto t3 = Clock::now();
    r.build_ms = millis(t0, t1);
    r.search_us = 1000.0 * millis(t2, t3) / dataset.queries.size();
    r.oracle_fp32 = 1.0;
    r.hnsw_fp32 = r.hnsw_oracle = recall(hits, exact);
    const auto coverage = [&](size_t candidate_count) {
        const size_t count = std::min(dataset.corpus.size(),
                                      std::max(k, candidate_count));
        return recall(search_fp32(index, dataset, count), exact);
    };
    r.candidate_50 = coverage(50);
    r.candidate_100 = coverage(100);
    r.candidate_200 = coverage(200);
    r.exhaustive_50 = r.exhaustive_100 = r.exhaustive_200 = 1.0;
    return r;
}

static Result run_quant(const Dataset& dataset, const Neighbors& exact,
                        const Mode& mode, size_t dim, size_t k, size_t ef,
                        bool ip) {
    Result r;
    r.name = mode.name;
    const size_t train_count = std::max<size_t>(1, dataset.corpus.size() / 10);
    std::vector<std::vector<float>> training(
        dataset.corpus.begin(), dataset.corpus.begin() + train_count);

    const auto t0 = Clock::now();
    std::unique_ptr<Space> space;
    if (mode.bin == hnswlib::OptBinMode::RABITQ)
        space = std::make_unique<hnswlib::SpaceRaBitQ>(dim, ip);
    else if (ip)
        space = std::make_unique<hnswlib::SpaceQuantizedIP<float>>(
            dim, mode.storage, mode.quant, mode.bin, &training);
    else
        space = std::make_unique<hnswlib::SpaceQuantized<float>>(
            dim, mode.storage, mode.quant, mode.bin, &training);
    const auto t1 = Clock::now();
    r.train_ms = millis(t0, t1);
    r.bytes = space->get_data_size();

    std::vector<std::vector<uint8_t>> corpus_codes(
        dataset.corpus.size(), std::vector<uint8_t>(r.bytes));
    const auto t2 = Clock::now();
    for (size_t i = 0; i < corpus_codes.size(); ++i)
        space->quantize(dataset.corpus[i].data(), corpus_codes[i].data());
    const auto t3 = Clock::now();
    r.corpus_encode_ms = millis(t2, t3);

    std::vector<std::vector<uint8_t>> query_codes(
        dataset.queries.size(), std::vector<uint8_t>(space->get_query_data_size()));
    const auto t4 = Clock::now();
    for (size_t q = 0; q < query_codes.size(); ++q)
        space->quantize_query(dataset.queries[q].data(), query_codes[q].data());
    const auto t5 = Clock::now();
    r.query_encode_us = 1000.0 * millis(t4, t5) / query_codes.size();

    hnswlib::HierarchicalNSW<float> index(space.get(), dataset.corpus.size(),
                                          16, 200);
    const auto t6 = Clock::now();
    for (size_t i = 0; i < corpus_codes.size(); ++i)
        index.addPoint(corpus_codes[i].data(), i);
    const auto t7 = Clock::now();
    r.build_ms = millis(t6, t7);
    index.setEf(std::max(k, ef));

    const auto t8 = Clock::now();
    const auto hits = search(index, query_codes, k);
    const auto t9 = Clock::now();
    r.search_us = 1000.0 * millis(t8, t9) / query_codes.size();

    // Exhaustive search is deliberately outside timed graph/search measurements.
    const auto func = space->get_dist_func();
    const auto* param = space->get_dist_func_param();
    const auto codec_distance = [&](size_t q, size_t i) {
        return func(query_codes[q].data(), corpus_codes[i].data(),
                    const_cast<void*>(param));
    };
    // Retrieve all desired candidate-pool depths with just one exhaustive
    // distance pass per query. Include k+1 so ties at rank k can be checked.
    const size_t oracle_depth =
        std::min(corpus_codes.size(), std::max(k + 1, size_t(200)));
    const auto oracle_candidates = exhaustive(query_codes.size(),
        corpus_codes.size(), oracle_depth, codec_distance);
    const auto oracle = prefix(oracle_candidates, k);

    size_t kth_ties = 0;
    for (size_t q = 0; q < query_codes.size(); ++q) {
        const auto& ranked = oracle_candidates[q];
        if (codec_distance(q, ranked[k-1]) == codec_distance(q, ranked[k]))
            ++kth_ties;
    }
    r.boundary_tie_percent = 100.0 * double(kth_ties) / query_codes.size();
    r.oracle_fp32 = recall(oracle, exact);
    r.hnsw_fp32 = recall(hits, exact);
    r.hnsw_oracle = recall(hits, oracle);
    const auto coverage = [&](size_t candidate_count) {
        const size_t count = std::min(dataset.corpus.size(),
                                      std::max(k, candidate_count));
        return recall(search(index, query_codes, count), exact);
    };
    r.candidate_50 = coverage(50);
    r.candidate_100 = coverage(100);
    r.candidate_200 = coverage(200);

    const auto exhaustive_coverage = [&](size_t candidate_count) {
        return recall(prefix(oracle_candidates,
            std::max(k, candidate_count)), exact);
    };
    r.exhaustive_50 = exhaustive_coverage(50);
    r.exhaustive_100 = exhaustive_coverage(100);
    r.exhaustive_200 = exhaustive_coverage(200);
    return r;
}

static void print_result(const Result& r, size_t dim) {
    const double compression = double(dim * sizeof(float)) / double(r.bytes);
    std::cout << std::left << std::setw(19) << r.name
              << std::right << std::setw(6) << r.bytes
              << std::setw(7) << std::fixed << std::setprecision(1) << compression
              << std::setw(11) << std::setprecision(3) << r.oracle_fp32
              << std::setw(11) << r.hnsw_fp32
              << std::setw(12) << r.hnsw_oracle
              << std::setw(8) << std::setprecision(1) << r.boundary_tie_percent
              << std::setw(9) << std::setprecision(1) << r.train_ms
              << std::setw(9) << r.corpus_encode_ms
              << std::setw(10) << r.build_ms
              << std::setw(10) << r.query_encode_us
              << std::setw(10) << r.search_us << '\n';
}

int main(int argc, char** argv) {
    try {
        const size_t n = argc > 1 ? std::stoull(argv[1]) : 5000;
        const size_t nq = argc > 2 ? std::stoull(argv[2]) : 100;
        const size_t k = argc > 3 ? std::stoull(argv[3]) : 10;
        const size_t ef = argc > 4 ? std::stoull(argv[4]) : 200;
        const std::string metric = argc > 5 ? argv[5] : "l2";
        if (n < 100 || nq < 1 || k < 1 || k >= n || ef < k ||
            (metric != "l2" && metric != "ip"))
            throw std::invalid_argument(
                "Usage: rotation_comparison [N>=100] [queries>=1] [1<=k<N] [ef>=k] [l2|ip]");

        constexpr size_t dim = 384;
        constexpr size_t M = 16, ef_construction = 200;
        (void)M;
        (void)ef_construction;
        const bool ip = metric == "ip";
        std::cout << "Held-out normalized 384D Gaussian-cluster corpus; "
                  << "N=" << n << " queries=" << nq << " k=" << k
                  << " M=16 efConstruction=200 efSearch=" << ef
                  << " metric=" << metric << "\n";
        const auto data = make_dataset(n, nq, dim);
        const auto exact = exhaustive(nq, n, k,
            [&](size_t q, size_t i) {
                return fp32_distance(data.queries[q].data(),
                                     data.corpus[i].data(), dim, ip);
            });

        const std::vector<Mode> modes = {
            {"BIN1 standard", hnswlib::QuantMode::BIN1,
                hnswlib::OptBinMode::STANDARD, hnswlib::StorageType::BIN1},
            {"BIN1 rotational", hnswlib::QuantMode::BIN1,
                hnswlib::OptBinMode::ROTATIONAL, hnswlib::StorageType::BIN1},
            {"BIN1 better", hnswlib::QuantMode::BIN1,
                hnswlib::OptBinMode::BETTER, hnswlib::StorageType::BIN1},
            {"BIN1 residual OLD", hnswlib::QuantMode::BIN1,
                hnswlib::OptBinMode::RESIDUAL_BIN, hnswlib::StorageType::BIN1},
            {"BIN1 RaBitQ v1", hnswlib::QuantMode::BIN1,
                hnswlib::OptBinMode::RABITQ, hnswlib::StorageType::BIN1},
            {"INT158 standard", hnswlib::QuantMode::INT158,
                hnswlib::OptBinMode::STANDARD, hnswlib::StorageType::INT2},
            {"INT158 rotational", hnswlib::QuantMode::INT158,
                hnswlib::OptBinMode::ROTATIONAL, hnswlib::StorageType::INT2},
            {"INT4 standard", hnswlib::QuantMode::INT4,
                hnswlib::OptBinMode::STANDARD, hnswlib::StorageType::INT4},
            {"INT4 rotational", hnswlib::QuantMode::INT4,
                hnswlib::OptBinMode::ROTATIONAL, hnswlib::StorageType::INT4},
            {"INT8 standard", hnswlib::QuantMode::INT8,
                hnswlib::OptBinMode::STANDARD, hnswlib::StorageType::INT8},
            {"INT8 rotational", hnswlib::QuantMode::INT8,
                hnswlib::OptBinMode::ROTATIONAL, hnswlib::StorageType::INT8},
            {"PASS INT4", hnswlib::QuantMode::NONE,
                hnswlib::OptBinMode::PASS, hnswlib::StorageType::INT4},
            {"PASS INT5", hnswlib::QuantMode::NONE,
                hnswlib::OptBinMode::PASS, hnswlib::StorageType::INT5},
            {"PASS INT8", hnswlib::QuantMode::NONE,
                hnswlib::OptBinMode::PASS, hnswlib::StorageType::INT8}
        };

        std::cout << std::left << std::setw(19) << "Mode"
                  << std::right << std::setw(6) << "B/vec"
                  << std::setw(7) << "x"
                  << std::setw(11) << "oracle/F32"
                  << std::setw(11) << "HNSW/F32"
                  << std::setw(12) << "HNSW/oracle"
                  << std::setw(8) << "ties%"
                  << std::setw(9) << "train ms"
                  << std::setw(9) << "enc ms"
                  << std::setw(10) << "build ms"
                  << std::setw(10) << "qenc us"
                  << std::setw(10) << "search us" << '\n';
        std::vector<Result> results;
        results.reserve(1 + modes.size());
        results.push_back(run_fp32(data, exact, dim, k, ef, ip));
        print_result(results.back(), dim);
        for (const Mode& mode : modes) {
            results.push_back(run_quant(data, exact, mode, dim, k, ef, ip));
            print_result(results.back(), dim);
            std::cout.flush();
        }

        std::cout << "\n=== FP32 top-" << k << " candidate coverage / exact reranking ===\n";
        std::cout << std::left << std::setw(19) << "Mode"
                  << std::right << std::setw(12) << "top50"
                  << std::setw(12) << "top100"
                  << std::setw(12) << "top200" << '\n';
        for (const auto& result : results)
            std::cout << std::left << std::setw(19) << result.name
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(12) << result.candidate_50
                      << std::setw(12) << result.candidate_100
                      << std::setw(12) << result.candidate_200 << '\n';
        std::cout << "\n=== Exact codec-distance candidate coverage (NO HNSW) ===\n";
        std::cout << std::left << std::setw(19) << "Mode"
                  << std::right << std::setw(12) << "scan50"
                  << std::setw(12) << "scan100"
                  << std::setw(12) << "scan200" << '\n';
        for (const auto& result : results)
            std::cout << std::left << std::setw(19) << result.name
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(12) << result.exhaustive_50
                      << std::setw(12) << result.exhaustive_100
                      << std::setw(12) << result.exhaustive_200 << '\n';

        std::cout << "Coverage is the fraction of true FP32 top-" << k
                  << " neighbors present in each candidate pool. "
                  << "After exact FP32 reranking, recall@" << k
                  << " equals coverage, assuming no exact-distance ties.\n"
                  << "Top-N HNSW versus scan-N separates graph loss from "
                  << "quantized-estimator loss at the same candidate depth.\n"
                  << "Candidate counts are capped at corpus size, and floored at k. "
                  << "Coverage search and exhaustive scans are excluded "
                  << "from the latency column above.\n";
        std::cout << "\nAll recall values are recall@" << k
                  << " (averaged across held-out queries).\n"
                  << "B/vec is payload only. Search excludes query encoding.\n"
                  << "HNSW/oracle is tie-sensitive, particularly for BIN1.\n"
                  << "Residual OLD is Schmate's historical residual-binary codec, "
                  << "not a reference implementation of the published algorithm.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "rotation_comparison: " << e.what() << '\n';
        return 1;
    }
}
