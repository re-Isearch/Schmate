// Manual recall/scale benchmark for the experimental one-bit RaBitQ space.
//
// Usage:
//   ./rabitq_scale [N=100000] [Q=50] [k=10] [efSearch=400]
//                  [candidates=200] [l2|ip] [rabitq|fp32]
//                  [base.fvecs query.fvecs] [--diagnose]
//
// With no input files, uses held-out normalized 384D Gaussian clusters.
// With both files, reads at most N and Q records respectively, and L2-normalizes
// all vectors (including held-out queries) before evaluation.
//
// Deliberately separate from CTest: no fixed pass/fail recall threshold here.
// All timings exclude input generation, exact-FP32 truth, and index construction.
// Reported peak RSS includes original FP32 inputs retained for oracle/rerank.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__) || defined(__unix__)
#include <sys/resource.h>
#endif

#include "hnswlib/hnswlib.h"

using Clock = std::chrono::steady_clock;
using Space = hnswlib::SpaceInterface<float>;
using Neighbors = std::vector<std::vector<size_t>>;

struct Options {
    size_t n = 100000;
    size_t nq = 50;
    size_t k = 10;
    size_t ef = 400;
    size_t candidates = 200;
    bool ip = false;
    bool rabitq = true;
    bool diagnose = false;
    std::string base_file, query_file;
};

struct Matrix {
    size_t dim = 0;
    size_t count = 0;
    std::vector<float> values;

    const float* row(size_t i) const {
        return values.data() + i * dim;
    }
    float* row(size_t i) {
        return values.data() + i * dim;
    }
};

struct Dataset {
    Matrix base, queries;
    bool real_embeddings = false;
};

static void normalize(float* x, size_t dim) {
    double squared = 0;
    for (size_t j = 0; j < dim; ++j)
        squared += double(x[j]) * x[j];
    if (!(squared > 0) || !std::isfinite(squared))
        throw std::invalid_argument("zero or non-finite vector cannot be normalized");
    const double inv = 1.0 / std::sqrt(squared);
    for (size_t j = 0; j < dim; ++j)
        x[j] = static_cast<float>(x[j] * inv);
}

static Matrix read_fvecs(const std::string& path, size_t limit,
                         size_t expected_dim = 0) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open .fvecs: " + path);
    Matrix result;
    result.dim = expected_dim;
    for (size_t i = 0; i < limit; ++i) {
        int32_t record_dim = 0;
        if (!input.read(reinterpret_cast<char*>(&record_dim), sizeof(record_dim)))
            throw std::runtime_error("not enough vectors in .fvecs: " + path);
        if (record_dim <= 0 || record_dim > 65536)
            throw std::runtime_error("invalid .fvecs vector dimension: " + path);
        if (result.dim == 0) result.dim = size_t(record_dim);
        if (size_t(record_dim) != result.dim)
            throw std::runtime_error(".fvecs vector dimension mismatch: " + path);
        if (i == 0) {
            if (limit > std::numeric_limits<size_t>::max() / result.dim)
                throw std::length_error(".fvecs storage size overflows");
            result.values.resize(limit * result.dim);
        }
        float* output = result.values.data() + i * result.dim;
        if (!input.read(reinterpret_cast<char*>(output),
                        result.dim * sizeof(float)))
            throw std::runtime_error("truncated .fvecs vector: " + path);
        normalize(output, result.dim);
        ++result.count;
    }
    return result;
}

static Dataset make_dataset(const Options& cfg) {
    Dataset dataset;
    if (!cfg.base_file.empty()) {
        dataset.base = read_fvecs(cfg.base_file, cfg.n);
        dataset.queries = read_fvecs(cfg.query_file, cfg.nq, dataset.base.dim);
        dataset.real_embeddings = true;
        return dataset;
    }

    constexpr size_t dim = 384;
    std::mt19937 rng(42);
    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    std::uniform_int_distribution<int> cluster_pick(0, 9);
    std::vector<std::vector<float>> centers(10, std::vector<float>(dim));
    for (auto& center : centers)
        for (auto& coordinate : center)
            coordinate = gaussian(rng);

    // Keep base prefixes AND held-out query prefixes fixed across N.
    // Previously, changing N also advanced the RNG before query generation.
    std::mt19937 query_rng(424242);
    std::normal_distribution<float> query_gaussian(0.0f, 1.0f);
    std::uniform_int_distribution<int> query_cluster_pick(0, 9);
    const auto generate = [&](Matrix& matrix, size_t count,
                              std::mt19937& engine,
                              std::normal_distribution<float>& normal,
                              std::uniform_int_distribution<int>& pick) {
        matrix.dim = dim;
        matrix.count = count;
        matrix.values.resize(count * dim);
        for (size_t i = 0; i < count; ++i) {
            const auto& center = centers[size_t(pick(engine))];
            float* output = matrix.row(i);
            for (size_t j = 0; j < dim; ++j)
                output[j] = center[j] + 0.45f * normal(engine);
            normalize(output, dim);
        }
    };
    generate(dataset.base, cfg.n, rng, gaussian, cluster_pick);
    generate(dataset.queries, cfg.nq, query_rng,
             query_gaussian, query_cluster_pick);
    return dataset;
}

static float fp32_distance(const float* x, const float* y,
                           size_t dim, bool ip) {
    double sum = 0;
    if (ip) {
        for (size_t j = 0; j < dim; ++j)
            sum += double(x[j]) * y[j];
        return float(1.0 - sum);
    }
    for (size_t j = 0; j < dim; ++j) {
        const double diff = double(x[j]) - y[j];
        sum += diff * diff;
    }
    return float(sum);
}

static Neighbors exact_truth(const Dataset& dataset, size_t k, bool ip) {
    Neighbors truth(dataset.queries.count);
    using Entry = std::pair<float, size_t>;
    for (size_t q = 0; q < dataset.queries.count; ++q) {
        std::priority_queue<Entry> best;
        const float* query = dataset.queries.row(q);
        for (size_t i = 0; i < dataset.base.count; ++i) {
            const Entry item{fp32_distance(query, dataset.base.row(i),
                                           dataset.base.dim, ip), i};
            if (best.size() < k) best.push(item);
            else if (item < best.top()) {
                best.pop();
                best.push(item);
            }
        }
        auto& ids = truth[q];
        ids.resize(k);
        for (size_t j = k; j-- > 0;) {
            ids[j] = best.top().second;
            best.pop();
        }
    }
    return truth;
}

static size_t matches(const std::vector<size_t>& selected,
                      const std::vector<size_t>& exact) {
    size_t count = 0;
    for (size_t id : selected)
        count += std::find(exact.begin(), exact.end(), id) != exact.end();
    return count;
}

static double elapsed_us(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

static double peak_rss_gib() {
#if defined(__APPLE__) || defined(__unix__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#if defined(__APPLE__)
    const double bytes = double(usage.ru_maxrss);
#else
    const double bytes = double(usage.ru_maxrss) * 1024.0;
#endif
    return bytes / (1024.0 * 1024.0 * 1024.0);
#else
    return 0;
#endif
}


// Expensive diagnosis, deliberately excluded from production-like query times.
// It compares the *exact RaBitQ metric* with HNSW at multiple candidate depths
// while reusing the SAME prebuilt graph and the SAME held-out queries.
static void run_diagnostics(
    const Options& cfg, const Dataset& data, const Neighbors& truth,
    Space& space, hnswlib::HierarchicalNSW<float>& index,
    const std::vector<uint8_t>& corpus_codes) {

    const size_t n = data.base.count;
    const size_t nq = data.queries.count;
    const size_t width = space.get_data_size();

    std::vector<size_t> pools;
    for (size_t multiplier : {size_t(1), size_t(5), size_t(25)}) {
        const size_t pool = cfg.candidates > n / multiplier
            ? n : cfg.candidates * multiplier;
        if (pools.empty() || pool > pools.back())
            pools.push_back(pool);
    }
    const size_t max_pool = pools.back();
    const auto distance = space.get_dist_func();
    void* const parameter = space.get_dist_func_param();
    using Entry = std::pair<float, size_t>; // ordered by distance, then ID

    std::vector<size_t> scan_correct(pools.size(), 0);
    std::vector<size_t> graph_correct(pools.size(), 0);
    std::vector<size_t> graph_oracle_correct(pools.size(), 0);
    std::vector<double> graph_search_us(pools.size(), 0.0);
    size_t codec_topk_correct = 0;

    std::vector<uint8_t> query_code(space.get_query_data_size());

    std::cout << "\nDiagnostic scan: " << nq << " queries x " << n
              << " codes, maximum candidate depth=" << max_pool
              << " (excluded from all QPS/latency measurements above)\n"
              << std::flush;
    const auto diag_start = Clock::now();
    for (size_t q = 0; q < nq; ++q) {
        space.quantize_query(data.queries.row(q), query_code.data());

        std::priority_queue<Entry> heap;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* code = corpus_codes.data() + i * width;
            const Entry item{distance(query_code.data(), code, parameter), i};
            if (heap.size() < max_pool)
                heap.push(item);
            else if (item < heap.top()) {
                heap.pop();
                heap.push(item);
            }
        }

        // Sorted exact RaBitQ ranking, allowing one pass for all pool depths.
        std::vector<Entry> oracle(heap.size());
        for (size_t j = oracle.size(); j-- > 0;) {
            oracle[j] = heap.top();
            heap.pop();
        }
        std::vector<size_t> oracle_topk;
        oracle_topk.reserve(cfg.k);
        for (size_t j = 0; j < cfg.k; ++j)
            oracle_topk.push_back(oracle[j].second);
        codec_topk_correct += matches(oracle_topk, truth[q]);

        for (size_t p = 0; p < pools.size(); ++p) {
            const size_t depth = pools[p];
            // Avoid overflow and keep a 2:1 traversal/candidate ratio.
            const size_t requested_ef = depth > n / 2 ? n : 2 * depth;
            const size_t search_ef = std::max(cfg.ef, requested_ef);
            index.setEf(search_ef);

            std::vector<size_t> oracle_ids;
            oracle_ids.reserve(depth);
            for (size_t j = 0; j < depth; ++j)
                oracle_ids.push_back(oracle[j].second);
            scan_correct[p] += matches(oracle_ids, truth[q]);

            const auto start = Clock::now();
            auto candidates = index.searchKnn(query_code.data(), depth);
            std::vector<Entry> graph;
            graph.reserve(depth);
            while (!candidates.empty()) {
                graph.push_back(candidates.top());
                candidates.pop();
            }
            std::sort(graph.begin(), graph.end());
            const auto end = Clock::now();

            graph_search_us[p] += elapsed_us(start, end);
            std::vector<size_t> graph_ids;
            graph_ids.reserve(graph.size());
            for (const Entry& entry : graph)
                graph_ids.push_back(entry.second);
            graph_correct[p] += matches(graph_ids, truth[q]);

            std::vector<size_t> graph_topk;
            graph_topk.reserve(cfg.k);
            for (size_t j = 0; j < std::min(cfg.k, graph_ids.size()); ++j)
                graph_topk.push_back(graph_ids[j]);
            graph_oracle_correct[p] += matches(graph_topk, oracle_topk);
        }
    }
    const auto diag_end = Clock::now();

    std::cout << "Exact RaBitQ codec top-" << cfg.k << " / FP32 top-"
              << cfg.k << " recall="
              << double(codec_topk_correct) / (nq * cfg.k) << '\n'
              << "pool     efSearch   scan/FP32    HNSW/FP32    HNSW/codecTopK"
              << "   graph search ms/q\n";
    for (size_t p = 0; p < pools.size(); ++p) {
        const size_t depth = pools[p];
        const size_t requested_ef = depth > n / 2 ? n : 2 * depth;
        const size_t search_ef = std::max(cfg.ef, requested_ef);
        std::cout << std::right << std::setw(6) << depth
                  << std::setw(12) << search_ef
                  << std::setw(13) << double(scan_correct[p]) / (nq * cfg.k)
                  << std::setw(13) << double(graph_correct[p]) / (nq * cfg.k)
                  << std::setw(18) << double(graph_oracle_correct[p]) / (nq * cfg.k)
                  << std::setw(20) << graph_search_us[p] / nq / 1000.0
                  << '\n';
    }
    std::cout << "Diagnostic scan+sweep seconds="
              << elapsed_us(diag_start, diag_end) / 1e6 << '\n'
              << "scan/FP32 and HNSW/FP32 are exact-FP32-rescored recall@"
              << cfg.k << " ceilings from each candidate pool. "
              << "At each pool, efSearch=max(configuredEf,2*pool). "
              << "These are diagnostic sweeps, not concurrent QPS results. "
              << "Query set is N-independent for synthetic data.\n";
}

static Options parse(int argc, char** argv) {
    Options cfg;
    if (argc > 1 && std::string(argv[argc - 1]) == "--diagnose") {
        cfg.diagnose = true;
        --argc;
    }
    if (argc > 10)
        throw std::invalid_argument("too many arguments (see file usage)");
    if (argc > 1) cfg.n = std::stoull(argv[1]);
    if (argc > 2) cfg.nq = std::stoull(argv[2]);
    if (argc > 3) cfg.k = std::stoull(argv[3]);
    if (argc > 4) cfg.ef = std::stoull(argv[4]);
    if (argc > 5) cfg.candidates = std::stoull(argv[5]);
    if (argc > 6) {
        const std::string metric = argv[6];
        if (metric != "l2" && metric != "ip")
            throw std::invalid_argument("metric must be l2 or ip");
        cfg.ip = metric == "ip";
    }
    if (argc > 7) {
        const std::string mode = argv[7];
        if (mode != "rabitq" && mode != "fp32")
            throw std::invalid_argument("mode must be rabitq or fp32");
        cfg.rabitq = mode == "rabitq";
    }
    if (argc > 8) cfg.base_file = argv[8];
    if (argc > 9) cfg.query_file = argv[9];
    if (cfg.base_file.empty() != cfg.query_file.empty())
        throw std::invalid_argument("supply both base.fvecs and query.fvecs");
    if (cfg.n < 100 || cfg.nq == 0 || cfg.k == 0 || cfg.k > cfg.n ||
        cfg.candidates < cfg.k || cfg.candidates > cfg.n || cfg.ef < cfg.k)
        throw std::invalid_argument("require N>=100, Q>=1, 1<=k<=candidates<=N, ef>=k");
    return cfg;
}

int main(int argc, char** argv) {
    try {
        const Options cfg = parse(argc, argv);
        const Dataset data = make_dataset(cfg);
        const size_t dim = data.base.dim;
        const size_t n = data.base.count;
        const size_t nq = data.queries.count;
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Dataset=" << (data.real_embeddings ? "fvecs" : "10-cluster synthetic")
                  << " normalized=true N=" << n << " Q=" << nq
                  << " dim=" << dim << " metric=" << (cfg.ip ? "ip" : "l2")
                  << " mode=" << (cfg.rabitq ? "rabitq" : "fp32")
                  << " k=" << cfg.k << " candidates=" << cfg.candidates
                  << " efSearch=" << cfg.ef
                  << " effectiveEf>=" << std::max(cfg.ef, cfg.candidates)
                  << " M=16 efConstruction=200"
                   << " diagnose=" << (cfg.diagnose ? "true" : "false")
                   << " querySeed=" << (data.real_embeddings ? "from-fvecs" : "424242")
                   << "\n";

        const auto truth_start = Clock::now();
        const Neighbors truth = exact_truth(data, cfg.k, cfg.ip);
        const auto truth_end = Clock::now();
        std::cout << "FP32 exact truth time s="
                  << elapsed_us(truth_start, truth_end) / 1e6
                  << " (excluded from query timings)\n" << std::flush;

        std::unique_ptr<Space> space;
        if (cfg.rabitq)
            space = std::make_unique<hnswlib::SpaceRaBitQ>(dim, cfg.ip);
        else if (cfg.ip)
            space = std::make_unique<hnswlib::InnerProductSpace>(dim);
        else
            space = std::make_unique<hnswlib::L2Space>(dim);

        const size_t payload = space->get_data_size();
        std::cout << "Payload B/vec=" << payload
                  << " corpus payload MiB=" << (double(n) * payload / (1024 * 1024))
                  << " (excluding HNSW graph, rotation and original vectors)\n";
        std::cout << "Creating HNSW index...\n" << std::flush;
        hnswlib::HierarchicalNSW<float> index(space.get(), n, 16, 200);
        const auto build_start = Clock::now();
        std::vector<uint8_t> scratch(cfg.rabitq ? payload : 0);
        // Keep a second copy of the encoded corpus only in diagnostic mode.
        // This lets us evaluate exhaustive codec rankings without re-rotating
        // every base vector; it is NOT included in the payload-only figure.
        std::vector<uint8_t> corpus_codes;
        if (cfg.rabitq && cfg.diagnose) {
            if (n > std::numeric_limits<size_t>::max() / payload)
                throw std::length_error("diagnostic code storage overflows");
            corpus_codes.resize(n * payload);
        }
        for (size_t i = 0; i < n; ++i) {
            const void* input = data.base.row(i);
            if (cfg.rabitq) {
                uint8_t* output = cfg.diagnose
                    ? corpus_codes.data() + i * payload : scratch.data();
                space->quantize(data.base.row(i), output);
                input = output;
            }
            index.addPoint(input, i);
        }
        const auto build_end = Clock::now();
        index.setEf(std::max(cfg.ef, cfg.k));
        std::cout << "Build+encode seconds="
                  << elapsed_us(build_start, build_end) / 1e6
                  << " peak process RSS GiB=" << peak_rss_gib() << "\n"
                  << std::flush;

        std::vector<uint8_t> query_code(
            cfg.rabitq ? space->get_query_data_size() : 0);

        // Warm both the query rotation and graph path before measuring.
        for (size_t q = 0; q < std::min(nq, size_t(3)); ++q) {
            const void* query = data.queries.row(q);
            if (cfg.rabitq) {
                space->quantize_query(data.queries.row(q), query_code.data());
                query = query_code.data();
            }
            (void)index.searchKnn(query, cfg.candidates);
        }

        double sum_encode_us = 0, sum_search_us = 0, sum_rerank_us = 0;
        size_t direct_correct = 0, rescored_correct = 0;
        std::vector<double> total_us;
        total_us.reserve(nq);
        for (size_t q = 0; q < nq; ++q) {
            const auto t0 = Clock::now();
            const void* query = data.queries.row(q);
            if (cfg.rabitq) {
                space->quantize_query(data.queries.row(q), query_code.data());
                query = query_code.data();
            }
            const auto t1 = Clock::now();

            auto heap = index.searchKnn(query, cfg.candidates);
            std::vector<std::pair<float, size_t>> ranked;
            ranked.reserve(cfg.candidates);
            while (!heap.empty()) {
                ranked.emplace_back(heap.top().first,
                                    size_t(heap.top().second));
                heap.pop();
            }
            std::sort(ranked.begin(), ranked.end());
            const auto t2 = Clock::now();

            std::vector<size_t> direct;
            direct.reserve(cfg.k);
            for (size_t j = 0; j < std::min(cfg.k, ranked.size()); ++j)
                direct.push_back(ranked[j].second);
            direct_correct += matches(direct, truth[q]);

            // Exact FP32 rerank is deliberately included in measured latency.
            std::vector<std::pair<float, size_t>> rescored;
            rescored.reserve(ranked.size());
            for (const auto& pair : ranked)
                rescored.emplace_back(
                    fp32_distance(data.queries.row(q),
                                  data.base.row(pair.second), dim, cfg.ip),
                    pair.second);
            const size_t output_k = std::min(cfg.k, rescored.size());
            std::partial_sort(rescored.begin(), rescored.begin() + output_k,
                              rescored.end());
            std::vector<size_t> rescored_ids;
            rescored_ids.reserve(output_k);
            for (size_t j = 0; j < output_k; ++j)
                rescored_ids.push_back(rescored[j].second);
            rescored_correct += matches(rescored_ids, truth[q]);
            const auto t3 = Clock::now();

            sum_encode_us += elapsed_us(t0, t1);
            sum_search_us += elapsed_us(t1, t2);
            sum_rerank_us += elapsed_us(t2, t3);
            total_us.push_back(elapsed_us(t0, t3));
        }
        std::sort(total_us.begin(), total_us.end());
        const double mean_encode = sum_encode_us / nq;
        const double mean_search = sum_search_us / nq;
        const double mean_rerank = sum_rerank_us / nq;
        const double mean_total = mean_encode + mean_search + mean_rerank;

        std::cout << "Recall@" << cfg.k << " direct="
                  << double(direct_correct) / (nq * cfg.k)
                  << " reranked=" << double(rescored_correct) / (nq * cfg.k)
                  << " (reranked recall = candidate coverage absent ties)\n"
                  << "Mean query us: encode=" << mean_encode
                  << " HNSW+heap=" << mean_search
                  << " exact rerank=" << mean_rerank
                  << " end_to_end=" << mean_total << "\n"
                  << "Single-thread effective QPS=" << 1e6 / mean_total
                  << " p50 end_to_end ms=" << total_us[total_us.size() / 2] / 1000
                  << " p95 end_to_end ms="
                  << total_us[std::min(total_us.size() - 1,
                                    (total_us.size() * 95) / 100)] / 1000
                  << " peak process RSS GiB=" << peak_rss_gib() << "\n";
        std::cout << "NOTE: full FP32 base retained in RAM for ground truth and rescoring; "
                     "RSS is NOT the compressed-index footprint. "
                     "Results are single-thread and without embedding generation. "
                     "Synthetic 10-cluster recall is not a semantic-embedding benchmark.\n";
        if (cfg.diagnose && cfg.rabitq)
            run_diagnostics(cfg, data, truth, *space, index, corpus_codes);
        else if (cfg.diagnose)
            std::cout << "FP32 ground truth is already exhaustive; "
                         "the RaBitQ diagnostic scan is skipped.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "rabitq_scale: " << e.what() << '\n'
                  << "Usage: rabitq_scale [N=100000] [Q=50] [k=10] "
                     "[ef=400] [candidates=200] [l2|ip] [rabitq|fp32] "
                     "[base.fvecs query.fvecs] [--diagnose]\n";
        return 1;
    }
}
