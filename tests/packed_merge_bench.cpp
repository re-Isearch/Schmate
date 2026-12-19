// Manual benchmark for byte-exact PASS compaction. Not a CTest.
// Usage: packed_merge_bench [vectors_per_shard=2000] [dim=128] [queries=20]
#include "unified_hnsw.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <sys/resource.h>

using namespace hnswlib;
using Clock = std::chrono::steady_clock;

static size_t positive(const char* arg, size_t fallback) {
    if (!arg) return fallback;
    const auto value = std::stoull(arg);
    if (!value || value > 1000000) throw std::invalid_argument("Invalid benchmark size");
    return static_cast<size_t>(value);
}
static double elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static double peak_rss_mib() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) return -1;
#ifdef __APPLE__
    return double(usage.ru_maxrss) / 1048576.0;
#else
    return double(usage.ru_maxrss) / 1024.0;
#endif
}
static std::vector<std::vector<float>> vectors(size_t count, size_t dim,
                                                std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<std::vector<float>> out(count, std::vector<float>(dim));
    for (auto& v : out) {
        double norm = 0;
        for (auto& x : v) { x = normal(rng); norm += double(x) * x; }
        for (auto& x : v) x /= float(std::sqrt(norm));
    }
    return out;
}
static double recall(UnifiedIndex& graph,
                     const std::vector<std::vector<float>>& corpus,
                     const std::vector<std::vector<float>>& queries, size_t k) {
    graph.setEf(std::max<size_t>(100, k * 5));
    size_t matches = 0;
    for (const auto& query : queries) {
        std::vector<std::pair<double, size_t>> ranks;
        ranks.reserve(corpus.size());
        for (size_t i = 0; i < corpus.size(); ++i) {
            double dist = 0;
            for (size_t d = 0; d < query.size(); ++d) {
                const double delta = double(query[d]) - corpus[i][d];
                dist += delta * delta;
            }
            ranks.emplace_back(dist, i);
        }
        std::partial_sort(ranks.begin(), ranks.begin() + k, ranks.end());
        std::unordered_set<size_t> expected;
        for (size_t j = 0; j < k; ++j) expected.insert(ranks[j].second);
        const auto found = graph.searchKnnCloserFirst(query.data(), k, false);
        for (const auto& hit : found) matches += expected.count(size_t(hit.second));
    }
    return double(matches) / double(queries.size() * k);
}
int main(int argc, char** argv) {
    try {
        if (argc > 4)
            throw std::invalid_argument("Usage: packed_merge_bench [per_shard] [dim] [queries]");
        const size_t per = positive(argc > 1 ? argv[1] : nullptr, 2000);
        const size_t dim = positive(argc > 2 ? argv[2] : nullptr, 128);
        const size_t queries_n = positive(argc > 3 ? argv[3] : nullptr, 20);
        if (per > 500000 || dim > 4096 || queries_n > 1000)
            throw std::invalid_argument("Benchmark size exceeds safety limit");
        const size_t n = 2 * per, k = std::min<size_t>(10, n);
        std::mt19937 rng(0x5C4A7E);
        const auto corpus = vectors(n, dim, rng);
        const auto queries = vectors(queries_n, dim, rng);

        // Model-side quantized embeddings are carried in float slots, and
        // encoded by PASS into the graph's actual packed INT4 payload.
        UnifiedIndexMeta source_meta(dim, per + 8, Metric::L2, QuantMode::NONE,
                                     OptBinMode::PASS, StorageType::INT4,
                                     false, 16, 120);
        source_meta.setIdentifer("packed-merge-benchmark");
        UnifiedIndexMeta target_meta = source_meta;
        target_meta.max_elements_ = n + 8;
        UnifiedIndex left(source_meta), right(source_meta);
        for (size_t i = 0; i < per; ++i) left.addPoint(corpus[i].data(), i);
        for (size_t i = per; i < n; ++i) right.addPoint(corpus[i].data(), i - per);

        std::cout << "INT4 PASS | source shards=2 x " << per
                  << " | dim=" << dim << " | queries=" << queries_n
                  << " | k=" << k << '\n';
        UnifiedIndex reencoded(target_meta);
        const auto a = Clock::now();
        for (size_t i = 0; i < n; ++i) reencoded.addPoint(corpus[i].data(), i);
        const auto b = Clock::now();
        const double rss_after_reencode = peak_rss_mib();

        UnifiedIndex packed(target_meta);
        const auto c = Clock::now();
        for (size_t i = 0; i < n; ++i) {
            const auto& source = i < per ? left : right;
            packed.add_compatible_packed_record(source, i < per ? i : i - per, i);
        }
        const auto d = Clock::now();
        const double rss_after_packed = peak_rss_mib();

        for (size_t i = 0; i < n; ++i) {
            const auto& source = i < per ? left : right;
            if (packed.copy_packed_record(i) !=
                source.copy_packed_record(i < per ? i : i - per))
                throw std::runtime_error("Packed transfer changed vector payload");
        }
        const double recall_reencode = recall(reencoded, corpus, queries, k);
        const double recall_packed = recall(packed, corpus, queries, k);
        const double ms_reencode = elapsed(a,b), ms_packed = elapsed(c,d);
        std::cout << std::fixed << std::setprecision(3)
                  << "FP32-carried insertion: " << ms_reencode << " ms; recall@"
                  << k << " (FP32 exact)=" << recall_reencode << '\n'
                  << "Packed-code insertion: " << ms_packed << " ms; recall@"
                  << k << " (FP32 exact)=" << recall_packed << '\n'
                  << "Build-time ratio (FP32/packed): "
                  << ms_reencode / std::max(ms_packed, 0.001) << "x\n"
                  << "Process peak RSS after FP32 build: " << rss_after_reencode
                  << " MiB; after packed build: " << rss_after_packed << " MiB\n"
                  << "Peak RSS is cumulative, includes both source graphs and"
                  << " retained FP32 corpus, and is NOT per-merge memory.\n"
                  << "Payload byte mismatches: 0\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "packed_merge_bench: " << e.what() << '\n';
        return 1;
    }
}
