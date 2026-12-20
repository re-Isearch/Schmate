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
// Shared exact references distinguish encoding loss from approximate search.
// The packed oracle invokes the identical SpaceQuantized PASS distance callback
// HNSW uses, over every stored code (not a decoded-FP32 approximation).
struct RecallReport {
    double codec_ceiling = 0;
    double hnsw_reencode_fp32 = 0;
    double hnsw_packed_fp32 = 0;
    double hnsw_reencode_codec = 0;
    double hnsw_packed_codec = 0;
};
static RecallReport measure_recall(
    UnifiedIndex& reencoded, UnifiedIndex& packed,
    const std::vector<std::vector<float>>& corpus,
    const std::vector<std::vector<float>>& queries, size_t k) {
    const size_t dim = corpus.front().size();
    const size_t ef = std::max<size_t>(100, k * 5);
    reencoded.setEf(ef);
    packed.setEf(ef);
    SpaceQuantized<float> oracle(dim, StorageType::INT4,
                                 QuantMode::NONE, OptBinMode::PASS);
    const auto distance = oracle.get_dist_func();
    const auto distance_param = oracle.get_dist_func_param();
    const size_t code_size = oracle.get_data_size();
    std::vector<std::vector<uint8_t>> codes;
    codes.reserve(corpus.size());
    for (size_t i = 0; i < corpus.size(); ++i) {
        codes.push_back(packed.copy_packed_record(i));
        if (codes.back().size() != code_size)
            throw std::runtime_error("Codec oracle payload size mismatch");
    }
    std::vector<uint8_t> query_code(oracle.get_query_data_size());
    size_t ceiling_hits = 0, reencoded_fp32_hits = 0, packed_fp32_hits = 0;
    size_t reencoded_codec_hits = 0, packed_codec_hits = 0;
    for (const auto& query : queries) {
        oracle.quantize_query(query.data(), query_code.data());
        std::vector<std::pair<double, size_t>> fp32_ranks, codec_ranks;
        fp32_ranks.reserve(corpus.size());
        codec_ranks.reserve(corpus.size());
        for (size_t i = 0; i < corpus.size(); ++i) {
            double squared_l2 = 0;
            for (size_t d = 0; d < dim; ++d) {
                const double delta = double(query[d]) - corpus[i][d];
                squared_l2 += delta * delta;
            }
            fp32_ranks.emplace_back(squared_l2, i);
            codec_ranks.emplace_back(
                double(distance(query_code.data(), codes[i].data(), distance_param)), i);
        }
        // Deterministic tie-breaking. INT4 produces many identical distances;
        // an arbitrary top-k boundary would distort codec ceiling comparisons.
        const auto rank_less = [](const auto& a, const auto& b) {
            return a.first < b.first || (a.first == b.first && a.second < b.second);
        };
        std::partial_sort(fp32_ranks.begin(), fp32_ranks.begin() + k,
                          fp32_ranks.end(), rank_less);
        std::partial_sort(codec_ranks.begin(), codec_ranks.begin() + k,
                          codec_ranks.end(), rank_less);
        std::unordered_set<size_t> exact_fp32, exact_codec;
        for (size_t j = 0; j < k; ++j) {
            exact_fp32.insert(fp32_ranks[j].second);
            exact_codec.insert(codec_ranks[j].second);
        }
        for (const auto id : exact_codec) ceiling_hits += exact_fp32.count(id);
        for (const auto& result : reencoded.searchKnnCloserFirst(query.data(), k, false)) {
            const size_t id = size_t(result.second);
            reencoded_fp32_hits += exact_fp32.count(id);
            reencoded_codec_hits += exact_codec.count(id);
        }
        for (const auto& result : packed.searchKnnCloserFirst(query.data(), k, false)) {
            const size_t id = size_t(result.second);
            packed_fp32_hits += exact_fp32.count(id);
            packed_codec_hits += exact_codec.count(id);
        }
    }
    const double denom = double(queries.size() * k);
    return {double(ceiling_hits) / denom,
            double(reencoded_fp32_hits) / denom, double(packed_fp32_hits) / denom,
            double(reencoded_codec_hits) / denom, double(packed_codec_hits) / denom};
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
        const auto report = measure_recall(reencoded, packed, corpus, queries, k);
        const double ms_reencode = elapsed(a,b), ms_packed = elapsed(c,d);
        std::cout << std::fixed << std::setprecision(3)
                  << "FP32-carried insertion: " << ms_reencode << " ms; recall@"
                  << k << " (FP32 exact)=" << report.hnsw_reencode_fp32 << '\\n'
                  << "Packed-code insertion: " << ms_packed << " ms; recall@"
                  << k << " (FP32 exact)=" << report.hnsw_packed_fp32 << '\\n'
                  << "Build-time ratio (FP32/packed): "
                  << ms_reencode / std::max(ms_packed, 0.001) << "x\\n"
                  << "Exact packed INT4 vs exact FP32 recall@" << k
                  << " (codec ceiling): " << report.codec_ceiling << '\\n'
                  << "FP32-carried HNSW vs exact packed INT4 recall@" << k
                  << ": " << report.hnsw_reencode_codec << '\\n'
                  << "Packed-code HNSW vs exact packed INT4 recall@" << k
                  << ": " << report.hnsw_packed_codec << '\\n'
                  << "FP32-carried HNSW vs exact FP32 recall@" << k
                  << ": " << report.hnsw_reencode_fp32 << '\\n'
                  << "Packed-code HNSW vs exact FP32 recall@" << k
                  << ": " << report.hnsw_packed_fp32 << '\\n'
                  << "Process peak RSS after FP32 build: " << rss_after_reencode
                  << " MiB; after packed build: " << rss_after_packed << " MiB\\n"
                  << "Peak RSS is cumulative, includes both source graphs and"
                  << " retained FP32 corpus, and is NOT per-merge memory.\\n"
                  << "Payload byte mismatches: 0\\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "packed_merge_bench: " << e.what() << '\n';
        return 1;
    }
}
