// Manual estimator-only comparison: zero-centroid versus trained-centroid RaBitQ.
//
// Both modes use EXACTLY the same one-bit SpaceRaBitQ codec. For each stored
// point x, the centered mode encodes residual r=x-c_nearest; the query q is
// encoded as q-c_nearest for the stored point's center. This identity preserves
// the underlying FP32 L2 distance before quantization:
//   ||x-q||^2 = ||(x-c) - (q-c)||^2.
// There is NO HNSW graph here. We first need to learn whether residual
// quantization improves the exhaustive estimator's FP32-neighbor coverage.
//
// Usage:
//   ./rabitq_centroid_probe [N=100000] [Q=50] [k=10]
//                           [max_pool=5000] [centroids=10] [l2|ip]
//                           [base.fvecs query.fvecs] [--graph|--compact|--compact-fp32] [--ef-floor N|--ef-sweep A,B,...] [--graph-m M] [--ef-construction N]
//
// The synthetic corpus and queries use the fixed, independent seeds of
// rabitq_scale.cpp. All vectors are L2-normalized. For normalized vectors,
// ranking by squared L2 is equivalent to ranking by 1 - inner_product,
// including when metric=ip. Shared orthogonal rotation is created once.
// Centroids are trained ONLY on a deterministic sample of base vectors.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hnswlib/hnswlib.h"

using Clock = std::chrono::steady_clock;
using Space = hnswlib::SpaceInterface<float>;
using Neighbors = std::vector<std::vector<size_t>>;

struct Options {
    size_t n = 100000;
    size_t nq = 50;
    size_t k = 10;
    size_t max_pool = 5000;
    size_t centroid_count = 10;
    bool ip = false;
    bool graph = false;
    bool compact = false;
    bool compact_fp32 = false;
    size_t ef_floor = 400;  // Optional graph search breadth control.
    std::vector<size_t> ef_sweep;  // Optional one-build recall/latency sweep.
    size_t graph_m = 16;  // HNSW maximum outgoing links per layer (compact modes).
    size_t ef_construction = 200;  // HNSW build candidate breadth.
    std::string base_file, query_file;
};

struct Matrix {
    size_t dim = 0, count = 0;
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
    double squared = 0.0;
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
            throw std::runtime_error(".fvecs dimension mismatch: " + path);
        if (i == 0) {
            if (limit > std::numeric_limits<size_t>::max() / result.dim)
                throw std::length_error(".fvecs matrix size overflows");
            result.values.resize(limit * result.dim);
        }
        float* output = result.row(i);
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
    generate(dataset.queries, cfg.nq,
             query_rng, query_gaussian, query_cluster_pick);
    return dataset;
}

static float fp32_distance(const float* x, const float* y,
                           size_t dim, bool ip) {
    double result = 0.0;
    if (ip) {
        for (size_t j = 0; j < dim; ++j)
            result += double(x[j]) * y[j];
        return float(1.0 - result);
    }
    for (size_t j = 0; j < dim; ++j) {
        const double diff = double(x[j]) - y[j];
        result += diff * diff;
    }
    return float(result);
}

static double squared_distance(const float* x, const float* y,
                               size_t dim) {
    double result = 0.0;
    for (size_t j = 0; j < dim; ++j) {
        const double diff = double(x[j]) - y[j];
        result += diff * diff;
    }
    return result;
}

using Entry = std::pair<float, size_t>; // tie break on stored ID

static Neighbors exact_truth(const Dataset& dataset, size_t k, bool ip) {
    Neighbors truth(dataset.queries.count);
    for (size_t q = 0; q < dataset.queries.count; ++q) {
        std::priority_queue<Entry> heap;
        const float* query = dataset.queries.row(q);
        for (size_t i = 0; i < dataset.base.count; ++i) {
            const Entry item{fp32_distance(query, dataset.base.row(i),
                                           dataset.base.dim, ip), i};
            if (heap.size() < k) heap.push(item);
            else if (item < heap.top()) {
                heap.pop();
                heap.push(item);
            }
        }
        auto& top = truth[q];
        top.resize(k);
        for (size_t j = k; j-- > 0;) {
            top[j] = heap.top().second;
            heap.pop();
        }
    }
    return truth;
}

static size_t matches(const std::vector<size_t>& pool,
                      const std::vector<size_t>& truth) {
    size_t count = 0;
    for (size_t id : pool)
        count += std::find(truth.begin(), truth.end(), id) != truth.end();
    return count;
}

static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

static size_t nearest_center(const float* x,
                             const std::vector<std::vector<float>>& centers,
                             size_t dim) {
    size_t nearest = 0;
    double best = squared_distance(x, centers[0].data(), dim);
    for (size_t c = 1; c < centers.size(); ++c) {
        const double distance = squared_distance(x, centers[c].data(), dim);
        if (distance < best) {
            best = distance;
            nearest = c;
        }
    }
    return nearest;
}

// Fit deterministic K-means using only a reservoir sample of the corpus.
// Sample max 4096 base vectors across the full corpus to avoid sorted-file
// bias; K-means++ initialization followed by six Lloyd updates.
static std::vector<std::vector<float>> train_centroids(
    const Matrix& base, size_t k, size_t sample_limit) {

    const size_t count = std::min(base.count, sample_limit);
    std::mt19937 rng(112358);
    std::vector<size_t> sample_indices(count);
    std::iota(sample_indices.begin(), sample_indices.end(), size_t(0));
    for (size_t i = count; i < base.count; ++i) {
        std::uniform_int_distribution<size_t> pick(0, i);
        const size_t j = pick(rng);
        if (j < count) sample_indices[j] = i;
    }

    std::vector<std::vector<float>> centers(
        k, std::vector<float>(base.dim));
    std::uniform_int_distribution<size_t> seed_pick(0, count - 1);
    const float* first = base.row(sample_indices[seed_pick(rng)]);
    std::copy(first, first + base.dim, centers[0].begin());

    std::vector<double> nearest_sq(count,
                                   std::numeric_limits<double>::infinity());
    // K-means++ seeding, with stable fall-back if every sampled point
    // becomes identical under the distance function.
    for (size_t c = 1; c < k; ++c) {
        double weight_sum = 0.0;
        for (size_t i = 0; i < count; ++i) {
            nearest_sq[i] = std::min(
                nearest_sq[i],
                squared_distance(base.row(sample_indices[i]),
                                 centers[c - 1].data(), base.dim));
            weight_sum += nearest_sq[i];
        }
        size_t selected = c % count;
        if (weight_sum > 0.0 && std::isfinite(weight_sum)) {
            std::uniform_real_distribution<double> draw(0.0, weight_sum);
            const double target = draw(rng);
            double prefix_sum = 0.0;
            for (size_t i = 0; i < count; ++i) {
                prefix_sum += nearest_sq[i];
                if (prefix_sum >= target) {
                    selected = i;
                    break;
                }
            }
        }
        const float* next = base.row(sample_indices[selected]);
        std::copy(next, next + base.dim, centers[c].begin());
    }

    for (size_t iteration = 0; iteration < 6; ++iteration) {
        std::vector<double> sum(k * base.dim, 0.0);
        std::vector<size_t> assigned(k, 0);
        for (size_t i : sample_indices) {
            const float* x = base.row(i);
            const size_t group = nearest_center(x, centers, base.dim);
            ++assigned[group];
            double* dst = sum.data() + group * base.dim;
            for (size_t d = 0; d < base.dim; ++d)
                dst[d] += x[d];
        }
        for (size_t c = 0; c < k; ++c) {
            if (assigned[c] == 0) continue; // preserve an empty centroid
            for (size_t d = 0; d < base.dim; ++d)
                centers[c][d] =
                    static_cast<float>(sum[c * base.dim + d] / assigned[c]);
        }
    }
    return centers;
}

struct Encoded {
    std::vector<uint8_t> codes;            // 60 B/vec at D=384
    std::vector<uint16_t> centroid_ids;    // 2 B/vec for learned centroids
    std::vector<size_t> counts;
    double mean_residual_norm2 = 0;
    double encoding_seconds = 0;
};

static Encoded encode_data(
    const Matrix& base, Space& space,
    const std::vector<std::vector<float>>& centers,
    bool zero_centroid) {

    const size_t width = space.get_data_size();
    if (base.count > std::numeric_limits<size_t>::max() / width)
        throw std::length_error("encoded corpus allocation overflows");
    Encoded encoded;
    encoded.codes.resize(base.count * width);
    if (!zero_centroid) encoded.centroid_ids.resize(base.count);
    encoded.counts.resize(centers.size(), 0);

    const auto start = Clock::now();
    std::vector<float> residual(base.dim);
    double norm_sum = 0.0;
    for (size_t i = 0; i < base.count; ++i) {
        const float* x = base.row(i);
        const size_t c = zero_centroid
            ? 0 : nearest_center(x, centers, base.dim);
        if (!zero_centroid) encoded.centroid_ids[i] = uint16_t(c);
        ++encoded.counts[c];

        for (size_t d = 0; d < base.dim; ++d)
            residual[d] = x[d] - centers[c][d];

        norm_sum += squared_distance(x, centers[c].data(), base.dim);
        space.quantize(residual.data(), encoded.codes.data() + i * width);
    }
    encoded.mean_residual_norm2 = norm_sum / base.count;
    encoded.encoding_seconds = seconds(start, Clock::now());
    return encoded;
}

struct Results {
    size_t max_pool = 0;
    std::vector<size_t> depths;
    std::vector<double> coverage;
    double query_encoding_seconds = 0;
    double scanning_seconds = 0;
};

static Results evaluate(
    const Dataset& data, const Neighbors& truth, Space& space,
    const std::vector<std::vector<float>>& centers,
    const Encoded& encoded, size_t k, size_t max_pool) {

    Results results;
    results.max_pool = max_pool;
    results.depths.push_back(k);
    for (size_t depth : {size_t(50), size_t(200),
                         size_t(1000), size_t(5000)}) {
        if (depth > k && depth < max_pool)
            results.depths.push_back(depth);
    }
    results.depths.push_back(max_pool);
    std::sort(results.depths.begin(), results.depths.end());
    results.depths.erase(
        std::unique(results.depths.begin(), results.depths.end()),
        results.depths.end());
    results.coverage.assign(results.depths.size(), 0.0);

    const size_t data_bytes = space.get_data_size();
    const size_t query_bytes = space.get_query_data_size();
    const auto distance = space.get_dist_func();
    void* const parameter = space.get_dist_func_param();

    std::vector<uint8_t> coded_queries(centers.size() * query_bytes);
    std::vector<float> residual_query(data.base.dim);
    std::vector<size_t> accumulated(results.depths.size(), 0);

    for (size_t q = 0; q < data.queries.count; ++q) {
        const float* query = data.queries.row(q);
        const auto encode_start = Clock::now();
        for (size_t c = 0; c < centers.size(); ++c) {
            for (size_t d = 0; d < data.base.dim; ++d)
                residual_query[d] = query[d] - centers[c][d];
            space.quantize_query(
                residual_query.data(),
                coded_queries.data() + c * query_bytes);
        }
        results.query_encoding_seconds +=
            seconds(encode_start, Clock::now());

        const auto scan_start = Clock::now();
        std::priority_queue<Entry> nearest;
        for (size_t i = 0; i < data.base.count; ++i) {
            const size_t center = encoded.centroid_ids.empty()
                ? 0 : encoded.centroid_ids[i];
            const uint8_t* query_code =
                coded_queries.data() + center * query_bytes;
            const uint8_t* data_code =
                encoded.codes.data() + i * data_bytes;
            const Entry item{distance(query_code, data_code, parameter), i};
            if (nearest.size() < max_pool) nearest.push(item);
            else if (item < nearest.top()) {
                nearest.pop();
                nearest.push(item);
            }
        }
        std::vector<size_t> ranked(max_pool);
        for (size_t j = max_pool; j-- > 0;) {
            ranked[j] = nearest.top().second;
            nearest.pop();
        }
        for (size_t p = 0; p < results.depths.size(); ++p) {
            const size_t depth = results.depths[p];
            for (size_t j = 0; j < depth; ++j)
                accumulated[p] +=
                    std::find(truth[q].begin(), truth[q].end(), ranked[j])
                    != truth[q].end();
        }
        results.scanning_seconds += seconds(scan_start, Clock::now());
    }

    for (size_t p = 0; p < results.depths.size(); ++p)
        results.coverage[p] = double(accumulated[p]) /
                               double(data.queries.count * k);
    return results;
}


// Graph-control experiment ONLY: each stored record carries full original FP32
// data plus BOTH one-bit codes, permitting a single exact-FP32-constructed graph
// to be queried by the zero- and learned-centroid RaBitQ estimators. This is
// intentionally NOT a production storage format and measures no compression.
class Fp32GraphCodecProbe final : public Space {
    static constexpr uint32_t kStored = 0x32505244u;
    static constexpr uint32_t kZeroQuery = 0x3250515au;
    static constexpr uint32_t kCenteredQuery = 0x32505143u;

    const size_t dim_;
    const size_t code_bytes_;
    const size_t query_code_bytes_;
    const size_t data_bytes_;
    const size_t query_bytes_;
    Space& codec_;
    const std::vector<std::vector<float>>& centers_;

    static uint32_t load_tag(const void* ptr) {
        uint32_t value = 0;
        std::memcpy(&value, ptr, sizeof(value));
        return value;
    }

    static void store_tag(void* ptr, uint32_t value) {
        std::memcpy(ptr, &value, sizeof(value));
    }

    const uint8_t* stored_zero_code(const uint8_t* data) const {
        return data + 2 * sizeof(uint32_t) + dim_ * sizeof(float);
    }

    float query_distance(const uint8_t* query,
                         const uint8_t* data, uint32_t tag) const {
        const size_t center = load_tag(data + sizeof(uint32_t));
        if (center >= centers_.size())
            throw std::runtime_error("graph probe: invalid centroid ID");

        const uint8_t* query_code = query + sizeof(uint32_t);
        const uint8_t* data_code = stored_zero_code(data);
        if (tag == kCenteredQuery) {
            query_code += center * query_code_bytes_;
            data_code += code_bytes_;
        }
        return codec_.get_dist_func()(query_code, data_code,
                                      codec_.get_dist_func_param());
    }

    static float distance(const void* va, const void* vb, const void* param) {
        const auto* self = static_cast<const Fp32GraphCodecProbe*>(param);
        const auto* a = static_cast<const uint8_t*>(va);
        const auto* b = static_cast<const uint8_t*>(vb);
        const uint32_t ta = load_tag(a), tb = load_tag(b);

        if (ta == kStored && tb == kStored) {
            // Exact original FP32 distance only for graph insertion/pruning.
            const float* xa = reinterpret_cast<const float*>(
                a + 2 * sizeof(uint32_t));
            const float* xb = reinterpret_cast<const float*>(
                b + 2 * sizeof(uint32_t));
            return fp32_distance(xa, xb, self->dim_, false);
        }
        if ((ta == kZeroQuery || ta == kCenteredQuery) && tb == kStored)
            return self->query_distance(a, b, ta);
        if ((tb == kZeroQuery || tb == kCenteredQuery) && ta == kStored)
            return self->query_distance(b, a, tb);
        throw std::runtime_error("graph probe: incompatible code markers");
    }

public:
    Fp32GraphCodecProbe(
        Space& codec, const std::vector<std::vector<float>>& centers,
        size_t dim)
        : dim_(dim),
          code_bytes_(codec.get_data_size()),
          query_code_bytes_(codec.get_query_data_size()),
          data_bytes_(2 * sizeof(uint32_t) + dim * sizeof(float)
                      + 2 * code_bytes_),
          query_bytes_(sizeof(uint32_t)
                       + centers.size() * query_code_bytes_),
          codec_(codec), centers_(centers) {}

    size_t get_data_size() override { return data_bytes_; }
    size_t get_query_data_size() override { return query_bytes_; }
    hnswlib::DISTFUNC<float> get_dist_func() override { return &distance; }
    void* get_dist_func_param() override { return this; }

    void pack_data(const float* original, uint32_t center,
                   const uint8_t* zero_code,
                   const uint8_t* centered_code, uint8_t* out) const {
        store_tag(out, kStored);
        store_tag(out + sizeof(uint32_t), center);
        std::memcpy(out + 2 * sizeof(uint32_t),
                    original, dim_ * sizeof(float));
        std::memcpy(out + 2 * sizeof(uint32_t) + dim_ * sizeof(float),
                    zero_code, code_bytes_);
        std::memcpy(out + 2 * sizeof(uint32_t) + dim_ * sizeof(float)
                    + code_bytes_, centered_code, code_bytes_);
    }

    void pack_query(const float* query, bool centered,
                    uint8_t* out) const {
        store_tag(out, centered ? kCenteredQuery : kZeroQuery);
        uint8_t* ptr = out + sizeof(uint32_t);
        if (!centered) {
            codec_.quantize_query(query, ptr);
            return;
        }
        std::vector<float> residual(dim_);
        for (size_t center = 0; center < centers_.size(); ++center) {
            for (size_t d = 0; d < dim_; ++d)
                residual[d] = query[d] - centers_[center][d];
            codec_.quantize_query(residual.data(),
                                  ptr + center * query_code_bytes_);
        }
    }
};

static void run_graph_probe(
    const Options& cfg, const Dataset& data, const Neighbors& truth,
    Space& codec, const Encoded& zero_codes, const Encoded& learned_codes,
    const std::vector<std::vector<float>>& centers,
    const Results& zero_scan, const Results& learned_scan) {

    const size_t n = data.base.count;
    const size_t nq = data.queries.count;
    const size_t code_bytes = codec.get_data_size();
    if (zero_codes.codes.size() != n * code_bytes ||
        learned_codes.codes.size() != n * code_bytes ||
        learned_codes.centroid_ids.size() != n)
        throw std::runtime_error("graph probe: missing encoder outputs");

    Fp32GraphCodecProbe graph_space(codec, centers, data.base.dim);
    hnswlib::HierarchicalNSW<float> index(&graph_space, n, 16, 200);

    std::cout << "\nFP32-built HNSW graph control: experimental "
                 "FULL-FP32+BOTH-CODES stored record, "
              << graph_space.get_data_size() << " B/vec (not production).\n"
              << std::flush;
    std::vector<uint8_t> stored(graph_space.get_data_size());
    const auto t0 = Clock::now();
    for (size_t i = 0; i < n; ++i) {
        graph_space.pack_data(
            data.base.row(i), learned_codes.centroid_ids[i],
            zero_codes.codes.data() + i * code_bytes,
            learned_codes.codes.data() + i * code_bytes, stored.data());
        index.addPoint(stored.data(), i);
    }
    const auto t1 = Clock::now();
    std::cout << "Exact-FP32 graph build seconds="
              << seconds(t0, t1) << '\n' << std::flush;

    // Build both query encodings once. They share the very same HNSW graph.
    const size_t query_bytes = graph_space.get_query_data_size();
    std::vector<uint8_t> zero_queries(nq * query_bytes);
    std::vector<uint8_t> learned_queries(nq * query_bytes);
    double zero_encode_s = 0, learned_encode_s = 0;
    for (size_t q = 0; q < nq; ++q) {
        auto start = Clock::now();
        graph_space.pack_query(data.queries.row(q), false,
                               zero_queries.data() + q * query_bytes);
        zero_encode_s += seconds(start, Clock::now());
        start = Clock::now();
        graph_space.pack_query(data.queries.row(q), true,
                               learned_queries.data() + q * query_bytes);
        learned_encode_s += seconds(start, Clock::now());
    }

    std::cout << "Mode             top-C  efSearch  codec scan  "
                 "FP32-graph HNSW  graph loss(pp)  search ms/query\n";
    for (size_t p = 0; p < zero_scan.depths.size(); ++p) {
        const size_t depth = zero_scan.depths[p];
        const size_t ef = std::min(n,
            std::max(cfg.ef_floor, depth > n/2 ? n : 2 * depth));
        index.setEf(ef);
        for (size_t mode = 0; mode < 2; ++mode) {
            const bool centered = mode == 1;
            const auto& codes = centered ? learned_queries : zero_queries;
            const double oracle_coverage = centered
                ? learned_scan.coverage[p] : zero_scan.coverage[p];

            // Warm first query; all searches are single-threaded.
            (void)index.searchKnn(codes.data(), depth);

            size_t correct = 0;
            const auto start = Clock::now();
            for (size_t q = 0; q < nq; ++q) {
                auto heap = index.searchKnn(
                    codes.data() + q * query_bytes, depth);
                std::vector<size_t> found;
                found.reserve(depth);
                while (!heap.empty()) {
                    found.push_back(size_t(heap.top().second));
                    heap.pop();
                }
                correct += matches(found, truth[q]);
            }
            const double elapsed = seconds(start, Clock::now());
            const double graph_coverage = double(correct) / (nq * cfg.k);
            std::cout << std::left << std::setw(18)
                      << (centered ? "centered" : "zero-centroid")
                      << std::right << std::setw(6) << depth
                      << std::setw(10) << ef
                      << std::setw(12) << oracle_coverage
                      << std::setw(17) << graph_coverage
                      << std::setw(16)
                      << (oracle_coverage - graph_coverage) * 100.0
                      << std::setw(17) << 1000.0 * elapsed / nq
                      << '\n';
        }
    }
    std::cout << "Query encoding ms/query for graph probe (untuned): "
              << "zero=" << 1000 * zero_encode_s / nq
              << " centered=" << 1000 * learned_encode_s / nq << '\n'
              << "Only graph construction uses raw FP32 vectors. "
              << "Each query traversal uses the selected one-bit estimator. "
              << "The graph stores full FP32 and both codes, deliberately "
              << "invalidating compression/QPS claims from this diagnostic. "
              << "Compare FP32-graph HNSW against the codec scan, NOT "
              << "against the earlier sign-proxy-built graph without "
              << "checking M/ef/candidate settings.\n";
}


// Experimental compact graph, separate from the production HIX format.
// Data: [4-byte marker][2-byte centroid ID][RaBitQ residual data code].
// Query: [4-byte marker][one RaBitQ query residual per centroid].
//
// For graph *construction*, two encoded residuals are compared by the
// existing SpaceRaBitQ symmetric proxy, plus squared centroid distance:
//   d_proxy(x,y) = ||c_x-c_y||^2 + d_sym(r_x,r_y).
// This is an intentionally cheap symmetric heuristic. It omits cross terms
// 2(c_x-c_y).(r_x-r_y), so it is NOT the true squared L2 estimator. That
// distinction is exactly what this research probe aims to measure.
// For graph *search*, use the actual asymmetric centered RaBitQ estimator.
class CompactCentroidGraphProbe final : public Space {
    static constexpr uint32_t kStored = 0x33515244u;
    static constexpr uint32_t kQuery = 0x33515144u;

    const size_t dim_;
    const size_t data_code_bytes_;
    const size_t query_code_bytes_;
    const size_t data_bytes_;
    const size_t query_bytes_;
    const size_t code_offset_;
    Space& codec_;
    const std::vector<std::vector<float>>& centers_;
    const Matrix* external_fp32_;
    std::vector<float> centroid_distance_sq_;

    static uint32_t load_tag(const void* ptr) {
        uint32_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }
    static void store_tag(void* ptr, uint32_t v) {
        std::memcpy(ptr, &v, sizeof(v));
    }
    static uint16_t load_centroid(const uint8_t* src) {
        uint16_t v = 0;
        std::memcpy(&v, src, sizeof(v));
        return v;
    }
    static void store_centroid(uint8_t* dst, uint16_t v) {
        std::memcpy(dst, &v, sizeof(v));
    }
    size_t read_centroid(const uint8_t* data) const {
        const size_t center = load_centroid(data + sizeof(uint32_t));
        if (center >= centers_.size())
            throw std::runtime_error("compact graph: invalid centroid ID");
        return center;
    }
    static float distance(const void* va, const void* vb, const void* param) {
        const auto* self = static_cast<const CompactCentroidGraphProbe*>(param);
        const auto* a = static_cast<const uint8_t*>(va);
        const auto* b = static_cast<const uint8_t*>(vb);
        const uint32_t ta = load_tag(a), tb = load_tag(b);

        if (ta == kStored && tb == kStored) {
            if (self->external_fp32_) {
                // Build-time-only control: original FP32 values are stored
                // outside the HNSW nodes and looked up through a test ID.
                // Query scoring NEVER reads this external array.
                const size_t id_offset =
                    sizeof(uint32_t) + sizeof(uint16_t);
                const uint32_t ia = load_tag(a + id_offset);
                const uint32_t ib = load_tag(b + id_offset);
                if (ia >= self->external_fp32_->count ||
                    ib >= self->external_fp32_->count)
                    throw std::runtime_error(
                        "compact graph: out-of-range external FP32 ID");
                return fp32_distance(
                    self->external_fp32_->row(ia),
                    self->external_fp32_->row(ib),
                    self->dim_, false);
            }
            const size_t ca = self->read_centroid(a);
            const size_t cb = self->read_centroid(b);
            const float symmetric_residual = self->codec_.get_dist_func()(
                a + self->code_offset_,
                b + self->code_offset_,
                self->codec_.get_dist_func_param());
            return self->centroid_distance_sq_[ca * self->centers_.size() + cb]
                   + symmetric_residual;
        }
        if ((ta == kStored && tb == kQuery) ||
            (ta == kQuery && tb == kStored)) {
            const uint8_t* query = ta == kQuery ? a : b;
            const uint8_t* data = ta == kStored ? a : b;
            const size_t center = self->read_centroid(data);
            const uint8_t* query_code = query + sizeof(uint32_t)
                                     + center * self->query_code_bytes_;
            const uint8_t* data_code = data + self->code_offset_;
            return self->codec_.get_dist_func()(
                query_code, data_code, self->codec_.get_dist_func_param());
        }
        throw std::runtime_error("compact graph: invalid record markers");
    }

public:
    CompactCentroidGraphProbe(
        Space& codec, const std::vector<std::vector<float>>& centers,
        size_t dim, const Matrix* external_fp32 = nullptr)
        : dim_(dim),
          data_code_bytes_(codec.get_data_size()),
          query_code_bytes_(codec.get_query_data_size()),
          data_bytes_(sizeof(uint32_t) + sizeof(uint16_t)
                      + (external_fp32 ? sizeof(uint32_t) : 0)
                      + data_code_bytes_),
          query_bytes_(sizeof(uint32_t)
                       + centers.size() * query_code_bytes_),
          code_offset_(sizeof(uint32_t) + sizeof(uint16_t)
                       + (external_fp32 ? sizeof(uint32_t) : 0)),
          codec_(codec), centers_(centers),
          external_fp32_(external_fp32),
          centroid_distance_sq_(centers.size() * centers.size(), 0.0f) {
        for (size_t i = 0; i < centers_.size(); ++i)
            for (size_t j = 0; j < centers_.size(); ++j)
                centroid_distance_sq_[i * centers_.size() + j] =
                    float(squared_distance(centers_[i].data(),
                                           centers_[j].data(), dim_));
    }

    size_t get_data_size() override { return data_bytes_; }
    size_t get_query_data_size() override { return query_bytes_; }
    hnswlib::DISTFUNC<float> get_dist_func() override { return &distance; }
    void* get_dist_func_param() override { return this; }

    void pack_data(uint16_t center, const uint8_t* code,
                   uint8_t* output, uint32_t original_id) const {
        store_tag(output, kStored);
        store_centroid(output + sizeof(uint32_t), center);
        if (external_fp32_)
            store_tag(output + sizeof(uint32_t) + sizeof(uint16_t),
                      original_id);
        std::memcpy(output + code_offset_, code, data_code_bytes_);
    }

    void pack_query(const float* query, uint8_t* output) const {
        store_tag(output, kQuery);
        std::vector<float> residual(dim_);
        uint8_t* codes = output + sizeof(uint32_t);
        for (size_t c = 0; c < centers_.size(); ++c) {
            for (size_t d = 0; d < dim_; ++d)
                residual[d] = query[d] - centers_[c][d];
            codec_.quantize_query(residual.data(),
                                  codes + c * query_code_bytes_);
        }
    }
};

static void run_compact_probe(
    const Options& cfg, const Dataset& data, const Neighbors& truth,
    Space& codec, const Encoded& learned_codes,
    const std::vector<std::vector<float>>& centers,
    const Results& learned_scan, bool build_from_fp32) {

    const size_t n = data.base.count;
    const size_t nq = data.queries.count;
    const size_t code_width = codec.get_data_size();
    if (learned_codes.codes.size() != n * code_width ||
        learned_codes.centroid_ids.size() != n)
        throw std::runtime_error("compact graph: missing encoder outputs");

    if (build_from_fp32 &&
        n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
        throw std::length_error(
            "compact FP32 construction requires at most 2^32-1 vectors");

    // FP32 data are available OUTSIDE the graph only while building.
    // The test adds a 4-byte ID to compact codes to look up that data.
    CompactCentroidGraphProbe compact(
        codec, centers, data.base.dim,
        build_from_fp32 ? &data.base : nullptr);
    hnswlib::HierarchicalNSW<float> index(
        &compact, n, cfg.graph_m, cfg.ef_construction);
    std::cout << "\nCompact centroid graph control: stored record="
              << compact.get_data_size() << " B/vec"
              << " (" << code_width
              << " B residual code + 2 B centroid ID + 4 B test marker"
              << (build_from_fp32 ? " + 4 B build lookup ID" : "")
              << "), M=" << cfg.graph_m
              << " efConstruction=" << cfg.ef_construction << ".\n"
              << (build_from_fp32
                  ? "Graph uses external FP32 data for data-data construction; "
                    "searches use asymmetric centered RaBitQ, without reading "
                    "the FP32 build lookup data.\n"
                  : "Graph uses centroid squared separation plus RaBitQ "
                    "symmetric residual proxy; searches use asymmetric "
                    "centered RaBitQ.\n")
              << std::flush;
    std::vector<uint8_t> buffer(compact.get_data_size());
    const auto build_start = Clock::now();
    for (size_t i = 0; i < n; ++i) {
        compact.pack_data(
            learned_codes.centroid_ids[i],
            learned_codes.codes.data() + i * code_width,
            buffer.data(), static_cast<uint32_t>(i));
        index.addPoint(buffer.data(), i);
    }
    const double build_s = seconds(build_start, Clock::now());
    std::cout << (build_from_fp32 ? "Compact FP32-built graph" : "Compact proxy-built graph")
              << " build seconds=" << build_s << '\n'
              << std::flush;

    // Query rotation is repeated K times for now, just as in the
    // estimator-only probe; this is a recall experiment, not tuned QPS.
    const size_t query_width = compact.get_query_data_size();
    std::vector<uint8_t> query_codes(nq * query_width);
    double encode_s = 0.0;
    for (size_t q = 0; q < nq; ++q) {
        const auto start = Clock::now();
        compact.pack_query(data.queries.row(q),
                           query_codes.data() + q * query_width);
        encode_s += seconds(start, Clock::now());
    }

    std::cout << "  pool  efSearch  codec scan  compact HNSW"
              << "  graph loss(pp)  search ms/q  rerank ms/q"
              << "   effective QPS\n";
    // For an efSearch sweep, reuse this single 100K graph and the already
    // encoded queries.  Floors that collapse to the same effective ef
    // (e.g. C1000 implies ef>=2000) are measured only once.
    const std::vector<size_t> floors = cfg.ef_sweep.empty()
        ? std::vector<size_t>{cfg.ef_floor}
        : cfg.ef_sweep;
    for (size_t p = 0; p < learned_scan.depths.size(); ++p) {
        const size_t depth = learned_scan.depths[p];
        const double oracle = learned_scan.coverage[p];
        size_t previous_ef = 0;
        for (size_t floor : floors) {
            const size_t ef = std::min(n,
                std::max(floor, depth > n/2 ? n : 2 * depth));
            if (ef == previous_ef) continue;
            previous_ef = ef;
            index.setEf(ef);

            // Warm query graph memory and dynamic dispatch.
            (void)index.searchKnn(query_codes.data(), depth);

            size_t correct = 0;
            double search_s = 0.0, rerank_s = 0.0;
            for (size_t q = 0; q < nq; ++q) {
                const auto search_start = Clock::now();
                auto heap = index.searchKnn(
                    query_codes.data() + q * query_width, depth);
                const auto search_end = Clock::now();

                std::vector<Entry> rescored;
                rescored.reserve(depth);
                while (!heap.empty()) {
                    const size_t id = size_t(heap.top().second);
                    rescored.emplace_back(
                        fp32_distance(data.queries.row(q),
                                      data.base.row(id), data.base.dim, cfg.ip),
                        id);
                    heap.pop();
                }
                const auto limit = std::min(cfg.k, rescored.size());
                std::partial_sort(rescored.begin(), rescored.begin() + limit,
                                  rescored.end());
                std::vector<size_t> selected;
                selected.reserve(limit);
                for (size_t j = 0; j < limit; ++j)
                    selected.push_back(rescored[j].second);
                correct += matches(selected, truth[q]);
                const auto rerank_end = Clock::now();
                search_s += seconds(search_start, search_end);
                rerank_s += seconds(search_end, rerank_end);
            }

            const double coverage = double(correct) / (nq * cfg.k);
            const double per_query = (search_s + rerank_s + encode_s) / nq;
            std::cout << std::right << std::setw(6) << depth
                      << std::setw(10) << ef
                      << std::setw(12) << oracle
                      << std::setw(14) << coverage
                      << std::setw(16) << (oracle - coverage) * 100.0
                      << std::setw(13) << 1000.0 * search_s / nq
                      << std::setw(14) << 1000.0 * rerank_s / nq
                      << std::setw(16) << 1.0 / per_query << '\n';
        }
    }
    std::cout << "Untuned query encoding ms/query="
              << 1000.0 * encode_s / nq
              << ". Effective QPS includes this encoding, HNSW search, "
                 "and exact reranking using FP32 originals kept outside "
                 "the compressed graph. It excludes embedding generation. "
                 "This is a benchmark-only construction control, NOT HIX "
                 "serialization or a production-validated graph. "
                 "Raw FP32 source vectors remain available externally for "
                 "ground truth/rerank in both modes.\n";
}

static Options parse(int argc, char** argv) {
    Options cfg;
    // Keep the existing positional CLI stable.  Optional suffixes can
    // appear in either order:
    //   ... base.fvecs queries.fvecs --ef-floor 2000 --compact
    //   ... base.fvecs queries.fvecs --compact --ef-floor 2000
    bool saw_mode = false, saw_ef = false, saw_sweep = false;
    bool saw_graph_m = false, saw_ef_construction = false;
    while (argc > 1) {
        const std::string last = argv[argc - 1];
        if (last == "--graph" || last == "--compact" ||
            last == "--compact-fp32") {
            if (saw_mode)
                throw std::invalid_argument("specify only one graph mode");
            cfg.graph = last == "--graph";
            cfg.compact = last == "--compact";
            cfg.compact_fp32 = last == "--compact-fp32";
            saw_mode = true;
            --argc;
        } else if (argc > 2 &&
                   std::string(argv[argc - 2]) == "--ef-floor") {
            if (saw_ef)
                throw std::invalid_argument("duplicate --ef-floor");
            const std::string value = argv[argc - 1];
            if (value.empty() || value[0] == '-')
                throw std::invalid_argument("--ef-floor must be positive");
            size_t parsed = 0;
            cfg.ef_floor = std::stoull(value, &parsed);
            if (parsed != value.size() || cfg.ef_floor == 0)
                throw std::invalid_argument("--ef-floor must be positive");
            saw_ef = true;
            argc -= 2;
        } else if (argc > 2 &&
                   std::string(argv[argc - 2]) == "--ef-sweep") {
            if (saw_sweep)
                throw std::invalid_argument("duplicate --ef-sweep");
            const std::string value = argv[argc - 1];
            size_t start = 0;
            while (true) {
                const size_t comma = value.find(',', start);
                const std::string part = value.substr(
                    start, comma == std::string::npos
                        ? std::string::npos : comma - start);
                if (part.empty() || part[0] == '-')
                    throw std::invalid_argument(
                        "--ef-sweep needs positive comma-separated integers");
                size_t used = 0;
                const size_t parsed = std::stoull(part, &used);
                if (used != part.size() || parsed == 0)
                    throw std::invalid_argument(
                        "--ef-sweep needs positive comma-separated integers");
                cfg.ef_sweep.push_back(parsed);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            std::sort(cfg.ef_sweep.begin(), cfg.ef_sweep.end());
            cfg.ef_sweep.erase(
                std::unique(cfg.ef_sweep.begin(), cfg.ef_sweep.end()),
                cfg.ef_sweep.end());
            saw_sweep = true;
            argc -= 2;
        } else if (argc > 2 &&
                   std::string(argv[argc - 2]) == "--graph-m") {
            if (saw_graph_m)
                throw std::invalid_argument("duplicate --graph-m");
            const std::string value = argv[argc - 1];
            if (value.empty() || value[0] == '-')
                throw std::invalid_argument("--graph-m must be positive");
            size_t parsed = 0;
            cfg.graph_m = std::stoull(value, &parsed);
            if (parsed != value.size() || cfg.graph_m < 2 ||
                cfg.graph_m > 128)
                throw std::invalid_argument("--graph-m must be in [2,128]");
            saw_graph_m = true;
            argc -= 2;
        } else if (argc > 2 &&
                   std::string(argv[argc - 2]) == "--ef-construction") {
            if (saw_ef_construction)
                throw std::invalid_argument("duplicate --ef-construction");
            const std::string value = argv[argc - 1];
            if (value.empty() || value[0] == '-')
                throw std::invalid_argument("--ef-construction must be positive");
            size_t parsed = 0;
            cfg.ef_construction = std::stoull(value, &parsed);
            if (parsed != value.size() || cfg.ef_construction == 0)
                throw std::invalid_argument(
                    "--ef-construction must be positive");
            saw_ef_construction = true;
            argc -= 2;
        } else {
            break;
        }
    }
    if (saw_ef && saw_sweep)
        throw std::invalid_argument(
            "choose --ef-floor or --ef-sweep, not both");
    if ((saw_sweep || saw_graph_m || saw_ef_construction) &&
        !(cfg.compact || cfg.compact_fp32))
        throw std::invalid_argument(
            "--ef-sweep, --graph-m and --ef-construction "
            "require --compact or --compact-fp32");
    if (cfg.ef_construction < cfg.graph_m)
        throw std::invalid_argument(
            "--ef-construction must be >= --graph-m");
    if (argc > 9)
        throw std::invalid_argument("too many arguments");
    if (argc > 1) cfg.n = std::stoull(argv[1]);
    if (argc > 2) cfg.nq = std::stoull(argv[2]);
    if (argc > 3) cfg.k = std::stoull(argv[3]);
    if (argc > 4) cfg.max_pool = std::stoull(argv[4]);
    if (argc > 5) cfg.centroid_count = std::stoull(argv[5]);
    if (argc > 6) {
        const std::string metric = argv[6];
        if (metric != "l2" && metric != "ip")
            throw std::invalid_argument("metric must be l2 or ip");
        cfg.ip = metric == "ip";
    }
    if (argc > 7) cfg.base_file = argv[7];
    if (argc > 8) cfg.query_file = argv[8];

    if (cfg.base_file.empty() != cfg.query_file.empty())
        throw std::invalid_argument("supply both base.fvecs and query.fvecs");
    if (cfg.n < 100 || cfg.nq < 1 || cfg.k < 1 || cfg.k > cfg.n ||
        cfg.max_pool < cfg.k || cfg.max_pool > cfg.n ||
        cfg.centroid_count < 1 || cfg.centroid_count > 65535 ||
        cfg.centroid_count > cfg.n)
        throw std::invalid_argument(
            "require N>=100, Q>=1, 1<=k<=max_pool<=N and "
            "1<=centroids<=min(N,65535)");
    return cfg;
}

int main(int argc, char** argv) {
    try {
        const Options cfg = parse(argc, argv);
        const Dataset data = make_dataset(cfg);
        const auto truth_start = Clock::now();
        const Neighbors truth = exact_truth(data, cfg.k, cfg.ip);
        const auto truth_end = Clock::now();

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "RaBitQ centroid probe: estimator-only comparison"
                  << (cfg.graph ? " + optional FP32-graph control\n"
                         : cfg.compact ? " + experimental compact HNSW control\n"
                         : cfg.compact_fp32
                             ? " + compact FP32-built HNSW control\n"
                             : " (NO HNSW)\n")
                  << "Dataset=" << (data.real_embeddings ? "fvecs" : "10-cluster synthetic")
                  << " normalized=true N=" << data.base.count
                  << " Q=" << data.queries.count
                  << " dim=" << data.base.dim
                  << " k=" << cfg.k
                  << " max_pool=" << cfg.max_pool
                  << " K=" << cfg.centroid_count
                  << " metric=" << (cfg.ip ? "ip" : "l2")
                  << " querySeed=" << (data.real_embeddings ? "from-fvecs" : "424242")
                  << '\n'
                  << "FP32 exact truth seconds="
                  << seconds(truth_start, truth_end) << '\n'
                  << "Distances use squared L2 of residuals: "
                     "same ranking as IP for normalized vectors.\n"
                  << "All recall values are against the same held-out FP32 top-"
                  << cfg.k << " (exact rescoring after candidate selection).\n"
                  << std::flush;

        // Shared deterministic rotation for zero-centroid and residual modes.
        hnswlib::SpaceRaBitQ codec(data.base.dim, false);
        Space& space = codec;
        std::vector<std::vector<float>> zero_center(
            1, std::vector<float>(data.base.dim, 0.0f));

        const auto start_zero = Clock::now();
        auto zero_codes = encode_data(data.base, space, zero_center, true);
        const Results zero = evaluate(
            data, truth, space, zero_center, zero_codes, cfg.k, cfg.max_pool);
        std::cout << "zero-centroid encoded in s="
                  << zero_codes.encoding_seconds
                  << " evaluated in s=" << seconds(start_zero, Clock::now())
                  << " residual mean norm2=" << zero_codes.mean_residual_norm2
                  << '\n' << std::flush;
        // Keep only one encoded base in memory at a time.
        if (!cfg.graph)
            zero_codes = Encoded{};

        const auto start_training = Clock::now();
        auto learned_centers = train_centroids(
            data.base, cfg.centroid_count, 4096);
        const double training_seconds = seconds(start_training, Clock::now());
        auto learned_codes = encode_data(
            data.base, space, learned_centers, false);
        const Results learned = evaluate(
            data, truth, space, learned_centers, learned_codes,
            cfg.k, cfg.max_pool);

        std::cout << "learned centroids K=" << cfg.centroid_count
                  << " train sample=" << std::min(size_t(4096), data.base.count)
                  << " train seconds=" << training_seconds
                  << " encoded in s=" << learned_codes.encoding_seconds
                  << " residual mean norm2="
                  << learned_codes.mean_residual_norm2 << '\n'
                  << "Stored vector payload: zero=" << space.get_data_size()
                  << " B, learned=" << (space.get_data_size() + sizeof(uint16_t))
                  << " B including a 2-byte centroid ID; plus "
                  << cfg.centroid_count * data.base.dim * sizeof(float)
                  << " B of shared FP32 centers.\n";

        std::cout << std::left << std::setw(13) << "Candidate pool"
                  << std::right << std::setw(19) << "Zero-centroid"
                  << std::setw(19) << "Learned-centroid"
                  << std::setw(15) << "Gain (pp)" << '\n';
        for (size_t p = 0; p < zero.depths.size(); ++p) {
            const double old_recall = zero.coverage[p];
            const double new_recall = learned.coverage[p];
            std::cout << std::left << std::setw(13) << zero.depths[p]
                      << std::right << std::setw(19) << old_recall
                      << std::setw(19) << new_recall
                      << std::setw(15) << (new_recall - old_recall) * 100.0
                      << '\n';
        }
        std::cout << "Query encoding ms/query (untuned experimental code): zero="
                  << 1000.0 * zero.query_encoding_seconds / data.queries.count
                  << " learned=" << 1000.0 * learned.query_encoding_seconds /
                                    data.queries.count << '\n'
                  << "Scan seconds (NOT HNSW/QPS): zero="
                  << zero.scanning_seconds
                  << " learned=" << learned.scanning_seconds << '\n'
                  << "Important: K-means uses only corpus samples. "
                     "No graph, no pruning, no production metric changed. "
                     "Full FP32 source vectors remain in memory. "
                     "This is a candidate-recall experiment, not a "
                     "claim of real semantic retrieval quality.\n";

        if (cfg.graph)
            run_graph_probe(cfg, data, truth, space,
                            zero_codes, learned_codes,
                            learned_centers, zero, learned);
        else if (cfg.compact || cfg.compact_fp32)
            run_compact_probe(cfg, data, truth, space,
                              learned_codes, learned_centers, learned,
                              cfg.compact_fp32);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "rabitq_centroid_probe: " << e.what() << '\n'
                  << "Usage: rabitq_centroid_probe [N=100000] [Q=50] [k=10] "
                     "[max_pool=5000] [centroids=10] [l2|ip] "
                     "[base.fvecs query.fvecs] [--graph|--compact|--compact-fp32] [--ef-floor N|--ef-sweep A,B,...] [--graph-m M] [--ef-construction N]\n";
        return 1;
    }
}
