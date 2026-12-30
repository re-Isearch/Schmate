// Manual, graph-free codec-fidelity benchmark for RaBitQ, RaBitQ-Extended
// and Schmate's actual calibrated INT8/L2 quantizer.
//
// Usage:
//   ./rabitq_extended_probe [N=5000] [Q=100] [k=10] [pool=200]
//                           [base.fvecs query.fvecs]
//                           [--base-seed 1337] [--sweep] [--dense]
//                           [--hadamard] [--hare-only] [--hare-bits 2..6] [--two-stage] [--coarse-lut 4|8] [--coarse-lut-f32] [--coarse-lut-u8] [--coarse-unroll 1|4|8] [--coarse-block 1|4|8|16] [--coarse-transpose] [--verify-coarse] [--coarse-split] [--native-split] [--csv results.csv] [--query-stats queries.csv] [--rank-output ranks.csv] [--rank-depth K]
//
// With no files, use a fixed 384D synthetic 10-cluster corpus with held-out
// queries. The default corpus RNG seed MUST differ from the RaBitQ rotation's
// seed 42; using both equal to 42 makes the first cluster centers lie exactly
// in the span of the first rotation rows, an artificial sign-code pathology.
// --base-seed 42 intentionally reproduces this confounded historical dataset.
// With files, load exactly N and Q records (int32 dimension, D floats)
// and normalize both matrices to unit L2. Q8 trains on up to 4096 *corpus*
// vectors (no query leakage) using a fixed-seed reservoir.
//
// This is an exhaustive CODEC scan, not HNSW and not BEIR:
// - Exact normalized FP32 squared-L2 top-k supplies the oracle.
// - Codec recall@k: intersection with FP32 top-k when ranking ALL N codes.
// - Coverage@pool: fraction of FP32 top-k occurring in a code top-pool.
// - MAE/RMSE: codec distance vs exact squared L2, over ALL Q*N pairs.
// - Query encoding and scan+top-pool timing are reported separately.
// Q8 uses Schmate SpaceQuantized<INT8,STANDARD> on BOTH corpus and queries.
// RaBitQ and RaBitQEx retain asymmetric FP32 query representations.
// No pretense that these are equivalent query precision or graph timings.
//
// Not a CTest: accuracy is an empirical question, not a hardcoded threshold.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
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
#include "hnswlib/space_rabitq_dense.h"
#include "hnswlib/hare_config.h"
#include "hnswlib/hare_storage.h"
#include "hare_lut4_u8_test.h"

using Clock = std::chrono::steady_clock;
using Space = hnswlib::SpaceInterface<float>;
using Entry = std::pair<float, size_t>;
using OracleEntry = std::pair<double, size_t>; // preserve double-accumulated FP32 scores

struct Options {
    size_t n = 5000;
    size_t nq = 100;
    size_t k = 10;
    size_t pool = 200;
    uint32_t synthetic_base_seed = 1337; // independent of rotation RNG seed 42
    bool sweep = false;  // manual sparse-residual count/byte-budget control
    bool dense = false;  // manual low-bit, all-dimension correction control
    bool hadamard = false; // compare opt-in fast seeded Walsh-Hadamard
    bool two_stage = false; // sign-only shortlist + full residual rerank
    std::string base_file, query_file, csv_file, query_stats_file, rank_output;
    size_t rank_depth = 0; // diagnostic export; independent of oracle k
    bool hare_only = false;
    unsigned hare_bits = 0; // 0 selects all residual depths
    unsigned coarse_lut = 0;
    bool coarse_lut_f32 = false;
    bool coarse_lut_u8 = false; // probe-only; not a HareConfig precision
    unsigned coarse_unroll = 1;
    unsigned coarse_block = 1;
    bool coarse_transpose = false;
    bool verify_coarse = false;
    bool coarse_split = false;
    bool native_split = false;
    const char* coarse_precision_name() const {
        return !coarse_lut ? "none" : coarse_lut_u8 ? "U8" :
            coarse_lut_f32 ? "FP32" : "FP64";
    }
    hnswlib::HareConfig hare_config() const {
        using namespace hnswlib;
        HareConfig c;
        c.residual = static_cast<HareResidual>(hare_bits ? hare_bits : 5);
        c.layout = !coarse_split ? HareLayout::Interleaved :
            !coarse_transpose ? HareLayout::Split :
            coarse_block == 4 ? HareLayout::Transposed4 :
            coarse_block == 8 ? HareLayout::Transposed8 : HareLayout::Transposed16;
        c.kernel = !coarse_lut ? HareKernel::Scalar :
            coarse_lut == 4 ? HareKernel::LUT4 :
            coarse_block == 4 ? HareKernel::LUT8_B4 :
            coarse_block == 8 ? HareKernel::LUT8_B8 :
            coarse_block == 16 ? HareKernel::LUT8_B16 :
            coarse_unroll == 4 ? HareKernel::LUT8_U4 :
            coarse_unroll == 8 ? HareKernel::LUT8_U8 : HareKernel::LUT8;
        c.precision = coarse_lut_f32 ? HarePrecision::FP32 : HarePrecision::FP64;
        c.search = two_stage ? HareSearch::TwoStage : HareSearch::Exhaustive;
        c.candidates = pool;
        return c;
    }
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
    std::vector<std::vector<float>> synthetic_centers;
};

struct QueryOutcome {
    size_t matches, coarse_matches;
    double scan_ms, select_ms, fine_ms;
};

struct Results {
    size_t topk_correct = 0, depth10_correct = 0, pool_correct = 0;
    double sum_error = 0.0, sum_abs_error = 0.0, sum_squared_error = 0.0;
    double encode_data_s = 0.0, encode_query_s = 0.0, scan_s = 0.0;
    std::vector<double> scan_ms;
    std::vector<QueryOutcome> outcomes;
    std::vector<uint32_t> rank_ids;
};

struct Variant {
    std::string name;
    std::unique_ptr<Space> space;
    size_t data_width = 0, query_width = 0;
    std::vector<uint8_t> codes, queries;
    Results result;
    // Experimental duplicate prefix array, not a new storage format.
    std::vector<uint8_t> coarse_codes;
    size_t coarse_width = 0;
    double coarse_copy_s = 0;
    bool native_split = false;
    size_t verified_coarse_pairs = 0;
    double coarse_abs_error = 0.0, coarse_squared_error = 0.0;
    double coarse_max_error = 0.0, coarse_max_allowed_error = 0.0;
};

// One row for a real two-stage codec pipeline:
// scan all N with sign-only RBQ1 -> select coarse top C
// -> score ONLY C candidates with dense residuals -> final top k.
struct TwoStageResult {
    size_t variant_index = 0, candidates = 0;
    size_t coarse_ceiling_correct = 0, final_correct = 0;
    double coarse_scan_s = 0, coarse_select_s = 0, fine_rerank_s = 0;
    std::vector<double> total_ms;
    std::vector<QueryOutcome> outcomes;
    std::vector<uint32_t> rank_ids;
};

// Probe-only query-local tables for the existing RBD2/RDH2 layout.
// Build each row in double precision, then round each entry once to
// the selected storage precision. Accumulation remains double in both
// paths. Grouping and optional FP32 table rounding can affect ties.
template <typename TableValue>
class CoarseLut {
    unsigned width_, unroll_;
    size_t groups_, stride_, sign_bytes_;
    double query_norm_;
    std::vector<TableValue> table_;
    static float read(const uint8_t* p) {
        float v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
public:
    CoarseLut(const uint8_t* q, size_t dim, unsigned width, unsigned unroll)
        : width_(width), unroll_(unroll), groups_((dim + width - 1) / width),
          stride_(size_t(1) << width), sign_bytes_((dim + 7) / 8),
          query_norm_(read(q + 4)), table_(groups_ * stride_) {
        for (size_t g = 0; g < groups_; ++g) {
            double values[8] = {};
            double negative_sum = 0;
            for (unsigned j = 0; j < width_; ++j) {
                const size_t d = g * width_ + j;
                if (d < dim) values[j] = read(q + 8 + d * sizeof(float));
                negative_sum -= values[j];
            }
            double row[256]; // scratch: never propagate FP32 rounding through recurrence
            row[0] = negative_sum;
            for (size_t m = 1; m < stride_; ++m) {
                const unsigned bit = __builtin_ctz(static_cast<unsigned>(m));
                row[m] = row[m & (m - 1)] + 2.0 * values[bit];
            }
            for (size_t m = 0; m < stride_; ++m)
                table_[g * stride_ + m] = static_cast<TableValue>(row[m]);
        }
    }
    // Independent accumulators expose load/add parallelism without
    // changing table entries. Explicit lanes avoid relying on reassociation.
    template <unsigned U>
    double dot8(const uint8_t* signs) const {
        double a[U] = {};
        size_t g = 0;
        for (; groups_ - g >= U; g += U) {
            if constexpr (U > 0) a[0] += table_[(g + 0) * 256 + signs[g + 0]];
            if constexpr (U > 1) a[1] += table_[(g + 1) * 256 + signs[g + 1]];
            if constexpr (U > 2) a[2] += table_[(g + 2) * 256 + signs[g + 2]];
            if constexpr (U > 3) a[3] += table_[(g + 3) * 256 + signs[g + 3]];
            if constexpr (U > 4) a[4] += table_[(g + 4) * 256 + signs[g + 4]];
            if constexpr (U > 5) a[5] += table_[(g + 5) * 256 + signs[g + 5]];
            if constexpr (U > 6) a[6] += table_[(g + 6) * 256 + signs[g + 6]];
            if constexpr (U > 7) a[7] += table_[(g + 7) * 256 + signs[g + 7]];
        }
        double dot = 0;
        for (unsigned j = 0; j < U; ++j) dot += a[j];
        for (; g < groups_; ++g) dot += table_[g * 256 + signs[g]];
        return dot;
    }
    // Row-major traversal across B database records. Each lane retains
    // the original sequential group accumulation order. Optional repacking
    // changes only the temporary prefix layout, not the codec.
    template <unsigned B, bool Transposed>
    void scan_blocks(const uint8_t* base, size_t stride, size_t n,
                     std::vector<Entry>& out) const {
        size_t i = 0;
        for (; n - i >= B; i += B) {
            const uint8_t* block = base + i * stride;
            double dot[B] = {};
            for (size_t g = 0; g < groups_; ++g) {
                const TableValue* row = table_.data() + g * 256;
                for (unsigned j = 0; j < B; ++j)
                    dot[j] += row[block[Transposed ? g * B + j : j * stride + 8 + g]];
            }
            for (unsigned j = 0; j < B; ++j) {
                const uint8_t* meta = Transposed
                    ? block + groups_ * B + j * 2 * sizeof(float)
                    : block + j * stride + 8 + sign_bytes_;
                const double norm = read(meta);
                const double alpha = read(meta + sizeof(float));
                const float value = static_cast<float>(
                    norm + query_norm_ - 2.0 * (alpha * dot[j]));
                if (!std::isfinite(value))
                    throw std::runtime_error("nonfinite BlockScan distance");
                out[i + j] = Entry{value, i + j};
            }
        }
        for (; i < n; ++i) {
            const float value = distance(base + i * stride);
            if (!std::isfinite(value))
                throw std::runtime_error("nonfinite BlockScan tail distance");
            out[i] = Entry{value, i};
        }
    }
    void scan_blocked(const uint8_t* base, size_t stride, size_t n,
                      std::vector<Entry>& out, unsigned block, bool transpose) const {
        switch (block) {
            case 4: if (transpose) scan_blocks<4, true>(base, stride, n, out); else scan_blocks<4, false>(base, stride, n, out); break;
            case 8: if (transpose) scan_blocks<8, true>(base, stride, n, out); else scan_blocks<8, false>(base, stride, n, out); break;
            case 16: if (transpose) scan_blocks<16, true>(base, stride, n, out); else scan_blocks<16, false>(base, stride, n, out); break;
            default: throw std::invalid_argument("invalid coarse block size");
        }
    }
    // Probe normalizes vectors and uses L2 only. Records were encoded
    // by the matching codec in this process, not loaded from disk.
    float distance(const uint8_t* data) const {
        const uint8_t* signs = data + 8;
        double dot = 0;
        if (width_ == 4) {
            for (size_t g = 0; g < groups_; ++g)
                dot += table_[g * 16 + ((signs[g / 2] >> (4 * (g % 2))) & 15u)];
        } else if (unroll_ == 4) {
            dot = dot8<4>(signs);
        } else if (unroll_ == 8) {
            dot = dot8<8>(signs);
        } else {
            for (size_t g = 0; g < groups_; ++g)
                dot += table_[g * 256 + signs[g]];
        }
        const double norm = read(signs + sign_bytes_);
        const double alpha = read(signs + sign_bytes_ + sizeof(float));
        return static_cast<float>(norm + query_norm_ - 2.0 * (alpha * dot));
    }
};

static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

static double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t at = std::min(values.size() - 1,
        static_cast<size_t>(std::ceil(fraction * values.size())) - 1);
    return values[at];
}

static void normalize(float* x, size_t dim) {
    double squared = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        if (!std::isfinite(x[d]))
            throw std::invalid_argument("nonfinite FP32 embedding");
        squared += double(x[d]) * x[d];
    }
    if (!(squared > 0.0) || !std::isfinite(squared))
        throw std::invalid_argument("cannot normalize zero/nonfinite embedding");
    const double inv = 1.0 / std::sqrt(squared);
    for (size_t d = 0; d < dim; ++d)
        x[d] = static_cast<float>(double(x[d]) * inv);
}

static Matrix read_fvecs(const std::string& path, size_t count,
                         size_t expected_dim = 0) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open .fvecs: " + path);

    Matrix matrix;
    matrix.dim = expected_dim;
    for (size_t i = 0; i < count; ++i) {
        int32_t d = 0;
        if (!input.read(reinterpret_cast<char*>(&d), sizeof(d)))
            throw std::runtime_error("not enough .fvecs records: " + path);
        if (d < 2 || d > 65535)
            throw std::runtime_error("invalid .fvecs dimension: " + path);
        if (matrix.dim == 0) matrix.dim = static_cast<size_t>(d);
        if (matrix.dim != static_cast<size_t>(d))
            throw std::runtime_error("inconsistent .fvecs dimensions: " + path);
        if (i == 0) {
            if (count > std::numeric_limits<size_t>::max() / matrix.dim)
                throw std::length_error(".fvecs allocation overflows");
            matrix.values.resize(count * matrix.dim);
        }
        float* output = matrix.row(i);
        if (!input.read(reinterpret_cast<char*>(output),
                        matrix.dim * sizeof(float)))
            throw std::runtime_error("truncated .fvecs record: " + path);
        normalize(output, matrix.dim);
        ++matrix.count;
    }
    return matrix;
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
    std::mt19937 base_rng(cfg.synthetic_base_seed), query_rng(424242);
    std::normal_distribution<float> base_normal(0.0f, 1.0f);
    std::normal_distribution<float> query_normal(0.0f, 1.0f);
    std::uniform_int_distribution<int> base_cluster(0, 9);
    std::uniform_int_distribution<int> query_cluster(0, 9);
    std::vector<std::vector<float>> centers(10, std::vector<float>(dim));
    for (auto& center : centers)
        for (auto& coordinate : center)
            coordinate = base_normal(base_rng);
    // Retain original cluster directions to reveal RNG/rotation correlations.
    dataset.synthetic_centers = centers;

    const auto generate = [&centers](Matrix& matrix, size_t count,
                                      std::mt19937& rng,
                                      std::normal_distribution<float>& normal,
                                      std::uniform_int_distribution<int>& pick) {
        matrix.dim = dim;
        matrix.count = count;
        matrix.values.resize(count * dim);
        for (size_t i = 0; i < count; ++i) {
            const auto& center = centers[static_cast<size_t>(pick(rng))];
            float* output = matrix.row(i);
            for (size_t d = 0; d < dim; ++d)
                output[d] = center[d] + 0.45f * normal(rng);
            normalize(output, dim);
        }
    };
    generate(dataset.base, cfg.n, base_rng, base_normal, base_cluster);
    generate(dataset.queries, cfg.nq, query_rng, query_normal, query_cluster);
    return dataset;
}

static double exact_l2(const float* x, const float* y, size_t dim) {
    double sum = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const double delta = double(x[d]) - y[d];
        sum += delta * delta;
    }
    return sum;
}

static std::vector<std::vector<float>> calibration_sample(
    const Matrix& matrix, size_t sample_limit) {
    const size_t count = std::min(sample_limit, matrix.count);
    std::vector<size_t> selected(count);
    std::iota(selected.begin(), selected.end(), size_t(0));
    // Fixed-seed, corpus-only reservoir, insensitive to the storage order.
    std::mt19937 rng(20261222);
    for (size_t i = count; i < matrix.count; ++i) {
        std::uniform_int_distribution<size_t> draw(0, i);
        const size_t j = draw(rng);
        if (j < count) selected[j] = i;
    }
    std::vector<std::vector<float>> sample(
        count, std::vector<float>(matrix.dim));
    for (size_t i = 0; i < count; ++i) {
        const float* x = matrix.row(selected[i]);
        std::copy(x, x + matrix.dim, sample[i].begin());
    }
    return sample;
}

static Options parse(int argc, char** argv) {
    Options cfg;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--csv") {
            if (++i == argc) throw std::invalid_argument("--csv needs a path");
            cfg.csv_file = argv[i];
        } else if (std::string(argv[i]) == "--query-stats") {
            if (++i == argc || !*argv[i] || !cfg.query_stats_file.empty())
                throw std::invalid_argument("--query-stats needs one new output path");
            cfg.query_stats_file = argv[i];
        } else if (std::string(argv[i]) == "--rank-output") {
            if (++i == argc || !*argv[i] || !cfg.rank_output.empty())
                throw std::invalid_argument("--rank-output needs one new file");
            cfg.rank_output = argv[i];
        } else if (std::string(argv[i]) == "--rank-depth") {
            if (++i == argc || !*argv[i] || cfg.rank_depth)
                throw std::invalid_argument("--rank-depth needs one positive integer");
            const std::string value = argv[i];
            if (value.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("invalid --rank-depth");
            const auto depth = std::stoull(value);
            if (!depth || depth > std::numeric_limits<size_t>::max())
                throw std::invalid_argument("invalid --rank-depth");
            cfg.rank_depth = static_cast<size_t>(depth);
        } else if (std::string(argv[i]) == "--base-seed") {
            if (++i == argc) throw std::invalid_argument("--base-seed needs a value");
            const auto v = std::stoull(argv[i]);
            if (v > std::numeric_limits<uint32_t>::max())
                throw std::invalid_argument("--base-seed must fit uint32_t");
            cfg.synthetic_base_seed = static_cast<uint32_t>(v);
        } else if (std::string(argv[i]) == "--sweep") {
            cfg.sweep = true;
        } else if (std::string(argv[i]) == "--dense") {
            cfg.dense = true;
        } else if (std::string(argv[i]) == "--hadamard") {
            cfg.hadamard = true;
        } else if (std::string(argv[i]) == "--hare-only") {
            cfg.hare_only = true;
        } else if (std::string(argv[i]) == "--hare-bits") {
            if (++i == argc) throw std::invalid_argument("--hare-bits needs 2..6");
            const std::string bits = argv[i];
            if (bits.size() != 1 || bits[0] < '2' || bits[0] > '6')
                throw std::invalid_argument("--hare-bits needs 2..6");
            cfg.hare_bits = static_cast<unsigned>(bits[0] - '0');
        } else if (std::string(argv[i]) == "--coarse-lut") {
            if (++i == argc) throw std::invalid_argument("--coarse-lut needs 4 or 8");
            const std::string width = argv[i];
            if (width != "4" && width != "8") throw std::invalid_argument("--coarse-lut needs 4 or 8");
            cfg.coarse_lut = width == "4" ? 4 : 8;
        } else if (std::string(argv[i]) == "--coarse-transpose") {
            cfg.coarse_transpose = true;
        } else if (std::string(argv[i]) == "--coarse-block") {
            if (++i == argc) throw std::invalid_argument("--coarse-block needs 1, 4, 8 or 16");
            const std::string b = argv[i];
            if (b != "1" && b != "4" && b != "8" && b != "16")
                throw std::invalid_argument("--coarse-block needs 1, 4, 8 or 16");
            cfg.coarse_block = b == "16" ? 16 : static_cast<unsigned>(b[0] - '0');
        } else if (std::string(argv[i]) == "--coarse-unroll") {
            if (++i == argc) throw std::invalid_argument("--coarse-unroll needs 1, 4 or 8");
            const std::string u = argv[i];
            if (u != "1" && u != "4" && u != "8")
                throw std::invalid_argument("--coarse-unroll needs 1, 4 or 8");
            cfg.coarse_unroll = static_cast<unsigned>(u[0] - '0');
        } else if (std::string(argv[i]) == "--coarse-lut-u8") {
            cfg.coarse_lut_u8 = true;
        } else if (std::string(argv[i]) == "--coarse-lut-f32") {
            cfg.coarse_lut_f32 = true;
        } else if (std::string(argv[i]) == "--native-split") {
            cfg.native_split = true;
            cfg.coarse_split = true;
        } else if (std::string(argv[i]) == "--coarse-split") {
            cfg.coarse_split = true;
        } else if (std::string(argv[i]) == "--verify-coarse") {
            cfg.verify_coarse = true;
        } else if (std::string(argv[i]) == "--two-stage") {
            cfg.two_stage = true;
        } else {
            positional.emplace_back(argv[i]);
        }
    }
    if (positional.size() > 6 || positional.size() == 5)
        throw std::invalid_argument("usage: [N] [Q] [k] [pool] [base.fvecs query.fvecs] [--base-seed value] [--sweep] [--dense] [--hadamard] [--hare-only] [--hare-bits 2..6] [--two-stage] [--coarse-lut 4|8] [--coarse-lut-f32] [--coarse-lut-u8] [--coarse-unroll 1|4|8] [--coarse-block 1|4|8|16] [--coarse-transpose] [--verify-coarse] [--coarse-split] [--native-split] [--csv output.csv] [--query-stats queries.csv] [--rank-output ranks.csv] [--rank-depth K]");
    if (positional.size() > 0) cfg.n = std::stoull(positional[0]);
    if (positional.size() > 1) cfg.nq = std::stoull(positional[1]);
    if (positional.size() > 2) cfg.k = std::stoull(positional[2]);
    if (positional.size() > 3) cfg.pool = std::stoull(positional[3]);
    if (positional.size() == 6) {
        cfg.base_file = positional[4];
        cfg.query_file = positional[5];
    }
    if (!cfg.n || !cfg.nq || !cfg.k || cfg.k > cfg.pool ||
        cfg.pool > cfg.n || cfg.n > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("require 1<=k<=pool<=N<=2^32-1 and Q>=1");
    if (!cfg.rank_output.empty()) {
        // Diagnostic ranking is intentionally separate from published timing CSVs.
        if (!cfg.csv_file.empty() || !cfg.query_stats_file.empty())
            throw std::invalid_argument("--rank-output excludes timing CSV and query-stats output");
        if (!cfg.rank_depth)
            cfg.rank_depth = std::min(cfg.pool, std::max(cfg.k, size_t(100)));
        if (cfg.rank_depth < cfg.k || cfg.rank_depth > cfg.pool ||
            cfg.nq > std::numeric_limits<size_t>::max() / cfg.rank_depth)
            throw std::invalid_argument("rank export requires k<=depth<=pool and nonoverflowing row count");
        if (std::filesystem::exists(cfg.rank_output) ||
            std::filesystem::is_symlink(cfg.rank_output))
            throw std::invalid_argument("--rank-output requires a new file");
    } else if (cfg.rank_depth) {
        throw std::invalid_argument("--rank-depth requires --rank-output");
    }
    if (cfg.hare_only) {
        if (cfg.dense || cfg.sweep)
            throw std::invalid_argument("--hare-only excludes --dense and --sweep");
        cfg.hadamard = true;
        cfg.two_stage = true;
    }
    if (cfg.hare_bits && !cfg.hadamard)
        throw std::invalid_argument("--hare-bits requires --hadamard or --hare-only");
    if (cfg.native_split && !cfg.hare_only)
        throw std::invalid_argument("--native-split requires --hare-only");
    if (cfg.coarse_transpose && (!cfg.coarse_split || cfg.coarse_block == 1))
        throw std::invalid_argument("--coarse-transpose requires --coarse-split and --coarse-block 4, 8 or 16");
    if (cfg.coarse_block != 1 && (cfg.coarse_lut != 8 || cfg.coarse_unroll != 1))
        throw std::invalid_argument("--coarse-block requires LUT8 and --coarse-unroll 1");
    if (cfg.coarse_unroll != 1 && cfg.coarse_lut != 8)
        throw std::invalid_argument("--coarse-unroll 4 or 8 requires --coarse-lut 8");
    if (cfg.coarse_lut_f32 && !cfg.coarse_lut)
        throw std::invalid_argument("--coarse-lut-f32 requires --coarse-lut 4 or 8");
    if (cfg.coarse_lut_u8 && (cfg.coarse_lut != 4 || cfg.coarse_lut_f32 ||
                            !cfg.native_split || cfg.coarse_block != 1 ||
                            cfg.coarse_unroll != 1 || cfg.coarse_transpose))
        throw std::invalid_argument("--coarse-lut-u8 requires LUT4 native split, no FP32, block or unroll option");
    if ((cfg.coarse_lut || cfg.verify_coarse || cfg.coarse_split) && !cfg.two_stage)
        throw std::invalid_argument("coarse options require --two-stage");
    if (cfg.verify_coarse && !cfg.coarse_lut && !cfg.coarse_split)
        throw std::invalid_argument("--verify-coarse requires --coarse-lut or --coarse-split");
    if (cfg.two_stage && !cfg.dense && !cfg.hadamard)
        throw std::invalid_argument("--two-stage requires --dense or --hadamard");
    if (cfg.hadamard)
        hnswlib::validate_hare_config(cfg.hare_config(), 0, cfg.n, cfg.k);
    return cfg;
}

static void encode(Variant& v, const Dataset& data, const Options& cfg) {
    v.data_width = v.space->get_data_size();
    v.query_width = v.space->get_query_data_size();
    if (!v.data_width || !v.query_width ||
        data.base.count > std::numeric_limits<size_t>::max() / v.data_width ||
        data.queries.count > std::numeric_limits<size_t>::max() / v.query_width)
        throw std::length_error("codec payload size overflows");
    const auto* dense = dynamic_cast<const hnswlib::SpaceRaBitQDense*>(v.space.get());
    v.native_split = cfg.native_split && dense;
    if (v.native_split) v.coarse_width = dense->coarse_data_size();
    const size_t suffix = v.data_width - v.coarse_width;
    v.codes.resize(data.base.count * suffix);
    if (v.native_split) v.coarse_codes.resize(data.base.count * v.coarse_width);
    v.queries.resize(data.queries.count * v.query_width);

    auto start = Clock::now();
    if (v.native_split) {
        // One temporary record, never an interleaved corpus allocation.
        std::vector<uint8_t> record(v.data_width);
        for (size_t i = 0; i < data.base.count; ++i) {
            v.space->quantize(data.base.row(i), record.data());
            hnswlib::hare_store_coarse(v.coarse_codes.data(), v.coarse_width,
                data.base.count, i, cfg.coarse_transpose ? cfg.coarse_block : 1,
                record.data());
            std::memcpy(v.codes.data() + i * suffix,
                        record.data() + v.coarse_width, suffix);
        }
    } else for (size_t i = 0; i < data.base.count; ++i)
        v.space->quantize(data.base.row(i),
                          v.codes.data() + i * v.data_width);
    v.result.encode_data_s = seconds(start, Clock::now());

    start = Clock::now();
    for (size_t q = 0; q < data.queries.count; ++q)
        v.space->quantize_query(data.queries.row(q),
                                v.queries.data() + q * v.query_width);
    v.result.encode_query_s = seconds(start, Clock::now());
}

// Copy exactly the dense record marker, embedded RBQ1 marker, signs,
// norm and original alpha. Stage 2 still uses the original full record.
// This deliberately isolates stride/locality without a persistence change.
static void prepare_coarse_copy(Variant& v, const Dataset& data, const Options& cfg) {
    if (!dynamic_cast<hnswlib::SpaceRaBitQDense*>(v.space.get())) return;
    const size_t width = 4 * sizeof(uint32_t) + (data.base.dim + 7) / 8;
    if (width > v.data_width ||
        data.base.count > std::numeric_limits<size_t>::max() / width)
        throw std::length_error("coarse prefix size overflows");
    const auto start = Clock::now();
    v.coarse_width = width;
    v.coarse_codes.resize(data.base.count * width);
    // Full blocks: group-major signs, per-vector norm/alpha pairs,
    // then reserved marker bytes. Keep the same block span as the
    // ordinary prefix copy; incomplete tail records stay vector-major.
    size_t i = 0;
    if (cfg.coarse_transpose) {
        const size_t b = cfg.coarse_block;
        const size_t signs = (data.base.dim + 7) / 8;
        for (; data.base.count - i >= b; i += b) {
            uint8_t* block = v.coarse_codes.data() + i * width;
            for (size_t j = 0; j < b; ++j) {
                const uint8_t* src = v.codes.data() + (i + j) * v.data_width;
                for (size_t g = 0; g < signs; ++g)
                    block[g * b + j] = src[8 + g];
                std::memcpy(block + signs * b + j * 2 * sizeof(float),
                            src + 8 + signs, 2 * sizeof(float));
                std::memcpy(block + (signs + 2 * sizeof(float)) * b + j * 8,
                            src, 8);
            }
        }
    }
    for (; i < data.base.count; ++i)
        std::memcpy(v.coarse_codes.data() + i * width,
                    v.codes.data() + i * v.data_width, width);
    v.coarse_copy_s = seconds(start, Clock::now());
}

// Only called outside timed regions, and only in opt-in diagnostic runs.
template <typename Ranked>
static void retain_rank_ids(const Ranked& ranked, size_t depth,
                            std::vector<uint32_t>& ids) {
    for (size_t j = 0; j < depth; ++j)
        ids.push_back(static_cast<uint32_t>(ranked[j].second));
}

static void scan(const Options& cfg, const Dataset& data,
                 std::vector<Variant>& variants,
                 std::vector<TwoStageResult>& two_stage,
                 double& exact_seconds, std::vector<uint32_t>& exact_ids) {
    const size_t n = data.base.count;
    const size_t dim = data.base.dim;
    const size_t depth10 = std::min(cfg.pool, cfg.k > cfg.pool / 10
                                                 ? cfg.pool : cfg.k * 10);
    std::vector<double> fp32(n);
    std::vector<OracleEntry> exact_rank(n);
    std::vector<Entry> ranked(n);
    std::vector<size_t> fp32_topk(cfg.k);
    std::vector<bool> is_truth(n, false);

    exact_seconds = 0.0;
    for (size_t q = 0; q < data.queries.count; ++q) {
        const float* query = data.queries.row(q);
        auto start = Clock::now();
        for (size_t i = 0; i < n; ++i) {
            fp32[i] = exact_l2(query, data.base.row(i), dim);
            exact_rank[i] = OracleEntry{fp32[i], i};
        }
        std::partial_sort(exact_rank.begin(), exact_rank.begin() + cfg.k,
                          exact_rank.end());
        for (size_t i = 0; i < cfg.k; ++i) {
            fp32_topk[i] = exact_rank[i].second;
            is_truth[fp32_topk[i]] = true;
        }
        exact_seconds += seconds(start, Clock::now());
        if (cfg.rank_depth) {
            // Preserve the already selected oracle top-k; extend its sorted tail.
            std::partial_sort(exact_rank.begin() + cfg.k,
                              exact_rank.begin() + cfg.rank_depth, exact_rank.end());
            retain_rank_ids(exact_rank, cfg.rank_depth, exact_ids);
        }

        for (Variant& v : variants) {
            const uint8_t* encoded_query =
                v.queries.data() + q * v.query_width;
            const auto fn = v.space->get_dist_func();
            void* const parameter = v.space->get_dist_func_param();
            const auto* split_codec = v.native_split
                ? static_cast<const hnswlib::SpaceRaBitQDense*>(v.space.get()) : nullptr;
            const size_t suffix = v.data_width - v.coarse_width;
            std::vector<uint8_t> coarse_scratch(split_codec && cfg.coarse_transpose ? v.coarse_width : 0);
            const auto native_coarse = [&](size_t i) {
                return hnswlib::hare_coarse_record(v.coarse_codes.data(), v.coarse_width,
                    n, i, cfg.coarse_transpose ? cfg.coarse_block : 1, coarse_scratch.data());
            };
            const auto refine = [&](size_t i) {
                return split_codec ? split_codec->split_query_distance(
                    encoded_query, native_coarse(i),
                    v.codes.data() + i * suffix)
                    : fn(encoded_query, v.codes.data() + i * v.data_width, parameter);
            };

            start = Clock::now();
            for (size_t i = 0; i < n; ++i) {
                const float approximate = refine(i);
                if (!std::isfinite(approximate))
                    throw std::runtime_error(v.name + " returned nonfinite distance");
                ranked[i] = Entry{approximate, i};
            }
            std::partial_sort(ranked.begin(),
                              ranked.begin() + cfg.pool, ranked.end());
            const double elapsed = seconds(start, Clock::now());
            v.result.scan_s += elapsed;
            v.result.scan_ms.push_back(1000.0 * elapsed);
            if (cfg.rank_depth)
                retain_rank_ids(ranked, cfg.rank_depth, v.result.rank_ids);

            // Diagnostic error accumulation is excluded from timed scans.
            // Every pair survives partial_sort with its original corpus ID.
            for (const Entry& pair : ranked) {
                const double error = double(pair.first) - fp32[pair.second];
                v.result.sum_error += error;
                v.result.sum_abs_error += std::abs(error);
                v.result.sum_squared_error += error * error;
            }
            const size_t previous_topk = v.result.topk_correct;
            for (size_t j = 0; j < cfg.pool; ++j) {
                if (!is_truth[ranked[j].second]) continue;
                if (j < cfg.k) ++v.result.topk_correct;
                if (j < depth10) ++v.result.depth10_correct;
                ++v.result.pool_correct;
            }

            if (!cfg.query_stats_file.empty())
                v.result.outcomes.push_back({v.result.topk_correct - previous_topk, 0,
                                             1000.0 * elapsed, 0, 0});

            // TRUE two-stage retrieval, separate from the exhaustive
            // all-vector dense baseline above. Stage 1 computes only
            // embedded RBQ1 sign estimates (no residual decoding) for
            // all N, then chooses C candidates. Stage 2 evaluates dense
            // residuals ONLY for those C candidates and returns top-k.
            // No FP32 oracle values enter either ranking.
            if (cfg.two_stage) {
                auto* dense = dynamic_cast<hnswlib::SpaceRaBitQDense*>(
                    v.space.get());
                if (dense) {
                    const size_t vid = static_cast<size_t>(&v - variants.data());
                    std::vector<Entry> coarse(n);
                    const auto coarse_start = Clock::now();
                    std::unique_ptr<CoarseLut<double>> lut;
                    std::unique_ptr<CoarseLut<float>> lut_f32;
                    std::unique_ptr<hare_probe::CoarseLut4U8> lut_u8;
                    if (cfg.coarse_lut) {
                        if (cfg.coarse_lut_u8)
                            lut_u8 = std::make_unique<hare_probe::CoarseLut4U8>(encoded_query, dim);
                        else if (cfg.coarse_lut_f32)
                            lut_f32 = std::make_unique<CoarseLut<float>>(encoded_query, dim, cfg.coarse_lut, cfg.coarse_unroll);
                        else
                            lut = std::make_unique<CoarseLut<double>>(encoded_query, dim, cfg.coarse_lut, cfg.coarse_unroll);
                    }
                    const auto* coarse_base = cfg.coarse_split ? v.coarse_codes.data() : v.codes.data();
                    const size_t coarse_stride = cfg.coarse_split ? v.coarse_width : v.data_width;
                    if (cfg.coarse_block != 1) {
                        if (lut_f32) lut_f32->scan_blocked(coarse_base, coarse_stride, n, coarse, cfg.coarse_block, cfg.coarse_transpose);
                        else lut->scan_blocked(coarse_base, coarse_stride, n, coarse, cfg.coarse_block, cfg.coarse_transpose);
                    } else for (size_t i = 0; i < n; ++i) {
                        const auto* code = coarse_base + i * coarse_stride;
                        const float value = lut_u8 ? lut_u8->distance(code)
                            : lut_f32 ? lut_f32->distance(code)
                            : lut ? lut->distance(code)
                            : dense->coarse_query_distance(encoded_query, code);
                        if (!std::isfinite(value))
                            throw std::runtime_error(v.name +
                                " returned nonfinite coarse distance");
                        coarse[i] = Entry{value, i};
                    }
                    const double coarse_elapsed =
                        seconds(coarse_start, Clock::now());
                    if (cfg.verify_coarse) {
                        for (size_t i = 0; i < n; ++i) {
                            const float ref = dense->coarse_query_distance(
                                encoded_query, v.native_split ? native_coarse(i)
                                    : v.codes.data() + i * v.data_width);
                            const double error = std::abs(double(ref) - coarse[i].first);
                            const double allowed = 1e-6 * (1.0 + std::abs(double(ref))) +
                                (lut_u8 ? lut_u8->distance_error_bound(coarse_base + i * coarse_stride) : 0.0);
                            if (!std::isfinite(ref) || !std::isfinite(allowed) || error > allowed)
                                throw std::runtime_error(v.name + " coarse score exceeds scalar error allowance");
                            ++v.verified_coarse_pairs;
                            v.coarse_abs_error += error;
                            v.coarse_squared_error += error * error;
                            v.coarse_max_error = std::max(v.coarse_max_error, error);
                            v.coarse_max_allowed_error = std::max(v.coarse_max_allowed_error, allowed);
                        }
                    }

                    for (TwoStageResult& t : two_stage) {
                        if (t.variant_index != vid) continue;
                        const auto select_start = Clock::now();
                        std::vector<Entry> shortlist = coarse;
                        std::partial_sort(shortlist.begin(),
                            shortlist.begin() + t.candidates, shortlist.end());
                        const double select_elapsed =
                            seconds(select_start, Clock::now());

                        const size_t previous_coarse = t.coarse_ceiling_correct;
                        const size_t previous_final = t.final_correct;
                        for (size_t j = 0; j < t.candidates; ++j)
                            if (is_truth[shortlist[j].second])
                                ++t.coarse_ceiling_correct;

                        const auto rerank_start = Clock::now();
                        for (size_t j = 0; j < t.candidates; ++j) {
                            const size_t corpus_id = shortlist[j].second;
                            const float refined = refine(corpus_id);
                            if (!std::isfinite(refined))
                                throw std::runtime_error(v.name +
                                    " returned nonfinite refined distance");
                            shortlist[j].first = refined;
                        }
                        std::partial_sort(shortlist.begin(),
                            shortlist.begin() + cfg.k,
                            shortlist.begin() + t.candidates);
                        const double fine_elapsed =
                            seconds(rerank_start, Clock::now());

                        for (size_t j = 0; j < cfg.k; ++j)
                            if (is_truth[shortlist[j].second])
                                ++t.final_correct;

                        // Export only the explicitly requested pool operating
                        // point, not the diagnostic candidate sweep.
                        if (cfg.rank_depth && t.candidates == cfg.pool) {
                            std::partial_sort(shortlist.begin() + cfg.k,
                                shortlist.begin() + cfg.rank_depth,
                                shortlist.begin() + t.candidates);
                            retain_rank_ids(shortlist, cfg.rank_depth, t.rank_ids);
                        }
                        t.coarse_scan_s += coarse_elapsed;
                        t.coarse_select_s += select_elapsed;
                        t.fine_rerank_s += fine_elapsed;
                        t.total_ms.push_back(1000.0 *
                            (coarse_elapsed + select_elapsed + fine_elapsed));
                        if (!cfg.query_stats_file.empty())
                            t.outcomes.push_back({t.final_correct - previous_final,
                                t.coarse_ceiling_correct - previous_coarse,
                                1000.0 * coarse_elapsed, 1000.0 * select_elapsed,
                                1000.0 * fine_elapsed});
                    }
                }
            }
        }
        for (size_t i : fp32_topk) is_truth[i] = false;
    }
}

static std::string csv_quote(const std::string& field) {
    std::string out = "\"";
    for (char ch : field) {
        if (ch == '"') out += "\"\"";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

static void append_csv(const Options& cfg, const Dataset& data,
                       const std::vector<Variant>& variants) {
    if (cfg.csv_file.empty()) return;
    std::ifstream probe(cfg.csv_file, std::ios::binary | std::ios::ate);
    const bool header = !probe || probe.tellg() == std::streampos(0);
    std::ofstream out(cfg.csv_file, std::ios::app);
    if (!out) throw std::runtime_error("cannot append CSV: " + cfg.csv_file);
    if (header)
        out << "dataset,base_file,query_file,N,Q,D,metric,normalized,k,pool,depth10,calibration,"
               "mode,data_bytes,query_bytes,recall_k,coverage_depth10,"
               "coverage_pool,mean_error,mae,rmse,query_encode_us,"
               "scan_ms_mean,scan_ms_p50,scan_ms_p95\n";
    const double pairs = double(data.base.count) * data.queries.count;
    const double denominator = double(cfg.k) * data.queries.count;
    const size_t depth10 = std::min(cfg.pool, cfg.k > cfg.pool / 10
                                                 ? cfg.pool : cfg.k * 10);
    for (const Variant& v : variants) {
        const Results& r = v.result;
        out << (data.real_embeddings ? "fvecs"
                                     : "synthetic-base-" +
                                       std::to_string(cfg.synthetic_base_seed)) << ','
            << csv_quote(cfg.base_file) << ','
            << csv_quote(cfg.query_file) << ','
            << data.base.count << ',' << data.queries.count << ','
            << data.base.dim << ",L2,true," << cfg.k << ',' << cfg.pool
            << ',' << depth10
            << ',' << std::min(size_t(4096), data.base.count) << ','
            << v.name << ',' << v.data_width << ',' << v.query_width << ','
            << std::setprecision(10)
            << r.topk_correct / denominator << ','
            << r.depth10_correct / denominator << ','
            << r.pool_correct / denominator << ','
            << r.sum_error / pairs << ','
            << r.sum_abs_error / pairs << ','
            << std::sqrt(r.sum_squared_error / pairs) << ','
            << 1e6 * r.encode_query_s / data.queries.count << ','
            << 1e3 * r.scan_s / data.queries.count << ','
            << percentile(r.scan_ms, 0.50) << ','
            << percentile(r.scan_ms, 0.95) << '\n';
    }
    if (!out) throw std::runtime_error("CSV write failed: " + cfg.csv_file);
}

static void append_two_stage_csv(const Options& cfg, const Dataset& data,
                                 const std::vector<Variant>& variants,
                                 const std::vector<TwoStageResult>& stages) {
    if (cfg.csv_file.empty() || stages.empty()) return;
    const std::string file = cfg.csv_file + (cfg.coarse_lut ? ".lut" + std::to_string(cfg.coarse_lut) : "") + (cfg.coarse_block != 1 ? ".b" + std::to_string(cfg.coarse_block) : "") + (cfg.coarse_unroll != 1 ? ".u" + std::to_string(cfg.coarse_unroll) : "") + (cfg.coarse_lut_u8 ? ".qu8" : cfg.coarse_lut_f32 ? ".f32" : "") + (cfg.coarse_split ? ".split" : "") + (cfg.coarse_transpose ? ".transpose" : "") + (cfg.native_split ? ".native" : "") + ".two_stage.csv";
    std::ifstream probe(file, std::ios::binary | std::ios::ate);
    const bool header = !probe || probe.tellg() == std::streampos(0);
    std::ofstream out(file, std::ios::app);
    if (!out) throw std::runtime_error("cannot append two-stage CSV: " + file);
    if (header)
        out << "dataset,base_file,query_file,N,Q,D,metric,normalized,k,"
               "mode,data_bytes,query_bytes,rotation_matrix_bytes,"
               "rotation_cache_bytes,candidates,coarse_ceiling,"
               "two_stage_recall,coarse_scan_ms,coarse_select_ms,"
               "fine_rerank_ms,total_ms,total_p95_ms,query_encode_us\n";

    const double denom = double(cfg.k) * data.queries.count;
    const double nq = double(data.queries.count);
    for (const TwoStageResult& t : stages) {
        const Variant& v = variants[t.variant_index];
        const auto* codec = dynamic_cast<const hnswlib::SpaceRaBitQDense*>(
            v.space.get());
        if (!codec) throw std::logic_error("non-dense two-stage variant");
        out << (data.real_embeddings ? "fvecs" : "synthetic-base-" +
                    std::to_string(cfg.synthetic_base_seed)) << ','
            << csv_quote(cfg.base_file) << ','
            << csv_quote(cfg.query_file) << ','
            << data.base.count << ',' << data.queries.count << ','
            << data.base.dim << ",L2,true," << cfg.k << ','
            << v.name << ',' << v.data_width << ',' << v.query_width << ','
            << codec->rotation_matrix_bytes() << ','
            << codec->cached_rotation_sign_bytes() << ','
            << t.candidates << ',' << std::setprecision(10)
            << t.coarse_ceiling_correct / denom << ','
            << t.final_correct / denom << ','
            << 1e3 * t.coarse_scan_s / nq << ','
            << 1e3 * t.coarse_select_s / nq << ','
            << 1e3 * t.fine_rerank_s / nq << ','
            << 1e3 * (t.coarse_scan_s + t.coarse_select_s +
                       t.fine_rerank_s) / nq << ','
            << percentile(t.total_ms, 0.95) << ','
            << 1e6 * v.result.encode_query_s / nq << '\n';
    }
    if (!out) throw std::runtime_error("two-stage CSV write failed: " + file);
}

// Separate single-run diagnostic output; never append repeated queries.
static void write_query_stats(const Options& cfg, const Dataset& data,
                              const std::vector<Variant>& variants,
                              const std::vector<TwoStageResult>& stages) {
    if (cfg.query_stats_file.empty()) return;
    std::ifstream existing(cfg.query_stats_file);
    if (existing.good()) throw std::runtime_error("query stats output already exists");
    std::ofstream out(cfg.query_stats_file);
    if (!out) throw std::runtime_error("cannot open query stats output");
    out << "dataset,base_file,query_file,N,Q,D,metric,normalized,k,mode,search,"
           "layout,kernel,precision,native_storage,candidates,query_id,matches,"
           "coarse_matches,scan_ms,select_ms,fine_ms,total_ms\n";
    out << std::setprecision(17);
    const auto config = cfg.hare_config();
    auto write = [&](const Variant& v, const std::vector<QueryOutcome>& rows,
                     const TwoStageResult* stage) {
        if (rows.size() != data.queries.count)
            throw std::logic_error("incomplete query outcomes");
        size_t matches = 0, coarse = 0;
        for (size_t q = 0; q < rows.size(); ++q) {
            const auto& r = rows[q];
            matches += r.matches;
            coarse += r.coarse_matches;
            if (r.matches > cfg.k || (stage && (r.matches > r.coarse_matches ||
                                                r.coarse_matches > cfg.k)))
                throw std::logic_error("invalid query match counts");
            out << (data.real_embeddings ? "fvecs" : "synthetic-base-" +
                        std::to_string(cfg.synthetic_base_seed)) << ','
                << csv_quote(cfg.base_file) << ',' << csv_quote(cfg.query_file) << ','
                << data.base.count << ',' << data.queries.count << ','
                << data.base.dim << ",L2,true," << cfg.k << ',' << v.name << ','
                << (stage ? "two-stage" : "exhaustive") << ','
                << (v.native_split || stage ? hnswlib::hare_layout_name(config.layout) : "interleaved") << ','
                << (stage ? hnswlib::hare_kernel_name(config.kernel) : "full-distance") << ','
                << (stage ? cfg.coarse_precision_name() : "none") << ','
                << (v.native_split ? "true" : "false") << ','
                << (stage ? stage->candidates : data.base.count) << ',' << q << ','
                << r.matches << ',';
            if (stage) out << r.coarse_matches;
            out << ',' << r.scan_ms << ',' << r.select_ms << ',' << r.fine_ms << ','
                << (stage ? stage->total_ms.at(q) : v.result.scan_ms.at(q)) << '\n';
        }
        if (matches != (stage ? stage->final_correct : v.result.topk_correct) ||
            (stage && coarse != stage->coarse_ceiling_correct))
            throw std::logic_error("query counts disagree with aggregate");
    };
    for (const auto& v : variants) write(v, v.result.outcomes, nullptr);
    for (const auto& t : stages) {
        const auto& v = variants[t.variant_index];
        if (t.candidates == data.base.count)
            for (size_t q = 0; q < t.outcomes.size(); ++q)
                if (t.outcomes[q].matches != v.result.outcomes.at(q).matches)
                    throw std::logic_error("C=N disagrees with exhaustive per-query recall");
        write(v, t.outcomes, &t);
    }
    out.close();
    if (!out) throw std::runtime_error("query stats write failed");
}

static void write_ranks(const Options& cfg, const Dataset& data,
                        const std::vector<Variant>& variants,
                        const std::vector<TwoStageResult>& stages,
                        const std::vector<uint32_t>& exact_ids) {
    if (!cfg.rank_depth) return;
    if (std::filesystem::exists(cfg.rank_output) ||
        std::filesystem::is_symlink(cfg.rank_output))
        throw std::runtime_error("rank output already exists");
    // Check full-pool control before opening output.
    for (const auto& t : stages)
        if (t.candidates == cfg.pool && t.candidates == data.base.count &&
            t.rank_ids != variants[t.variant_index].result.rank_ids)
            throw std::logic_error("C=N ranked IDs disagree with exhaustive");
    std::ofstream out(cfg.rank_output);
    if (!out) throw std::runtime_error("cannot open rank output");
    out << "dataset,base_file,query_file,N,Q,D,metric,normalized,k,depth,mode,search,"
           "layout,kernel,precision,native_storage,candidates,query_index,rank,base_index\n";
    const auto config = cfg.hare_config();
    const auto write = [&](const std::string& mode, const char* search,
                           const char* layout, const char* kernel,
                           const char* precision, bool native, size_t candidates,
                           const std::vector<uint32_t>& ids) {
        if (ids.size() != data.queries.count * cfg.rank_depth)
            throw std::logic_error("incomplete ranked IDs");
        for (size_t q = 0; q < data.queries.count; ++q)
            for (size_t j = 0; j < cfg.rank_depth; ++j) {
                const auto id = ids[q * cfg.rank_depth + j];
                if (id >= data.base.count)
                    throw std::logic_error("ranked ID outside corpus");
                out << (data.real_embeddings ? "fvecs" : "synthetic-base-" +
                            std::to_string(cfg.synthetic_base_seed)) << ','
                    << csv_quote(cfg.base_file) << ',' << csv_quote(cfg.query_file) << ','
                    << data.base.count << ',' << data.queries.count << ','
                    << data.base.dim << ",L2,true," << cfg.k << ',' << cfg.rank_depth << ','
                    << mode << ',' << search << ',' << layout << ',' << kernel << ','
                    << precision << ',' << (native ? "true" : "false") << ','
                    << candidates << ',' << q << ',' << j + 1 << ',' << id << '\n';
            }
    };
    write("FP32", "exact", "none", "full-distance", "FP64", false,
          data.base.count, exact_ids);
    for (const auto& v : variants)
        write(v.name, "exhaustive",
              v.native_split ? hnswlib::hare_layout_name(config.layout) : "interleaved",
              "full-distance", "none", v.native_split, data.base.count, v.result.rank_ids);
    for (const auto& t : stages) {
        if (t.candidates != cfg.pool) continue;
        const auto& v = variants[t.variant_index];
        write(v.name, "two-stage", hnswlib::hare_layout_name(config.layout),
              hnswlib::hare_kernel_name(config.kernel),
              cfg.coarse_precision_name(),
              v.native_split, t.candidates, t.rank_ids);
    }
    out.close();
    if (!out) throw std::runtime_error("rank output write failed");
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test-coarse-u8") {
            const size_t checked = hare_probe::self_test_coarse_u8();
            std::cout << "LUT4-QU8 self-test passed: " << checked << " scores\n";
            return 0;
        }
        const Options cfg = parse(argc, argv);
        if (!cfg.query_stats_file.empty()) {
            std::ifstream existing(cfg.query_stats_file);
            if (existing.good() || cfg.query_stats_file == cfg.csv_file)
                throw std::invalid_argument("--query-stats requires a new distinct file");
        }
        const Dataset data = make_dataset(cfg);
        const size_t dim = data.base.dim;
        const size_t depth10 = std::min(cfg.pool, cfg.k > cfg.pool / 10
                                                     ? cfg.pool : cfg.k * 10);
        std::cout << std::fixed << std::setprecision(5)
                  << "Graph-free codec probe, "
                  << (data.real_embeddings ? "fvecs" : "synthetic-10-cluster")
                  << " N=" << data.base.count << " Q=" << data.queries.count
                  << " D=" << dim << " k=" << cfg.k
                  << " pool=" << cfg.pool << " normalized=true metric=L2"
                  << " seeds(base=" << cfg.synthetic_base_seed
                  << ",queries=424242,rotation=42,Q8-sample=20261222)\n"
                  << "Files(base=" << (cfg.base_file.empty() ? "[synthetic]" : cfg.base_file)
                  << ",queries=" << (cfg.query_file.empty() ? "[synthetic]" : cfg.query_file)
                  << ")\n"
                  << "Q8=Schmate INT8 STANDARD (per-dimension calibration, "
                     "both stored and query vectors quantized); "
                     "RaBitQ variants use asymmetric rotated FP32 queries.\n"
                  << "Focused HARE-only mode=" << (cfg.hare_only ? "enabled" : "disabled")
                  << " (Q4/Q8 and FP32 controls retained).\n"
                  << "Manual sparse-residual sweep="
                  << (cfg.sweep ? "enabled" : "disabled")
                  << " (default RXP1/HIX always retains 64).\n"
                  << "Manual dense low-bit residuals="
                  << (cfg.dense ? "enabled" : "disabled")
                  << " (benchmark-only; not a persisted HIX mode).\n"
                  << "Seeded Hadamard dense codec="
                  << (cfg.hadamard ? "enabled" : "disabled")
                  << " (research-only; D must be power of 2).\n"
                  << "Sign-only shortlist plus dense rerank="
                  << (cfg.two_stage ? "enabled" : "disabled") << ".\n"
                  << "Native Schmate Q4 control="
                  << ((cfg.dense || cfg.hadamard) ? "enabled" : "disabled")
                  << " (same calibrated data/query quantization as Q8).\n";

        std::vector<Variant> variants;
        if (!cfg.hare_only) {
            variants.push_back(Variant{"RaBitQ", std::make_unique<hnswlib::SpaceRaBitQ>(dim, false)});
            variants.push_back(Variant{"RaBitQEx", std::make_unique<hnswlib::SpaceRaBitQExtended>(dim, false)});
        }
        if (cfg.sweep) {
            // Fixed HIX mode stays at 64; these manual-only controls expose
            // the accuracy/byte tradeoff without changing persisted defaults.
            // At D=384, 78 residuals yield 380 B, still smaller than Q8.
            std::vector<size_t> used{std::min(dim, size_t(64))};
            for (size_t requested : {size_t(16), size_t(32), size_t(78),
                                      size_t(128), size_t(256), dim}) {
                const size_t count = std::min(requested, dim);
                if (std::find(used.begin(), used.end(), count) != used.end())
                    continue;
                used.push_back(count);
                variants.push_back(Variant{
                    "RaBitQEx" + std::to_string(count),
                    std::make_unique<hnswlib::SpaceRaBitQExtended>(
                        dim, false, count)});
            }
        }
        if (cfg.dense) {
            for (unsigned bits : {2u, 3u, 4u, 5u, 6u})
                variants.push_back(Variant{
                    "RaBitQDn" + std::to_string(bits),
                    std::make_unique<hnswlib::SpaceRaBitQDense>(
                        dim, false, bits)});
        }
        if (cfg.hadamard) {
            if (dim < 2 || (dim & (dim - 1)) != 0)
                throw std::invalid_argument(
                    "--hadamard needs D power of 2; 1024D fvecs works");
            for (unsigned bits : {2u, 3u, 4u, 5u, 6u})
                if (!cfg.hare_bits || cfg.hare_bits == bits)
                variants.push_back(Variant{
                    "RaBitQHd" + std::to_string(bits),
                    std::make_unique<hnswlib::SpaceRaBitQDense>(
                        dim, false, bits, true)});
        }
        if (cfg.dense || cfg.hadamard) {
            // Same corpus-only Q8 calibration sample, same quantized-query
            // convention, but at a much smaller 4-bit (D/2 bytes) budget.
            // This simpler native Schmate codec is a mandatory control for
            // claims about a more complicated dense residual design.
            variants.push_back(Variant{"SchmateQ4", std::make_unique<hnswlib::SpaceQuantized<float>>(
                dim, hnswlib::StorageType::INT4, hnswlib::QuantMode::INT4,
                hnswlib::OptBinMode::STANDARD)});
        }
        variants.push_back(Variant{"SchmateQ8", std::make_unique<hnswlib::SpaceQuantized<float>>(
            dim, hnswlib::StorageType::INT8, hnswlib::QuantMode::INT8,
            hnswlib::OptBinMode::STANDARD)});

        if (!cfg.hare_only && !data.synthetic_centers.empty()) {
            auto& base_codec =
                static_cast<hnswlib::SpaceRaBitQ&>(*variants.front().space);
            const size_t head = std::min(dim, size_t(10));
            std::vector<float> rotated(dim);
            double head_energy = 0.0, all_energy = 0.0;
            for (const auto& center : data.synthetic_centers) {
                base_codec.rotate_vector(center.data(), rotated.data());
                for (size_t d = 0; d < dim; ++d) {
                    const double energy = double(rotated[d]) * rotated[d];
                    all_energy += energy;
                    if (d < head) head_energy += energy;
                }
            }
            const double fraction = all_energy > 0.0
                ? head_energy / all_energy : 0.0;
            std::cout << "Synthetic center energy in first " << head
                      << " rotated dimensions=" << fraction
                      << " (isotropic expectation=" << double(head) / dim
                      << "; near 1.0 indicates RNG/rotation collision)\n";
            if (cfg.synthetic_base_seed == 42)
                std::cout << "WARNING: base seed 42 collides with RaBitQ "
                             "rotation seed. Results intentionally confounded; "
                             "do not generalize to independent embeddings.\n";
        }

        auto training = calibration_sample(data.base, 4096);
        for (Variant& v : variants)
            if (v.name == "SchmateQ4" || v.name == "SchmateQ8")
                v.space->fit(training);
        std::cout << "Native Q4/Q8 calibration corpus sample=" << training.size()
                  << " (no query vectors; identical calibration vectors)\n";
        training.clear();
        training.shrink_to_fit();

        for (Variant& v : variants) {
            encode(v, data, cfg);
            if (cfg.coarse_split && !v.native_split) prepare_coarse_copy(v, data, cfg);
            std::cout << v.name << ": data=" << v.data_width
                      << " B/vector, query=" << v.query_width
                      << " B/query, corpus payload MiB="
                      << (double(data.base.count) * v.data_width / (1024.0 * 1024.0))
                      << " encode data s=" << v.result.encode_data_s;
            if (const auto* d = dynamic_cast<const hnswlib::SpaceRaBitQDense*>(
                    v.space.get()))
                std::cout << " transform=" << (d->is_hadamard() ? "Hadamard" : "matrix")
                          << " matrix_bytes=" << d->rotation_matrix_bytes()
                          << " sign_cache_bytes=" << d->cached_rotation_sign_bytes();
            if (v.native_split)
                std::cout << " native_coarse_bytes=" << v.coarse_codes.size()
                          << " native_residual_bytes=" << v.codes.size()
                          << " actual_payload_bytes=" << v.coarse_codes.size() + v.codes.size();
            else if (v.coarse_width)
                std::cout << " coarse_copy_stride=" << v.coarse_width
                          << " coarse_copy_bytes=" << v.coarse_codes.size()
                          << " coarse_copy_s=" << v.coarse_copy_s;
            std::cout << '\n';
        }
        std::cout << std::flush;

        std::vector<TwoStageResult> two_stage;
        if (cfg.two_stage) {
            for (size_t vid = 0; vid < variants.size(); ++vid) {
                if (!dynamic_cast<hnswlib::SpaceRaBitQDense*>(
                        variants[vid].space.get())) continue;
                std::vector<size_t> counts;
                for (size_t requested : {size_t(50), size_t(100),
                                        size_t(200), size_t(500),
                                        size_t(1000), cfg.pool, cfg.k,
                                        cfg.n}) {
                    if (requested < cfg.k || requested > cfg.n ||
                        std::find(counts.begin(), counts.end(), requested)
                            != counts.end())
                        continue;
                    counts.push_back(requested);
                }
                std::sort(counts.begin(), counts.end());
                for (size_t count : counts)
                    two_stage.push_back(TwoStageResult{vid, count});
            }
        }
        double exact_seconds = 0.0;
        std::vector<uint32_t> exact_ids;
        scan(cfg, data, variants, two_stage, exact_seconds, exact_ids);
        for (const TwoStageResult& t : two_stage)
            if (t.candidates == cfg.n &&
                t.final_correct != variants[t.variant_index].result.topk_correct)
                throw std::runtime_error(
                    "C=N two-stage must reproduce exhaustive dense top-k");

        std::cout << "\nExact-FP32 oracle scan+top-k time s="
                  << exact_seconds << " (excluded from codec scan timings)\n"
                  << "Code scan results against exact FP32 (no graph):\n"
                  << std::left << std::setw(13) << "Mode"
                  << std::right << std::setw(9) << "Recall@k"
                  << std::setw(13) << ("Coverage@" + std::to_string(depth10))
                  << std::setw(13) << ("Coverage@" + std::to_string(cfg.pool))
                  << std::setw(12) << "MAE"
                  << std::setw(12) << "RMSE"
                  << std::setw(14) << "scan ms/q"
                  << std::setw(13) << "p95 ms/q"
                  << std::setw(15) << "q encode us"
                  << '\n';
        const double denominator = double(cfg.k) * data.queries.count;
        const double pairs = double(data.base.count) * data.queries.count;
        for (const Variant& v : variants) {
            const Results& r = v.result;
            std::cout << std::left << std::setw(13) << v.name
                      << std::right << std::setw(9) << r.topk_correct / denominator
                      << std::setw(13) << r.depth10_correct / denominator
                      << std::setw(13) << r.pool_correct / denominator
                      << std::setw(12) << r.sum_abs_error / pairs
                      << std::setw(12) << std::sqrt(r.sum_squared_error / pairs)
                      << std::setw(14) << 1e3 * r.scan_s / data.queries.count
                      << std::setw(13) << percentile(r.scan_ms, 0.95)
                      << std::setw(15) << 1e6 * r.encode_query_s / data.queries.count
                      << '\n';
        }
        if (!two_stage.empty()) {
            const double denom = double(cfg.k) * data.queries.count;
            std::cout << "\nCoarse kernel: " << (cfg.coarse_lut ? "LUT" + std::to_string(cfg.coarse_lut) : "scalar")
                      << (cfg.coarse_lut ? (cfg.coarse_lut_u8 ? "-QU8" : cfg.coarse_lut_f32 ? "-F32" : "-F64") : "")
                      << (cfg.coarse_lut ? "-U" + std::to_string(cfg.coarse_unroll) : "")
                      << (cfg.coarse_block != 1 ? "-B" + std::to_string(cfg.coarse_block) : "")
                      << (cfg.coarse_lut_u8 ? " (uint32 accumulation)" : cfg.coarse_lut ? " (FP64 accumulation)" : "")
                      << (cfg.verify_coarse ? " (scalar score/error verification enabled; diagnostic timing)" : "")
                      << "; layout=" << (cfg.native_split ? (cfg.coarse_transpose ? "native transposed (no duplicate)" : "native split (no duplicate)") : cfg.coarse_transpose ? "transposed duplicate coarse blocks" : cfg.coarse_split ? "contiguous duplicate coarse prefix" : "interleaved")
                      << "; config=" << hnswlib::hare_kernel_name(cfg.hare_config().kernel)
                      << "/" << hnswlib::hare_layout_name(cfg.hare_config().layout)
                      << "; table preparation included in coarse time.\n"
                      << "\nTRUE TWO-STAGE: scan all N with sign only; select"
                         " coarse top C; fully score only C; return top-k.\n"
                      << "Timing includes coarse scan, shortlist selection,"
                         " and C-code reranking, but excludes query encoding.\n"
                      << std::left << std::setw(13) << "Mode"
                      << std::right << std::setw(8) << "C"
                      << std::setw(13) << "CoarseCap"
                      << std::setw(13) << "Recall@k"
                      << std::setw(14) << "total ms/q"
                      << std::setw(14) << "coarse ms/q"
                      << std::setw(14) << "select ms/q"
                      << std::setw(14) << "fine ms/q"
                      << std::setw(13) << "p95 ms/q"
                      << std::setw(15) << "q encode us" << '\n';
            for (const TwoStageResult& t : two_stage) {
                const Variant& v = variants[t.variant_index];
                std::cout << std::left << std::setw(13) << v.name
                          << std::right << std::setw(8) << t.candidates
                          << std::setw(13) << t.coarse_ceiling_correct / denom
                          << std::setw(13) << t.final_correct / denom
                          << std::setw(14) << (t.coarse_scan_s +
                              t.coarse_select_s + t.fine_rerank_s) * 1000.0 /
                              data.queries.count
                          << std::setw(14) << t.coarse_scan_s * 1000.0 /
                              data.queries.count
                          << std::setw(14) << t.coarse_select_s * 1000.0 /
                              data.queries.count
                          << std::setw(14) << t.fine_rerank_s * 1000.0 /
                              data.queries.count
                          << std::setw(13) << percentile(t.total_ms, 0.95)
                          << std::setw(15) << 1e6 * v.result.encode_query_s /
                              data.queries.count << '\n';
            }
        }
        if (cfg.coarse_lut_u8)
            std::cout << "LUT4-QU8 table bytes=" << ((dim + 3) / 4) * 16
                      << " (query-local; additional factors excluded; research only)\n";
        if (cfg.verify_coarse) {
            for (const auto& v : variants)
                if (v.verified_coarse_pairs)
                    std::cout << std::scientific << std::setprecision(8)
                              << "Coarse vs scalar " << v.name
                              << ": pairs=" << v.verified_coarse_pairs
                              << " MAE=" << v.coarse_abs_error / v.verified_coarse_pairs
                              << " RMSE=" << std::sqrt(v.coarse_squared_error / v.verified_coarse_pairs)
                              << " max_abs=" << v.coarse_max_error
                              << " max_allowed=" << v.coarse_max_allowed_error << '\n';
            std::cout << std::fixed << std::setprecision(5)
                      << "Verification is diagnostic; do not compare timings to non-verification runs.\n";
        }
        append_csv(cfg, data, variants);
        append_two_stage_csv(cfg, data, variants, two_stage);
        write_query_stats(cfg, data, variants, two_stage);
        write_ranks(cfg, data, variants, two_stage, exact_ids);
        if (cfg.rank_depth)
            std::cout << "Rank export: diagnostic run; do not compare timings to non-export runs.\n";
        std::cout << "NOTE: exhaustive CODEC ranking only. This is not HNSW "
                     "latency, HNSW recall, BEIR relevance, or compressed "
                     "process RSS. Both original FP32 matrices and all "
                     "selected encoded corpora coexist in memory. Q8 parameter "
                     "table and graph bytes are omitted from payload figures.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "rabitq_extended_probe: " << e.what() << '\n'
                  << "Usage: rabitq_extended_probe [N] [Q] [k] [pool] "
                     "[base.fvecs query.fvecs] [--base-seed value] "
                     "[--sweep] [--dense] [--csv output.csv] [--query-stats queries.csv] [--rank-output ranks.csv] [--rank-depth K]\n";
        return 1;
    }
}
