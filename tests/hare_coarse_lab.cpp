// Coarse-kernel laboratory, development only. Compile this source separately
// for each arithmetic policy; the driver, encoder and verifier remain precise.
// Optional independent FP32 oracle; no graph, production changes or handwritten SIMD.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include "hnswlib/hare/hare_lut8_blocks.h"
#include "hnswlib/hare/hare_omp_simd.h"
#include "hnswlib/hare/hare_neon_lut4.h"
#ifndef HARE_LAB_SCAN
#include "hare_neon_audit.h"
#endif

namespace hare_lab {

enum class Kernel {
    U4Checked, U4, U4F32, U4F32Rank, L4Single, L4Pair, L4PairF32, L4PairU8,
    F32D1024U2, F32D1024U4, F32D1024U8, F32D1024U16,
    F32D1024B2, F32D1024B4, F32D1024B8,
    F32HalfSelect, F32HalfXor, S16U4, S16U8, S8U4, S8U8,
    S8B4, S8B8, S8B16, S8T4, S8T8, S8T16, S8T32,
    S8T8N, S8T16N, S8T32N, S16B8, S16T8,
    S8T16Loop, S8T16LoopN, QU8T16Loop, QU8T16Neon
};
struct TableView {
    const double* f64 = nullptr;
    const float* f32 = nullptr;
    const uint8_t* u8 = nullptr;
    const int16_t* s16 = nullptr;
    const int8_t* s8 = nullptr;
    hare_blocks::View packed{};
    double offset = 0.0, step = 0.0;
    float query_norm = 0.0f;
};
using Scan = void (*)(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_precise(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_fma(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_relaxed(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_fast(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_omp_simd(Kernel, const uint8_t*, size_t, size_t, TableView, float*);

namespace {
float read_float(const uint8_t* p) {
    float x;
    std::memcpy(&x, p, sizeof(x));
    return x;
}
} // namespace

#ifdef HARE_LAB_SCAN

// The full fast-math object deliberately assumes finite values. Never expose
// its nominally checked kernel as a validation path. The precise driver checks
// every output after timing, and this policy is compiled, not linked, with
// fast-math so that no fast-math startup object changes the process FP mode.
#if defined(HARE_LAB_FAST) && !defined(__FAST_MATH__)
#error The fast policy must be compiled with full fast-math
#endif

// Internal linkage is intentional: no ODR coalescing of differently
// compiled template instantiations between arithmetic policies.
namespace {
template <class T>
T lut8_u4(const T* table, const uint8_t* signs, size_t bytes) {
    T a[4] = {};
    size_t g = 0;
    for (; bytes - g >= 4; g += 4) {
        a[0] += table[(g + 0) * 256 + signs[g + 0]];
        a[1] += table[(g + 1) * 256 + signs[g + 1]];
        a[2] += table[(g + 2) * 256 + signs[g + 2]];
        a[3] += table[(g + 3) * 256 + signs[g + 3]];
    }
    T dot = 0;
    for (unsigned j = 0; j < 4; ++j) dot += a[j];
    for (; g < bytes; ++g) dot += table[g * 256 + signs[g]];
    return dot;
}

// Static byte count for the production-sized research corpus, generic
// fallback for other dimensions. No assumed alignment or vector intrinsics.
// Keep the independent lanes explicit even in the precise FP32 object.
template <size_t... I>
void add_lut8_lanes(float* sums, const float* table, const uint8_t* signs,
                    std::index_sequence<I...>) {
    ((sums[I] += table[I * 256 + signs[I]]), ...);
}

template <size_t FixedBytes, size_t U>
float lut8_f32_specialized(const float* table, const uint8_t* signs,
                          size_t runtime_bytes) {
    const size_t bytes = FixedBytes ? FixedBytes : runtime_bytes;
    float sums[U] = {};
    size_t g = 0;
    for (; bytes - g >= U; g += U)
        add_lut8_lanes(sums, table + g * 256, signs + g,
                       std::make_index_sequence<U>{});
    float dot = 0;
    for (size_t j = 0; j < U; ++j) dot += sums[j];
    for (; g < bytes; ++g) dot += table[g * 256 + signs[g]];
    return dot;
}

inline float reconstruct_f32(const uint8_t* signs, size_t bytes,
                             float query_norm, float dot) {
    const float alpha = read_float(signs + bytes + 4);
    return read_float(signs + bytes) + query_norm - 2.0f * (alpha * dot);
}

template <size_t FixedBytes, size_t U>
void scan_f32_specialized(const uint8_t* base, size_t n, size_t runtime_bytes,
                          TableView t, float* out) {
    const size_t bytes = FixedBytes ? FixedBytes : runtime_bytes;
    const size_t stride = bytes + 16;
    for (size_t i = 0; i < n; ++i) {
        const auto* signs = base + i * stride + 8;
        out[i] = reconstruct_f32(signs, bytes, t.query_norm,
                     lut8_f32_specialized<FixedBytes,U>(t.f32, signs, bytes));
    }
}

// Reuse each query table row across B adjacent vector-major records.
// Each vector's accumulator is independent. No transpose or extra storage;
// the incomplete block takes the ordinary FP32 U4 path.
template <size_t... I>
void add_block_lanes(float* sums, const float* row, const uint8_t* signs,
                     size_t stride, std::index_sequence<I...>) {
    ((sums[I] += row[signs[I * stride]]), ...);
}

template <size_t FixedBytes, size_t B>
void scan_f32_blocks(const uint8_t* base, size_t n, size_t runtime_bytes,
                     TableView t, float* out) {
    const size_t bytes = FixedBytes ? FixedBytes : runtime_bytes;
    const size_t stride = bytes + 16;
    size_t i = 0;
    for (; n - i >= B; i += B) {
        const auto* signs = base + i * stride + 8;
        float sums[B] = {};
        for (size_t g = 0; g < bytes; ++g)
            add_block_lanes(sums, t.f32 + g * 256, signs + g, stride,
                            std::make_index_sequence<B>{});
        for (size_t j = 0; j < B; ++j)
            out[i+j] = reconstruct_f32(signs+j*stride, bytes, t.query_norm, sums[j]);
    }
    if (i < n)
        scan_f32_specialized<FixedBytes,4>(base+i*stride, n-i, bytes, t, out+i);
}

template <size_t U>
void dispatch_f32_specialized(const uint8_t* base, size_t n, size_t bytes,
                              TableView t, float* out) {
    if (bytes == 128) scan_f32_specialized<128,U>(base,n,bytes,t,out);
    else scan_f32_specialized<0,U>(base,n,bytes,t,out);
}

template <size_t B>
void dispatch_f32_blocks(const uint8_t* base, size_t n, size_t bytes,
                         TableView t, float* out) {
    if (bytes == 128) scan_f32_blocks<128,B>(base,n,bytes,t,out);
    else scan_f32_blocks<0,B>(base,n,bytes,t,out);
}

template <class T, class Sum>
Sum lut4_pair(const T* table, const uint8_t* signs, size_t bytes) {
    Sum low = 0, high = 0;
    for (size_t b = 0; b < bytes; ++b) {
        const unsigned v = signs[b];
        const T* row = table + b * 32;
        low += row[v & 15u];
        high += row[16 + (v >> 4)];
    }
    return low + high;
}

template <Kernel K>
void scan_impl(const uint8_t* base, size_t n, size_t bytes,
               TableView t, float* out) {
    const size_t stride = bytes + 16;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* signs = base + i * stride + 8;
        const float alpha = read_float(signs + bytes + 4);
        float score;
        if constexpr (K == Kernel::U4F32 || K == Kernel::U4F32Rank ||
                      K == Kernel::L4PairF32) {
            const float dot = K == Kernel::L4PairF32
                ? lut4_pair<float, float>(t.f32, signs, bytes)
                : lut8_u4(t.f32, signs, bytes);
            if constexpr (K == Kernel::U4F32Rank)
                score = -(alpha * dot); // normalized vectors: ranking only
            else
                score = read_float(signs + bytes) + t.query_norm - 2.0f * (alpha * dot);
        } else {
            double dot = 0.0;
            if constexpr (K == Kernel::L4Single) {
                for (size_t g = 0; g < 2 * bytes; ++g)
                    dot += t.f64[g * 16 + ((signs[g / 2] >> (4 * (g % 2))) & 15u)];
            } else if constexpr (K == Kernel::L4Pair) {
                dot = lut4_pair<double, double>(t.f64, signs, bytes);
            } else if constexpr (K == Kernel::L4PairU8) {
                // uint32 covers all supported D (<=32768).
                dot = t.offset + t.step * lut4_pair<uint8_t, uint32_t>(t.u8, signs, bytes);
            } else {
                dot = lut8_u4(t.f64, signs, bytes);
            }
            score = static_cast<float>(double(read_float(signs + bytes)) +
                t.query_norm - 2.0 * (double(alpha) * dot));
        }
        if constexpr (K == Kernel::U4Checked)
            if (!std::isfinite(score)) throw std::runtime_error("nonfinite coarse score");
        out[i] = score;
    }
}
} // namespace

void HARE_LAB_SCAN(Kernel k, const uint8_t* base, size_t n, size_t bytes,
                   TableView t, float* out) {
    // One dispatch per complete scan, not per vector.
#define HARE_CASE(K) case Kernel::K: return scan_impl<Kernel::K>(base,n,bytes,t,out)
    switch (k) {
        case Kernel::S8T16Loop:
            return hare_omp::scan<false,false>(t.packed.signs,t.packed.norms,t.packed.alphas,
                        n,bytes,t.s8,0.0,t.step,t.query_norm,out);
        case Kernel::S8T16LoopN:
            return hare_omp::scan<false,true>(t.packed.signs,t.packed.norms,t.packed.alphas,
                        n,bytes,t.s8,0.0,t.step,t.query_norm,out);
        case Kernel::QU8T16Loop:
            return hare_omp::scan<true,true>(t.packed.signs,t.packed.norms,t.packed.alphas,
                        n,bytes,t.u8,t.offset,t.step,t.query_norm,out);
#ifndef HARE_LAB_OMP
        case Kernel::QU8T16Neon:
            return hare_neon::scan(t.packed.signs,t.packed.norms,t.packed.alphas,
                        n,bytes,t.u8,t.offset,t.step,t.query_norm,out);
#ifdef HARE_LAB_FAST
        case Kernel::U4Checked:
            throw std::invalid_argument("checked scoring requires the precise policy");
#else
        HARE_CASE(U4Checked);
#endif
        HARE_CASE(U4);
        HARE_CASE(U4F32);
        HARE_CASE(U4F32Rank);
        HARE_CASE(L4Single);
        HARE_CASE(L4Pair);
        HARE_CASE(L4PairF32);
        HARE_CASE(L4PairU8);
        case Kernel::F32D1024U2: return dispatch_f32_specialized<2>(base,n,bytes,t,out);
        case Kernel::F32D1024U4: return dispatch_f32_specialized<4>(base,n,bytes,t,out);
        case Kernel::F32D1024U8: return dispatch_f32_specialized<8>(base,n,bytes,t,out);
        case Kernel::F32D1024U16: return dispatch_f32_specialized<16>(base,n,bytes,t,out);
        case Kernel::F32D1024B2: return dispatch_f32_blocks<2>(base,n,bytes,t,out);
        case Kernel::F32D1024B4: return dispatch_f32_blocks<4>(base,n,bytes,t,out);
        case Kernel::F32D1024B8: return dispatch_f32_blocks<8>(base,n,bytes,t,out);
        case Kernel::F32HalfSelect: return hare_compact::scan<float,false,4>(base,n,bytes,t.f32,0.0,t.query_norm,out);
        case Kernel::F32HalfXor: return hare_compact::scan<float,true,4>(base,n,bytes,t.f32,0.0,t.query_norm,out);
        case Kernel::S16U4: return hare_compact::scan<int16_t,false,4>(base,n,bytes,t.s16,t.step,t.query_norm,out);
        case Kernel::S16U8: return hare_compact::scan<int16_t,false,8>(base,n,bytes,t.s16,t.step,t.query_norm,out);
        case Kernel::S8U4: return hare_compact::scan<int8_t,false,4>(base,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8U8: return hare_compact::scan<int8_t,false,8>(base,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8B4: return hare_blocks::scan<int8_t,4,false,false>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8B8: return hare_blocks::scan<int8_t,8,false,false>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8B16: return hare_blocks::scan<int8_t,16,false,false>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8T4: return hare_blocks::scan<int8_t,4,true,false>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8T8: return hare_blocks::scan<int8_t,8,true,false>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8T16: return hare_blocks::scan<int8_t,16,true,false>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8T32: return hare_blocks::scan<int8_t,32,true,false>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8T8N: return hare_blocks::scan<int8_t,8,true,true>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8T16N: return hare_blocks::scan<int8_t,16,true,true>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S8T32N: return hare_blocks::scan<int8_t,32,true,true>(base,t.packed,n,bytes,t.s8,t.step,t.query_norm,out);
        case Kernel::S16B8: return hare_blocks::scan<int16_t,8,false,false>(base,t.packed,n,bytes,t.s16,t.step,t.query_norm,out);
        case Kernel::S16T8: return hare_blocks::scan<int16_t,8,true,false>(base,t.packed,n,bytes,t.s16,t.step,t.query_norm,out);
#else
        default: break; // The SIMD-only object exposes only the matched loops.
#endif
    }
#undef HARE_CASE
    throw std::invalid_argument("invalid lab kernel");
}

#endif // HARE_LAB_SCAN
} // namespace hare_lab

#ifndef HARE_LAB_SCAN
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error The HARE lab driver must retain finite-value checks and precise arithmetic
#endif
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "hnswlib/hnswlib.h"
#include "hnswlib/space_rabitq_dense.h"
#include "hnswlib/hare/hare_lut4_u8.h"

namespace hare_lab {
namespace {
using Clock = std::chrono::steady_clock;
using Entry = std::pair<float, size_t>;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
size_t product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::length_error("lab allocation size overflow");
    return a * b;
}
size_t positive(const char* arg) {
    const std::string s(arg);
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected positive integer");
    const auto v = std::stoull(s);
    if (!v || v > std::numeric_limits<size_t>::max())
        throw std::invalid_argument("invalid positive integer");
    return static_cast<size_t>(v);
}
size_t dimension(std::istream& in) {
    int32_t d = 0;
    if (!in.read(reinterpret_cast<char*>(&d), sizeof(d)) ||
        d < 8 || d > 32768 || (d & (d-1)))
        throw std::invalid_argument("lab requires power-of-two fvecs D in [8,32768]");
    return static_cast<size_t>(d);
}
void read_row(std::istream& in, std::vector<float>& row) {
    if (dimension(in) != row.size() ||
        !in.read(reinterpret_cast<char*>(row.data()), row.size()*sizeof(float)))
        throw std::runtime_error("truncated or inconsistent fvecs row");
}
void normalize(std::vector<float>& row) {
    double squared = 0.0;
    for (float x : row) {
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite embedding");
        squared += double(x)*x;
    }
    if (!(squared > 0) || !std::isfinite(squared))
        throw std::invalid_argument("zero/nonfinite embedding norm");
    const double inv = 1.0/std::sqrt(squared);
    for (float& x : row) x = static_cast<float>(double(x)*inv);
}

// Streaming encoding: one temporary FP32 row and one dense record.
// This is the same codec, residual depth, normalization and seed as
// the full native-split probe, not an independently implemented encoder.
bool is_s8(Kernel k) {
    return k==Kernel::S8U4 || k==Kernel::S8U8 ||
           (k>=Kernel::S8B4 && k<=Kernel::S8T32N) ||
           k==Kernel::S8T16Loop || k==Kernel::S8T16LoopN;
}
bool is_s16(Kernel k) {
    return k==Kernel::S16U4 || k==Kernel::S16U8 ||
           k==Kernel::S16B8 || k==Kernel::S16T8;
}
bool is_qu8(Kernel k) {
    return k==Kernel::L4PairU8 || k==Kernel::QU8T16Loop || k==Kernel::QU8T16Neon;
}
int packed_index(Kernel k) {
    switch (k) {
        case Kernel::S8T4: return 0;
        case Kernel::S8T8: case Kernel::S8T8N: case Kernel::S16T8: return 1;
        case Kernel::S8T16: case Kernel::S8T16N:
        case Kernel::S8T16Loop: case Kernel::S8T16LoopN:
        case Kernel::QU8T16Loop: case Kernel::QU8T16Neon: return 2;
        case Kernel::S8T32: case Kernel::S8T32N: return 3;
        default: return -1;
    }
}
struct Data {
    size_t n, nq, dim, stride, residual_stride, qstride;
    hnswlib::SpaceRaBitQDense codec;
    std::vector<uint8_t> coarse, residual, queries;
    std::vector<hare_blocks::Packed> packed;
    // Raw normalized reference vectors are retained ONLY in oracle mode.
    std::vector<float> raw_base, raw_queries;
    double max_norm_error = 0.0;
    Data(size_t n_, size_t nq_, size_t d, bool retain_oracle=false)
        : n(n_), nq(nq_), dim(d), codec(d,false,6,true,20261223u) {
        stride = codec.coarse_data_size();
        residual_stride = codec.get_data_size() - stride;
        qstride = codec.get_query_data_size();
        if (stride != 16 + dim/8 || qstride != 8 + dim*sizeof(float))
            throw std::logic_error("unexpected codec record layout");
        coarse.resize(product(n,stride));
        residual.resize(product(n,residual_stride));
        queries.resize(product(nq,qstride));
        if (retain_oracle) {
            raw_base.resize(product(n,dim));
            raw_queries.resize(product(nq,dim));
        }
    }
    template <class Base, class Query>
    void encode(Base get_base, Query get_query) {
        std::vector<float> row(dim);
        std::vector<uint8_t> record(stride + residual_stride);
        for (size_t i = 0; i < n; ++i) {
            get_base(row);
            normalize(row);
            if (!raw_base.empty()) std::copy(row.begin(),row.end(),raw_base.data()+i*dim);
            codec.quantize(row.data(),record.data());
            std::memcpy(coarse.data()+i*stride,record.data(),stride);
            std::memcpy(residual.data()+i*residual_stride,record.data()+stride,residual_stride);
            check_norm(read_float(record.data()+8+dim/8));
            if (!std::isfinite(read_float(record.data()+12+dim/8)))
                throw std::runtime_error("nonfinite stored alpha");
        }
        for (size_t q = 0; q < nq; ++q) {
            get_query(row);
            normalize(row);
            if (!raw_queries.empty()) std::copy(row.begin(),row.end(),raw_queries.data()+q*dim);
            auto* p = queries.data()+q*qstride;
            codec.quantize_query(row.data(),p);
            check_norm(read_float(p+4));
            for (size_t d=0; d<dim; ++d)
                if (!std::isfinite(read_float(p+8+d*sizeof(float))))
                    throw std::runtime_error("nonfinite encoded query");
        }
    }
    void prepare_blocks() {
        if (!packed.empty()) throw std::logic_error("packed views already built");
        const auto start=Clock::now();
        packed.reserve(4);
        packed.push_back(hare_blocks::pack<4>(coarse.data(),n,dim/8));
        packed.push_back(hare_blocks::pack<8>(coarse.data(),n,dim/8));
        packed.push_back(hare_blocks::pack<16>(coarse.data(),n,dim/8));
        packed.push_back(hare_blocks::pack<32>(coarse.data(),n,dim/8));
        size_t bytes=0;
        for (const auto& p:packed) bytes+=p.payload();
        std::cerr << "Untimed packing ms=" << ms(start)
                  << "; diagnostic packed-view payload bytes=" << bytes
                  << "; per view=" << packed.front().payload() << '\n';
    }
    TableView scan_view(Kernel k, TableView v) const {
        const int index=packed_index(k);
        if (index>=0) v.packed=packed.at(static_cast<size_t>(index)).view();
        return v;
    }
    void check_norm(float value) {
        if (!std::isfinite(value) || std::abs(double(value)-1.0)>1e-5)
            throw std::runtime_error("lab ranking proxy requires normalized vectors");
        max_norm_error = std::max(max_norm_error,std::abs(double(value)-1.0));
    }
};

template <class T>
std::vector<T> prepare_lut(const uint8_t* q, size_t dim, unsigned width) {
    const size_t groups = dim/width, stride = size_t(1)<<width;
    std::vector<T> table(groups*stride);
    for (size_t g=0; g<groups; ++g) {
        double values[8] = {}, row[256], negative = 0;
        for (unsigned j=0; j<width; ++j) {
            values[j]=read_float(q+8+(g*width+j)*sizeof(float));
            negative -= values[j];
        }
        row[0]=negative;
        for (size_t m=1; m<stride; ++m)
            row[m]=row[m & (m-1)]+2.0*values[__builtin_ctz(static_cast<unsigned>(m))];
        for (size_t m=0; m<stride; ++m)
            table[g*stride+m]=static_cast<T>(row[m]);
    }
    return table;
}
struct Prepared {
    std::vector<double> d8,d4;
    std::vector<float> f8,f4,half8;
    hare_compact::SignedLut<int16_t> s16;
    hare_compact::SignedLut<int8_t> s8;
    double thalf=0.0,ts16=0.0,ts8=0.0;
    std::unique_ptr<hare_probe::CoarseLut4U8> u4;
    double t8d,t4d,t8f,t4f,t4u;
    float norm;
    Prepared(const uint8_t* q, size_t dim, bool compact=false) : norm(read_float(q+4)) {
        auto start=Clock::now(); d8=prepare_lut<double>(q,dim,8); t8d=ms(start);
        start=Clock::now(); d4=prepare_lut<double>(q,dim,4); t4d=ms(start);
        start=Clock::now(); f8=prepare_lut<float>(q,dim,8); t8f=ms(start);
        start=Clock::now(); f4=prepare_lut<float>(q,dim,4); t4f=ms(start);
        start=Clock::now(); u4=std::make_unique<hare_probe::CoarseLut4U8>(q,dim); t4u=ms(start);
        if (compact) {
            start=Clock::now(); half8=hare_compact::prepare_half(q,dim); thalf=ms(start);
            start=Clock::now(); s16=hare_compact::prepare_signed<int16_t>(q,dim); ts16=ms(start);
            start=Clock::now(); s8=hare_compact::prepare_signed<int8_t>(q,dim); ts8=ms(start);
        }
    }
    std::pair<TableView,double> view(Kernel k) const {
        TableView v;
        v.query_norm=norm;
        switch (k) {
            case Kernel::U4Checked: case Kernel::U4: v.f64=d8.data(); return {v,t8d};
            case Kernel::U4F32: case Kernel::U4F32Rank:
            case Kernel::F32D1024U2: case Kernel::F32D1024U4:
            case Kernel::F32D1024U8: case Kernel::F32D1024U16:
            case Kernel::F32D1024B2: case Kernel::F32D1024B4: case Kernel::F32D1024B8:
                v.f32=f8.data(); return {v,t8f};
            case Kernel::F32HalfSelect: case Kernel::F32HalfXor:
                v.f32=half8.data(); return {v,thalf};
            case Kernel::S16U4: case Kernel::S16U8:
            case Kernel::S16B8: case Kernel::S16T8:
                v.s16=s16.entries.data(); v.step=s16.step; return {v,ts16};
            case Kernel::S8U4: case Kernel::S8U8:
            case Kernel::S8B4: case Kernel::S8B8: case Kernel::S8B16:
            case Kernel::S8T4: case Kernel::S8T8: case Kernel::S8T16: case Kernel::S8T32:
            case Kernel::S8T8N: case Kernel::S8T16N: case Kernel::S8T32N:
            case Kernel::S8T16Loop: case Kernel::S8T16LoopN:
                v.s8=s8.entries.data(); v.step=s8.step; return {v,ts8};
            case Kernel::L4Single: case Kernel::L4Pair: v.f64=d4.data(); return {v,t4d};
            case Kernel::L4PairF32: v.f32=f4.data(); return {v,t4f};
            case Kernel::L4PairU8: case Kernel::QU8T16Loop: case Kernel::QU8T16Neon:
                v.u8=u4->entries(); v.offset=u4->offset(); v.step=u4->step(); return {v,t4u};
        }
        throw std::logic_error("invalid table request");
    }
};
struct Case {
    const char* name;
    const char* policy;
    Kernel kernel;
    Scan scan;
};
std::vector<Case> cases() {
    return {
        {"LUT8-F64-U4-checked","precise",Kernel::U4Checked,scan_precise},
        {"LUT8-F64-U4","precise",Kernel::U4,scan_precise},
        {"LUT8-F64-U4","fma",Kernel::U4,scan_fma},
        {"LUT8-F64-U4","relaxed",Kernel::U4,scan_relaxed},
        {"LUT8-F64-U4","fast",Kernel::U4,scan_fast},
        {"LUT8-F32-U4","precise",Kernel::U4F32,scan_precise},
        {"LUT8-F32-U4","fma",Kernel::U4F32,scan_fma},
        {"LUT8-F32-U4","relaxed",Kernel::U4F32,scan_relaxed},
        {"LUT8-F32-U4","fast",Kernel::U4F32,scan_fast},
        {"LUT8-F32-U4-rank","precise",Kernel::U4F32Rank,scan_precise},
        {"LUT8-F32-U4-rank","relaxed",Kernel::U4F32Rank,scan_relaxed},
        {"LUT8-F32-U4-rank","fast",Kernel::U4F32Rank,scan_fast},
        {"LUT4-F64-single","precise",Kernel::L4Single,scan_precise},
        {"LUT4-F64-single","relaxed",Kernel::L4Single,scan_relaxed},
        {"LUT4-F64-single","fast",Kernel::L4Single,scan_fast},
        {"LUT4-F64-pair","precise",Kernel::L4Pair,scan_precise},
        {"LUT4-F64-pair","relaxed",Kernel::L4Pair,scan_relaxed},
        {"LUT4-F64-pair","fast",Kernel::L4Pair,scan_fast},
        {"LUT4-F32-pair","precise",Kernel::L4PairF32,scan_precise},
        {"LUT4-F32-pair","relaxed",Kernel::L4PairF32,scan_relaxed},
        {"LUT4-F32-pair","fast",Kernel::L4PairF32,scan_fast},
        {"LUT4-QU8-pair","precise",Kernel::L4PairU8,scan_precise},
        {"LUT4-QU8-pair","relaxed",Kernel::L4PairU8,scan_relaxed},
        {"LUT4-QU8-pair","fast",Kernel::L4PairU8,scan_fast}
    };
}
std::vector<Case> specialized_cases() {
    std::vector<Case> v = {
        {"LUT8-F64-U4-checked","precise",Kernel::U4Checked,scan_precise},
        {"LUT8-F64-U4","precise",Kernel::U4,scan_precise},
        {"LUT8-F32-U4","precise",Kernel::U4F32,scan_precise},
        {"LUT8-F32-U4","relaxed",Kernel::U4F32,scan_relaxed},
        {"LUT8-F32-U4-rank","precise",Kernel::U4F32Rank,scan_precise}
    };
    v.push_back({"LUT8-F32-D1024-U2","precise",Kernel::F32D1024U2,scan_precise});
    v.push_back({"LUT8-F32-D1024-U2","relaxed",Kernel::F32D1024U2,scan_relaxed});
    v.push_back({"LUT8-F32-D1024-U4","precise",Kernel::F32D1024U4,scan_precise});
    v.push_back({"LUT8-F32-D1024-U4","relaxed",Kernel::F32D1024U4,scan_relaxed});
    v.push_back({"LUT8-F32-D1024-U8","precise",Kernel::F32D1024U8,scan_precise});
    v.push_back({"LUT8-F32-D1024-U8","relaxed",Kernel::F32D1024U8,scan_relaxed});
    v.push_back({"LUT8-F32-D1024-U16","precise",Kernel::F32D1024U16,scan_precise});
    v.push_back({"LUT8-F32-D1024-U16","relaxed",Kernel::F32D1024U16,scan_relaxed});
    v.push_back({"LUT8-F32-D1024-B2","precise",Kernel::F32D1024B2,scan_precise});
    v.push_back({"LUT8-F32-D1024-B2","relaxed",Kernel::F32D1024B2,scan_relaxed});
    v.push_back({"LUT8-F32-D1024-B4","precise",Kernel::F32D1024B4,scan_precise});
    v.push_back({"LUT8-F32-D1024-B4","relaxed",Kernel::F32D1024B4,scan_relaxed});
    v.push_back({"LUT8-F32-D1024-B8","precise",Kernel::F32D1024B8,scan_precise});
    v.push_back({"LUT8-F32-D1024-B8","relaxed",Kernel::F32D1024B8,scan_relaxed});
    return v;
}
std::vector<Case> compact_cases() {
    std::vector<Case> v = {
        {"LUT8-F64-U4-checked","precise",Kernel::U4Checked,scan_precise},
        {"LUT8-F32-D1024-U4","precise",Kernel::F32D1024U4,scan_precise},
        {"LUT8-F32-D1024-U4","relaxed",Kernel::F32D1024U4,scan_relaxed}
    };
    v.push_back({"LUT8-F32-HALF-select-U4","precise",Kernel::F32HalfSelect,scan_precise});
    v.push_back({"LUT8-F32-HALF-select-U4","relaxed",Kernel::F32HalfSelect,scan_relaxed});
    v.push_back({"LUT8-F32-HALF-xor-U4","precise",Kernel::F32HalfXor,scan_precise});
    v.push_back({"LUT8-F32-HALF-xor-U4","relaxed",Kernel::F32HalfXor,scan_relaxed});
    v.push_back({"LUT8-S16-U4","precise",Kernel::S16U4,scan_precise});
    v.push_back({"LUT8-S16-U4","relaxed",Kernel::S16U4,scan_relaxed});
    v.push_back({"LUT8-S16-U8","precise",Kernel::S16U8,scan_precise});
    v.push_back({"LUT8-S16-U8","relaxed",Kernel::S16U8,scan_relaxed});
    v.push_back({"LUT8-S8-U4","precise",Kernel::S8U4,scan_precise});
    v.push_back({"LUT8-S8-U4","relaxed",Kernel::S8U4,scan_relaxed});
    v.push_back({"LUT8-S8-U8","precise",Kernel::S8U8,scan_precise});
    v.push_back({"LUT8-S8-U8","relaxed",Kernel::S8U8,scan_relaxed});
    return v;
}
std::vector<Case> block_cases() {
    std::vector<Case> v = {
        {"LUT8-F64-U4-checked","precise",Kernel::U4Checked,scan_precise},
        {"LUT8-F32-D1024-U4","precise",Kernel::F32D1024U4,scan_precise},
        {"LUT8-S8-U4","relaxed",Kernel::S8U4,scan_relaxed},
        {"LUT8-S8-U8","relaxed",Kernel::S8U8,scan_relaxed},
        {"LUT8-S16-U4","relaxed",Kernel::S16U4,scan_relaxed}
    };
    v.push_back({"LUT8-S8-B4","precise",Kernel::S8B4,scan_precise});
    v.push_back({"LUT8-S8-B4","relaxed",Kernel::S8B4,scan_relaxed});
    v.push_back({"LUT8-S8-B8","precise",Kernel::S8B8,scan_precise});
    v.push_back({"LUT8-S8-B8","relaxed",Kernel::S8B8,scan_relaxed});
    v.push_back({"LUT8-S8-B16","precise",Kernel::S8B16,scan_precise});
    v.push_back({"LUT8-S8-B16","relaxed",Kernel::S8B16,scan_relaxed});
    v.push_back({"LUT8-S8-T4","precise",Kernel::S8T4,scan_precise});
    v.push_back({"LUT8-S8-T4","relaxed",Kernel::S8T4,scan_relaxed});
    v.push_back({"LUT8-S8-T8","precise",Kernel::S8T8,scan_precise});
    v.push_back({"LUT8-S8-T8","relaxed",Kernel::S8T8,scan_relaxed});
    v.push_back({"LUT8-S8-T16","precise",Kernel::S8T16,scan_precise});
    v.push_back({"LUT8-S8-T16","relaxed",Kernel::S8T16,scan_relaxed});
    v.push_back({"LUT8-S8-T32","precise",Kernel::S8T32,scan_precise});
    v.push_back({"LUT8-S8-T32","relaxed",Kernel::S8T32,scan_relaxed});
    v.push_back({"LUT8-S8-T8-I16","precise",Kernel::S8T8N,scan_precise});
    v.push_back({"LUT8-S8-T8-I16","relaxed",Kernel::S8T8N,scan_relaxed});
    v.push_back({"LUT8-S8-T16-I16","precise",Kernel::S8T16N,scan_precise});
    v.push_back({"LUT8-S8-T16-I16","relaxed",Kernel::S8T16N,scan_relaxed});
    v.push_back({"LUT8-S8-T32-I16","precise",Kernel::S8T32N,scan_precise});
    v.push_back({"LUT8-S8-T32-I16","relaxed",Kernel::S8T32N,scan_relaxed});
    v.push_back({"LUT8-S16-B8","precise",Kernel::S16B8,scan_precise});
    v.push_back({"LUT8-S16-B8","relaxed",Kernel::S16B8,scan_relaxed});
    v.push_back({"LUT8-S16-T8","precise",Kernel::S16T8,scan_precise});
    v.push_back({"LUT8-S16-T8","relaxed",Kernel::S16T8,scan_relaxed});
    return v;
}
std::vector<Case> omp_cases() {
#ifdef HARE_LAB_HAVE_OMP
    return {
        {"LUT8-F64-U4-checked","precise",Kernel::U4Checked,scan_precise},
        {"LUT8-F32-D1024-U4","precise",Kernel::F32D1024U4,scan_precise},
        {"LUT8-S8-U8","relaxed",Kernel::S8U8,scan_relaxed},
        {"LUT8-S16-U4","relaxed",Kernel::S16U4,scan_relaxed},
        {"LUT8-S8-T16","relaxed",Kernel::S8T16,scan_relaxed},
        {"LUT8-S8-T16-I16","relaxed",Kernel::S8T16N,scan_relaxed},
        {"LUT4-QU8-pair","relaxed",Kernel::L4PairU8,scan_relaxed},
        {"LUT8-S8-T16-loop","relaxed",Kernel::S8T16Loop,scan_relaxed},
        {"LUT8-S8-T16-loop","omp-simd",Kernel::S8T16Loop,scan_omp_simd},
        {"LUT8-S8-T16-I16-loop","relaxed",Kernel::S8T16LoopN,scan_relaxed},
        {"LUT8-S8-T16-I16-loop","omp-simd",Kernel::S8T16LoopN,scan_omp_simd},
        {"LUT4-QU8-T16-loop","relaxed",Kernel::QU8T16Loop,scan_relaxed},
        {"LUT4-QU8-T16-loop","omp-simd",Kernel::QU8T16Loop,scan_omp_simd}
    };
#else
    throw std::invalid_argument("configure with -DSCHMATE_HARE_OMP_SIMD=ON to enable this experiment");
#endif
}
std::vector<Case> neon_cases() {
#if HARE_LAB_HAS_NEON
    return {
        {"LUT8-F64-U4-checked","precise",Kernel::U4Checked,scan_precise},
        {"LUT8-F32-D1024-U4","precise",Kernel::F32D1024U4,scan_precise},
        {"LUT8-S8-U8","relaxed",Kernel::S8U8,scan_relaxed},
        {"LUT8-S16-U4","relaxed",Kernel::S16U4,scan_relaxed},
        {"LUT4-QU8-pair","precise",Kernel::L4PairU8,scan_precise},
        {"LUT4-QU8-pair","relaxed",Kernel::L4PairU8,scan_relaxed},
        {"LUT4-QU8-T16-loop","precise",Kernel::QU8T16Loop,scan_precise},
        {"LUT4-QU8-T16-loop","relaxed",Kernel::QU8T16Loop,scan_relaxed},
        {"LUT4-QU8-T16-NEON","precise",Kernel::QU8T16Neon,scan_precise},
        {"LUT4-QU8-T16-NEON","relaxed",Kernel::QU8T16Neon,scan_relaxed}
    };
#else
    throw std::invalid_argument("NEON benchmark requires AArch64 Advanced SIMD");
#endif
}
struct Stats {
    std::vector<double> times;
    double prep=0, abs_error=0, squared_error=0, max_error=0;
    size_t shortlist=0, refined=0;
    uint64_t checksum=0;
};
std::vector<size_t> top(const std::vector<float>& scores, size_t count,
                        std::vector<Entry>& scratch) {
    for (size_t i=0; i<scores.size(); ++i) scratch[i]={scores[i],i};
    std::partial_sort(scratch.begin(),scratch.begin()+count,scratch.end());
    std::vector<size_t> ids(count);
    for (size_t i=0; i<count; ++i) ids[i]=scratch[i].second;
    return ids;
}
std::vector<size_t> refine(Data& d, const uint8_t* query,
                            const std::vector<size_t>& ids, size_t k) {
    std::vector<Entry> ranked;
    ranked.reserve(ids.size());
    for (size_t id : ids) {
        const float s=d.codec.split_query_distance(query,d.coarse.data()+id*d.stride,
                                                     d.residual.data()+id*d.residual_stride);
        if (!std::isfinite(s)) throw std::runtime_error("nonfinite refined score");
        ranked.emplace_back(s,id);
    }
    std::partial_sort(ranked.begin(),ranked.begin()+k,ranked.end());
    std::vector<size_t> out(k);
    for (size_t i=0; i<k; ++i) out[i]=ranked[i].second;
    return out;
}
size_t overlap(const std::vector<size_t>& a, const std::vector<size_t>& b) {
    size_t n=0;
    for (size_t x : a) n += std::find(b.begin(),b.end(),x)!=b.end();
    return n;
}
double p95(std::vector<double> times) {
    std::sort(times.begin(),times.end());
    return times[static_cast<size_t>(std::ceil(0.95*times.size()))-1];
}
uint64_t check_and_hash(const std::vector<float>& scores) {
    uint64_t h=14695981039346656037ull;
    for (float x : scores) {
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite scan result");
        uint32_t bits;
        std::memcpy(&bits,&x,sizeof(bits));
        h=(h^bits)*1099511628211ull;
    }
    return h;
}

void run_qu8_audit() {
    const auto counts=hare_audit::verify_qu8(
        hare_blocks::pack<16>,
        [](bool relaxed, hare_blocks::View view, size_t n, size_t bytes,
           const uint8_t* table, double offset, double step, float qnorm, float* out) {
            TableView t;
            t.packed=view; t.u8=table; t.offset=offset; t.step=step; t.query_norm=qnorm;
            // Deliberately pass no original record buffer to the packed scan.
            (relaxed ? scan_relaxed : scan_precise)(Kernel::QU8T16Neon,nullptr,n,bytes,t,out);
        });
    std::cerr << "HARE QU8 audit passed; path="
              << (HARE_LAB_HAS_NEON ? "native NEON + large-D fallback" : "portable fallback only")
              << "; scans=" << counts.scans << "; exact scores=" << counts.scores
              << "; packed sign bytes=" << counts.sign_bytes
              << "; packed factors=" << counts.factors << "; guards=" << counts.guards << '\n';
}

void run(Data& d, size_t k, size_t c, size_t repeats, std::ostream& out,
         bool smoke=false, bool specialize=false, bool compact=false, bool blocks=false, bool omp=false, bool neon=false) {
    if (!k || k>c || c>d.n || !repeats)
        throw std::invalid_argument("require 1<=k<=C<=N and repeats>=1");
    const auto variants=neon ? neon_cases() : omp ? omp_cases() : blocks ? block_cases() : compact ? compact_cases() : specialize ? specialized_cases() : cases();
    std::vector<Stats> stats(variants.size());
    for (auto& s : stats) s.times.reserve(product(d.nq,repeats));
    std::vector<float> reference(d.n), scores(d.n);
    std::vector<float> signed8_reference(blocks?d.n:0), signed16_reference(blocks?d.n:0);
    std::vector<float> qu8_reference((omp || neon)?d.n:0);
    std::vector<Entry> scratch(d.n);
    std::vector<size_t> order(variants.size());
    std::iota(order.begin(),order.end(),0);
    std::vector<uint64_t> hashes(variants.size());
    std::mt19937 rng(20261227u);
    size_t scalar_checks=0;
    for (size_t q=0; q<d.nq; ++q) {
        const auto* query=d.queries.data()+q*d.qstride;
        const Prepared tables(query,d.dim,compact || blocks);
        const auto [vref,ignored]=tables.view(Kernel::U4Checked);
        hare_audit::poison(reference);
        scan_precise(Kernel::U4Checked,d.coarse.data(),d.n,d.dim/8,vref,reference.data());
        check_and_hash(reference);
        if (blocks) {
            hare_audit::poison(signed8_reference);
            hare_audit::poison(signed16_reference);
            scan_precise(Kernel::S8U4,d.coarse.data(),d.n,d.dim/8,
                         tables.view(Kernel::S8U4).first,signed8_reference.data());
            scan_precise(Kernel::S16U4,d.coarse.data(),d.n,d.dim/8,
                         tables.view(Kernel::S16U4).first,signed16_reference.data());
            check_and_hash(signed8_reference);
            check_and_hash(signed16_reference);
        }
        if (neon) {
            // Independent row-major scalar method, not the lab dispatch.
            for (size_t j=0; j<d.n; ++j)
                qu8_reference[j]=tables.u4->distance(d.coarse.data()+j*d.stride);
            check_and_hash(qu8_reference);
        } else if (omp) {
            hare_audit::poison(qu8_reference);
            scan_precise(Kernel::L4PairU8,d.coarse.data(),d.n,d.dim/8,
                         tables.view(Kernel::L4PairU8).first,qu8_reference.data());
            check_and_hash(qu8_reference);
        }
        // Independent original scalar codec reference: evenly spaced rows,
        // varying offset by query. Full scalar N*Q verification is deliberately
        // omitted from this hot-loop laboratory.
        const size_t samples=std::min(d.n,size_t(64));
        for (size_t j=0; j<samples; ++j) {
            const size_t id=(j*(d.n/samples)+q%d.n)%d.n;
            const float exact=d.codec.coarse_query_distance(query,d.coarse.data()+id*d.stride);
            if (!std::isfinite(exact) ||
                std::abs(double(exact)-reference[id])>1e-6*(1+std::abs(double(exact))))
                throw std::runtime_error("FP64 laboratory reference disagrees with codec");
            ++scalar_checks;
        }
        const auto ref_ids=top(reference,c,scratch);
        const auto ref_fine=refine(d,query,ref_ids,k);
        // Original warmup plus an untimed, poisoned coverage preflight on
        // every query of the NEON matrix. Timed scans are not preceded by
        // poison writes, preserving the existing timed scan boundaries.
        if (q==0 || neon)
            for (size_t i=0; i<variants.size(); ++i) {
                const auto& v=variants[i];
                hare_audit::poison(scores);
                v.scan(v.kernel,d.coarse.data(),d.n,d.dim/8,d.scan_view(v.kernel,tables.view(v.kernel).first),scores.data());
                hashes[i]=check_and_hash(scores);
            }
        for (size_t rep=0; rep<repeats; ++rep) {
            std::shuffle(order.begin(),order.end(),rng);
            for (size_t i : order) {
                const auto& v=variants[i];
                auto& s=stats[i];
                const auto [raw_table,prep]=tables.view(v.kernel);
                const auto table=d.scan_view(v.kernel,raw_table);
                const auto start=Clock::now();
                v.scan(v.kernel,d.coarse.data(),d.n,d.dim/8,table,scores.data());
                s.times.push_back(ms(start));
                // All validation and result consumption occur in the precise
                // driver outside the timed interval, including unchecked scans.
                const uint64_t hash=check_and_hash(scores);
                if (rep!=0 || neon) {
                    if (hash!=hashes[i]) throw std::runtime_error("scan score differs from verified preflight/repeat");
                    if (rep!=0) continue;
                }
                hashes[i]=hash;
                s.checksum ^= hash + 0x9e3779b97f4a7c15ull + (s.checksum<<6) + (s.checksum>>2);
                s.prep+=prep;
                for (size_t j=0; j<d.n; ++j) {
                    const double mapped=v.kernel==Kernel::U4F32Rank ? 2.0+2.0*scores[j] : scores[j];
                    const double error=std::abs(mapped-reference[j]);
                    const double tol=1e-6*(1+std::abs(double(reference[j])));
                    if ((v.kernel==Kernel::U4Checked || v.kernel==Kernel::U4 ||
                         v.kernel==Kernel::L4Single || v.kernel==Kernel::L4Pair) && error>tol)
                        throw std::runtime_error("FP64 kernel exceeds rounding tolerance");
                    if (is_qu8(v.kernel) &&
                        error>tables.u4->distance_error_bound(d.coarse.data()+j*d.stride)+tol)
                        throw std::runtime_error("QU8 kernel exceeds quantization allowance");
                    if (specialize && v.kernel!=Kernel::U4Checked && v.kernel!=Kernel::U4 &&
                        error > 1e-4*(1.0+std::abs(double(reference[j]))))
                        throw std::runtime_error("FP32 specialized kernel exceeds sanity tolerance");
                    if (compact || blocks) {
                        const auto* code=d.coarse.data()+j*d.stride;
                        double allowed=1e-4*(1.0+std::abs(double(reference[j])));
                        if (is_s16(v.kernel))
                            allowed=tables.s16.distance_error_bound(code,d.dim/8)+tol;
                        else if (is_s8(v.kernel))
                            allowed=tables.s8.distance_error_bound(code,d.dim/8)+tol;
                        else if (is_qu8(v.kernel))
                            allowed=tables.u4->distance_error_bound(code)+tol;
                        if (!std::isfinite(allowed) || error>allowed)
                            throw std::runtime_error("compact LUT8 exceeds score error allowance");
                    }
                    if (blocks && (is_s8(v.kernel) || is_s16(v.kernel))) {
                        const float expected=is_s8(v.kernel) ? signed8_reference[j] : signed16_reference[j];
                        if (std::abs(double(scores[j])-expected)>1e-6*(1+std::abs(double(expected))))
                            throw std::runtime_error("block score differs from matching signed scalar table");
                    }
                    if ((omp || neon) && is_qu8(v.kernel)) {
                        const float expected=qu8_reference[j];
                        if (std::abs(double(scores[j])-expected)>1e-6*(1+std::abs(double(expected))))
                            throw std::runtime_error("packed QU8 differs from row-major QU8 reference");
                    }
                    s.abs_error+=error;
                    s.squared_error+=error*error;
                    s.max_error=std::max(s.max_error,error);
                }
                const auto ids=top(scores,c,scratch);
                s.shortlist+=overlap(ids,ref_ids);
                s.refined+=overlap(refine(d,query,ids,k),ref_fine);
            }
        }
        if (!smoke && ((q+1)%10==0 || q+1==d.nq))
            std::cerr << "lab queries " << q+1 << "/" << d.nq << '\n';
    }
    out << "kernel,policy,N,Q,D,k,C,repeats,prep_ms_mean,scan_ms_mean,scan_p95_pooled_ms,"
           "shortlist_overlap,refined_overlap,coarse_mae,coarse_rmse,coarse_max_abs,checksum\n";
    out << std::setprecision(10);
    for (size_t i=0; i<variants.size(); ++i) {
        const auto& v=variants[i]; const auto& s=stats[i];
        const double pairs=double(d.n)*d.nq;
        out << v.name << ',' << v.policy << ',' << d.n << ',' << d.nq << ',' << d.dim
            << ',' << k << ',' << c << ',' << repeats << ',' << s.prep/d.nq << ','
            << std::accumulate(s.times.begin(),s.times.end(),0.0)/s.times.size() << ','
            << p95(s.times) << ',' << s.shortlist/(double(c)*d.nq) << ','
            << s.refined/(double(k)*d.nq) << ',' << s.abs_error/pairs << ','
            << std::sqrt(s.squared_error/pairs) << ',' << s.max_error << ',' << s.checksum << '\n';
    }
    std::cerr << "Scalar reference checks=" << scalar_checks
              << "; max encoded norm deviation=" << d.max_norm_error << '\n'
              << "Overlap is against precise coarse U4 and its residual rerank, NOT FP32 oracle recall.\n"
              << "Scan-only: float output array; preparation separate, no shortlist/rerank/encoding time.\n";
    if (neon) std::cerr << "NEON scan: all timed score hashes matched poisoned preflight; QU8 checked against independent scalar scores and quantization bounds.\n";
    if (!out) throw std::runtime_error("lab output failed");
}
// Separate end-to-end search measurement, with an independent FP32
// corpus oracle outside the timed interval. No full residual corpus scan.
// Query embeddings are normalized before timing, as in the original probe.
struct SearchResult {
    std::vector<size_t> candidates, final;
    double encode_ms=0, prep_ms=0, scan_ms=0, select_ms=0, fine_ms=0, total_ms=0;
};
double elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
std::vector<size_t> oracle_top(Data& d, size_t q, size_t k,
                              std::vector<std::pair<double,size_t>>& work) {
    const float* query=d.raw_queries.data()+q*d.dim;
    for (size_t i=0; i<d.n; ++i) {
        const float* x=d.raw_base.data()+i*d.dim;
        double squared=0.0;
        for (size_t j=0; j<d.dim; ++j) {
            const double delta=double(query[j])-x[j];
            squared+=delta*delta;
        }
        work[i]={squared,i};
    }
    std::partial_sort(work.begin(),work.begin()+k,work.end());
    std::vector<size_t> ids(k);
    for (size_t i=0; i<k; ++i) ids[i]=work[i].second;
    return ids;
}
SearchResult search_once(Data& d, size_t q, const Case& v, size_t k, size_t c,
                          std::vector<uint8_t>& encoded, std::vector<float>& scores,
                          std::vector<Entry>& scratch, bool preflight) {
    SearchResult result;
    TableView table;
    std::vector<double> f64;
    std::vector<float> f32;
    hare_compact::SignedLut<int16_t> s16;
    hare_compact::SignedLut<int8_t> s8;
    std::unique_ptr<hare_probe::CoarseLut4U8> qu8;
    // Coverage validation outside timing: an omitted score remains nonfinite.
    if (preflight) hare_audit::poison(scores);
    const auto t0=Clock::now();
    d.codec.quantize_query(d.raw_queries.data()+q*d.dim,encoded.data());
    const auto t1=Clock::now();
    table.query_norm=read_float(encoded.data()+4);
    if (v.kernel==Kernel::U4Checked || v.kernel==Kernel::U4) {
        f64=prepare_lut<double>(encoded.data(),d.dim,8);
        table.f64=f64.data();
    } else if (v.kernel==Kernel::F32HalfSelect || v.kernel==Kernel::F32HalfXor) {
        f32=hare_compact::prepare_half(encoded.data(),d.dim);
        table.f32=f32.data();
    } else if (is_qu8(v.kernel)) {
        qu8=std::make_unique<hare_probe::CoarseLut4U8>(encoded.data(),d.dim);
        table.u8=qu8->entries(); table.offset=qu8->offset(); table.step=qu8->step();
    } else if (is_s16(v.kernel)) {
        s16=hare_compact::prepare_signed<int16_t>(encoded.data(),d.dim);
        table.s16=s16.entries.data(); table.step=s16.step;
    } else if (is_s8(v.kernel)) {
        s8=hare_compact::prepare_signed<int8_t>(encoded.data(),d.dim);
        table.s8=s8.entries.data(); table.step=s8.step;
    } else {
        f32=prepare_lut<float>(encoded.data(),d.dim,8);
        table.f32=f32.data();
    }
    table=d.scan_view(v.kernel,table);
    const auto t2=Clock::now();
    v.scan(v.kernel,d.coarse.data(),d.n,d.dim/8,table,scores.data());
    const auto t3=Clock::now();
    // Before any timed repetition, validate this exact deterministic query
    // and kernel, including the complete score array before sorting.
    if (preflight) {
        if (std::memcmp(encoded.data(),d.queries.data()+q*d.qstride,d.qstride)!=0)
            throw std::runtime_error("query re-encoding changed bytes");
        check_and_hash(scores);
    }
    result.candidates=top(scores,c,scratch);
    const auto t4=Clock::now();
    result.final=refine(d,encoded.data(),result.candidates,k);
    const auto t5=Clock::now();
    // Include destruction of query-local table storage in total.
    std::vector<double>().swap(f64);
    std::vector<float>().swap(f32);
    std::vector<int16_t>().swap(s16.entries);
    std::vector<int8_t>().swap(s8.entries);
    qu8.reset();
    result.encode_ms=elapsed(t0,t1);
    result.prep_ms=elapsed(t1,t2);
    result.scan_ms=elapsed(t2,t3);
    result.select_ms=elapsed(t3,t4);
    result.fine_ms=elapsed(t4,t5);
    result.total_ms=ms(t0);
    return result;
}
struct EndStats {
    double encode=0, prep=0, scan=0, select=0, fine=0, total=0;
    size_t ceiling=0, recall=0, coarse_overlap=0, refined_overlap=0;
    std::vector<double> times;
};
void run_end_to_end(Data& d, size_t k, size_t c, size_t repeats, std::ostream& out,
                    bool smoke=false, bool compact=false, bool blocks=false, bool omp=false, bool neon=false) {
    if (!k || k>c || c>d.n || !repeats ||
        d.raw_base.size()!=product(d.n,d.dim) ||
        d.raw_queries.size()!=product(d.nq,d.dim))
        throw std::invalid_argument("end-to-end mode requires normalized oracle vectors");
    const auto variants=neon ? neon_cases() : omp ? omp_cases() : blocks ? block_cases() : compact ? compact_cases() : specialized_cases();
    std::vector<EndStats> stats(variants.size());
    std::vector<SearchResult> expected(variants.size());
    std::vector<uint64_t> hashes(variants.size());
    std::vector<float> scores(d.n), qu8_reference(neon?d.n:0);
    std::vector<Entry> scratch(d.n);
    std::vector<std::pair<double,size_t>> oracle_scratch(d.n);
    std::vector<uint8_t> encoded(d.qstride);
    std::vector<size_t> order(variants.size());
    std::iota(order.begin(),order.end(),0);
    for (auto& s : stats) s.times.reserve(product(d.nq,repeats));
    std::mt19937 rng(20261227u);
    double oracle_ms=0;
    for (size_t q=0; q<d.nq; ++q) {
        auto start=Clock::now();
        const auto truth=oracle_top(d,q,k,oracle_scratch);
        oracle_ms+=ms(start);
        if (neon) {
            const auto* query=d.queries.data()+q*d.qstride;
            const hare_probe::CoarseLut4U8 lut(query,d.dim);
            for (size_t j=0; j<d.n; ++j)
                qu8_reference[j]=lut.distance(d.coarse.data()+j*d.stride);
            check_and_hash(qu8_reference);
        }
        // Oracle and every preflight are outside all reported search timings.
        // Preflight also warms up each policy once for the current query.
        std::shuffle(order.begin(),order.end(),rng);
        for (size_t i : order) {
            expected[i]=search_once(d,q,variants[i],k,c,encoded,scores,scratch,true);
            hashes[i]=check_and_hash(scores);
            if (neon && is_qu8(variants[i].kernel))
                for (size_t j=0; j<d.n; ++j)
                    if (std::abs(double(scores[j])-qu8_reference[j])>
                            1e-6*(1+std::abs(double(qu8_reference[j]))))
                        throw std::runtime_error("NEON matrix QU8 differs from row-major QU8 reference");
        }
        for (size_t i=0; i<variants.size(); ++i) {
            auto& s=stats[i];
            s.ceiling+=overlap(expected[i].candidates,truth);
            s.recall+=overlap(expected[i].final,truth);
            s.coarse_overlap+=overlap(expected[i].candidates,expected[0].candidates);
            s.refined_overlap+=overlap(expected[i].final,expected[0].final);
        }
        for (size_t rep=0; rep<repeats; ++rep) {
            std::shuffle(order.begin(),order.end(),rng);
            for (size_t i : order) {
                const auto result=search_once(d,q,variants[i],k,c,encoded,scores,scratch,false);
                // Result consumption and full finite checks remain outside
                // the measured search interval. Verify every repetition.
                if (check_and_hash(scores)!=hashes[i] ||
                    result.candidates!=expected[i].candidates ||
                    result.final!=expected[i].final)
                    throw std::runtime_error("end-to-end result changed after preflight");
                auto& s=stats[i];
                s.encode+=result.encode_ms;
                s.prep+=result.prep_ms;
                s.scan+=result.scan_ms;
                s.select+=result.select_ms;
                s.fine+=result.fine_ms;
                s.total+=result.total_ms;
                s.times.push_back(result.total_ms);
            }
        }
        if (!smoke && ((q+1)%10==0 || q+1==d.nq))
            std::cerr << "end-to-end queries " << q+1 << "/" << d.nq << '\n';
    }
    const double samples=double(d.nq)*repeats;
    const double positions=double(k)*d.nq;
    out << "kernel,policy,N,Q,D,k,C,repeats,query_encode_ms_mean,prep_ms_mean,"
           "scan_ms_mean,select_ms_mean,rerank_ms_mean,total_ms_mean,total_p95_pooled_ms,"
           "oracle_ceiling,oracle_recall_at_k,shortlist_overlap,refined_overlap\n";
    out << std::setprecision(10);
    for (size_t i=0; i<variants.size(); ++i) {
        const auto& v=variants[i]; const auto& s=stats[i];
        out << v.name << ',' << v.policy << ',' << d.n << ',' << d.nq << ',' << d.dim
            << ',' << k << ',' << c << ',' << repeats << ',' << s.encode/samples << ','
            << s.prep/samples << ',' << s.scan/samples << ',' << s.select/samples << ','
            << s.fine/samples << ',' << s.total/samples << ',' << p95(s.times) << ','
            << s.ceiling/positions << ',' << s.recall/positions << ','
            << s.coarse_overlap/(double(c)*d.nq) << ',' << s.refined_overlap/positions << '\n';
    }
    std::cerr << "Untimed FP32 exact oracle total ms=" << oracle_ms
              << "; oracle input payload bytes=" << (d.raw_base.size()+d.raw_queries.size())*sizeof(float)
              << "; normalized input; warm query preflight; C=" << c << '\n'
              << "End-to-end search includes query encoding, table construction, scan, selection and reranking.\n"
              << "Excludes model inference, input normalization, corpus encoding, oracle and post-timing verification.\n"
              << "FP32 reference vectors and scratch are benchmark-only, not encoded sidecar storage.\n";
    if (neon) std::cerr << "NEON E2E: all score buffers validated from poisoned preflight; QU8 checked against independent scalar scores.\n";
    if (!out) throw std::runtime_error("end-to-end output failed");
}
} // namespace
} // namespace hare_lab

int main(int argc, char** argv) {
    using namespace hare_lab;
    try {
        if (argc==2 && std::string(argv[1])=="--audit-neon") {
            run_qu8_audit();
            return 0;
        }
        if (argc==2 && std::string(argv[1])=="--self-test") {
            run_qu8_audit();
            std::mt19937 rng(20261227u);
            std::uniform_real_distribution<float> dist(-1,1);
            auto generate=[&](std::vector<float>& row) { for (float& x:row) x=dist(rng); };
            for (size_t dim : {size_t(8),size_t(32),size_t(1024)}) {
                Data d(35,3,dim,true);
                d.encode(generate,generate);
                run(d,5,12,2,std::cout,true);
                run(d,5,12,2,std::cout,true,true);
                run_end_to_end(d,5,12,2,std::cout,true);
                run(d,5,12,2,std::cout,true,false,true);
                run_end_to_end(d,5,12,2,std::cout,true,true);
                d.prepare_blocks();
                run(d,5,12,2,std::cout,true,false,false,true);
                run_end_to_end(d,5,12,2,std::cout,true,false,true);
#ifdef HARE_LAB_HAVE_OMP
                run(d,5,12,2,std::cout,true,false,false,true,true);
                run_end_to_end(d,5,12,2,std::cout,true,false,true,true);
#endif
#if HARE_LAB_HAS_NEON
                run(d,5,12,2,std::cout,true,false,false,true,false,true);
                run_end_to_end(d,5,12,2,std::cout,true,false,true,false,true);
#endif
            }
            std::cout << "HARE coarse lab self-test passed\n";
            return 0;
        }
        bool specialize=false, end_to_end=false, compact=false, blocks=false, omp=false, neon=false;
        if (argc>1 && std::string(argv[1])=="--specialize") {
            specialize=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--e2e") {
            end_to_end=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--compact") {
            compact=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--compact-e2e") {
            compact=true; end_to_end=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--blocks") {
            blocks=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--blocks-e2e") {
            blocks=true; end_to_end=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--omp") {
            omp=true; blocks=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--omp-e2e") {
            omp=true; blocks=true; end_to_end=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--neon") {
            neon=true; blocks=true; ++argv; --argc;
        } else if (argc>1 && std::string(argv[1])=="--neon-e2e") {
            neon=true; blocks=true; end_to_end=true; ++argv; --argc;
        }
#if !HARE_LAB_HAS_NEON
        if (neon) throw std::invalid_argument("NEON benchmark requires AArch64 Advanced SIMD");
#endif
#ifndef HARE_LAB_HAVE_OMP
        if (omp) throw std::invalid_argument("configure with -DSCHMATE_HARE_OMP_SIMD=ON");
#endif
        if (argc!=8 && argc!=9)
            throw std::invalid_argument("usage: hare_coarse_lab --audit-neon | [--specialize|--e2e|--compact|--compact-e2e|--blocks|--blocks-e2e|--omp|--omp-e2e|--neon|--neon-e2e] N Q k C repeats base.fvecs query.fvecs [new.csv]");
        const size_t n=positive(argv[1]), nq=positive(argv[2]), k=positive(argv[3]),
                     c=positive(argv[4]), repeats=positive(argv[5]);
        if (n>std::numeric_limits<uint32_t>::max() || k>c || c>n)
            throw std::invalid_argument("require k<=C<=N<=2^32-1");
        if (argc==9 && (std::filesystem::exists(argv[8]) || std::filesystem::is_symlink(argv[8])))
            throw std::invalid_argument("output CSV must be a new path");
        std::ifstream base(argv[6],std::ios::binary), queries(argv[7],std::ios::binary);
        if (!base || !queries) throw std::runtime_error("cannot open fvecs");
        const size_t dim=dimension(base);
        if (neon && dim>1024) throw std::invalid_argument("NEON benchmark requires D<=1024; larger D uses portable fallback");
        if (dimension(queries)!=dim) throw std::invalid_argument("query dimension differs");
        base.seekg(0); queries.seekg(0);
        std::cerr << "Compiler: " << __VERSION__
                  << "; precise=-O3 -fno-fast-math -ffp-contract=off"
                     "; fma=precise except -ffp-contract=fast"
                     "; relaxed=fma + -fno-signed-zeros -fno-trapping-math -fassociative-math"
                     "; fast=-O3 -ffast-math (scoring object only)"
                     "; no LTO on lab objects\n";
        std::cerr << "HARE R6 native split, N=" << n << " Q=" << nq << " D=" << dim
                  << " C=" << c << " k=" << k << " repeats=" << repeats
                  << "; seed=20261223; randomized case order seed=20261227\n";
        const auto start=Clock::now();
        Data d(n,nq,dim,end_to_end);
        d.encode([&](std::vector<float>& row){read_row(base,row);},
                 [&](std::vector<float>& row){read_row(queries,row);});
        std::cerr << "Encoding ms=" << ms(start) << "; coarse bytes=" << d.coarse.size()
                  << "; residual bytes=" << d.residual.size() << '\n';
        if (blocks) d.prepare_blocks();
        if (argc==9) {
            std::ofstream out(argv[8]);
            if (!out) throw std::runtime_error("cannot create CSV");
            if (end_to_end) run_end_to_end(d,k,c,repeats,out,false,compact,blocks,omp,neon);
            else run(d,k,c,repeats,out,false,specialize,compact,blocks,omp,neon);
            out.close();
            if (!out) throw std::runtime_error("CSV close failed");
            std::cerr << "CSV: " << argv[8] << '\n';
        } else if (end_to_end) run_end_to_end(d,k,c,repeats,std::cout,false,compact,blocks,omp,neon);
        else run(d,k,c,repeats,std::cout,false,specialize,compact,blocks,omp,neon);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "hare_coarse_lab: " << e.what() << '\n';
        return 1;
    }
}
#endif // !HARE_LAB_SCAN
