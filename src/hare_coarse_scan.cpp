// Reusable internal score-policy implementation, extracted from the Phase I lab.
// Builders and validators must remain in precise translation units.
#ifndef HARE_LAB_SCAN
#error Compile the scanner with an explicit HARE_LAB_SCAN entry-point name
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include "hnswlib/hare/hare_scan.h"
#include "hnswlib/hare/hare_omp_simd.h"
#include "hnswlib/hare/hare_neon_lut4.h"

namespace hare_lab {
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
} // namespace hare_lab
