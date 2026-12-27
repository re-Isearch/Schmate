#pragma once
// Research-only compact query LUT8 tables, not a stored codec change.
// The builder is used by the precise driver; the scanner is instantiated
// independently in each compiler-policy object.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace hare_compact {
namespace {
static_assert(sizeof(float)==sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);

inline float load_f32(const uint8_t* p) {
    float x;
    std::memcpy(&x,p,sizeof(x));
    return x;
}

#ifndef HARE_LAB_SCAN
// Never compile table construction or its validation under relaxed policies.
inline void check_dim(size_t dim) {
    if (dim<8 || dim>32768 || dim%8)
        throw std::invalid_argument("compact LUT8 requires D in [8,32768], divisible by 8");
}

// First 128 sign patterns, bit 7 always zero. The other half is the
// additive inverse under byte complementation. Use the same FP64
// recurrence as the full FP32 table builder.
inline void half_row(const uint8_t* q, size_t g, double* row) {
    double values[8], negative=0.0;
    for (unsigned j=0; j<8; ++j) {
        values[j]=load_f32(q+8+(g*8+j)*sizeof(float));
        if (!std::isfinite(values[j])) throw std::invalid_argument("nonfinite LUT8 query");
        negative-=values[j];
    }
    row[0]=negative;
    for (unsigned m=1; m<128; ++m)
        row[m]=row[m & (m-1)]+2.0*values[std::countr_zero(m)];
}

inline std::vector<float> prepare_half(const uint8_t* q, size_t dim) {
    check_dim(dim);
    std::vector<float> table(dim/8*128);
    for (size_t g=0; g<dim/8; ++g) {
        double row[128];
        half_row(q,g,row);
        for (unsigned m=0; m<128; ++m)
            table[g*128+m]=static_cast<float>(row[m]);
    }
    return table;
}

template <class T>
struct SignedLut {
    static_assert(std::is_same_v<T,int8_t> || std::is_same_v<T,int16_t>);
    std::vector<T> entries;
    double step=0.0, dot_error_bound=0.0;

    double distance_error_bound(const uint8_t* code, size_t bytes) const {
        return 2.0*std::abs(double(load_f32(code+12+bytes)))*dot_error_bound;
    }
};

// A single symmetric query-wide scale makes signed contributions additive.
// Use [-127,127] or [-32767,32767], avoiding the unpaired signed minimum.
// Complementary entries are exact integer negatives of one another.
// The summed per-group maximum rounding error bounds error relative to
// the sign-only dot product, NOT the exact FP32 vector distance.
template <class T>
SignedLut<T> prepare_signed(const uint8_t* q, size_t dim) {
    check_dim(dim);
    SignedLut<T> result;
    constexpr int limit=std::numeric_limits<T>::max();
    double max_abs=0.0;
    for (size_t g=0; g<dim/8; ++g) {
        double abs_sum=0.0;
        for (unsigned j=0; j<8; ++j) {
            const double x=load_f32(q+8+(g*8+j)*sizeof(float));
            if (!std::isfinite(x)) throw std::invalid_argument("nonfinite LUT8 query");
            abs_sum+=std::abs(x);
        }
        max_abs=std::max(max_abs,abs_sum);
    }
    result.step=max_abs/limit;
    const double inv=result.step>0.0 ? 1.0/result.step : 0.0;
    result.entries.resize(dim/8*256);
    for (size_t g=0; g<dim/8; ++g) {
        double row[128], group_error=0.0;
        half_row(q,g,row);
        auto* dst=result.entries.data()+g*256;
        for (unsigned m=0; m<128; ++m) {
            const int v=static_cast<int>(std::clamp(std::round(row[m]*inv),
                                                   -double(limit),double(limit)));
            dst[m]=static_cast<T>(v);
            dst[m^255u]=static_cast<T>(-v);
            group_error=std::max(group_error,std::abs(row[m]-result.step*v));
        }
        result.dot_error_bound+=group_error;
    }
    return result;
}

#endif // !HARE_LAB_SCAN

template <bool Xor>
inline float folded_lookup(const float* row, unsigned b) {
    const unsigned flip=b>>7;
    const unsigned index=(b^(0u-flip))&127u;
    const float v=row[index];
    if constexpr (Xor)
        return std::bit_cast<float>(std::bit_cast<uint32_t>(v)^(flip<<31));
    else
        return flip ? -v : v;
}

template <class T>
using Sum=std::conditional_t<std::is_same_v<T,float>,float,int32_t>;

template <class T, bool Xor>
inline Sum<T> lookup(const T* table, unsigned b) {
    if constexpr (std::is_same_v<T,float>)
        return folded_lookup<Xor>(table,b);
    else
        return table[b];
}

template <class T>
constexpr size_t row_width=std::is_same_v<T,float> ? 128 : 256;

template <class T, bool Xor, size_t... I>
inline void add_lanes(Sum<T>* sums, const T* table, const uint8_t* signs,
                      std::index_sequence<I...>) {
    ((sums[I]+=lookup<T,Xor>(table+I*row_width<T>,signs[I])),...);
}

template <class T, bool Xor, size_t FixedBytes, size_t U>
void scan_impl(const uint8_t* base, size_t n, size_t runtime_bytes,
               const T* table, double step, float query_norm, float* out) {
    static_assert(U==4 || U==8);
    // At most 4096 groups. Even signed 16-bit contributions cannot
    // overflow int32 (4096*32767 < 2^31).
    const size_t bytes=FixedBytes ? FixedBytes : runtime_bytes;
    const size_t stride=bytes+16;
    for (size_t i=0; i<n; ++i) {
        const auto* signs=base+i*stride+8;
        Sum<T> sums[U]={};
        size_t g=0;
        for (; bytes-g>=U; g+=U)
            add_lanes<T,Xor>(sums,table+g*row_width<T>,signs+g,
                             std::make_index_sequence<U>{});
        Sum<T> dot=0;
        for (size_t j=0; j<U; ++j) dot+=sums[j];
        for (; g<bytes; ++g)
            dot+=lookup<T,Xor>(table+g*row_width<T>,signs[g]);
        const float norm=load_f32(signs+bytes);
        const float alpha=load_f32(signs+bytes+4);
        if constexpr (std::is_same_v<T,float>)
            out[i]=norm+query_norm-2.0f*(alpha*dot);
        else
            out[i]=static_cast<float>(double(norm)+query_norm-2.0*(double(alpha)*(step*dot)));
    }
}

template <class T, bool Xor, size_t U>
void scan(const uint8_t* base, size_t n, size_t bytes, const T* table,
           double step, float query_norm, float* out) {
    // One dispatch per scan. All callers supply validated records and table.
    if (bytes==128) scan_impl<T,Xor,128,U>(base,n,bytes,table,step,query_norm,out);
    else scan_impl<T,Xor,0,U>(base,n,bytes,table,step,query_norm,out);
}
} // namespace
} // namespace hare_compact
