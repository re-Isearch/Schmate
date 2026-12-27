#pragma once
// Research-only multi-vector scan views. No change to the stored codec.
#include "hare_lut8_compact.h"

namespace hare_blocks {
struct View {
    const uint8_t* signs=nullptr;
    const float* norms=nullptr;
    const float* alphas=nullptr;
};

namespace {
#ifndef HARE_LAB_SCAN
struct Packed {
    std::vector<uint8_t> signs;
    std::vector<float> norms, alphas;
    View view() const { return {signs.data(),norms.data(),alphas.data()}; }
    size_t payload() const { return signs.size()+(norms.size()+alphas.size())*sizeof(float); }
};

// Full blocks are group-major: B consecutive vectors' sign bytes for each
// group. The final incomplete block is vector-major, without padding.
// Norms and alphas are separate contiguous float arrays, in original ID order.
// The original marker is not copied into this validated, temporary scan view.
template <size_t B>
Packed pack(const uint8_t* base, size_t n, size_t bytes) {
    static_assert(B==4 || B==8 || B==16 || B==32);
    if (!bytes || bytes>4096 || n>std::numeric_limits<size_t>::max()/(bytes+16))
        throw std::invalid_argument("invalid packed scan shape");
    const size_t stride=bytes+16;
    Packed p;
    p.signs.resize(n*bytes);
    p.norms.resize(n); p.alphas.resize(n);
    for (size_t i=0; i<n; ++i) {
        p.norms[i]=hare_compact::load_f32(base+i*stride+8+bytes);
        p.alphas[i]=hare_compact::load_f32(base+i*stride+12+bytes);
        if (!std::isfinite(p.norms[i]) || !std::isfinite(p.alphas[i]))
            throw std::invalid_argument("nonfinite packed factor");
    }
    size_t i=0;
    for (; n-i>=B; i+=B)
        for (size_t g=0; g<bytes; ++g)
            for (size_t j=0; j<B; ++j)
                p.signs[i*bytes+g*B+j]=base[(i+j)*stride+8+g];
    for (; i<n; ++i)
        std::memcpy(p.signs.data()+i*bytes,base+i*stride+8,bytes);
    return p;
}
#endif

// A lookup per group per vector. Independent integer accumulators across
// vectors. Packed and vector-major variants differ only in sign access and
// factor storage. No explicit ISA instructions or alignment assumptions.
template <class T, class Sum, size_t... I>
inline void add_lanes(Sum* sums, const T* row, const uint8_t* signs,
                      size_t stride, std::index_sequence<I...>) {
    ((sums[I]+=row[signs[I*stride]]),...);
}

inline float distance(float norm, float alpha, float qnorm, double step, int32_t dot) {
    return static_cast<float>(double(norm)+qnorm-2.0*(double(alpha)*(step*dot)));
}

template <class T, class Sum, size_t B, bool Transposed, size_t FixedBytes>
void scan_impl(const uint8_t* base, View packed, size_t n, size_t runtime_bytes,
               const T* table, double step, float qnorm, float* out) {
    static_assert(std::is_same_v<T,int8_t> || std::is_same_v<T,int16_t>);
    static_assert(std::is_same_v<Sum,int32_t> ||
                  (std::is_same_v<T,int8_t> && std::is_same_v<Sum,int16_t>));
    const size_t bytes=FixedBytes ? FixedBytes : runtime_bytes;
    const size_t stride=bytes+16;
    size_t i=0;
    for (; n-i>=B; i+=B) {
        Sum sums[B]={};
        if constexpr (Transposed) {
            const auto* signs=packed.signs+i*bytes;
            for (size_t g=0; g<bytes; ++g)
                add_lanes(sums,table+g*256,signs+g*B,1,std::make_index_sequence<B>{});
        } else {
            const auto* signs=base+i*stride+8;
            for (size_t g=0; g<bytes; ++g)
                add_lanes(sums,table+g*256,signs+g,stride,std::make_index_sequence<B>{});
        }
        for (size_t j=0; j<B; ++j) {
            const size_t id=i+j;
            if constexpr (Transposed)
                out[id]=distance(packed.norms[id],packed.alphas[id],qnorm,step,sums[j]);
            else {
                const auto* factors=base+id*stride+8+bytes;
                out[id]=distance(hare_compact::load_f32(factors),
                                 hare_compact::load_f32(factors+4),qnorm,step,sums[j]);
            }
        }
    }
    // Generic unpadded tail. The packed scan does not require the original
    // vector-major records, even for the final partial block.
    if constexpr (Transposed) {
        for (; i<n; ++i) {
            const auto* signs=packed.signs+i*bytes;
            int32_t dot=0;
            for (size_t g=0; g<bytes; ++g) dot+=table[g*256+signs[g]];
            out[i]=distance(packed.norms[i],packed.alphas[i],qnorm,step,dot);
        }
    } else if (i<n) {
        hare_compact::scan_impl<T,false,FixedBytes,4>(base+i*stride,n-i,bytes,
                                                     table,step,qnorm,out+i);
    }
}

template <class T, size_t B, bool Transposed, bool Narrow=false>
void scan(const uint8_t* base, View packed, size_t n, size_t bytes,
          const T* table, double step, float qnorm, float* out) {
    // Signed-byte builders guarantee [-127,127]. Even including -128,
    // 256 groups fit int16; use int32 for any larger dimension. No signed
    // overflow or saturating arithmetic, and no per-group width dispatch.
    if constexpr (Narrow) {
        static_assert(std::is_same_v<T,int8_t>);
        if (bytes==128)
            return scan_impl<T,int16_t,B,Transposed,128>(base,packed,n,bytes,table,step,qnorm,out);
        if (bytes<=256)
            return scan_impl<T,int16_t,B,Transposed,0>(base,packed,n,bytes,table,step,qnorm,out);
    }
    if (bytes==128)
        scan_impl<T,int32_t,B,Transposed,128>(base,packed,n,bytes,table,step,qnorm,out);
    else
        scan_impl<T,int32_t,B,Transposed,0>(base,packed,n,bytes,table,step,qnorm,out);
}
} // namespace
} // namespace hare_blocks
