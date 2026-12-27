#pragma once
// Research-only: identical packed T16 loops with/without an OpenMP SIMD hint.
// This header is compiled with HARE_LAB_OMP only in the isolated SIMD object.
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hare_omp {
namespace {
template <bool Nibbles, class Sum, size_t FixedBytes>
void scan_impl(const uint8_t* signs, const float* norms, const float* alphas,
               size_t n, size_t runtime_bytes,
               const std::conditional_t<Nibbles,uint8_t,int8_t>* table,
               double offset, double step, float qnorm, float* out) {
    const size_t bytes=FixedBytes ? FixedBytes : runtime_bytes;
    size_t i=0;
    for (; n-i>=16; i+=16) {
        Sum sums[16]={};
        const auto* block=signs+i*bytes;
        for (size_t g=0; g<bytes; ++g) {
            const auto* codes=block+g*16;
            const auto* row=table+g*(Nibbles ? 32 : 256);
#ifdef HARE_LAB_OMP
#pragma omp simd
#endif
            for (size_t j=0; j<16; ++j) {
                const unsigned b=codes[j];
                if constexpr (Nibbles)
                    sums[j]+=row[b&15u]+row[16+(b>>4)];
                else
                    sums[j]+=row[b];
            }
        }
        for (size_t j=0; j<16; ++j) {
            const double dot=offset+step*sums[j];
            out[i+j]=static_cast<float>(double(norms[i+j])+qnorm-2.0*(double(alphas[i+j])*dot));
        }
    }
    // Last incomplete packed block uses original ID order, no padding.
    for (; i<n; ++i) {
        int32_t sum=0;
        const auto* codes=signs+i*bytes;
        for (size_t g=0; g<bytes; ++g) {
            const unsigned b=codes[g];
            if constexpr (Nibbles)
                sum+=table[g*32+(b&15u)]+table[g*32+16+(b>>4)];
            else
                sum+=table[g*256+b];
        }
        const double dot=offset+step*sum;
        out[i]=static_cast<float>(double(norms[i])+qnorm-2.0*(double(alphas[i])*dot));
    }
}

template <bool Nibbles, bool Narrow>
void scan(const uint8_t* signs, const float* norms, const float* alphas,
          size_t n, size_t bytes,
          const std::conditional_t<Nibbles,uint8_t,int8_t>* table,
          double offset, double step, float qnorm, float* out) {
    // A full QU8 nibble pair contributes <=510, so 128 pairs fit uint16.
    // Signed-byte sums fit int16 through 256 groups, including -128.
    // Larger dimensions use int32; supported D<=32768.
    if constexpr (Narrow) {
        using Small=std::conditional_t<Nibbles,uint16_t,int16_t>;
        if (bytes==128)
            return scan_impl<Nibbles,Small,128>(signs,norms,alphas,n,bytes,table,offset,step,qnorm,out);
        if (bytes<=(Nibbles ? 128u : 256u))
            return scan_impl<Nibbles,Small,0>(signs,norms,alphas,n,bytes,table,offset,step,qnorm,out);
    }
    if (bytes==128)
        scan_impl<Nibbles,int32_t,128>(signs,norms,alphas,n,bytes,table,offset,step,qnorm,out);
    else
        scan_impl<Nibbles,int32_t,0>(signs,norms,alphas,n,bytes,table,offset,step,qnorm,out);
}
} // namespace
} // namespace hare_omp
