#pragma once
// Research-only AArch64 register lookup. Same QU8 table and T16 layout.
#include "hare_omp_simd.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define HARE_LAB_HAS_NEON 1
#else
#define HARE_LAB_HAS_NEON 0
#endif

namespace hare_neon {
namespace {
#if HARE_LAB_HAS_NEON
template <size_t FixedBytes>
void scan_impl(const uint8_t* signs, const float* norms, const float* alphas,
               size_t n, size_t runtime_bytes, const uint8_t* table,
               double offset, double step, float qnorm, float* out) {
    const size_t bytes=FixedBytes ? FixedBytes : runtime_bytes;
    const uint8x16_t mask=vdupq_n_u8(15);
    size_t i=0;
    // Each lane represents one vector. Every nibble contributes 0..255.
    // At most 128 sign bytes: 2*128*255=65280, so no uint16 overflow.
    for (; n-i>=16; i+=16) {
        uint16x8_t a=vdupq_n_u16(0), b=vdupq_n_u16(0);
        const auto* block=signs+i*bytes;
        for (size_t g=0; g<bytes; ++g) {
            const uint8x16_t codes=vld1q_u8(block+16*g);
            const uint8x16_t lo=vqtbl1q_u8(vld1q_u8(table+32*g),vandq_u8(codes,mask));
            const uint8x16_t hi=vqtbl1q_u8(vld1q_u8(table+32*g+16),vshrq_n_u8(codes,4));
            a=vaddw_u8(a,vget_low_u8(lo));
            b=vaddw_high_u8(b,lo);
            a=vaddw_u8(a,vget_low_u8(hi));
            b=vaddw_high_u8(b,hi);
        }
        uint16_t sums[16];
        vst1q_u16(sums,a); vst1q_u16(sums+8,b);
        for (size_t j=0; j<16; ++j) {
            const double dot=offset+step*sums[j];
            out[i+j]=static_cast<float>(double(norms[i+j])+qnorm-2.0*(double(alphas[i+j])*dot));
        }
    }
    // Unpadded partial block has vector-major signs. No overread.
    if (i<n)
        hare_omp::scan<true,true>(signs+i*bytes,norms+i,alphas+i,n-i,bytes,
                                  table,offset,step,qnorm,out+i);
}
#endif

void scan(const uint8_t* signs, const float* norms, const float* alphas,
          size_t n, size_t bytes, const uint8_t* table,
          double offset, double step, float qnorm, float* out) {
#if HARE_LAB_HAS_NEON
    if (bytes==128)
        return scan_impl<128>(signs,norms,alphas,n,bytes,table,offset,step,qnorm,out);
    if (bytes<=128)
        return scan_impl<0>(signs,norms,alphas,n,bytes,table,offset,step,qnorm,out);
#endif
    // Non-NEON and larger dimensions use the portable exact integer loop.
    hare_omp::scan<true,true>(signs,norms,alphas,n,bytes,table,offset,step,qnorm,out);
}
} // namespace
} // namespace hare_neon
