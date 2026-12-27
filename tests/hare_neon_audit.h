#pragma once
// Untimed research validation. Never include in a relaxed scoring object.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace hare_audit {
inline void poison(std::vector<float>& scores) {
    std::fill(scores.begin(),scores.end(),std::numeric_limits<float>::quiet_NaN());
}
struct Counts {
    size_t scans=0, scores=0, sign_bytes=0, factors=0, guards=0;
};

// Pack is the real T16 builder; scan calls the real precise/relaxed dispatch.
// Expected scores come from original row-major bytes and an independent
// uint64 scalar sum, never from a packed view or another scoring kernel.
template <class Pack, class Scan>
Counts verify_qu8(Pack pack, Scan scan) {
    Counts counts;
    std::mt19937 rng(20261227u);
    std::vector<size_t> sizes;
    for (size_t n=0; n<=33; ++n) sizes.push_back(n);
    for (size_t n : {size_t(63),size_t(64),size_t(65),size_t(257)}) sizes.push_back(n);
    for (size_t bytes : {size_t(1),size_t(4),size_t(127),size_t(128),size_t(129),
                         size_t(255),size_t(256),size_t(257),size_t(4096)}) {
        const size_t stride=bytes+16;
        for (size_t n : sizes) {
            for (unsigned profile=0; profile<4; ++profile) {
                std::vector<uint8_t> original(n*stride,0xA5), table(bytes*32);
                for (size_t j=0; j<table.size(); ++j)
                    table[j]=profile==0 ? uint8_t(0) : profile==1 ? uint8_t(255) :
                        profile==2 ? static_cast<uint8_t>(rng()) : static_cast<uint8_t>(j*29+17);
                std::vector<float> norms(n), alphas(n), expected(n);
                // Binary-exact synthetic factors and scale: all intermediate
                // arithmetic fits exactly in double, so require exact scores.
                constexpr double offset=-2.0, step=1.0/256.0;
                constexpr float qnorm=1.0f;
                for (size_t i=0; i<n; ++i) {
                    auto* code=original.data()+i*stride+8;
                    uint64_t sum=0;
                    for (size_t g=0; g<bytes; ++g) {
                        const unsigned b=profile==2 ? rng()&255u : (i+g*13)&255u;
                        code[g]=static_cast<uint8_t>(b);
                        sum+=table[32*g+b%16]+table[32*g+16+b/16];
                    }
                    if (profile==1 && sum!=uint64_t(bytes)*510)
                        throw std::logic_error("audit maximum-sum reference is wrong");
                    norms[i]=1.0f+float(i%32)/64.0f;
                    alphas[i]=float(128+i)/8192.0f;
                    std::memcpy(code+bytes,&norms[i],sizeof(float));
                    std::memcpy(code+bytes+4,&alphas[i],sizeof(float));
                    expected[i]=static_cast<float>(double(norms[i])+qnorm-
                                     2.0*double(alphas[i])*(offset+step*double(sum)));
                }
                const auto packed=pack(original.data(),n,bytes);
                if (packed.signs.size()!=n*bytes || packed.norms.size()!=n || packed.alphas.size()!=n)
                    throw std::runtime_error("audit packed shape mismatch");
                const size_t full=n/16*16;
                for (size_t i=0; i<n; ++i) {
                    if (packed.norms[i]!=norms[i] || packed.alphas[i]!=alphas[i])
                        throw std::runtime_error("audit packed factor mismatch");
                    counts.factors+=2;
                    for (size_t g=0; g<bytes; ++g) {
                        const size_t index=i<full ? (i/16)*16*bytes+g*16+i%16 : i*bytes+g;
                        if (packed.signs[index]!=original[i*stride+8+g])
                            throw std::runtime_error("audit packed sign mismatch");
                        ++counts.sign_bytes;
                    }
                }
                for (bool relaxed : {false,true}) {
                    std::vector<float> out(n+2);
                    poison(out);
                    out.front()=-12345.0f; out.back()=23456.0f;
                    scan(relaxed,packed.view(),n,bytes,table.data(),offset,step,qnorm,out.data()+1);
                    ++counts.scans;
                    if (out.front()!=-12345.0f || out.back()!=23456.0f)
                        throw std::runtime_error("audit output guard changed");
                    counts.guards+=2;
                    for (size_t i=0; i<n; ++i) {
                        if (!std::isfinite(out[i+1]) || out[i+1]!=expected[i])
                            throw std::runtime_error("audit QU8 score mismatch or unwritten output");
                        ++counts.scores;
                    }
                }
            }
        }
    }
    return counts;
}
} // namespace hare_audit
