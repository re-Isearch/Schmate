// Independent consumer of the typed scoring adapter; no model/IB linkage.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE scoring audit must retain precise arithmetic
#endif
#include "hnswlib/hare/hare_scoring.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace {
using hnswlib::hare::CoarseBatch;
using hnswlib::hare::PreparedQuery;
using hnswlib::hare::ScorePolicy;

template<class T> void put(uint8_t* p,T v) { std::memcpy(p,&v,sizeof(v)); }
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input was accepted");
}

std::vector<uint8_t> query(size_t dim, unsigned profile) {
    std::vector<uint8_t> q(8+dim*sizeof(float));
    put(q.data(),uint32_t(0x31514251u));
    double norm=0.0;
    for (size_t d=0; d<dim; ++d) {
        const float x=profile==0 ? 0.0f : profile==1 ?
            float(int(d%19)-9)/32.0f : (d%13==0 ? 0.9375f : -0.003f);
        put(q.data()+8+d*sizeof(float),x);
        norm+=double(x)*x;
    }
    put(q.data()+4,float(norm));
    return q;
}

std::vector<uint8_t> records(size_t dim,size_t n) {
    const size_t bytes=dim/8,stride=bytes+16;
    std::vector<uint8_t> r(n*stride);
    std::mt19937 rng(20261227u);
    for (size_t i=0;i<n;++i) {
        auto* row=r.data()+i*stride;
        put(row,uint32_t(0x32484452u));
        put(row+4,uint32_t(0x31514244u));
        for (size_t g=0;g<bytes;++g) row[8+g]=static_cast<uint8_t>(rng());
        put(row+8+bytes,1.0f+float(i%19)/32.0f);
        put(row+12+bytes,float(i%17)/128.0f);
    }
    return r;
}

size_t audit() {
    size_t comparisons=0;
    for (size_t dim : {size_t(8),size_t(32),size_t(1024),size_t(2048),size_t(32768)}) {
        for (unsigned p=0;p<3;++p) {
            auto q=query(dim,p);
            const hare_probe::CoarseLut4U8 reference(q.data(),dim);
            const PreparedQuery prepared(dim,q);
            require(prepared.table_bytes()==4*dim,"query table shape");
            std::fill(q.begin(),q.end(),0); // prepared query must own its data
            for (size_t n : {size_t(0),size_t(1),size_t(15),size_t(16),size_t(17),
                             size_t(31),size_t(32),size_t(33),size_t(65)}) {
                auto r=records(dim,n);
                const CoarseBatch batch(dim,r);
                require(batch.size()==n && batch.dimension()==dim &&
                        batch.payload_bytes()==n*(dim/8+8),"batch shape");
                std::vector<float> expected(n);
                for (size_t i=0;i<n;++i)
                    expected[i]=reference.distance(r.data()+i*(dim/8+16));
                std::vector<uint8_t> prefix(dim/8+16);
                for (size_t i=0;i<n;++i) {
                    batch.copy_prefix(i,prefix);
                    require(std::memcmp(prefix.data(),r.data()+i*prefix.size(),prefix.size())==0,
                            "coarse prefix reconstruction mismatch");
                }
                std::fill(r.begin(),r.end(),0); // no dependency on original records
                for (ScorePolicy policy : {ScorePolicy::Precise,ScorePolicy::Relaxed}) {
                    std::vector<float> out(n+2,std::numeric_limits<float>::quiet_NaN());
                    out.front()=-12345.0f; out.back()=23456.0f;
                    prepared.score(batch,std::span<float>(out).subspan(1,n),policy);
                    require(out.front()==-12345.0f && out.back()==23456.0f,"output guard");
                    for (size_t i=0;i<n;++i) {
                        const double err=std::abs(double(out[i+1])-expected[i]);
                        const double tolerance=policy==ScorePolicy::Precise ? 0.0 :
                            1e-6*(1.0+std::abs(double(expected[i])));
                        require(std::isfinite(out[i+1]) && err<=tolerance,"score/reference mismatch");
                        ++comparisons;
                    }
                }
            }
        }
    }
    return comparisons;
}

void invalid_inputs() {
    constexpr size_t d=32,bytes=d/8;
    const auto q=query(d,1);
    const auto r=records(d,17);
    const PreparedQuery prepared(d,q);
    const CoarseBatch batch(d,r);
    const float nan=std::numeric_limits<float>::quiet_NaN();
    const float inf=std::numeric_limits<float>::infinity();
    reject([&]{ PreparedQuery x(0,q); });
    reject([&]{ PreparedQuery x(24,q); });
    reject([&]{ PreparedQuery x(65536,q); });
    reject([&]{ PreparedQuery x(d,std::span<const uint8_t>(q).first(q.size()-1)); });
    reject([&]{ auto bad=q; bad.push_back(0); PreparedQuery x(d,bad); });
    reject([&]{ auto bad=q; bad[0]^=1; PreparedQuery x(d,bad); });
    reject([&]{ auto bad=q; put(bad.data()+4,nan); PreparedQuery x(d,bad); });
    reject([&]{ auto bad=q; put(bad.data()+4,-1.0f); PreparedQuery x(d,bad); });
    reject([&]{ auto bad=q; put(bad.data()+8,inf); PreparedQuery x(d,bad); });
    reject([&]{ CoarseBatch x(4,r); });
    reject([&]{ CoarseBatch x(d,std::span<const uint8_t>(r).first(r.size()-1)); });
    reject([&]{ auto bad=r; bad[0]^=1; CoarseBatch x(d,bad); });
    reject([&]{ auto bad=r; bad[4]^=1; CoarseBatch x(d,bad); });
    reject([&]{ auto bad=r; put(bad.data()+8+bytes,inf); CoarseBatch x(d,bad); });
    reject([&]{ auto bad=r; put(bad.data()+12+bytes,nan); CoarseBatch x(d,bad); });
    reject([&]{ auto bad=r; put(bad.data()+12+bytes,-1.0f); CoarseBatch x(d,bad); });
    reject([&]{ auto bad=r; bad[16*(bytes+16)]^=1; CoarseBatch x(d,bad); });
    std::vector<uint8_t> prefix(bytes+16);
    reject([&]{ batch.copy_prefix(0,std::span<uint8_t>(prefix).first(prefix.size()-1)); });
    bool out_of_range=false;
    try { batch.copy_prefix(batch.size(),prefix); }
    catch (const std::out_of_range&) { out_of_range=true; }
    require(out_of_range,"out-of-range prefix row accepted");
    std::vector<float> out(batch.size());
    reject([&]{ prepared.score(batch,std::span<float>(out).first(out.size()-1)); });
    reject([&]{ prepared.score(batch,out,static_cast<ScorePolicy>(99)); });
    reject([&]{ CoarseBatch wrong(8,records(8,17)); prepared.score(wrong,out); });
    // Finite operands can still yield a nonfinite FP32 reconstruction.
    auto huge=query(d,0);
    put(huge.data()+4,std::numeric_limits<float>::max());
    auto large=records(d,1);
    put(large.data()+8+bytes,std::numeric_limits<float>::max());
    PreparedQuery big(d,huge);
    CoarseBatch b(d,large);
    float score=0.0f;
    bool overflow=false;
    try { big.score(b,std::span<float>(&score,1)); }
    catch (const std::overflow_error&) { overflow=true; }
    require(overflow,"nonfinite reconstructed score accepted");
}
} // namespace

int main() {
    try {
        const size_t n=audit();
        invalid_inputs();
        std::cout << "HARE scoring: " << n
                  << " scalar reference comparisons; shape, ownership and invalid-input checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE scoring test: " << e.what() << '\n';
        return 1;
    }
}
