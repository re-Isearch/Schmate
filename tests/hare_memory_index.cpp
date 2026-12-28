// Model-independent end-to-end audit against the original row-major codec.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE memory index audit requires precise arithmetic
#endif
#include "hnswlib/hare/hare_memory_index.h"
#include "hnswlib/hnswlib.h"
#include "hnswlib/space_rabitq_dense.h"
#include <algorithm>
#include <array>
#include <memory>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace {
using namespace hnswlib::hare;
using Entry=std::pair<float,size_t>;
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input was accepted");
}

std::vector<Entry> reference(IndexSpec s,std::span<const float> rows,
                             std::span<const float> q,size_t k,size_t c) {
    hnswlib::SpaceRaBitQDense codec(s.dimension,false,s.residual_bits,true,s.transform_seed);
    const size_t n=rows.size()/s.dimension, stride=codec.get_data_size();
    std::vector<uint8_t> raw(n*stride), encoded(codec.get_query_data_size());
    codec.quantize_query(q.data(),encoded.data());
    const hare_probe::CoarseLut4U8 lut(encoded.data(),s.dimension);
    std::vector<Entry> expected;
    for (size_t i=0;i<n;++i) {
        codec.quantize(rows.data()+i*s.dimension,raw.data()+i*stride);
        expected.emplace_back(lut.distance(raw.data()+i*stride),i);
    }
    // Independent full sorts and contiguous full-record refinement.
    std::sort(expected.begin(),expected.end());
    expected.resize(std::min(c,n));
    for (auto& e : expected)
        e.first=codec.get_dist_func()(encoded.data(),raw.data()+e.second*stride,
                                      codec.get_dist_func_param());
    std::sort(expected.begin(),expected.end());
    expected.resize(std::min(k,expected.size()));
    return expected;
}

void compare(const std::vector<SearchHit>& actual,const std::vector<Entry>& expected) {
    require(actual.size()==expected.size(),"wrong hit count");
    for (size_t i=0;i<actual.size();++i)
        require(actual[i].row==expected[i].second &&
                std::isfinite(actual[i].distance) && actual[i].distance==expected[i].first,
                "refined score or order differs from row-major oracle");
}

// Independent relaxed selection oracle for a FIXED segmentation. Reuse
// the existing typed coarse scorer but build prefixes from full records;
// sort all coarse results globally and refine via the full-record codec.
// Precise cases below instead use the scalar row-major oracle above.
std::vector<Entry> relaxed_reference(IndexSpec s,std::span<const float> rows,
                                     std::span<const float> q,size_t k,size_t c,
                                     std::span<const size_t> counts) {
    hnswlib::SpaceRaBitQDense codec(s.dimension,false,s.residual_bits,true,s.transform_seed);
    const size_t n=rows.size()/s.dimension, stride=codec.get_data_size();
    const size_t coarse_stride=codec.coarse_data_size();
    std::vector<uint8_t> raw(n*stride), encoded(codec.get_query_data_size());
    codec.quantize_query(q.data(),encoded.data());
    const PreparedQuery prepared(s.dimension,encoded);
    for (size_t i=0;i<n;++i)
        codec.quantize(rows.data()+i*s.dimension,raw.data()+i*stride);
    std::vector<Entry> expected;
    size_t begin=0;
    for (size_t count : counts) {
        std::vector<uint8_t> prefixes(count*coarse_stride);
        for (size_t i=0;i<count;++i)
            std::copy_n(raw.data()+(begin+i)*stride,coarse_stride,
                        prefixes.data()+i*coarse_stride);
        const CoarseBatch batch(s.dimension,prefixes);
        std::vector<float> scores(count);
        prepared.score(batch,scores,ScorePolicy::Relaxed);
        for (size_t i=0;i<count;++i) expected.emplace_back(scores[i],begin+i);
        begin+=count;
    }
    require(begin==n,"relaxed oracle partition shape");
    std::sort(expected.begin(),expected.end());
    expected.resize(std::min(c,n));
    for (auto& e : expected)
        e.first=codec.get_dist_func()(encoded.data(),raw.data()+e.second*stride,
                                      codec.get_dist_func_param());
    std::sort(expected.begin(),expected.end());
    expected.resize(std::min(k,expected.size()));
    return expected;
}

void compare_segments(const std::vector<SegmentSearchHit>& actual,
                      std::span<const MemoryIndex* const> segments,
                      const std::vector<Entry>& expected) {
    std::vector<size_t> starts;
    size_t offset=0;
    for (const auto* s : segments) {
        starts.push_back(offset);
        offset+=s->size();
    }
    std::vector<SearchHit> flattened;
    for (const auto& hit : actual) {
        require(hit.segment<segments.size() && hit.row<segments[hit.segment]->size(),
                "invalid segment locator");
        flattened.push_back({starts[hit.segment]+hit.row,hit.distance});
    }
    compare(flattened,expected);
}

size_t segmented_audit() {
    size_t searches=0;
    std::mt19937 rng(20261228u);
    for (size_t dim : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            for (size_t n : {size_t(0),size_t(1),size_t(15),size_t(16),size_t(17),
                             size_t(33),size_t(65)}) {
                const IndexSpec spec{dim,bits,uint32_t(20261223u+bits)};
                std::vector<float> rows(n*dim), q(dim), zero(dim,0.0f);
                for (auto& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
                for (auto& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
                // Duplicates across a segment boundary, including the first
                // row of the next segment in each partition when it exists.
                if (n>1) std::copy_n(rows.begin(),dim,rows.begin()+dim);
                if (n>16) std::copy_n(rows.begin(),dim,rows.begin()+16*dim);
                for (const auto& pattern : {std::array<size_t,3>{1,16,17},
                                            std::array<size_t,3>{16,15,1}}) {
                    std::vector<size_t> counts{0};
                    size_t remaining=n;
                    for (size_t limit : pattern) {
                        counts.push_back(std::min(limit,remaining));
                        remaining-=counts.back();
                    }
                    counts.push_back(0);
                    counts.push_back(remaining);
                    counts.push_back(0);
                    std::vector<std::unique_ptr<MemoryIndex>> owned;
                    std::vector<const MemoryIndex*> segments;
                    size_t begin=0;
                    for (size_t count : counts) {
                        owned.push_back(std::make_unique<MemoryIndex>(
                            spec,std::span<const float>(rows).subspan(begin*dim,count*dim)));
                        segments.push_back(owned.back().get());
                        begin+=count;
                    }
                    const auto check=[&](std::span<const float> query,SearchOptions opt,
                                         bool relaxed_oracle=false) {
                        const auto expected=relaxed_oracle
                            ? relaxed_reference(spec,rows,query,opt.k,opt.candidates,counts)
                            : reference(spec,rows,query,opt.k,opt.candidates);
                        compare_segments(MemoryIndex::search_segments(segments,query,opt),
                                         segments,expected);
                        ++searches;
                    };
                    check(q,{1,1});
                    check(q,{5,13});
                    check(q,{3,n+3});
                    check(q,{5,13,ScorePolicy::Relaxed},true);
                    check(q,{3,n+3,ScorePolicy::Relaxed});
                    check(zero,{5,13,ScorePolicy::Relaxed});
                }
            }
        }
    }
    return searches;
}

void segmented_invalid_and_concurrent() {
    const IndexSpec spec{32,6,42};
    std::vector<float> rows(33*spec.dimension,0.25f), q(spec.dimension,0.5f);
    const auto source=std::span<const float>(rows);
    const MemoryIndex a(spec,source.first(15*spec.dimension));
    const MemoryIndex b(spec,source.subspan(15*spec.dimension));
    const MemoryIndex empty(spec,{});
    const MemoryIndex wrong_dim({16,6,42},{});
    const MemoryIndex wrong_bits({32,5,42},{});
    const MemoryIndex wrong_seed({32,6,43},{});
    const MemoryIndex* segments[]{&empty,&a,&empty,&b};
    const auto search=[&](std::span<const MemoryIndex* const> list) {
        return MemoryIndex::search_segments(list,q,{1,1});
    };
    reject([&]{ search({}); });
    const MemoryIndex* null_first[]{nullptr,&a};
    reject([&]{ search(null_first); });
    for (const auto* other : {static_cast<const MemoryIndex*>(nullptr),
                              &wrong_dim,&wrong_bits,&wrong_seed}) {
        const MemoryIndex* bad[]{&a,other};
        reject([&]{ search(bad); });
    }
    const MemoryIndex* all_empty[]{&empty,&empty};
    reject([&]{ MemoryIndex::search_segments(all_empty,q,{1,1,static_cast<ScorePolicy>(99)}); });
    reject([&]{ MemoryIndex::search_segments(segments,q,{2,1}); });
    reject([&]{ MemoryIndex::search_segments(segments,std::span<const float>(q).first(31),{1,1}); });
    reject([&]{ auto bad=q; bad[0]=std::numeric_limits<float>::infinity();
                MemoryIndex::search_segments(segments,bad,{1,1}); });
    const auto expected=reference(spec,rows,q,10,20);
    const std::vector<float> q2(spec.dimension,-0.5f);
    const auto expected2=reference(spec,rows,q2,7,33);
    auto first=std::async(std::launch::async,[&]{
        return MemoryIndex::search_segments(segments,q,{10,20}); });
    auto second=std::async(std::launch::async,[&]{
        return MemoryIndex::search_segments(segments,q2,{7,33}); });
    compare_segments(first.get(),segments,expected);
    compare_segments(second.get(),segments,expected2);
}

size_t audit() {
    size_t searches=0;
    std::mt19937 rng(20261227u);
    for (size_t dim : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            for (size_t n : {size_t(0),size_t(1),size_t(15),size_t(16),size_t(17),
                             size_t(33),size_t(65)}) {
                const IndexSpec spec{dim,bits,uint32_t(20261223u+bits)};
                std::vector<float> rows(n*dim);
                for (float& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
                if (n>1) std::copy_n(rows.begin(),dim,rows.begin()+dim); // equal rows
                auto source=rows;
                const MemoryIndex index(spec,source);
                std::fill(source.begin(),source.end(),0);
                require(index.size()==n && index.spec().dimension==dim &&
                        index.spec().residual_bits==bits &&
                        index.spec().transform_seed==spec.transform_seed,"index metadata");
                require(index.payload_bytes()==n*(dim/8+8+8+dim*bits/8),"encoded payload");
                std::vector<float> q(dim);
                for (float& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
                const auto check=[&](size_t k,size_t c,ScorePolicy policy) {
                    compare(index.search(q,{k,c,policy}),reference(spec,rows,q,k,c));
                    ++searches;
                };
                check(1,1,ScorePolicy::Precise);
                check(5,13,ScorePolicy::Precise);
                check(3,n+3,ScorePolicy::Precise);
                // With C>=N, relaxed coarse order cannot affect the final set.
                check(3,n+3,ScorePolicy::Relaxed);
                std::fill(q.begin(),q.end(),0);
                // Zero query yields exact coarse ties; exercise relaxed partial
                // candidate selection and deterministic ID tie breaking.
                check(5,13,ScorePolicy::Relaxed);
            }
        }
    }
    return searches;
}

void invalid_and_concurrent() {
    const IndexSpec spec{32,6,42};
    std::vector<float> rows(33*spec.dimension,0.25f), q(spec.dimension,0.5f);
    const MemoryIndex index(spec,rows);
    reject([&]{ MemoryIndex x({0,6,42},rows); });
    reject([&]{ MemoryIndex x({24,6,42},rows); });
    reject([&]{ MemoryIndex x({65536,6,42},rows); });
    reject([&]{ MemoryIndex x({32,1,42},rows); });
    reject([&]{ MemoryIndex x({32,7,42},rows); });
    reject([&]{ MemoryIndex x(spec,std::span<const float>(rows).first(rows.size()-1)); });
    reject([&]{ auto bad=rows; bad.back()=std::numeric_limits<float>::quiet_NaN();
                MemoryIndex x(spec,bad); });
    reject([&]{ index.search(q,{0,1}); });
    reject([&]{ index.search(q,{2,1}); });
    reject([&]{ index.search(std::span<const float>(q).first(q.size()-1),{1,1}); });
    reject([&]{ index.search(q,{1,1,static_cast<ScorePolicy>(99)}); });
    reject([&]{ auto bad=q; bad[0]=std::numeric_limits<float>::infinity();
                index.search(bad,{1,1}); });
    reject([&]{ auto bad=q; bad[0]=std::numeric_limits<float>::max();
                index.search(bad,{1,1}); });
    const auto a=reference(spec,rows,q,10,20);
    std::vector<float> q2(spec.dimension,-0.5f);
    const auto b=reference(spec,rows,q2,7,33);
    auto first=std::async(std::launch::async,[&]{ return index.search(q,{10,20}); });
    auto second=std::async(std::launch::async,[&]{ return index.search(q2,{7,33}); });
    compare(first.get(),a);
    compare(second.get(),b);
}
} // namespace

int main() {
    try {
        const auto n=audit();
        invalid_and_concurrent();
        std::cout << "HARE memory index: " << n
                  << " row-major reference searches; payload, ownership, ties, invalid inputs and concurrent queries passed\n";
        const auto segmented=segmented_audit();
        segmented_invalid_and_concurrent();
        std::cout << "HARE segmented index: " << segmented
                  << " global reference searches; empty segments, codec compatibility, ties, locators and concurrent queries passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE memory index test: " << e.what() << '\n';
        return 1;
    }
}
