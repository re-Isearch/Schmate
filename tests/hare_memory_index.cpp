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
                             std::span<const float> q,size_t k,size_t c,
                             std::span<const uint8_t> eligible={}) {
    hnswlib::SpaceRaBitQDense codec(s.dimension,false,s.residual_bits,true,s.transform_seed);
    const size_t n=rows.size()/s.dimension, stride=codec.get_data_size();
    std::vector<uint8_t> raw(n*stride), encoded(codec.get_query_data_size());
    codec.quantize_query(q.data(),encoded.data());
    const hare_probe::CoarseLut4U8 lut(encoded.data(),s.dimension);
    std::vector<Entry> expected;
    for (size_t i=0;i<n;++i) {
        if (!eligible.empty() && !eligible[i]) continue;
        codec.quantize(rows.data()+i*s.dimension,raw.data()+i*stride);
        expected.emplace_back(lut.distance(raw.data()+i*stride),i);
    }
    // Independent full sorts and contiguous full-record refinement.
    std::sort(expected.begin(),expected.end());
    expected.resize(std::min(c,expected.size()));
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
                                     std::span<const size_t> counts,
                                     std::span<const uint8_t> eligible={}) {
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
        for (size_t i=0;i<count;++i)
            if (eligible.empty() || eligible[begin+i])
                expected.emplace_back(scores[i],begin+i);
        begin+=count;
    }
    require(begin==n,"relaxed oracle partition shape");
    std::sort(expected.begin(),expected.end());
    expected.resize(std::min(c,expected.size()));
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

size_t visibility_audit() {
    constexpr std::array<size_t,7> counts{0,17,63,64,65,1,0};
    constexpr size_t n=210;
    size_t searches=0;
    std::mt19937 rng(20261230u);
    for (size_t dim : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            const IndexSpec spec{dim,bits,uint32_t(20261223u+bits)};
            std::vector<float> rows(n*dim), q(dim), zero(dim,0.0f);
            for (float& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
            for (float& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
            // Several equal vectors straddling segment and word boundaries.
            for (size_t row : {size_t(1),size_t(17),size_t(80),size_t(144),size_t(208)})
                std::copy_n(rows.begin(),dim,rows.begin()+row*dim);
            std::vector<std::unique_ptr<MemoryIndex>> owners;
            std::vector<const MemoryIndex*> segments;
            size_t start=0;
            for (size_t count : counts) {
                owners.push_back(std::make_unique<MemoryIndex>(
                    spec,std::span<const float>(rows).subspan(start*dim,count*dim)));
                segments.push_back(owners.back().get());
                start+=count;
            }
            require(start==n,"visibility fixture row count");
            for (unsigned mode=0;mode<6;++mode) {
                std::vector<std::vector<uint64_t>> words(counts.size());
                std::vector<VisibilityMask> masks(counts.size());
                std::vector<uint8_t> eligible(n,0);
                start=0;
                for (size_t si=0;si<counts.size();++si) {
                    const size_t count=counts[si];
                    const bool unmasked=mode==5 && si%2==0;
                    if (!unmasked) words[si].resize(count/64+size_t(count%64!=0));
                    for (size_t r=0;r<count;++r) {
                        const bool live=unmasked || mode==0 ||
                            (mode==2 && (start+r)%2==0) ||
                            (mode==3 && (r%19>=3 && r%19<=16)) ||
                            ((mode==4 || mode==5) && r+1==count);
                        eligible[start+r]=live;
                        if (live && !unmasked)
                            words[si][r/64]|=uint64_t{1}<<(r%64);
                    }
                    masks[si]=words[si];
                    start+=count;
                }
                const auto check=[&](std::span<const float> query,SearchOptions opt,
                                     bool relaxed_oracle=false) {
                    const auto expected=relaxed_oracle
                        ? relaxed_reference(spec,rows,query,opt.k,opt.candidates,counts,eligible)
                        : reference(spec,rows,query,opt.k,opt.candidates,eligible);
                    const auto masked=MemoryIndex::search_segments(segments,query,opt,masks);
                    compare_segments(masked,segments,expected);
                    std::vector<size_t> starts;
                    size_t first=0;
                    for (size_t count : counts) { starts.push_back(first); first+=count; }
                    std::vector<uint8_t> inspected(n,0);
                    const auto competitive=MemoryIndex::search_segments_filtered(segments,query,opt,{},
                        [&](size_t si,size_t row) {
                            const size_t i=starts[si]+row;
                            require(i<n && !inspected[i],"competitive row inspected twice");
                            inspected[i]=1;
                            return eligible[i]!=0;
                        });
                    const auto same_hits=[&](const std::vector<SegmentSearchHit>& hits) {
                        require(hits.size()==masked.size(),"competitive result count differs from mask");
                        for (size_t i=0;i<hits.size();++i)
                            require(hits[i].segment==masked[i].segment &&
                                    hits[i].row==masked[i].row && hits[i].distance==masked[i].distance,
                                    "competitive coarse selection differs from prefiltered mask");
                    };
                    same_hits(competitive);
                    same_hits(MemoryIndex::search_segments_filtered(segments,query,opt,masks,
                        [&](size_t si,size_t row) {
                            require(eligible[starts[si]+row]!=0,"predicate saw masked row");
                            return true;
                        }));
                    ++searches;
                };
                check(q,{1,1});
                check(q,{5,13});
                check(q,{7,n+1,ScorePolicy::Relaxed});
                check(q,{5,13,ScorePolicy::Relaxed},true);
                check(zero,{5,13,ScorePolicy::Relaxed});
            }
        }
    }
    return searches;
}

void visibility_invalid_and_concurrent() {
    const IndexSpec spec{32,6,42};
    constexpr size_t n=65;
    std::vector<float> rows(n*spec.dimension,0.25f), q(spec.dimension,0.5f);
    const MemoryIndex index(spec,rows), empty(spec,{});
    const MemoryIndex* list[]{&index,&empty};
    // Equal vectors: without pre-shortlist filtering, C=1 would be consumed
    // by the now-ineligible row zero. Old and new masks coexist.
    const uint64_t old_words[]{1,0}, new_words[]{uint64_t{1}<<63,1};
    const VisibilityMask old_mask[]{old_words,{}}, new_mask[]{new_words,{}};
    const auto search=[&](std::span<const VisibilityMask> masks,SearchOptions opt={1,1}) {
        return MemoryIndex::search_segments(list,q,opt,masks);
    };
    auto old=std::async(std::launch::async,[&]{ return search(old_mask); });
    auto current=std::async(std::launch::async,[&]{ return search(new_mask,{2,2}); });
    const auto a=old.get(), b=current.get();
    require(a.size()==1 && a[0].segment==0 && a[0].row==0,"old visibility generation");
    require(b.size()==2 && b[0].segment==0 && b[0].row==63 &&
            b[1].segment==0 && b[1].row==64,"new visibility generation");
    require(search(new_mask)[0].row==63,"hidden row consumed candidate budget");
    require(index.search(q,{1,1})[0].row==0,"visibility modified source");
    reject([&]{(void)MemoryIndex::search_segments_filtered(list,q,{1,1},{},{});});
    // A callback must propagate failure instead of returning a partial list.
    // reject() above handles invalid_argument only, so check the callback's
    // runtime_error independently.
    bool propagated=false;
    try {
        (void)MemoryIndex::search_segments_filtered(list,q,{1,1},{},
            [](size_t,size_t)->bool {throw std::runtime_error("source failure");});
    } catch (const std::runtime_error& e) {
        propagated=std::string(e.what())=="source failure";
    }
    require(propagated,"competitive source predicate failure was not propagated");

    const VisibilityMask wrong_count[]{old_words};
    const uint64_t too_short[]{1}, too_long[]{1,1,0}, bad_padding[]{0,2};
    const VisibilityMask short_mask[]{too_short,{}}, long_mask[]{too_long,{}},
                         padding_mask[]{bad_padding,{}}, empty_mask[]{old_words,too_short};
    for (auto masks : {std::span<const VisibilityMask>(wrong_count),
                       std::span<const VisibilityMask>(short_mask),
                       std::span<const VisibilityMask>(long_mask),
                       std::span<const VisibilityMask>(padding_mask),
                       std::span<const VisibilityMask>(empty_mask)}) {
        reject([&]{ search(masks); });
        reject([&]{ (void)MemoryIndex::merge_segments(list,index.payload_bytes(),masks); });
    }
    const uint64_t dead_words[]{0,0};
    const VisibilityMask dead[]{dead_words,{}};
    require(search(dead).empty(),"fully hidden index returned hits");
    reject([&]{ search(dead,{0,1}); });
    reject([&]{ search(dead,{1,1,static_cast<ScorePolicy>(99)}); });
    auto bad=q;
    bad[0]=std::numeric_limits<float>::infinity();
    reject([&]{ MemoryIndex::search_segments(list,bad,{1,1},dead); });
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
        const auto filtered=visibility_audit();
        visibility_invalid_and_concurrent();
        std::cout << "HARE visibility: " << filtered
                  << " filtered reference searches; global budget, bitmap boundaries and concurrent generations passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE memory index test: " << e.what() << '\n';
        return 1;
    }
}
