// Keep encoding, refinement, ranking and validation in a precise TU.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE memory index requires precise arithmetic
#endif
#include "hnswlib/hare/hare_memory_index.h"
#include "hnswlib/hnswlib.h"
#include "hnswlib/space_rabitq_dense.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace hnswlib::hare {
namespace {
using Ranked = std::pair<float,size_t>;

IndexSpec checked_spec(IndexSpec spec) {
    const size_t d=spec.dimension;
    if (d<8 || d>32768 || (d&(d-1)) || spec.residual_bits<2 || spec.residual_bits>6)
        throw std::invalid_argument("invalid HARE dimension or residual bit depth");
    return spec;
}

size_t product(size_t a,size_t b) {
    if (b && a>std::numeric_limits<size_t>::max()/b)
        throw std::length_error("HARE corpus allocation overflow");
    return a*b;
}

CoarseBatch encode(SpaceRaBitQDense& codec, IndexSpec spec,
                   std::span<const float> rows, size_t coarse_stride,
                   size_t residual_stride, std::vector<uint8_t>& residuals) {
    if (rows.size()%spec.dimension)
        throw std::invalid_argument("HARE corpus is not a whole number of rows");
    const size_t n=rows.size()/spec.dimension;
    const size_t stride=coarse_stride+residual_stride;
    // Also check the sum of both encoded byte counts.
    product(n,stride);
    std::vector<uint8_t> prefixes(product(n,coarse_stride));
    residuals.resize(product(n,residual_stride));
    std::vector<uint8_t> code(stride);
    for (size_t row=0;row<n;++row) {
        codec.quantize(rows.data()+row*spec.dimension,code.data());
        std::memcpy(prefixes.data()+row*coarse_stride,code.data(),coarse_stride);
        std::memcpy(residuals.data()+row*residual_stride,code.data()+coarse_stride,
                    residual_stride);
    }
    return CoarseBatch(spec.dimension,prefixes);
}
} // namespace

struct MemoryIndex::Impl {
    const IndexSpec spec;
    SpaceRaBitQDense codec;
    const size_t coarse_stride, residual_stride, query_stride;
    std::vector<uint8_t> residuals;
    CoarseBatch coarse;

    Impl(IndexSpec s,std::span<const float> rows)
        : spec(checked_spec(s)),
          codec(spec.dimension,false,spec.residual_bits,true,spec.transform_seed),
          coarse_stride(codec.coarse_data_size()),
          residual_stride(codec.get_data_size()-coarse_stride),
          query_stride(codec.get_query_data_size()),
          coarse(encode(codec,spec,rows,coarse_stride,residual_stride,residuals)) {}
};

MemoryIndex::MemoryIndex(IndexSpec spec,std::span<const float> rows)
    : impl_(std::make_unique<Impl>(spec,rows)) {}
MemoryIndex::~MemoryIndex() = default;
IndexSpec MemoryIndex::spec() const noexcept { return impl_->spec; }
size_t MemoryIndex::size() const noexcept { return impl_->coarse.size(); }
size_t MemoryIndex::payload_bytes() const noexcept {
    return impl_->coarse.payload_bytes()+impl_->residuals.size();
}

std::vector<SearchHit> MemoryIndex::search(std::span<const float> query,
                                            SearchOptions options) const {
    const auto& d=*impl_;
    if (!options.k || options.candidates<options.k || query.size()!=d.spec.dimension)
        throw std::invalid_argument("invalid HARE search shape or candidate budget");
    for (float v : query)
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite HARE input query");
    std::vector<uint8_t> encoded(d.query_stride);
    d.codec.quantize_query(query.data(),encoded.data());
    const PreparedQuery prepared(d.spec.dimension,encoded);
    std::vector<float> scores(size());
    prepared.score(d.coarse,scores,options.policy);
    const size_t c=std::min(options.candidates,size()), k=std::min(options.k,c);
    if (!c) return {};
    std::vector<Ranked> ranked;
    ranked.reserve(size());
    for (size_t row=0;row<size();++row) ranked.emplace_back(scores[row],row);
    // Deliberately retain the lab's deterministic full-score/partial-sort
    // policy. Selection optimizations and bounded scratch are later work.
    std::partial_sort(ranked.begin(),ranked.begin()+c,ranked.end());
    ranked.resize(c);
    std::vector<uint8_t> prefix(d.coarse_stride);
    for (auto& entry : ranked) {
        const size_t row=entry.second;
        d.coarse.copy_prefix(row,prefix);
        entry.first=d.codec.split_query_distance(encoded.data(),prefix.data(),
                                                  d.residuals.data()+row*d.residual_stride);
        if (!std::isfinite(entry.first))
            throw std::overflow_error("nonfinite HARE refined score");
    }
    std::partial_sort(ranked.begin(),ranked.begin()+k,ranked.end());
    std::vector<SearchHit> hits;
    hits.reserve(k);
    for (size_t i=0;i<k;++i) hits.push_back({ranked[i].second,ranked[i].first});
    return hits;
}

} // namespace hnswlib::hare
