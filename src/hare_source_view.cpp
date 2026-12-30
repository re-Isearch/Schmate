#include "hnswlib/hare/hare_source_view.h"
#include "SentenceStore.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <unordered_set>

namespace hnswlib::hare {
namespace {

// Visit only set bits. The callback may stop traversal by returning false.
template<class Visit>
void visit_visible(std::span<const BoundSegment* const> segments,
                   std::span<const VisibilityMask> masks,Visit&& visit) {
    for (size_t si=0;si<segments.size();++si) {
        const auto& segment=*segments[si];
        const auto labels=segment.labels();
        const auto offsets=segment.offsets();
        for (size_t w=0;w<masks[si].size();++w) {
            uint64_t bits=masks[si][w];
            while (bits) {
                const size_t row=w*64+std::countr_zero(bits);
                if (!visit(labels[row],offsets[row])) return;
                bits&=bits-1;
            }
        }
    }
}

std::vector<std::vector<uint64_t>> make_visibility(
    const std::shared_ptr<const PinnedGeneration>& pin,
    const SourceView::SourceVisible& visible) {
    if (!pin || !visible)
        throw std::invalid_argument("HARE source view requires a pin and visibility predicate");
    // First claim newest label incarnations, then consult source visibility.
    // Hiding a current occupant must never expose an older incarnation.
    auto words=pin->latest_label_masks();
    for (size_t si=0;si<words.size();++si) {
        const auto& segment=*pin->segments()[si];
        for (size_t w=0;w<words[si].size();++w) {
            uint64_t bits=words[si][w];
            while (bits) {
                const unsigned bit=std::countr_zero(bits);
                const size_t row=w*64+bit;
                if (!visible(segment.labels()[row],segment.offsets()[row]))
                    words[si][w]&=~(uint64_t{1}<<bit);
                bits&=bits-1;
            }
        }
    }
    return words;
}

void check_public_coordinates(const OffsetEntry& offset) {
    if (uint64_t(offset.start_tok)>uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(offset.end_tok)>uint64_t(std::numeric_limits<int>::max()) ||
        uint64_t(offset.span)>uint64_t(std::numeric_limits<int32_t>::max()))
        throw std::overflow_error("HARE offset cannot fit public SearchResult");
}
} // namespace

SourceView::SourceView(std::shared_ptr<const PinnedGeneration> pin,
                       const SourceVisible& visible)
    : SourceView(pin,make_visibility(pin,visible),MaskWordsTag{}) {}

SourceView::SourceView(std::shared_ptr<const PinnedGeneration> pin,
                       std::vector<std::vector<uint64_t>> words,MaskWordsTag)
    : pin_(std::move(pin)),words_(std::move(words)) {
    masks_.reserve(words_.size());
    for (const auto& words : words_) {
        masks_.emplace_back(words);
        for (uint64_t word : words) eligible_+=std::popcount(word);
    }
}

std::shared_ptr<const SourceView> SourceView::without_labels(
    std::span<const size_t> labels) const {
    // At most one eligible incarnation of each label in an existing
    // view. Intersect with its masks, rather than recalculate visibility,
    // so clearing a newest occurrence cannot resurrect a predecessor.
    auto words=words_;
    std::unordered_set<size_t> remaining(labels.begin(),labels.end());
    const auto segments=pin_->segments();
    for (size_t si=0;si<words.size() && !remaining.empty();++si) {
        const auto slots=segments[si]->labels();
        for (size_t w=0;w<words[si].size() && !remaining.empty();++w) {
            uint64_t bits=words[si][w];
            while (bits && !remaining.empty()) {
                const unsigned bit=std::countr_zero(bits);
                const size_t row=w*64+bit;
                if (remaining.erase(slots[row]))
                    words[si][w]&=~(uint64_t{1}<<bit);
                bits&=bits-1;
            }
        }
    }
    return std::shared_ptr<const SourceView>(
        new SourceView(pin_,std::move(words),MaskWordsTag{}));
}

std::vector<BoundSearchHit> SourceView::search(std::span<const float> query,
                                                SearchOptions options) const {
    // An initialized empty manifest has no codec instance. Retain the
    // shape/policy/finite-input checks, but no transform is needed.
    if (pin_->segments().empty()) {
        if (query.size()!=pin_->manifest().spec.dimension || !options.k ||
            options.candidates<options.k ||
            (options.policy!=ScorePolicy::Precise && options.policy!=ScorePolicy::Relaxed))
            throw std::invalid_argument("invalid HARE source search options");
        for (float v : query)
            if (!std::isfinite(v)) throw std::invalid_argument("nonfinite HARE input query");
        return {};
    }
    return BoundSegment::search_segments(pin_->segments(),query,options,masks_);
}

namespace {
std::vector<SearchResult> materialize_hits(std::span<const BoundSearchHit> hits,
    SentenceStore& source,const SourceView::DistanceToScore& score,uint32_t shard) {
    std::vector<SearchResult> result;
    result.reserve(hits.size());
    for (const auto& hit : hits) {
        const float value=score(hit.hit.distance);
        if (!std::isfinite(value))
            throw std::invalid_argument("nonfinite HARE public score");
        check_public_coordinates(hit.offset);
        std::string text;
        if (!source.populate_search_text(hit.offset,text)) continue;
        const auto& e=hit.offset;
        result.push_back({value,e.file_start,e.file_end,hit.label,
                          static_cast<int>(e.start_tok),static_cast<int>(e.end_tok),
                          e.sid,static_cast<int32_t>(e.span),shard,std::move(text)});
    }
    std::stable_sort(result.begin(),result.end(),
        [](const SearchResult& a,const SearchResult& b){ return a.score>b.score; });
    return result;
}

} // namespace

std::vector<SearchResult> SourceView::search_results(std::span<const float> query,
    SearchOptions options,SentenceStore& source,const DistanceToScore& score,
    uint32_t shard) const {
    if (!score) throw std::invalid_argument("HARE search requires a score conversion");
    const auto hits=search(query,options);
    return materialize_hits(hits,source,score,shard);
}

std::vector<SearchResult> SourceView::search_competitive_results(
    std::span<const float> query,SearchOptions options,SentenceStore& source,
    const DistanceToScore& score,const SourceVisible& visible,uint32_t shard) const {
    if (!score || !visible)
        throw std::invalid_argument("HARE competitive search requires score and source callbacks");
    // Empty-manifest validation remains identical to ordinary search.
    const auto hits=pin_->segments().empty()?search(query,options):
        BoundSegment::search_segments_filtered(pin_->segments(),query,options,masks_,visible);
    return materialize_hits(hits,source,score,shard);
}

std::vector<SearchResult> SourceView::search_filtered_results(
    std::span<const float> query,SearchOptions options,SentenceStore& source,
    const DistanceToScore& score,const SourceVisible& visible,uint32_t shard) const {
    if (!score || !visible)
        throw std::invalid_argument("HARE filtered search requires score and source callbacks");
    if (!options.k || options.candidates<options.k)
        throw std::invalid_argument("invalid HARE filtered search candidate budget");
    const size_t k=options.k;
    // The existing numerical search already refines all C candidates.
    // Request their full ordering instead of throwing away C-k scores.
    // No new coarse scan, query transform, residual pass or source mask.
    options.k=options.candidates;
    const auto hits=search(query,options);
    std::vector<SearchResult> result;
    result.reserve(std::min(k,hits.size()));
    size_t accepted=0;
    for (const auto& hit : hits) {
        if (!visible(hit.label,hit.offset)) continue;
        ++accepted;
        const float value=score(hit.hit.distance);
        if (!std::isfinite(value))
            throw std::invalid_argument("nonfinite HARE public score");
        check_public_coordinates(hit.offset);
        std::string text;
        if (source.populate_search_text(hit.offset,text)) {
            const auto& e=hit.offset;
            result.push_back({value,e.file_start,e.file_end,hit.label,
                              static_cast<int>(e.start_tok),static_cast<int>(e.end_tok),
                              e.sid,static_cast<int32_t>(e.span),shard,std::move(text)});
        }
        // Select k eligible numerical hits, not k readable texts. An
        // empty read is omitted only in text-bearing mode; coordinates
        // alone are sufficient for a coordinate-based host.
        if (accepted==k) break;
    }
    std::stable_sort(result.begin(),result.end(),
        [](const SearchResult& a,const SearchResult& b){ return a.score>b.score; });
    return result;
}

std::optional<OffsetEntry> SourceView::find_offset(size_t label) const {
    std::optional<OffsetEntry> result;
    visit_visible(pin_->segments(),masks_,[&](size_t candidate,const OffsetEntry& e) {
        if (candidate!=label) return true;
        result=e;
        return false;
    });
    return result;
}
std::vector<size_t> SourceView::find_labels_by_sid(int64_t sid,
                                                  std::optional<uint32_t> span) const {
    std::vector<size_t> result;
    visit_visible(pin_->segments(),masks_,[&](size_t label,const OffsetEntry& e) {
        if (e.sid==sid && (!span || e.span==*span)) result.push_back(label);
        return true;
    });
    std::sort(result.begin(),result.end());
    return result;
}
std::string SourceView::get_text_by_label(size_t label,SentenceStore& source) const {
    const auto offset=find_offset(label);
    return offset?source.get(*offset):std::string{};
}
std::string SourceView::reconstruct_source(int64_t sid,uint32_t span,
                                           SentenceStore& source) const {
    return reconstruct_impl(sid,span,source);
}
std::string SourceView::reconstruct_source(int64_t sid,SentenceStore& source) const {
    return reconstruct_impl(sid,std::nullopt,source);
}
std::string SourceView::reconstruct_impl(int64_t sid,std::optional<uint32_t> span,
                                         SentenceStore& source) const {
    std::vector<std::pair<size_t,OffsetEntry>> found;
    std::optional<uint32_t> field;
    visit_visible(pin_->segments(),masks_,[&](size_t label,const OffsetEntry& e) {
        if (e.sid!=sid || (span && e.span!=*span)) return true;
        if (field && *field!=e.span)
            throw std::invalid_argument("HARE SID has multiple spans; specify a field");
        field=e.span;
        found.emplace_back(label,e);
        return true;
    });
    if (found.empty()) return {};
    // Match OffsetFile's ascending-label enumeration before letting the
    // existing backend apply its token-order/overlap reconstruction.
    std::sort(found.begin(),found.end(),
        [](const auto& a,const auto& b){return a.first<b.first;});
    std::vector<OffsetEntry> chunks;
    chunks.reserve(found.size());
    for (const auto& match : found) chunks.push_back(match.second);
    return source.get_source(sid,chunks);
}

} // namespace hnswlib::hare
