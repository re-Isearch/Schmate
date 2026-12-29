#pragma once
// Source-facing experimental reader; no model or IB dependencies.
#include "hare_manifest.h"
#include "SearchResult.hpp"
#include <functional>

class SentenceStore;

namespace hnswlib::hare {

// The caller establishes the source/offset visibility view while constructing
// this object, and guarantees that the selected source coordinates remain
// readable for its lifetime. A numerical pin alone cannot snapshot IB or
// a mutable source store. The predicate is evaluated once per latest slot;
// it is neither retained nor invoked during search. It must not race with
// label recycling or source changes while the view is being constructed.
class SourceView {
public:
    using SourceVisible = std::function<bool(size_t,const OffsetEntry&)>;
    using DistanceToScore = std::function<float(float)>;
private:
    const std::shared_ptr<const PinnedGeneration> pin_;
    const std::vector<std::vector<uint64_t>> words_;
    std::vector<VisibilityMask> masks_;
    size_t eligible_=0;
    struct MaskWordsTag {};
    SourceView(std::shared_ptr<const PinnedGeneration> pin,
               std::vector<std::vector<uint64_t>> words,MaskWordsTag);
public:
    SourceView(std::shared_ptr<const PinnedGeneration> pin,
               const SourceVisible& visible);
    SourceView(const SourceView&)=delete;
    SourceView& operator=(const SourceView&)=delete;

    const PinnedGeneration& pin() const noexcept { return *pin_; }
    size_t size() const noexcept { return eligible_; }
    std::span<const VisibilityMask> visibility() const noexcept { return masks_; }

    // Lazy deletion feedback from result processing. Derive a view of
    // this SAME pin with the specified labels hidden before selection.
    // Labels must refer to this view's generation, never a later pin:
    // OBN slots can be recycled. Unknown, duplicate and already-hidden
    // labels have no effect. The original view remains unchanged.
    // Copy/scan only metadata and masks; no source predicate, OBN lookup,
    // numerical remap or persistent deletion. A decrease in size()
    // indicates progress for a bounded retry. A fresh source capture
    // may restore source-visible rows; do not carry old labels across it.
    std::shared_ptr<const SourceView> without_labels(
        std::span<const size_t> labels) const;

    // Global shortlist over eligible current label incarnations only.
    // Returns original labels and copied offsets; no source lookup.
    std::vector<BoundSearchHit> search(std::span<const float> query,
                                       SearchOptions options) const;

    // Reuse the public SearchResult and existing SentenceStore. Caller
    // supplies the higher-is-better distance conversion policy. Preserve
    // label, SID/span and all source coordinates; reject narrowing that
    // cannot fit the existing public result fields. Text follows the
    // backend's search-output policy: coordinate-only hits need no read,
    // while empty retrieved text is omitted in text-bearing mode.
    std::vector<SearchResult> search_results(std::span<const float> query,
        SearchOptions options,SentenceStore& source,const DistanceToScore& score,
        uint32_t shard=0) const;

    // Experimental single-pass post-refinement filtering. Retain the best
    // C coarse candidates in refined distance order, inspect their copied
    // coordinates, and select up to k source-visible rows before reading
    // their text. The predicate is query-local and must remain consistent
    // for the call; it is not retained and cannot change the pinned view.
    // A dead row still consumes a C slot. If C is exhausted, return fewer
    // hits; never rescan, expand C or resurrect an older label incarnation.
    // As with search_results, omit empty reads only in text-bearing mode.
    std::vector<SearchResult> search_filtered_results(std::span<const float> query,
        SearchOptions options,SentenceStore& source,const DistanceToScore& score,
        const SourceVisible& visible,uint32_t shard=0) const;

    // Source-aware coarse heap: retain C live coarse candidates rather
    // than C physical candidates. Test only competitive rows in physical
    // scan order, intersecting with this immutable source view's masks.
    // With a stable predicate this matches a prefiltered view's results.
    // Callback may inspect more than C rows (at most once per eligible
    // physical row). No text reads for rejected or evicted candidates.
    std::vector<SearchResult> search_competitive_results(std::span<const float> query,
        SearchOptions options,SentenceStore& source,const DistanceToScore& score,
        const SourceVisible& visible,uint32_t shard=0) const;

    // Occasional metadata access scans the cached eligible rows rather
    // than maintaining another permanent label/SID index. No reads from
    // the mutable OBN slot at retrieval time.
    std::optional<OffsetEntry> find_offset(size_t label) const;
    std::vector<size_t> find_labels_by_sid(int64_t sid,
                               std::optional<uint32_t> span=std::nullopt) const;
    std::string get_text_by_label(size_t label,SentenceStore& source) const;

    // Collect ALL eligible chunks for one exact (SID,span), not just hits
    // from the shortlist. Delegate reconstruction once to the store.
    std::string reconstruct_source(int64_t sid,uint32_t span,
                                   SentenceStore& source) const;
    // Refuse ambiguous SID-only lookups across different spans.
    std::string reconstruct_source(int64_t sid,SentenceStore& source) const;
private:
    std::string reconstruct_impl(int64_t sid,std::optional<uint32_t> span,
                                 SentenceStore& source) const;
};

} // namespace hnswlib::hare
