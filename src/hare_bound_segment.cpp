#include "hnswlib/hare/hare_bound_segment.h"
#include "hnswlib/hare/hare_visibility.h"
#include <stdexcept>
#include <limits>
#include <utility>
#include <unordered_set>

namespace hnswlib::hare {
namespace {

std::vector<const MemoryIndex*> numerical_segments(
    std::span<const BoundSegment* const> segments) {
    std::vector<const MemoryIndex*> result;
    result.reserve(segments.size());
    for (const auto* segment : segments) {
        if (!segment)
            throw std::invalid_argument("null HARE bound segment");
        result.push_back(&segment->index());
    }
    return result;
}

} // namespace

BoundSegment::BoundSegment(std::shared_ptr<const MemoryIndex> index,
                           std::vector<OffsetEntry> offsets,std::vector<size_t> labels)
    : BoundSegment(std::move(index),std::move(offsets),std::move(labels),std::nullopt) {}

BoundSegment::BoundSegment(std::shared_ptr<const MemoryIndex> index,
                           std::vector<OffsetEntry> offsets,std::vector<size_t> labels,
                           std::optional<uint64_t> metadata_checksum)
    : index_(std::move(index)),offsets_(std::move(offsets)),labels_(std::move(labels)),
      metadata_checksum_(metadata_checksum) {
    if (!index_ || index_->size()!=offsets_.size() || labels_.size()!=offsets_.size())
        throw std::invalid_argument("HARE index/OffsetEntry/label count mismatch");
}

std::vector<std::vector<uint64_t>> BoundSegment::current_label_masks(
    std::span<const BoundSegment* const> segments,
    std::span<const VisibilityMask> source_visibility) {
    detail::check_visibility_list(source_visibility,segments.size());
    std::vector<std::vector<uint64_t>> masks(segments.size());
    size_t rows=0;
    for (size_t si=0;si<segments.size();++si) {
        if (!segments[si]) throw std::invalid_argument("null HARE bound segment");
        const size_t n=segments[si]->size();
        (void)detail::checked_eligible(detail::mask_at(source_visibility,si),n);
        if (n>std::numeric_limits<size_t>::max()-rows)
            throw std::length_error("HARE label selection row count overflow");
        rows+=n;
        masks[si].resize(n/64+size_t(n%64!=0),0);
    }
    // Managed retained labels normally occupy [0,physical_rows).
    // Claim them in a bounded bitmap, not one hash node per row.
    // Arbitrary explicit/sparse labels remain valid, including SIZE_MAX;
    // never size an allocation from the largest external label.
    std::vector<uint64_t> dense_claimed(rows/64+size_t(rows%64!=0),0);
    std::unordered_set<size_t> sparse_claimed;
    const auto claim=[&](size_t label) {
        if (label>=rows) return sparse_claimed.insert(label).second;
        auto& word=dense_claimed[label/64];
        const uint64_t bit=uint64_t{1}<<(label%64);
        const bool first=(word&bit)==0;
        word|=bit;
        return first;
    };
    for (size_t si=segments.size();si!=0;) {
        --si;
        const auto labels=segments[si]->labels();
        const auto source=detail::mask_at(source_visibility,si);
        for (size_t r=labels.size();r!=0;) {
            --r;
            // Claim even when the latest occupant is not source-visible.
            // Comparing offsets alone cannot distinguish recycled labels
            // that happen to have identical SID/span/token coordinates.
            if (claim(labels[r]) && detail::row_eligible(source,r))
                masks[si][r/64]|=uint64_t{1}<<(r%64);
        }
    }
    return masks;
}

std::vector<BoundSearchHit> BoundSegment::search_segments(
    std::span<const BoundSegment* const> segments,
    std::span<const float> query,SearchOptions options,
    std::span<const VisibilityMask> visibility) {
    const auto numerical=numerical_segments(segments);
    const auto hits=MemoryIndex::search_segments(numerical,query,options,visibility);
    std::vector<BoundSearchHit> result;
    result.reserve(hits.size());
    for (const auto& hit : hits)
        result.push_back({hit,segments[hit.segment]->offsets_[hit.row],
                          segments[hit.segment]->labels_[hit.row]});
    return result;
}

std::vector<BoundSearchHit> BoundSegment::search_segments_filtered(
    std::span<const BoundSegment* const> segments,
    std::span<const float> query,SearchOptions options,
    std::span<const VisibilityMask> visibility,const SourceFilter& eligible) {
    if (!eligible) throw std::invalid_argument("HARE competitive search requires source predicate");
    const auto numerical=numerical_segments(segments);
    const auto hits=MemoryIndex::search_segments_filtered(numerical,query,options,visibility,
        [&](size_t si,size_t row) {
            const auto& segment=*segments[si];
            return eligible(segment.labels_[row],segment.offsets_[row]);
        });
    std::vector<BoundSearchHit> result;
    result.reserve(hits.size());
    for (const auto& hit : hits)
        result.push_back({hit,segments[hit.segment]->offsets_[hit.row],
                          segments[hit.segment]->labels_[hit.row]});
    return result;
}

BoundSegment BoundSegment::merge_segments(
    std::span<const BoundSegment* const> segments,size_t max_payload_bytes,
    std::span<const VisibilityMask> visibility) {
    const auto numerical=numerical_segments(segments);
    // Numerical merge validates compatibility, bitmap shape, full mapped
    // source integrity and payload budget before building its destination.
    // Direct initialization from the returned prvalue does not require
    // moving the noncopyable MemoryIndex.
    std::shared_ptr<const MemoryIndex> merged(new MemoryIndex(
        MemoryIndex::merge_segments(numerical,max_payload_bytes,visibility)));
    std::vector<OffsetEntry> offsets;
    std::vector<size_t> labels;
    offsets.reserve(merged->size());
    labels.reserve(merged->size());
    for (size_t si=0;si<segments.size();++si) {
        const auto entries=segments[si]->offsets();
        const auto slots=segments[si]->labels();
        detail::for_each_eligible_run(detail::mask_at(visibility,si),entries.size(),
            [&](size_t first,size_t count) {
                const auto run=entries.subspan(first,count);
                offsets.insert(offsets.end(),run.begin(),run.end());
                const auto label_run=slots.subspan(first,count);
                labels.insert(labels.end(),label_run.begin(),label_run.end());
            });
    }
    return BoundSegment(std::move(merged),std::move(offsets),std::move(labels));
}

} // namespace hnswlib::hare
