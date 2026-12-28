#include "hnswlib/hare/hare_bound_segment.h"
#include "hnswlib/hare/hare_visibility.h"
#include <stdexcept>
#include <utility>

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
                           std::vector<OffsetEntry> offsets)
    : BoundSegment(std::move(index),std::move(offsets),std::nullopt) {}

BoundSegment::BoundSegment(std::shared_ptr<const MemoryIndex> index,
                           std::vector<OffsetEntry> offsets,
                           std::optional<uint64_t> metadata_checksum)
    : index_(std::move(index)),offsets_(std::move(offsets)),
      metadata_checksum_(metadata_checksum) {
    if (!index_ || index_->size()!=offsets_.size())
        throw std::invalid_argument("HARE index/OffsetEntry count mismatch");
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
        result.push_back({hit,segments[hit.segment]->offsets_[hit.row]});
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
    offsets.reserve(merged->size());
    for (size_t si=0;si<segments.size();++si) {
        const auto entries=segments[si]->offsets();
        detail::for_each_eligible_run(detail::mask_at(visibility,si),entries.size(),
            [&](size_t first,size_t count) {
                const auto run=entries.subspan(first,count);
                offsets.insert(offsets.end(),run.begin(),run.end());
            });
    }
    return BoundSegment(std::move(merged),std::move(offsets));
}

} // namespace hnswlib::hare
