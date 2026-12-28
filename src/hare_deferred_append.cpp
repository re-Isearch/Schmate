#include "hnswlib/hare/hare_deferred_append.h"
#include <stdexcept>
#include <utility>

namespace hnswlib::hare {

DeferredAppend::DeferredAppend(const std::filesystem::path& root,
                               size_t max_staged_bytes,size_t max_metadata_bytes)
    : store_(root),batch_(store_.read().spec,max_staged_bytes),
      metadata_budget_(max_metadata_bytes) {}

bool DeferredAppend::can_append() const noexcept {
    return batch_.can_append() && offsets_.size()<metadata_budget_/bound_metadata_bytes;
}
void DeferredAppend::append(std::span<const float> row,size_t label,const OffsetEntry& offset) {
    if (!can_append())
        throw std::length_error("HARE deferred append budget exhausted");
    offsets_.push_back(offset);
    try {
        labels_.push_back(label);
        try {
            batch_.append(row);
        } catch (...) {
            labels_.pop_back();
            throw;
        }
    } catch (...) {
        offsets_.pop_back();
        throw;
    }
}
std::optional<SegmentManifest> DeferredAppend::flush(const std::string& name,
    ValidationPolicy validation) {
    if (!size()) return std::nullopt;
    // Build an owning immutable copy without altering the pending batch.
    // Guaranteed copy elision supports the non-movable MemoryIndex.
    auto index=std::shared_ptr<const MemoryIndex>(new MemoryIndex(batch_.build()));
    BoundSegment segment(std::move(index),offsets_,labels_);
    auto manifest=store_.publish_append(name,segment,validation);
    // No potentially throwing cleanup or copy after the manifest commit.
    batch_.clear();
    std::vector<OffsetEntry>().swap(offsets_);
    std::vector<size_t>().swap(labels_);
    return std::optional<SegmentManifest>(std::move(manifest));
}

} // namespace hnswlib::hare
