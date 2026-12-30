#pragma once
// Experimental caller-flushed, single-writer encoded staging.
// Independent of graph admission, source storage and IB.
#include "hare_manifest.h"

namespace hnswlib::hare {

class DeferredAppend {
    const ManifestStore store_;
    EncodedBatchBuilder batch_;
    const size_t metadata_budget_;
    std::vector<OffsetEntry> offsets_;
    std::vector<size_t> labels_;
public:
    // Open an already initialized manifest. Does not open any numerical
    // bundle. Separate budgets cover staged native code bytes and the
    // logical serialized metadata payload (44 bytes/row), not peak RSS.
    DeferredAppend(const std::filesystem::path& root,size_t max_staged_bytes,
                   size_t max_metadata_bytes);
    DeferredAppend(const DeferredAppend&) = delete;
    DeferredAppend& operator=(const DeferredAppend&) = delete;

    IndexSpec spec() const noexcept { return batch_.spec(); }
    size_t size() const noexcept { return batch_.size(); }
    size_t staged_bytes() const noexcept { return batch_.staged_bytes(); }
    size_t staged_metadata_bytes() const noexcept { return offsets_.size()*bound_metadata_bytes; }
    bool can_append() const noexcept;

    // OffsetEntry is copied exactly, including duplicate SIDs/spans.
    // Caller establishes source coordinates and embedding provenance.
    // Each successful append adds exactly one row and one offset.
    void append(std::span<const float> row,size_t label,const OffsetEntry& offset);

    // Empty flush is a no-op (nullopt). Otherwise publish one fresh
    // immutable bundle and append its descriptor under the manifest lock.
    // Pending rows are released only after the manifest commit succeeds.
    // On failure keep pending rows; retry with a NEW unique bundle name
    // (an inactive completed bundle may remain from the failed attempt).
    // Caller flushes its source store before calling this method.
    std::optional<SegmentManifest> flush(const std::string& name,
        ValidationPolicy validation=ValidationPolicy::Structural);

    // This is volatile staging, not BertIndex's durable deferred queue.
    // No implicit flush on destruction, automatic retry or crash replay.
    // Caller must successfully flush before eviction/destruction.
};

} // namespace hnswlib::hare
