#pragma once
// Internal Phase II adapter: bind immutable encoded rows to the existing
// Schmate OffsetEntry. No source text, model, HIX/OBN I/O or IB linkage.
#include "hare_memory_index.h"
#include "OffsetFile.hpp"
#include <optional>

namespace hnswlib::hare {

struct BoundSearchHit {
    SegmentSearchHit hit; // physical locator and approximate squared L2
    OffsetEntry offset;   // value copy; valid independently of segment lifetime
};

// The numerical index and the copied offset array have the same row order.
// Caller establishes the association and validates source coordinates.
// SIDs, spans, tokens and byte offsets retain their existing semantics;
// duplicate SIDs and duplicate SID/span pairs are intentional (chunking).
// No ID assignment, metadata reinterpretation, or source-store writes.
class BoundSegment {
    const std::shared_ptr<const MemoryIndex> index_;
    const std::vector<OffsetEntry> offsets_;
    const std::optional<uint64_t> metadata_checksum_;
    BoundSegment(std::shared_ptr<const MemoryIndex> index,
                 std::vector<OffsetEntry> offsets,
                 std::optional<uint64_t> metadata_checksum);
public:
    // Requires a non-null owning/mapped index and exactly one entry per row.
    // The metadata is copied, or transferred if given an rvalue vector.
    BoundSegment(std::shared_ptr<const MemoryIndex> index,
                 std::vector<OffsetEntry> offsets);
    BoundSegment(const BoundSegment&) = delete;
    BoundSegment& operator=(const BoundSegment&) = delete;

    const MemoryIndex& index() const noexcept { return *index_; }
    size_t size() const noexcept { return offsets_.size(); }
    std::span<const OffsetEntry> offsets() const noexcept { return offsets_; }
    // Present only after successful map_bundle; verified against the
    // actual metadata bytes read for this immutable binding.
    std::optional<uint64_t> mapped_metadata_checksum() const noexcept {
        return metadata_checksum_;
    }

    // Immutable POSIX bundle: existing v2 numerical snapshot plus
    // explicit little-endian OffsetEntry records and a binding checksum.
    // Publish a NEW, non-reused directory name in a trusted stable parent.
    // Existing destinations are rejected; concurrent generation selection
    // and source-store synchronization are separate. No directory fsync.
    void publish_bundle(const std::filesystem::path& directory,
                        ValidationPolicy validation = ValidationPolicy::Structural) const;

    // Keep the published directory and its files immutable and stable
    // while opening. Numerical rows are mmap-backed; metadata is copied
    // and always checksum-verified. Both payload budgets exclude headers,
    // allocator overhead, and input residency. Metadata is 36 bytes/row.
    // The usual numerical Structural/Full and residency policies apply.
    static BoundSegment map_bundle(const std::filesystem::path& directory,
                                   size_t max_payload_bytes,size_t max_metadata_bytes,
                                   ResidencyPolicy residency = ResidencyPolicy::LockCoarse,
                                   ValidationPolicy validation = ValidationPolicy::Structural);

    // Same compatibility, lifetime, visibility and ordering as MemoryIndex.
    // Hits retain physical locators as well as a copy of the metadata.
    static std::vector<BoundSearchHit> search_segments(
        std::span<const BoundSegment* const> segments,
        std::span<const float> query, SearchOptions options,
        std::span<const VisibilityMask> visibility = {});

    // Keep eligible encoded rows AND their associated offsets in the same
    // order, with all six OffsetEntry fields unchanged. Caller must ensure
    // a common source coordinate space (or relocate file offsets beforehand
    // through the existing sentence-store layer). Never combine unrelated
    // standalone file offsets as though they belonged to one source file.
    // Budget limits encoded payload only; metadata and input residency extra.
    // No persistent format, source-store transaction, or generation publication.
    static BoundSegment merge_segments(
        std::span<const BoundSegment* const> segments,size_t max_payload_bytes,
        std::span<const VisibilityMask> visibility = {});
};

} // namespace hnswlib::hare
