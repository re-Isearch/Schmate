#pragma once
// Internal Phase II adapter: bind immutable encoded rows to the existing
// Schmate OffsetEntry. No source text, model, HIX/OBN I/O or IB linkage.
#include "hare_memory_index.h"
#include "OffsetFile.hpp"
#include <optional>
#include <functional>

namespace hnswlib::hare {

// Serialized payload: the existing 36-byte OffsetEntry fields followed
// by its existing OBN slot (u64). Never derive a label from SID or row.
inline constexpr size_t bound_metadata_bytes = 44;

struct BoundSearchHit {
    SegmentSearchHit hit; // physical locator and approximate squared L2
    OffsetEntry offset;   // value copy; valid independently of segment lifetime
    size_t label;         // original recyclable Schmate/OBN slot
};

// The numerical index and the copied offset array have the same row order.
// Caller establishes the association and validates source coordinates.
// SIDs, spans, tokens and byte offsets retain their existing semantics;
// duplicate SIDs and duplicate SID/span pairs are intentional (chunking).
// No ID assignment, metadata reinterpretation, or source-store writes.
class BoundSegment {
    const std::shared_ptr<const MemoryIndex> index_;
    const std::vector<OffsetEntry> offsets_;
    const std::vector<size_t> labels_;
    const std::optional<uint64_t> metadata_checksum_;
    BoundSegment(std::shared_ptr<const MemoryIndex> index,
                 std::vector<OffsetEntry> offsets,std::vector<size_t> labels,
                 std::optional<uint64_t> metadata_checksum);
public:
    // Exactly one existing label and offset per row. The same label may
    // occur multiple times after recycling; order must reflect admission
    // order within the logical index. No automatic label allocation.
    // Metadata is copied, or transferred if given rvalue vectors.
    BoundSegment(std::shared_ptr<const MemoryIndex> index,
                 std::vector<OffsetEntry> offsets,std::vector<size_t> labels);
    BoundSegment(const BoundSegment&) = delete;
    BoundSegment& operator=(const BoundSegment&) = delete;

    const MemoryIndex& index() const noexcept { return *index_; }
    size_t size() const noexcept { return offsets_.size(); }
    std::span<const OffsetEntry> offsets() const noexcept { return offsets_; }
    std::span<const size_t> labels() const noexcept { return labels_; }

    // Build generation-local eligibility for recyclable labels. Segments
    // and rows MUST be in chronological admission order for each label.
    // The newest occurrence claims its slot even when source visibility
    // excludes it, so an older occupant can never be exposed by deletion.
    // Source masks, if supplied, use the existing VisibilityMask contract.
    // Returns owned words (one mask per segment); callers retain them and
    // make spans for search/compaction. Cache per immutable generation,
    // not per query. Raw search/merge below still accept explicit masks.
    // Do not compact a subset using masks that would expose a predecessor
    // in the surviving list. Source tombstone/undelete policy is external.
    static std::vector<std::vector<uint64_t>> current_label_masks(
        std::span<const BoundSegment* const> segments,
        std::span<const VisibilityMask> source_visibility = {});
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
    // allocator overhead, and input residency. Metadata is 44 bytes/row.
    // The usual numerical Structural/Full and residency policies apply.
    static BoundSegment map_bundle(const std::filesystem::path& directory,
                                   size_t max_payload_bytes,size_t max_metadata_bytes,
                                   ResidencyPolicy residency = ResidencyPolicy::LockCoarse,
                                   ValidationPolicy validation = ValidationPolicy::Structural);

    // Metadata-only traversal of a previously admitted immutable bundle.
    // Bind to the manifest's expected checksums and row count; do not
    // open or validate the numerical file. Callback side effects must be
    // provisional until the entire metadata checksum has been verified.
    static void visit_bundle_metadata(const std::filesystem::path& directory,
        size_t rows,uint64_t numerical_checksum,uint64_t metadata_checksum,
        const std::function<void(size_t,const OffsetEntry&)>& visit);

    // Same compatibility, lifetime, visibility and ordering as MemoryIndex.
    // Hits retain physical locators as well as a copy of the metadata.
    static std::vector<BoundSearchHit> search_segments(
        std::span<const BoundSegment* const> segments,
        std::span<const float> query, SearchOptions options,
        std::span<const VisibilityMask> visibility = {});

    // Competitive coarse eligibility, with immutable bound source
    // coordinates rather than numerical row locators. The caller supplies
    // the base generation masks (including latest-label eligibility).
    using SourceFilter=std::function<bool(size_t,const OffsetEntry&)>;
    static std::vector<BoundSearchHit> search_segments_filtered(
        std::span<const BoundSegment* const> segments,
        std::span<const float> query,SearchOptions options,
        std::span<const VisibilityMask> visibility,const SourceFilter& eligible);

    // Keep eligible encoded rows AND their associated offsets in the same
    // order, with original labels and all six OffsetEntry fields unchanged.
    // Unfiltered merge preserves even superseded rows. For filtered merge
    // the caller must establish safe visibility/undelete semantics.
    // Caller must ensure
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
