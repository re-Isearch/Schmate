#pragma once
// Internal, immutable, graph-free HARE reference index.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <iosfwd>
#include <filesystem>
#include <functional>
#include <span>
#include <vector>
#include "hare_scoring.h"

namespace hnswlib::hare {

struct IndexSpec {
    size_t dimension;
    unsigned residual_bits;
    uint32_t transform_seed;
};

enum class ResidencyPolicy { LockCoarse, LockAll, Pageable };
enum class ValidationPolicy { Structural, Full };

// Optional caller-owned, immutable row eligibility bitmap. Bit r%64 in
// word r/64 corresponds to physical row r (1 = eligible). Empty means all
// rows eligible. Otherwise require ceil(segment.size()/64) words, with
// unused high bits zero. This is an in-memory interface, not a file format.
using VisibilityMask = std::span<const uint64_t>;

struct SearchOptions {
    size_t k;
    size_t candidates;
    ScorePolicy policy = ScorePolicy::Precise;
};

struct SearchHit {
    size_t row;       // local row ordinal, not an external document ID
    float distance;   // approximate squared L2; may be negative
};

struct SegmentSearchHit {
    size_t segment;   // position in the caller's ordered segment list
    size_t row;       // local row ordinal within that segment
    float distance;   // approximate squared L2; may be negative
};

// Builds from contiguous row-major FP32 embeddings. Owns only the encoded
// representation or a read-only file mapping, never the input embeddings. Uses one existing seeded
// Hadamard dense codec for corpus and query encoding; no implicit normalization.
// Immutable after construction; searches use separate call-local scratch.
// No graph, external IDs, deletion, model inference or IB integration.
class MemoryIndex {
    struct Impl;
    std::unique_ptr<const Impl> impl_;
    explicit MemoryIndex(std::unique_ptr<const Impl> impl);
    friend class EncodedBatchBuilder;
public:
    MemoryIndex(IndexSpec spec, std::span<const float> rows);
    ~MemoryIndex();
    MemoryIndex(const MemoryIndex&) = delete;
    MemoryIndex& operator=(const MemoryIndex&) = delete;

    IndexSpec spec() const noexcept;
    size_t size() const noexcept;
    // Packed signs/factors plus residual bytes only. Excludes transform cache,
    // vector capacity, construction temporaries and per-query scratch.
    size_t payload_bytes() const noexcept;
    // Exact packed payload and codec equality, including FP32 bit patterns.
    // Not an integrity check: validate mapped input before comparing.
    bool same_encoding(const MemoryIndex& other) const noexcept;

    // Experimental HARESNAP-LE v2. Caller supplies a fresh binary output
    // stream or stable seekable input at position zero. The owning reference
    // loader always verifies the checksum and all numerical factors.
    void save_snapshot(std::ostream& out) const;
    static MemoryIndex load_snapshot(std::istream& in, size_t max_payload_bytes);

    // POSIX publication into a trusted, stable directory. Write a new
    // owner-only sibling, fsync/close, validate, then atomically replace
    // the pathname. Before rename, failures leave an existing destination
    // untouched. No in-place edits, directory fsync or multi-writer ordering.
    // Full validation of the staged file is optional; creation always
    // writes the checksum. Reserved temporary basename prefix: .hare-publish-
    void publish_snapshot(const std::filesystem::path& path,
                          ValidationPolicy validation = ValidationPolicy::Structural) const;

    // Normal POSIX open: zero-copy read-only mapping, structural validation,
    // locked coarse pages. Lock failures throw; pageable is explicit opt-in.
    // The inode must remain immutable until the last mapping is destroyed.
    // No implicit migration, file replacement, fsync or source-ID binding.
    // Budget limits file payload bytes, NOT RSS or lock size.
    static MemoryIndex map_snapshot(const std::filesystem::path& path,
                                    size_t max_payload_bytes,
                                    ResidencyPolicy residency = ResidencyPolicy::LockCoarse,
                                    ValidationPolicy validation = ValidationPolicy::Structural);
    bool is_mapped() const noexcept;
    // Stored v2 trailer of this exact mapped inode, not a computed or
    // verified checksum. Throws for an owning index. For companion binding.
    uint64_t mapped_snapshot_checksum() const;
    // Logical prefix successfully passed to mlock; OS rounds to pages.
    size_t locked_prefix_bytes() const noexcept;

    // Require 1 <= k <= candidates. Both counts are capped at corpus size.
    // Return min(k,size()) refined hits ordered by (distance,row).
    // Empty corpus is valid. Invalid inputs throw; no partial result escapes.
    std::vector<SearchHit> search(std::span<const float> query,
                                  SearchOptions options) const;

    // One prepared query and one GLOBAL candidate budget over the ordered
    // concatenation of immutable segments. Require at least one non-null
    // segment (empty segments are allowed) and identical IndexSpec values;
    // the caller must also establish common model/preprocessing provenance.
    // The caller owns the list and keeps all segments alive for the call.
    // List positions are physical locators, not SIDs or stable generation IDs.
    // An empty visibility list means all rows eligible. Otherwise supply
    // exactly one VisibilityMask per segment, from the same immutable
    // visibility generation. The caller keeps all masks alive and unchanged.
    // Ineligible rows never enter the candidate heap or residual refinement.
    // Return min(k,eligible rows) hits ordered by (distance,segment,row).
    // Scratch: one largest-segment score array and min(C,eligible rows)
    // ranked records. Relaxed coarse arithmetic may differ with T16 tails;
    // fixed segmentation is deterministic, not necessarily merge-invariant.
    static std::vector<SegmentSearchHit> search_segments(
        std::span<const MemoryIndex* const> segments,
        std::span<const float> query, SearchOptions options,
        std::span<const VisibilityMask> visibility = {});

    // Query-local row eligibility, after immutable masks and only when
    // the row can enter the current best-C coarse heap. The predicate
    // sees physical locators, at most once per row, and must be stable for
    // the duration of this call. Rejected rows consume no C slots and
    // are never refined. Under stable eligibility this is equivalent to
    // intersecting visibility with the predicate over the entire corpus.
    // The number of calls is data/order dependent (worst case all rows).
    // No persistent visibility state or extra coarse scoring pass.
    using RowFilter=std::function<bool(size_t,size_t)>;
    static std::vector<SegmentSearchHit> search_segments_filtered(
        std::span<const MemoryIndex* const> segments,
        std::span<const float> query, SearchOptions options,
        std::span<const VisibilityMask> visibility,const RowFilter& eligible);

private:
    template<bool Filtered>
    static std::vector<SegmentSearchHit> search_segments_impl(
        std::span<const MemoryIndex* const> segments,
        std::span<const float> query,SearchOptions options,
        std::span<const VisibilityMask> visibility,const RowFilter& eligible);
public:
    // Out-of-place encoded consolidation, in segment-list/row order.
    // Same compatibility and caller provenance/lifetime contract as search.
    // The owning result contains every eligible input row, including
    // duplicates, in original segment/row order. Apply the same selection to
    // external metadata. Omitting visibility preserves every input row.
    // No original FP32 embeddings, inference, re-quantization or source edits.
    // Mapped sources receive full checksum and factor validation; all source
    // factors are checked before copying. The output payload must fit the
    // explicit budget (not a total RSS budget). The caller establishes the
    // visibility/metadata generation and coordinates publication; neither is
    // persisted by this primitive. Old readers remain valid.
    static MemoryIndex merge_segments(
        std::span<const MemoryIndex* const> segments, size_t max_payload_bytes,
        std::span<const VisibilityMask> visibility = {});
};

// Single-writer, bounded staging of already encoded rows. Append encodes
// once using a reusable codec; build packs the stored prefixes and copies
// residuals, never re-encodes FP32. Not a durable queue or search index.
// The byte budget counts the logical pending native code bytes (including
// the two prefix markers), NOT allocator capacity, scratch or peak RSS.
class EncodedBatchBuilder {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    EncodedBatchBuilder(IndexSpec spec,size_t max_staged_bytes);
    ~EncodedBatchBuilder();
    EncodedBatchBuilder(const EncodedBatchBuilder&) = delete;
    EncodedBatchBuilder& operator=(const EncodedBatchBuilder&) = delete;

    IndexSpec spec() const noexcept;
    size_t size() const noexcept;
    size_t staged_bytes() const noexcept;
    bool can_append() const noexcept;
    // Bad shape, nonfinite/overflowing coordinates, budget exhaustion or
    // allocation failure leave the previously staged rows unchanged.
    void append(std::span<const float> row);
    // Internal native RDH2/DBQ1 record boundary for encoded disk staging.
    // The caller establishes the same codec/transform provenance.
    size_t record_bytes() const noexcept;
    void encode_record(std::span<const float> row,std::span<uint8_t> record) const;
    void validate_record(std::span<const uint8_t> record) const;
    void append_encoded(std::span<const uint8_t> record);
    // Keep staging intact, including on failure, for a later flush retry.
    MemoryIndex build() const;
    // Release staged buffers; retain the codec and one-row scratch.
    void clear() noexcept;
};

} // namespace hnswlib::hare
