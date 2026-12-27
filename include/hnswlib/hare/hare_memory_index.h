#pragma once
// Internal, immutable, graph-free HARE reference index.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <iosfwd>
#include <filesystem>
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

struct SearchOptions {
    size_t k;
    size_t candidates;
    ScorePolicy policy = ScorePolicy::Precise;
};

struct SearchHit {
    size_t row;       // local row ordinal, not an external document ID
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
    // Logical prefix successfully passed to mlock; OS rounds to pages.
    size_t locked_prefix_bytes() const noexcept;

    // Require 1 <= k <= candidates. Both counts are capped at corpus size.
    // Return min(k,size()) refined hits ordered by (distance,row).
    // Empty corpus is valid. Invalid inputs throw; no partial result escapes.
    std::vector<SearchHit> search(std::span<const float> query,
                                  SearchOptions options) const;
};

} // namespace hnswlib::hare
