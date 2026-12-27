#pragma once
// Internal, immutable, graph-free HARE reference index.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <iosfwd>
#include <span>
#include <vector>
#include "hare_scoring.h"

namespace hnswlib::hare {

struct IndexSpec {
    size_t dimension;
    unsigned residual_bits;
    uint32_t transform_seed;
};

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
// representation, never the input embeddings. Uses one existing seeded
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

    // Experimental HARESNAP v1. Caller supplies a fresh binary output stream
    // or a stable seekable binary input at position zero. The load limit is
    // mandatory and counts encoded payload only, not RSS. No re-encoding.
    // These functions do not publish, replace, lock or fsync files.
    void save_snapshot(std::ostream& out) const;
    static MemoryIndex load_snapshot(std::istream& in, size_t max_payload_bytes);

    // Require 1 <= k <= candidates. Both counts are capped at corpus size.
    // Return min(k,size()) refined hits ordered by (distance,row).
    // Empty corpus is valid. Invalid inputs throw; no partial result escapes.
    std::vector<SearchHit> search(std::span<const float> query,
                                  SearchOptions options) const;
};

} // namespace hnswlib::hare
