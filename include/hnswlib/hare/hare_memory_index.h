#pragma once
// Internal, immutable, graph-free HARE reference index. Not a file format.
#include <cstddef>
#include <cstdint>
#include <memory>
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
// No graph, IDs, deletion, persistence, model inference or IB integration.
class MemoryIndex {
    struct Impl;
    std::unique_ptr<const Impl> impl_;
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

    // Require 1 <= k <= candidates. Both counts are capped at corpus size.
    // Return min(k,size()) refined hits ordered by (distance,row).
    // Empty corpus is valid. Invalid inputs throw; no partial result escapes.
    std::vector<SearchHit> search(std::span<const float> query,
                                  SearchOptions options) const;
};

} // namespace hnswlib::hare
