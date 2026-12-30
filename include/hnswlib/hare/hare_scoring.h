#pragma once
// Internal Phase II boundary for squared-L2 coarse scoring.
// Not a persistent format, encoder, or search policy.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include "hare_lut4_u8.h"

namespace hnswlib::hare {

enum class ScorePolicy { Precise, Relaxed };

// Borrowed, immutable T16 view of already validated arrays. Full blocks
// are group-major; the final incomplete block is vector-major. Factors
// must be aligned native binary32. Owner must outlive every use.
struct CoarseView {
    size_t dimension;
    std::span<const uint8_t> signs;
    std::span<const float> norms, alphas;
    size_t size() const noexcept { return norms.size(); }
    void copy_prefix(size_t row, std::span<uint8_t> out) const;
};

// Owns a temporary T16 scan batch, packed once from contiguous RDH2 coarse
// prefixes in original ID order. No residuals or record markers are retained.
// The caller must supply records encoded with the same Hadamard rotation
// (including seed) as the query. Markers do not establish that provenance.
class CoarseBatch {
    size_t dim_;
    std::vector<uint8_t> signs_;
    std::vector<float> norms_, alphas_;
    friend class PreparedQuery;
    friend class MemoryIndex; // validated snapshot import/export and encoded consolidation
public:
    CoarseBatch(size_t dim, std::span<const uint8_t> prefixes);
    size_t dimension() const noexcept { return dim_; }
    size_t size() const noexcept { return norms_.size(); }
    CoarseView view() const noexcept { return {dim_,signs_,norms_,alphas_}; }
    // Recover one original RDH2 prefix for the existing residual estimator.
    // Caller owns scratch of exactly dimension()/8 + 16 bytes.
    void copy_prefix(size_t row, std::span<uint8_t> out) const;
    size_t payload_bytes() const noexcept {
        return signs_.size() + (norms_.size() + alphas_.size()) * sizeof(float);
    }
};

// Owns the QU8 LUT and query norm, independent of the encoded input lifetime.
// Both inputs use the established native in-memory codec layout. This first
// boundary supports power-of-two D in [8,32768] and squared L2, not IP scoring.
// No rotation, normalization, allocation of output, selection or reranking.
class PreparedQuery {
    size_t dim_;
    hare_probe::CoarseLut4U8 lut_;
    float norm_;
public:
    PreparedQuery(size_t dim, std::span<const uint8_t> encoded_query);
    size_t dimension() const noexcept { return dim_; }
    size_t table_bytes() const noexcept { return lut_.table_bytes(); }

    // One score per batch row, lower is better (approximate, may be negative).
    // Empty batches are valid. Output size must exactly match batch size.
    // On exception, output is unspecified; do not rank a failed score array.
    // Concurrent calls may share immutable query/batch with separate outputs.
    void score(const CoarseBatch& batch, std::span<float> out,
               ScorePolicy policy = ScorePolicy::Precise) const;
    // Same kernel for an already validated borrowed view (including mmap).
    void score(CoarseView batch, std::span<float> out,
               ScorePolicy policy = ScorePolicy::Precise) const;
};

} // namespace hnswlib::hare
