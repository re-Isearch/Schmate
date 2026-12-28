#pragma once
// Shared internal row-selection contract for numerical and metadata compaction.
#include "hare_memory_index.h"
#include <bit>
#include <stdexcept>

namespace hnswlib::hare::detail {

inline void check_visibility_list(std::span<const VisibilityMask> masks,size_t segments) {
    if (!masks.empty() && masks.size()!=segments)
        throw std::invalid_argument("HARE visibility list length mismatch");
}

inline VisibilityMask mask_at(std::span<const VisibilityMask> masks,size_t segment) {
    return masks.empty()?VisibilityMask{}:masks[segment];
}
inline bool row_eligible(VisibilityMask mask,size_t row) noexcept {
    return mask.empty() || ((mask[row/64]>>(row%64))&uint64_t{1});
}
inline size_t checked_eligible(VisibilityMask mask,size_t n) {
    if (mask.empty()) return n;
    if (mask.size()!=n/64+size_t(n%64!=0))
        throw std::invalid_argument("HARE visibility mask length mismatch");
    if (n%64 && (mask.back()>>(n%64)))
        throw std::invalid_argument("HARE visibility mask has nonzero padding bits");
    size_t count=0;
    for (uint64_t word : mask) count+=std::popcount(word);
    return count;
}

// Caller has validated the mask and keeps it immutable. Enumerate
// contiguous eligible runs in original row order, including bulk copies.
template<class CopyRun>
void for_each_eligible_run(VisibilityMask mask,size_t n,CopyRun&& copy_run) {
    if (mask.empty()) {
        if (n) copy_run(size_t{0},n);
        return;
    }
    size_t row=0;
    while (row<n) {
        if (!row_eligible(mask,row)) { ++row; continue; }
        const size_t first=row++;
        while (row<n && row_eligible(mask,row)) ++row;
        copy_run(first,row-first);
    }
}

} // namespace hnswlib::hare::detail
