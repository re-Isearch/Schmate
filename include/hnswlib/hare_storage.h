#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hnswlib {

// Research-only coarse prefix layout: two markers, sign bytes, norm/alpha.
// Full blocks store group-major signs, lane-major factors, lane-major
// markers. Incomplete final blocks remain vector-major, without padding.
// Callers supply valid indices, widths, block sizes and allocated buffers.
inline void hare_store_coarse(uint8_t* base, size_t width, size_t n,
                              size_t i, size_t b, const uint8_t* src) {
    const size_t start = i - i % b;
    if (b == 1 || n - start < b) {
        std::memcpy(base + i * width, src, width);
        return;
    }
    const size_t signs = width - 16, lane = i % b;
    uint8_t* block = base + start * width;
    for (size_t g = 0; g < signs; ++g)
        block[g * b + lane] = src[8 + g];
    std::memcpy(block + signs * b + lane * 8, src + 8 + signs, 8);
    std::memcpy(block + (signs + 8) * b + lane * 8, src, 8);
}

// Return a direct pointer for vector-major records, or reconstruct one
// prefix in caller-owned scratch. No allocation, no residual copying.
inline const uint8_t* hare_coarse_record(const uint8_t* base, size_t width,
                                         size_t n, size_t i, size_t b,
                                         uint8_t* scratch) {
    const size_t start = i - i % b;
    if (b == 1 || n - start < b) return base + i * width;
    const size_t signs = width - 16, lane = i % b;
    const uint8_t* block = base + start * width;
    std::memcpy(scratch, block + (signs + 8) * b + lane * 8, 8);
    for (size_t g = 0; g < signs; ++g)
        scratch[8 + g] = block[g * b + lane];
    std::memcpy(scratch + 8 + signs, block + signs * b + lane * 8, 8);
    return scratch;
}
} // namespace hnswlib
