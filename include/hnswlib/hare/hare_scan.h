#pragma once
// Internal Phase I scanner interface, not a persistent representation or public API.
// Each score policy has a separately compiled entry point; validated inputs only.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "hare_lut8_blocks.h"

namespace hare_lab {

enum class Kernel {
    U4Checked, U4, U4F32, U4F32Rank, L4Single, L4Pair, L4PairF32, L4PairU8,
    F32D1024U2, F32D1024U4, F32D1024U8, F32D1024U16,
    F32D1024B2, F32D1024B4, F32D1024B8,
    F32HalfSelect, F32HalfXor, S16U4, S16U8, S8U4, S8U8,
    S8B4, S8B8, S8B16, S8T4, S8T8, S8T16, S8T32,
    S8T8N, S8T16N, S8T32N, S16B8, S16T8,
    S8T16Loop, S8T16LoopN, QU8T16Loop, QU8T16Neon
};
struct TableView {
    const double* f64 = nullptr;
    const float* f32 = nullptr;
    const uint8_t* u8 = nullptr;
    const int16_t* s16 = nullptr;
    const int8_t* s8 = nullptr;
    hare_blocks::View packed{};
    double offset = 0.0, step = 0.0;
    float query_norm = 0.0f;
};
using Scan = void (*)(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_precise(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_fma(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_relaxed(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_fast(Kernel, const uint8_t*, size_t, size_t, TableView, float*);
void scan_omp_simd(Kernel, const uint8_t*, size_t, size_t, TableView, float*);

namespace {
inline float read_float(const uint8_t* p) {
    float x;
    std::memcpy(&x, p, sizeof(x));
    return x;
}
} // namespace
} // namespace hare_lab
