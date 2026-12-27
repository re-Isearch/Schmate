#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace hnswlib {

// Research configuration values, NOT serialized format identifiers.
enum class HareResidual : uint8_t { R2=2, R3=3, R4=4, R5=5, R6=6 };
enum class HareLayout : uint8_t { Interleaved=0, Split=1, Transposed4=2, Transposed8=3, Transposed16=4 };
enum class HareKernel : uint8_t { Scalar=0, LUT4=1, LUT8=2, LUT8_U4=3, LUT8_U8=4, LUT8_B4=5, LUT8_B8=6, LUT8_B16=7 };
enum class HarePrecision : uint8_t { FP64=0, FP32=1 };
enum class HareSearch : uint8_t { Exhaustive=0, TwoStage=1 };

struct HareConfig {
    HareResidual residual = HareResidual::R5;
    HareLayout layout = HareLayout::Split;
    HareKernel kernel = HareKernel::LUT8_U4;
    HarePrecision precision = HarePrecision::FP64;
    HareSearch search = HareSearch::TwoStage;
    size_t candidates = 200;
    uint32_t seed = 20261223;
};

inline unsigned hare_lut_width(HareKernel k) {
    switch (k) {
        case HareKernel::Scalar: return 0;
        case HareKernel::LUT4: return 4;
        case HareKernel::LUT8: case HareKernel::LUT8_U4: case HareKernel::LUT8_U8:
        case HareKernel::LUT8_B4: case HareKernel::LUT8_B8: case HareKernel::LUT8_B16: return 8;
    }
    throw std::invalid_argument("invalid HARE kernel");
}
inline unsigned hare_unroll(HareKernel k) {
    return k == HareKernel::LUT8_U4 ? 4 : k == HareKernel::LUT8_U8 ? 8 : 1;
}
inline unsigned hare_block(HareKernel k) {
    return k == HareKernel::LUT8_B4 ? 4 : k == HareKernel::LUT8_B8 ? 8 : k == HareKernel::LUT8_B16 ? 16 : 1;
}
inline unsigned hare_transpose(HareLayout l) {
    switch (l) {
        case HareLayout::Interleaved: case HareLayout::Split: return 1;
        case HareLayout::Transposed4: return 4;
        case HareLayout::Transposed8: return 8;
        case HareLayout::Transposed16: return 16;
    }
    throw std::invalid_argument("invalid HARE layout");
}
inline void validate_hare_config(const HareConfig& c, size_t dim=0, size_t n=0, size_t k=0) {
    const unsigned bits = static_cast<unsigned>(c.residual);
    if (bits < 2 || bits > 6) throw std::invalid_argument("invalid HARE residual depth");
    const unsigned width = hare_lut_width(c.kernel);
    const unsigned trans = hare_transpose(c.layout);
    if (c.precision != HarePrecision::FP32 && c.precision != HarePrecision::FP64)
        throw std::invalid_argument("invalid HARE table precision");
    if (c.search != HareSearch::Exhaustive && c.search != HareSearch::TwoStage)
        throw std::invalid_argument("invalid HARE search strategy");
    if (trans != 1 && trans != hare_block(c.kernel))
        throw std::invalid_argument("HARE transpose and kernel block sizes must match");
    if (!width && c.precision == HarePrecision::FP32)
        throw std::invalid_argument("FP32 table precision requires a LUT");
    if (c.search == HareSearch::Exhaustive &&
        (c.kernel != HareKernel::Scalar || c.layout != HareLayout::Interleaved))
        throw std::invalid_argument("exhaustive research mode requires scalar interleaved configuration");
    if (c.search == HareSearch::TwoStage &&
        (!c.candidates || (k && c.candidates < k) || (n && c.candidates > n)))
        throw std::invalid_argument("HARE requires k <= candidates <= N");
    if (dim && (dim & (dim-1)))
        throw std::invalid_argument("HARE requires power-of-two dimensions");
}
inline const char* hare_kernel_name(HareKernel k) {
    switch (k) {
        case HareKernel::Scalar: return "scalar";
        case HareKernel::LUT4: return "lut4";
        case HareKernel::LUT8: return "lut8";
        case HareKernel::LUT8_U4: return "lut8-u4";
        case HareKernel::LUT8_U8: return "lut8-u8";
        case HareKernel::LUT8_B4: return "lut8-b4";
        case HareKernel::LUT8_B8: return "lut8-b8";
        case HareKernel::LUT8_B16: return "lut8-b16";
    }
    throw std::invalid_argument("invalid HARE kernel");
}
inline const char* hare_layout_name(HareLayout l) {
    switch (l) {
        case HareLayout::Interleaved: return "interleaved";
        case HareLayout::Split: return "split";
        case HareLayout::Transposed4: return "transpose4";
        case HareLayout::Transposed8: return "transpose8";
        case HareLayout::Transposed16: return "transpose16";
    }
    throw std::invalid_argument("invalid HARE layout");
}
} // namespace hnswlib
