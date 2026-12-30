// The sidecar-facing adapter and all validation stay in a precise TU.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE scoring preparation and validation require precise arithmetic
#endif
#include "hnswlib/hare/hare_scoring.h"
#include "hnswlib/hare/hare_scan.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace hnswlib::hare {
namespace {
// Existing research codec markers (space_rabitq{,_dense}.h), NOT new tags.
constexpr uint32_t query_marker = 0x31514251u; // QBQ1
constexpr uint32_t coarse_marker = 0x32484452u; // RDH2
constexpr uint32_t base_marker = 0x31514244u; // DBQ1

template<class T> T load(const uint8_t* p) {
    T v;
    std::memcpy(&v,p,sizeof(v));
    return v;
}

size_t checked_dimension(size_t dim) {
    if (dim < 8 || dim > 32768 || (dim & (dim-1)) != 0)
        throw std::invalid_argument("HARE scoring requires power-of-two D in [8,32768]");
    return dim;
}

bool valid_factor(float value) {
    return std::isfinite(value) && value >= 0.0f;
}

const uint8_t* checked_query(size_t dim, std::span<const uint8_t> query) {
    if (query.size() != 8 + dim*sizeof(float))
        throw std::invalid_argument("HARE encoded query size mismatch");
    if (load<uint32_t>(query.data()) != query_marker ||
        !valid_factor(load<float>(query.data()+4)))
        throw std::invalid_argument("HARE encoded query marker or norm invalid");
    // The existing precise LUT builder checks every rotated coordinate.
    return query.data();
}
} // namespace

CoarseBatch::CoarseBatch(size_t dim, std::span<const uint8_t> prefixes)
    : dim_(checked_dimension(dim)) {
    const size_t bytes = dim_/8, stride = bytes+16;
    if (prefixes.size() % stride != 0)
        throw std::invalid_argument("HARE coarse prefix size mismatch");
    const size_t n = prefixes.size()/stride;
    for (size_t i=0; i<n; ++i) {
        const auto* row = prefixes.data()+i*stride;
        if (load<uint32_t>(row) != coarse_marker ||
            load<uint32_t>(row+4) != base_marker ||
            !valid_factor(load<float>(row+8+bytes)) ||
            !valid_factor(load<float>(row+12+bytes)))
            throw std::invalid_argument("HARE coarse prefix marker or factor invalid");
    }
    // Reuse Phase I packing, including the unpadded vector-major tail.
    auto packed = hare_blocks::pack<16>(prefixes.data(),n,bytes);
    signs_ = std::move(packed.signs);
    norms_ = std::move(packed.norms);
    alphas_ = std::move(packed.alphas);
}

void CoarseBatch::copy_prefix(size_t row, std::span<uint8_t> out) const {
    view().copy_prefix(row,out);
}

void CoarseView::copy_prefix(size_t row, std::span<uint8_t> out) const {
    const size_t bytes=checked_dimension(dimension)/8, n=size();
    if (n>std::numeric_limits<size_t>::max()/bytes ||
        out.size()!=bytes+16 || alphas.size()!=n || signs.size()!=n*bytes)
        throw std::invalid_argument("HARE coarse prefix output shape mismatch");
    if (row>=n) throw std::out_of_range("HARE coarse row out of range");
    std::memcpy(out.data(),&coarse_marker,sizeof(coarse_marker));
    std::memcpy(out.data()+4,&base_marker,sizeof(base_marker));
    const size_t full=n/16*16;
    if (row<full) {
        const size_t start=(row/16)*16*bytes;
        for (size_t g=0;g<bytes;++g)
            out[8+g]=signs[start+16*g+row%16];
    } else {
        std::memcpy(out.data()+8,signs.data()+row*bytes,bytes);
    }
    std::memcpy(out.data()+8+bytes,&norms[row],sizeof(float));
    std::memcpy(out.data()+12+bytes,&alphas[row],sizeof(float));
}

PreparedQuery::PreparedQuery(size_t dim, std::span<const uint8_t> query)
    : dim_(checked_dimension(dim)),
      lut_(checked_query(dim_,query),dim_),
      norm_(load<float>(query.data()+4)) {}

void PreparedQuery::score(const CoarseBatch& batch, std::span<float> out,
                          ScorePolicy policy) const {
    score(batch.view(),out,policy);
}

void PreparedQuery::score(CoarseView batch, std::span<float> out,
                          ScorePolicy policy) const {
    hare_lab::Scan scan;
    switch (policy) {
        case ScorePolicy::Precise: scan=hare_lab::scan_precise; break;
        case ScorePolicy::Relaxed: scan=hare_lab::scan_relaxed; break;
        default: throw std::invalid_argument("invalid HARE scoring policy");
    }
    if (batch.dimension!=dim_ || out.size()!=batch.size())
        throw std::invalid_argument("HARE score shape mismatch");
    const size_t bytes=dim_/8, n=batch.size();
    // Reject inconsistent state (e.g. a moved-from prepared query).
    if (n>std::numeric_limits<size_t>::max()/bytes ||
        lut_.table_bytes()!=bytes*32 || batch.alphas.size()!=n ||
        batch.signs.size()!=n*bytes)
        throw std::invalid_argument("HARE score buffer shape mismatch");
    if (!n) return;
    hare_lab::TableView table;
    table.u8=lut_.entries();
    table.offset=lut_.offset();
    table.step=lut_.step();
    table.query_norm=norm_;
    table.packed={batch.signs.data(),batch.norms.data(),batch.alphas.data()};
    // Select the native register lookup when available; the existing entry
    // point handles non-NEON, large dimensions and unpadded tails portably.
    scan(hare_lab::Kernel::QU8T16Neon,nullptr,n,bytes,table,out.data());
    for (float value : out)
        if (!std::isfinite(value))
            throw std::overflow_error("nonfinite HARE coarse score");
}

} // namespace hnswlib::hare
