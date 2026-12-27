#pragma once
// Shared test adapter; independent of benchmark CLI and model/IB code.
#include <iostream>
#include "hnswlib/hare/hare_scan.h"
#include "hnswlib/hare/hare_neon_lut4.h"
#include "hare_neon_audit.h"

namespace hare_lab {
inline void run_qu8_audit() {
    const auto counts=hare_audit::verify_qu8(
        hare_blocks::pack<16>,
        [](bool relaxed, hare_blocks::View view, size_t n, size_t bytes,
           const uint8_t* table, double offset, double step, float qnorm, float* out) {
            TableView t;
            t.packed=view; t.u8=table; t.offset=offset; t.step=step; t.query_norm=qnorm;
            // Deliberately pass no original record buffer to the packed scan.
            (relaxed ? scan_relaxed : scan_precise)(Kernel::QU8T16Neon,nullptr,n,bytes,t,out);
        });
    std::cerr << "HARE QU8 audit passed; path="
              << (HARE_LAB_HAS_NEON ? "native NEON + large-D fallback" : "portable fallback only")
              << "; scans=" << counts.scans << "; exact scores=" << counts.scores
              << "; packed sign bytes=" << counts.sign_bytes
              << "; packed factors=" << counts.factors << "; guards=" << counts.guards << '\n';
}
} // namespace hare_lab
