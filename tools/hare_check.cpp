// Explicit full diagnostic, not part of normal mapped startup.
#include "hnswlib/hare/hare_memory_index.h"
#include <iostream>
#include <limits>
#include <stdexcept>

int main(int argc,char** argv) {
    if (argc!=2) {
        std::cerr << "usage: hare_check <snapshot.hare>\n";
        return 2;
    }
    try {
        using namespace hnswlib::hare;
        const auto index=MemoryIndex::map_snapshot(argv[1],
            std::numeric_limits<size_t>::max(),ResidencyPolicy::Pageable,ValidationPolicy::Full);
        const auto spec=index.spec();
        std::cout << "HARESNAP-LE v2: full validation passed\n"
                  << "dimension=" << spec.dimension << "\n"
                  << "residual_bits=" << spec.residual_bits << "\n"
                  << "transform_seed=" << spec.transform_seed << "\n"
                  << "rows=" << index.size() << "\n"
                  << "coarse_bytes=" << index.size()*(spec.dimension/8+8) << "\n"
                  << "residual_bytes=" << index.size()*(8+spec.dimension*spec.residual_bits/8) << "\n"
                  << "payload_bytes=" << index.payload_bytes() << "\n"
                  << "checksum=verified\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "hare_check: " << e.what() << '\n';
        return 1;
    }
}
