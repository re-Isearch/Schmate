// Standalone consumer of the extracted scanner archive. No model or IB linkage.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error The independent HARE audit must retain precise arithmetic
#endif
#include "hare_kernel_audit.h"
#include "hare_lut4_u8_test.h"

int main() {
    try {
        hare_lab::run_qu8_audit();
        const auto checked = hare_probe::self_test_coarse_u8();
        std::cout << "HARE library: " << checked << " QU8 builder/reference checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE library test: " << e.what() << '\n';
        return 1;
    }
}
