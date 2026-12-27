#include "hnswlib/hare_config.h"
#include <iostream>
#include <stdexcept>
#include <string>
using namespace hnswlib;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static bool valid(const HareConfig& c, size_t dim=1024, size_t n=5000, size_t k=10) {
    try { validate_hare_config(c, dim, n, k); return true; }
    catch (const std::invalid_argument&) { return false; }
}
int main() {
    try {
        size_t tested=0, accepted=0;
        for (unsigned r=2; r<=6; ++r)
        for (unsigned l=0; l<5; ++l)
        for (unsigned h=0; h<8; ++h)
        for (unsigned p=0; p<2; ++p)
        for (unsigned s=0; s<2; ++s) {
            HareConfig c;
            c.residual=static_cast<HareResidual>(r);
            c.layout=static_cast<HareLayout>(l);
            c.kernel=static_cast<HareKernel>(h);
            c.precision=static_cast<HarePrecision>(p);
            c.search=static_cast<HareSearch>(s);
            // Independent compatibility oracle based on the enum contract.
            const bool expected = s==0 ? (l==0 && h==0 && p==0)
                : ((l<2 || (l==2 && h==5) || (l==3 && h==6) || (l==4 && h==7))
                   && (h!=0 || p==0));
            check(valid(c)==expected, "configuration matrix mismatch");
            ++tested;
            accepted+=expected;
        }
        HareConfig c;
        check(valid(c), "default rejected");
        for (size_t d : {size_t(1),size_t(128),size_t(1024),size_t(4096)})
            check(valid(c,d), "power-of-two dimension rejected");
        for (size_t d : {size_t(3),size_t(384),size_t(1023)})
            check(!valid(c,d), "non-power-of-two dimension accepted");
        for (size_t count : {size_t(0),size_t(9),size_t(5001)}) {
            c.candidates=count; check(!valid(c), "invalid candidate count accepted");
        }
        for (size_t count : {size_t(10),size_t(5000)}) {
            c.candidates=count; check(valid(c), "candidate boundary rejected");
        }
        c=HareConfig{}; c.residual=static_cast<HareResidual>(1); check(!valid(c), "invalid residual");
        c=HareConfig{}; c.residual=static_cast<HareResidual>(7); check(!valid(c), "invalid residual");
        c=HareConfig{}; c.layout=static_cast<HareLayout>(255); check(!valid(c), "invalid layout");
        c=HareConfig{}; c.kernel=static_cast<HareKernel>(255); check(!valid(c), "invalid kernel");
        c=HareConfig{}; c.precision=static_cast<HarePrecision>(255); check(!valid(c), "invalid precision");
        c=HareConfig{}; c.search=static_cast<HareSearch>(255); check(!valid(c), "invalid search");
        const unsigned widths[]={0,4,8,8,8,8,8,8};
        const unsigned unrolls[]={1,1,1,4,8,1,1,1};
        const unsigned blocks[]={1,1,1,1,1,4,8,16};
        const char* names[]={"scalar","lut4","lut8","lut8-u4","lut8-u8","lut8-b4","lut8-b8","lut8-b16"};
        for(unsigned i=0;i<8;++i) {
            auto h=static_cast<HareKernel>(i);
            check(hare_lut_width(h)==widths[i], "width mapping");
            check(hare_unroll(h)==unrolls[i], "unroll mapping");
            check(hare_block(h)==blocks[i], "block mapping");
            check(std::string(hare_kernel_name(h))==names[i], "kernel name");
        }
        const unsigned transpose[]={1,1,4,8,16};
        const char* layouts[]={"interleaved","split","transpose4","transpose8","transpose16"};
        for(unsigned i=0;i<5;++i) {
            auto l=static_cast<HareLayout>(i);
            check(hare_transpose(l)==transpose[i], "transpose mapping");
            check(std::string(hare_layout_name(l))==layouts[i], "layout name");
        }
        std::cout << "HARE config matrix: " << tested << " tested, " << accepted
                  << " accepted, " << tested-accepted << " rejected; boundary and mapping checks passed\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr << "HARE config test: " << e.what() << '\n';
        return 1;
    }
}
