// Experimental snapshot admission and exact same-build retrieval round trips.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE snapshot audit requires precise arithmetic
#endif
#include "hnswlib/hare/hare_memory_index.h"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace hnswlib::hare;

void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
void compare(const std::vector<SearchHit>& a,const std::vector<SearchHit>& b) {
    require(a.size()==b.size(),"snapshot hit count");
    for (size_t i=0;i<a.size();++i)
        require(a[i].row==b[i].row &&
                std::bit_cast<uint32_t>(a[i].distance)==std::bit_cast<uint32_t>(b[i].distance),
                "snapshot changed retrieval result");
}
uint64_t get(const std::string& s,size_t offset,size_t n) {
    uint64_t v=0;
    for (size_t i=0;i<n;++i) v|=uint64_t(static_cast<unsigned char>(s.at(offset+i)))<<(8*i);
    return v;
}
void put(std::string& s,size_t offset,uint64_t v,size_t n) {
    for (size_t i=0;i<n;++i) s.at(offset+i)=static_cast<char>((v>>(8*i))&255u);
}
uint64_t checksum(const std::string& s) {
    uint64_t value=0xcbf29ce484222325ull;
    for (size_t i=0;i<s.size()-8;++i)
        value=(value^static_cast<unsigned char>(s[i]))*0x100000001b3ull;
    return value;
}
void repair_checksum(std::string& s) { put(s,s.size()-8,checksum(s),8); }
std::string snapshot(const MemoryIndex& index) {
    std::ostringstream out(std::ios::binary);
    index.save_snapshot(out);
    return out.str();
}
MemoryIndex open(const std::string& bytes,size_t limit) {
    std::istringstream in(bytes,std::ios::binary);
    return MemoryIndex::load_snapshot(in,limit);
}
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::length_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid snapshot accepted");
}

size_t audit() {
    size_t searches=0;
    std::mt19937 rng(20261227u);
    for (size_t d : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            for (size_t n : {size_t(0),size_t(1),size_t(15),size_t(16),size_t(17),
                             size_t(33),size_t(65)}) {
                const IndexSpec spec{d,bits,uint32_t(20261223u+bits)};
                std::vector<float> q(d);
                for (auto& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
                std::vector<float> zero(d,0);
                const std::vector<SearchOptions> opts{{1,1},{5,13},{3,n+3,ScorePolicy::Relaxed},
                                                      {5,13,ScorePolicy::Relaxed}};
                std::vector<std::vector<SearchHit>> expected;
                std::string bytes;
                const size_t payload=n*(d/8+16+d*bits/8);
                {
                    std::vector<float> rows(n*d);
                    for (auto& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
                    if (n>1) std::copy_n(rows.begin(),d,rows.begin()+d);
                    const MemoryIndex index(spec,rows);
                    for (size_t i=0;i<opts.size();++i)
                        expected.push_back(index.search(i==3?zero:q,opts[i]));
                    bytes=snapshot(index);
                } // source embeddings and index are gone before opening
                require(bytes.size()==72+payload && bytes.substr(0,8)=="HARESNAP",
                        "snapshot size or magic");
                require(get(bytes,8,4)==1 && get(bytes,12,4)==64 &&
                        get(bytes,16,4)==d && get(bytes,20,4)==bits &&
                        get(bytes,24,4)==spec.transform_seed && get(bytes,28,4)==1 &&
                        get(bytes,32,4)==1 && get(bytes,36,4)==1 &&
                        get(bytes,40,8)==n && get(bytes,48,8)==payload &&
                        get(bytes,56,8)==0,"snapshot header contract");
                require(get(bytes,bytes.size()-8,8)==checksum(bytes),"snapshot checksum contract");
                auto index=open(bytes,payload);
                require(index.size()==n && index.payload_bytes()==payload &&
                        index.spec().dimension==d && index.spec().residual_bits==bits &&
                        index.spec().transform_seed==spec.transform_seed,"reopened metadata");
                require(snapshot(index)==bytes,"snapshot bytes changed after reload");
                for (size_t i=0;i<opts.size();++i) {
                    compare(index.search(i==3?zero:q,opts[i]),expected[i]);
                    ++searches;
                }
            }
        }
    }
    return searches;
}

void invalid() {
    constexpr size_t d=32,n=17;
    const IndexSpec spec{d,6,42};
    const std::vector<float> rows(n*d,0.25f);
    const MemoryIndex index(spec,rows);
    const auto bytes=snapshot(index);
    const size_t limit=index.payload_bytes();
    auto bad=[&](std::string s) { reject([&]{ (void)open(s,limit); }); };
    reject([&]{ (void)open(bytes,limit-1); });
    for (size_t cut : {size_t(0),size_t(7),size_t(63),size_t(64),bytes.size()-1})
        bad(bytes.substr(0,cut));
    bad(bytes+"X");
    // All supported IDs and reserved bytes must be validated, even when
    // the checksum matches. Also reject malformed dimensions and lengths.
    for (size_t off : {size_t(0),size_t(8),size_t(12),size_t(16),size_t(20),
                       size_t(28),size_t(32),size_t(36),size_t(48),size_t(56)}) {
        auto copy=bytes;
        copy[off]^=char(0x40);
        repair_checksum(copy);
        bad(copy);
    }
    {
        auto copy=bytes;
        put(copy,40,std::numeric_limits<uint64_t>::max(),8);
        repair_checksum(copy);
        reject([&]{ (void)open(copy,std::numeric_limits<size_t>::max()); });
    }
    // A coherent but false payload declaration must not trigger allocation.
    {
        auto copy=bytes;
        put(copy,40,1000000000ull,8);
        put(copy,48,1000000000ull*(d/8+16+d*6/8),8);
        repair_checksum(copy);
        reject([&]{ (void)open(copy,std::numeric_limits<size_t>::max()); });
    }
    const size_t signs=64, norms=signs+n*d/8, alphas=norms+4*n, residuals=alphas+4*n;
    for (size_t off : {signs,norms,alphas,residuals,bytes.size()-1,size_t(24)}) {
        auto copy=bytes;
        copy[off]^=1;
        bad(copy); // checksum covers every section, including the seed
    }
    // Repair the checksum to exercise semantic factor admission.
    for (size_t off : {norms,alphas,residuals,residuals+4}) {
        for (uint32_t pattern : {0x7f800000u,0x7fc00000u}) {
            auto copy=bytes;
            put(copy,off,pattern,4); repair_checksum(copy); bad(copy);
        }
    }
    for (size_t off : {norms,alphas,residuals}) {
        auto copy=bytes;
        put(copy,off,0xbf800000u,4); repair_checksum(copy); bad(copy);
    }
    {
        auto copy=bytes; // adjusted alpha need only be finite
        put(copy,residuals+4,0xbf800000u,4); repair_checksum(copy);
        require(open(copy,limit).size()==n,"negative adjusted alpha incorrectly rejected");
    }
    std::istringstream displaced(bytes,std::ios::binary);
    displaced.seekg(1);
    reject([&]{ (void)MemoryIndex::load_snapshot(displaced,limit); });
    std::ostringstream failed(std::ios::binary);
    failed.setstate(std::ios::badbit);
    reject([&]{ index.save_snapshot(failed); });
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::random_device rng;
        for (unsigned i=0;i<64;++i) {
            auto p=std::filesystem::temp_directory_path()/
                ("schmate-hare-snapshot-"+std::to_string(rng())+"-"+std::to_string(i));
            if (std::filesystem::create_directory(p)) { path=std::move(p); return; }
        }
        throw std::runtime_error("could not create snapshot test directory");
    }
    ~TempDir() { std::error_code ec; std::filesystem::remove_all(path,ec); }
};
void disk_reopen() {
    const TempDir tmp;
    const auto path=tmp.path/"index.hare";
    const IndexSpec spec{1024,6,20261223u};
    const std::vector<float> query(spec.dimension,0.03125f);
    std::vector<SearchHit> expected;
    size_t limit=0;
    {
        std::vector<float> rows(33*spec.dimension);
        for (size_t i=0;i<rows.size();++i) rows[i]=float(int(i%17)-8)/32.0f;
        const MemoryIndex index(spec,rows);
        expected=index.search(query,{10,20});
        limit=index.payload_bytes();
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        index.save_snapshot(out);
        out.close();
        require(bool(out),"file close failed");
    }
    require(std::filesystem::file_size(path)==72+limit,"file size contract");
    auto index=[&] {
        std::ifstream in(path,std::ios::binary);
        return MemoryIndex::load_snapshot(in,limit);
    }();
    require(std::filesystem::remove(path),"could not remove test snapshot");
    compare(index.search(query,{10,20}),expected); // owns data after file closure/removal
}
} // namespace

int main() {
    try {
        const auto n=audit();
        invalid();
        disk_reopen();
        std::cout << "HARE snapshot: " << n
                  << " exact retrieval round trips; header, checksum, budgets, corruption and disk reopen passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE snapshot test: " << e.what() << '\n';
        return 1;
    }
}
