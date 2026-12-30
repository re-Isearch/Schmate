// Experimental snapshot admission and exact same-build retrieval round trips.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE snapshot audit requires precise arithmetic
#endif
#include "hnswlib/hare/hare_memory_index.h"
#include <algorithm>
#include <array>
#include <memory>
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
#include <system_error>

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

// Stronger than comparing rankings: the entire canonical destination,
// including every factor, sign bit, residual code, and checksum, must equal
// the same-build monolithic encoding of the ordered original rows.
size_t merge_audit() {
    size_t comparisons=0;
    std::mt19937 rng(20261229u);
    for (size_t d : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            for (size_t n : {size_t(0),size_t(1),size_t(15),size_t(16),size_t(17),
                             size_t(33),size_t(65)}) {
                const IndexSpec spec{d,bits,20261223u+bits};
                std::vector<float> rows(n*d), q(d);
                for (auto& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
                for (auto& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
                if (n>1) std::copy_n(rows.begin(),d,rows.begin()+d);
                const MemoryIndex monolithic(spec,rows);
                const auto expected=snapshot(monolithic);
                const auto budget=monolithic.payload_bytes();
                for (const auto& pattern : {std::array<size_t,4>{0,1,16,17},
                                            std::array<size_t,4>{16,15,0,1},
                                            std::array<size_t,4>{15,16,17,0},
                                            std::array<size_t,4>{0,17,32,16}}) {
                    const auto merged=[&] {
                        std::vector<std::unique_ptr<MemoryIndex>> owners;
                        std::vector<const MemoryIndex*> list;
                        std::vector<std::string> before;
                        size_t start=0;
                        const auto add=[&](size_t count) {
                            owners.push_back(std::make_unique<MemoryIndex>(
                                spec,std::span<const float>(rows).subspan(start*d,count*d)));
                            list.push_back(owners.back().get());
                            before.push_back(snapshot(*list.back()));
                            start+=count;
                        };
                        for (size_t count : pattern) add(std::min(count,n-start));
                        add(n-start);
                        add(0);
                        auto verify_sources=[&] {
                            for (size_t i=0;i<list.size();++i)
                                require(snapshot(*list[i])==before[i],"merge modified source");
                        };
                        // Check sources after one successful consolidation;
                        // return a second owning merge after source destruction.
                        require(snapshot(MemoryIndex::merge_segments(list,budget))==expected,
                                "encoded merge changed canonical bytes");
                        verify_sources();
                        return MemoryIndex::merge_segments(list,budget);
                    }();
                    require(!merged.is_mapped() && merged.size()==n &&
                            merged.payload_bytes()==budget &&
                            snapshot(merged)==expected,"merged ownership or payload mismatch");
                    compare(merged.search(q,{5,13}),monolithic.search(q,{5,13}));
                    ++comparisons;
                }
            }
        }
    }
    return comparisons;
}

void merge_boundaries_and_invalid() {
    const IndexSpec spec{32,6,42};
    constexpr size_t n=65,d=32;
    std::mt19937 rng(93);
    std::vector<float> rows(n*d);
    for (auto& x : rows) x=float(int(rng()%1025)-512)/1024.0f;
    const auto view=std::span<const float>(rows);
    const MemoryIndex whole(spec,rows), empty(spec,{});
    const auto expected=snapshot(whole);
    const size_t budget=whole.payload_bytes();
    // Every possible two-segment boundary, including every T16 lane shift.
    for (size_t cut=0;cut<=n;++cut) {
        const MemoryIndex a(spec,view.first(cut*d)), b(spec,view.subspan(cut*d));
        const MemoryIndex* list[]{&empty,&a,&empty,&b};
        require(snapshot(MemoryIndex::merge_segments(list,budget))==expected,
                "encoded merge boundary bytes differ");
    }
    const MemoryIndex* single[]{&whole};
    reject([&]{ (void)MemoryIndex::merge_segments(single,budget-1); });
    require(snapshot(MemoryIndex::merge_segments(single,budget))==expected,
            "single segment merge bytes differ");
    reject([&]{ (void)MemoryIndex::merge_segments({},budget); });
    const MemoryIndex wrong_dim({16,6,42},{}), wrong_bits({32,5,42},{}),
                      wrong_seed({32,6,43},{});
    const MemoryIndex* null_first[]{nullptr,&whole};
    reject([&]{ (void)MemoryIndex::merge_segments(null_first,budget); });
    for (const auto* other : {static_cast<const MemoryIndex*>(nullptr),
                              &wrong_dim,&wrong_bits,&wrong_seed}) {
        const MemoryIndex* list[]{&whole,other};
        reject([&]{ (void)MemoryIndex::merge_segments(list,budget); });
    }
    const MemoryIndex* no_rows[]{&empty,&empty};
    require(snapshot(MemoryIndex::merge_segments(no_rows,0))==snapshot(empty),
            "empty merge budget");
    // Order and duplicates are intentional; consolidation is not deduplication.
    const MemoryIndex first(spec,view.first(17*d)), last(spec,view.subspan(17*d));
    std::vector<float> reordered(rows.begin()+17*d,rows.end());
    reordered.insert(reordered.end(),rows.begin(),rows.begin()+17*d);
    reordered.insert(reordered.end(),rows.begin(),rows.begin()+17*d);
    const MemoryIndex repeated(spec,reordered);
    const MemoryIndex* reversed[]{&last,&first,&first};
    require(snapshot(MemoryIndex::merge_segments(reversed,repeated.payload_bytes()))==
            snapshot(repeated),"merge lost order or repeated rows");
}

size_t filtered_merge_audit() {
    constexpr std::array<size_t,7> counts{0,17,63,64,65,1,0};
    constexpr size_t n=210;
    std::mt19937 rng(20261230u);
    size_t comparisons=0;
    for (size_t d : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            const IndexSpec spec{d,bits,20261223u+bits};
            std::vector<float> rows(n*d), q(d);
            for (float& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
            for (float& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
            std::vector<std::unique_ptr<MemoryIndex>> owners;
            std::vector<const MemoryIndex*> list;
            std::vector<std::string> before;
            size_t start=0;
            for (size_t count : counts) {
                owners.push_back(std::make_unique<MemoryIndex>(
                    spec,std::span<const float>(rows).subspan(start*d,count*d)));
                list.push_back(owners.back().get());
                before.push_back(snapshot(*list.back()));
                start+=count;
            }
            require(start==n,"filtered merge fixture row count");
            for (unsigned mode=0;mode<6;++mode) {
                std::vector<std::vector<uint64_t>> words(counts.size());
                std::vector<VisibilityMask> masks(counts.size());
                std::vector<float> retained;
                start=0;
                for (size_t si=0;si<counts.size();++si) {
                    const size_t count=counts[si];
                    const bool unmasked=mode==5 && si%2==0;
                    if (!unmasked) words[si].resize(count/64+size_t(count%64!=0));
                    for (size_t row=0;row<count;++row) {
                        const bool keep=unmasked || mode==0 ||
                            (mode==2 && row%2==1) ||
                            (mode==3 && (row%47>=5 && row%47<=39)) ||
                            ((mode==4 || mode==5) && row+1==count);
                        if (!keep) continue;
                        if (!unmasked) words[si][row/64]|=uint64_t{1}<<(row%64);
                        retained.insert(retained.end(),rows.begin()+(start+row)*d,
                                        rows.begin()+(start+row+1)*d);
                    }
                    masks[si]=words[si];
                    start+=count;
                }
                const MemoryIndex expected(spec,retained);
                const auto budget=expected.payload_bytes();
                if (budget)
                    reject([&]{ (void)MemoryIndex::merge_segments(list,budget-1,masks); });
                const auto merged=MemoryIndex::merge_segments(list,budget,masks);
                require(merged.payload_bytes()==budget &&
                        snapshot(merged)==snapshot(expected),"filtered merge canonical bytes differ");
                compare(merged.search(q,{5,13}),expected.search(q,{5,13}));
                for (size_t i=0;i<list.size();++i)
                    require(snapshot(*list[i])==before[i],"filtered merge changed source");
                ++comparisons;
            }
        }
    }
    return comparisons;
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
                require(get(bytes,8,4)==2 && get(bytes,12,4)==64 &&
                        get(bytes,16,4)==d && get(bytes,20,4)==bits &&
                        get(bytes,24,4)==spec.transform_seed && get(bytes,28,4)==1 &&
                        get(bytes,32,4)==1 && get(bytes,36,4)==2 &&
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
    {
        auto v1=bytes;
        put(v1,8,1,4); put(v1,36,1,4);
        repair_checksum(v1); bad(v1);
    }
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
    const size_t norms=64, alphas=norms+4*n, signs=alphas+4*n, residuals=signs+n*d/8;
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

#if defined(__unix__) || defined(__APPLE__)
void write_file(const std::filesystem::path& path,const std::string& bytes) {
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
    out.close();
    require(bool(out),"snapshot test file write failed");
}

size_t mapped_audit() {
    const TempDir tmp;
    const auto path=tmp.path/"mapped.hare";
    std::mt19937 rng(20261228u);
    size_t comparisons=0;
    for (size_t d : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            for (size_t n : {size_t(0),size_t(1),size_t(15),size_t(16),size_t(17),
                             size_t(33),size_t(65)}) {
                const IndexSpec spec{d,bits,20261223u+bits};
                std::vector<float> q(d), zero(d,0);
                for (auto& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
                const std::vector<SearchOptions> opts{{1,1},{5,13},
                    {3,n+3,ScorePolicy::Relaxed},{5,13,ScorePolicy::Relaxed}};
                std::vector<std::vector<SearchHit>> expected;
                size_t limit=0;
                {
                    std::vector<float> rows(n*d);
                    for (auto& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
                    if (n>1) std::copy_n(rows.begin(),d,rows.begin()+d);
                    const MemoryIndex index(spec,rows);
                    for (size_t i=0;i<opts.size();++i)
                        expected.push_back(index.search(i==3?zero:q,opts[i]));
                    limit=index.payload_bytes();
                    write_file(path,snapshot(index));
                }
                auto mapped=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable);
                require(mapped.is_mapped() && mapped.locked_prefix_bytes()==0 &&
                        mapped.size()==n && mapped.payload_bytes()==limit &&
                        mapped.spec().dimension==d && mapped.spec().residual_bits==bits &&
                        mapped.spec().transform_seed==spec.transform_seed,"mapped metadata");
                for (size_t i=0;i<opts.size();++i) {
                    compare(mapped.search(i==3?zero:q,opts[i]),expected[i]);
                    ++comparisons;
                }
                // POSIX unlink leaves the immutable mapped inode alive.
                require(std::filesystem::remove(path),"mapped unlink failed");
                compare(mapped.search(q,opts[0]),expected[0]);
            }
        }
    }
    return comparisons;
}

void published_snapshots() {
    const TempDir tmp;
    const auto path=tmp.path/"published.hare";
    const auto damaged=tmp.path/"damaged.hare";
    const IndexSpec spec{32,6,42};
    constexpr size_t n=17;
    std::vector<float> rows(n*spec.dimension,0.25f), q(spec.dimension,0.5f);
    const MemoryIndex first(spec,rows);
    const auto first_hits=first.search(q,{3,17});
    const auto limit=first.payload_bytes();
    first.publish_snapshot(path);
    auto old=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable,
                                        ValidationPolicy::Full);
    require(snapshot(old)==snapshot(first),"initial publication bytes differ");
    std::fill(rows.begin(),rows.end(),-0.25f);
    const MemoryIndex second(spec,rows);
    const auto second_hits=second.search(q,{3,17});
    require(second_hits[0].distance!=first_hits[0].distance,"publication fixture");

    auto check_no_stage=[&] {
        for (const auto& entry : std::filesystem::directory_iterator(tmp.path))
            require(entry.path().filename().string().rfind(".hare-publish-",0)!=0,
                    "abandoned HARE staging file");
    };
    auto check_current=[&](const std::vector<SearchHit>& expected) {
        const auto current=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable,
                                                       ValidationPolicy::Full);
        compare(current.search(q,{3,17}),expected);
        check_no_stage();
    };

    // An invalid source must not replace the currently usable index.
    auto bytes=snapshot(second);
    bytes.back()^=1;
    write_file(damaged,bytes);
    {
        const auto corrupt=MemoryIndex::map_snapshot(damaged,limit,ResidencyPolicy::Pageable);
        reject([&]{ corrupt.publish_snapshot(path); });
    }
    check_current(first_hits);
    reject([&]{ second.publish_snapshot(path,static_cast<ValidationPolicy>(99)); });
    check_current(first_hits);
    reject([&]{ second.publish_snapshot(tmp.path/"missing"/"index.hare"); });
    check_current(first_hits);

    // Force failure at the final rename after a complete staged write.
    const auto directory=tmp.path/"directory";
    require(std::filesystem::create_directory(directory),"publication test directory");
    const auto sentinel=directory/"keep";
    write_file(sentinel,"unchanged");
    reject([&]{ second.publish_snapshot(directory); });
    require(std::filesystem::is_regular_file(sentinel),"rename damaged destination directory");
    check_current(first_hits);

    // Successful replacement, with old inode still mapped and usable.
    second.publish_snapshot(path,ValidationPolicy::Full);
    check_current(second_hits);
    compare(old.search(q,{3,17}),first_hits);
    const auto next=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable);
    require(snapshot(next)==snapshot(second),"replacement publication bytes differ");

    // The ordered segment list may mix owning and mapped segments, and
    // even refer to old and new inodes formerly published at one pathname.
    std::vector<float> both(2*n*spec.dimension,0.25f);
    std::fill(both.begin()+n*spec.dimension,both.end(),-0.25f);
    const MemoryIndex combined(spec,both);
    const MemoryIndex* mixed[]{&old,&second};
    const MemoryIndex* mapped[]{&old,&next};
    for (const auto& query : {q,std::vector<float>(spec.dimension,-0.5f)}) {
        for (const SearchOptions opt : {SearchOptions{1,1},SearchOptions{5,13},
                                        SearchOptions{6,2*n}}) {
            const auto expected=combined.search(query,opt);
            for (const auto* list : {mixed,mapped}) {
                const auto hits=MemoryIndex::search_segments(
                    std::span<const MemoryIndex* const>(list,2),query,opt);
                std::vector<SearchHit> flattened;
                for (const auto& hit : hits) {
                    require(hit.segment<2 && hit.row<n,"mapped segment locator");
                    flattened.push_back({hit.segment*n+hit.row,hit.distance});
                }
                compare(flattened,expected);
            }
        }
    }

    // Select across an owning/mapped mix and consolidate only eligible
    // rows. The same mask can be used to compact external offset metadata.
    const uint64_t old_visible=(uint64_t{1}<<1)|(uint64_t{1}<<16);
    const uint64_t new_visible=(uint64_t{1}<<0)|(uint64_t{1}<<2)|(uint64_t{1}<<4);
    const VisibilityMask visible[]{VisibilityMask(&old_visible,1),VisibilityMask(&new_visible,1)};
    std::vector<float> retained(5*spec.dimension,0.25f);
    std::fill(retained.begin()+2*spec.dimension,retained.end(),-0.25f);
    const MemoryIndex expected_visible(spec,retained);
    const auto visible_merge=MemoryIndex::merge_segments(mixed,expected_visible.payload_bytes(),visible);
    require(snapshot(visible_merge)==snapshot(expected_visible),"mixed filtered consolidation bytes");
    const auto visible_hits=MemoryIndex::search_segments(mapped,q,{5,5},visible);
    std::vector<SearchHit> flat_visible;
    for (const auto& hit : visible_hits) {
        require(hit.segment<2 && hit.row<n,"filtered mapped locator");
        if (hit.segment==0) {
            require(hit.row==1 || hit.row==16,"hidden old row");
            flat_visible.push_back({hit.row==1?size_t(0):size_t(1),hit.distance});
        } else {
            require(hit.row==0 || hit.row==2 || hit.row==4,"hidden new row");
            flat_visible.push_back({2+hit.row/2,hit.distance});
        }
    }
    compare(flat_visible,expected_visible.search(q,{5,5}));

    // Consolidate both old and current mapped inodes, also with mixed
    // backing. Publish the new segment without changing either source.
    const auto combined_budget=combined.payload_bytes();
    const auto merged=MemoryIndex::merge_segments(mapped,combined_budget);
    require(snapshot(merged)==snapshot(combined),"mapped consolidation bytes differ");
    require(snapshot(MemoryIndex::merge_segments(mixed,combined_budget))==snapshot(combined),
            "mixed consolidation bytes differ");
    const auto merged_path=tmp.path/"consolidated.hare";
    merged.publish_snapshot(merged_path);
    {
        const auto reopened=MemoryIndex::map_snapshot(merged_path,combined_budget,
            ResidencyPolicy::Pageable,ValidationPolicy::Full);
        require(snapshot(reopened)==snapshot(combined),"published consolidation bytes differ");
        compare(reopened.search(q,{5,13}),combined.search(q,{5,13}));
    }
    check_current(second_hits);
    compare(old.search(q,{3,17}),first_hits);
    compare(next.search(q,{3,17}),second_hits);

    // Even exporting an index back to its own pathname must create a new
    // inode, not truncate the source mapping.
    next.publish_snapshot(path);
    check_current(second_hits);
    compare(next.search(q,{3,17}),second_hits);
    compare(old.search(q,{3,17}),first_hits);

    const auto empty_path=tmp.path/"empty.hare";
    const MemoryIndex empty(spec,{});
    empty.publish_snapshot(empty_path);
    const auto reopened=MemoryIndex::map_snapshot(empty_path,0,ResidencyPolicy::Pageable,
                                                    ValidationPolicy::Full);
    require(reopened.size()==0 && reopened.search(q,{1,1}).empty(),"empty publication");
    check_no_stage();
    std::cout << "HARE publication: create, replace, failure cleanup and old-reader lifetime passed\n";
}

void mapped_invalid_and_lifetime() {
    const TempDir tmp;
    const auto path=tmp.path/"index.hare";
    const auto replacement=tmp.path/"replacement.hare";
    const IndexSpec spec{32,6,42};
    constexpr size_t n=17,d=32;
    std::vector<float> rows(n*d,0.25f), q(d,0.5f);
    const MemoryIndex original(spec,rows);
    const auto bytes=snapshot(original);
    const size_t limit=original.payload_bytes();
    const size_t coarse_end=64+n*(d/8+8);
    const auto expected=original.search(q,{3,17});
    auto bad=[&](std::string copy) {
        write_file(path,copy);
        reject([&]{ (void)MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable); });
    };
    bad(bytes.substr(0,bytes.size()-1));
    bad(bytes+"X");
    { auto copy=bytes; put(copy,8,1,4); put(copy,36,1,4); repair_checksum(copy); bad(copy); }
    { auto copy=bytes; put(copy,64,0x7fc00000u,4); repair_checksum(copy); bad(copy); }
    write_file(path,bytes);
    reject([&]{ (void)MemoryIndex::map_snapshot(path,limit-1,ResidencyPolicy::Pageable); });
    reject([&]{ (void)MemoryIndex::map_snapshot(path,limit,static_cast<ResidencyPolicy>(99)); });
    reject([&]{ (void)MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable,
                                                 static_cast<ValidationPolicy>(99)); });

    // Structural admission deliberately does not walk residual pages or
    // calculate the checksum. Full diagnosis rejects the same file.
    {
        auto copy=bytes;
        copy.back()^=1;
        write_file(path,copy);
        auto mapped=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable);
        compare(mapped.search(q,{3,17}),expected);
        reject([&]{ (void)snapshot(mapped); }); // cannot bless corrupted source
        const MemoryIndex* mixed[]{&original,&mapped};
        reject([&]{ (void)MemoryIndex::merge_segments(mixed,2*limit); });
        reject([&]{ (void)MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable,
                                                     ValidationPolicy::Full); });
    }
    {
        auto copy=bytes;
        put(copy,coarse_end,0x7fc00000u,4); repair_checksum(copy);
        write_file(path,copy);
        auto mapped=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable);
        reject([&]{ (void)mapped.search(q,{3,17}); }); // all rows refined
        const MemoryIndex* mixed[]{&original,&mapped};
        reject([&]{ (void)MemoryIndex::search_segments(mixed,q,{3,2*n}); });
        reject([&]{ (void)MemoryIndex::merge_segments(mixed,2*limit); });
        // The corrupted residual is row zero. A structural search must
        // not touch it when hidden, even when C covers every live row.
        // Consolidation still fully validates ALL source data.
        const uint64_t word=((uint64_t{1}<<n)-1)&~uint64_t{1};
        const VisibilityMask masks[]{VisibilityMask(&word,1)};
        const MemoryIndex* clean[]{&original};
        const MemoryIndex* damaged[]{&mapped};
        const auto a=MemoryIndex::search_segments(clean,q,{3,n},masks);
        const auto b=MemoryIndex::search_segments(damaged,q,{3,n},masks);
        require(a.size()==3 && b.size()==a.size(),"filtered mapped hit count");
        for (size_t i=0;i<a.size();++i)
            require(b[i].row==a[i].row && b[i].row!=0 &&
                    b[i].distance==a[i].distance,"hidden residual accessed");
        reject([&]{ (void)MemoryIndex::merge_segments(damaged,limit,masks); });
        reject([&]{ (void)MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable,
                                                     ValidationPolicy::Full); });
    }
    write_file(path,bytes);
    {
        auto mapped=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable,
                                               ValidationPolicy::Full);
        require(snapshot(mapped)==bytes,"mapped reserialization changed bytes");
    }
    // A strict lock may legitimately be refused by the host. Report it,
    // never claim residency or silently downgrade in the implementation.
    for (auto policy : {ResidencyPolicy::LockCoarse,ResidencyPolicy::LockAll}) {
        try {
            auto mapped=policy==ResidencyPolicy::LockCoarse
                ? MemoryIndex::map_snapshot(path,limit)
                : MemoryIndex::map_snapshot(path,limit,policy);
            require(mapped.locked_prefix_bytes()==
                    (policy==ResidencyPolicy::LockCoarse?coarse_end:bytes.size()),
                    "incorrect lock range");
            compare(mapped.search(q,{3,17}),expected);
            std::cout << (policy==ResidencyPolicy::LockCoarse?"LockCoarse":"LockAll")
                      << ": locked " << mapped.locked_prefix_bytes() << " logical bytes\n";
        } catch (const std::system_error& e) {
            if (std::string(e.what()).find("HARE mlock")!=0) throw;
            std::cout << "HARE explicit lock refusal (host limit): " << e.what() << '\n';
        }
    }
    {
        auto old=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable);
        std::fill(rows.begin(),rows.end(),-0.25f);
        const MemoryIndex newer(spec,rows);
        const auto next_expected=newer.search(q,{3,17});
        require(next_expected[0].distance!=expected[0].distance,"replacement test fixture");
        write_file(replacement,snapshot(newer));
        // Replace the directory entry, NEVER truncate the mapped inode.
        std::filesystem::rename(replacement,path);
        auto next=MemoryIndex::map_snapshot(path,limit,ResidencyPolicy::Pageable);
        compare(old.search(q,{3,17}),expected);
        compare(next.search(q,{3,17}),next_expected);
    }
}
#endif
} // namespace

int main() {
    try {
        const auto n=audit();
        invalid();
        disk_reopen();
        const auto merged=merge_audit();
        merge_boundaries_and_invalid();
        std::cout << "HARE encoded merge: " << merged
                  << " canonical byte comparisons; all 66 split points, budget, order, ownership and compatibility passed\n";
        const auto filtered=filtered_merge_audit();
        std::cout << "HARE filtered merge: " << filtered
                  << " canonical byte comparisons; live-row budgets and source preservation passed\n";
#if defined(__unix__) || defined(__APPLE__)
        const auto mapped=mapped_audit();
        mapped_invalid_and_lifetime();
        published_snapshots();
        std::cout << "HARE mmap: " << mapped
                  << " exact retrieval round trips; structural/full checks and inode lifetime passed\n";
#endif
        std::cout << "HARE snapshot: " << n
                  << " exact retrieval round trips; header, checksum, budgets, corruption and disk reopen passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE snapshot test: " << e.what() << '\n';
        return 1;
    }
}
