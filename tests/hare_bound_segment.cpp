// Model- and IB-independent audit of the existing OffsetEntry association.
#include "hnswlib/hare/hare_bound_segment.h"
#include <algorithm>
#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <limits>
#include <future>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#include <cstdlib>
#endif

namespace {
using namespace hnswlib::hare;
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::length_error&) { return; }
    throw std::runtime_error("invalid bound segment operation accepted");
}
bool same(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
        a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
std::string snapshot(const MemoryIndex& index) {
    std::ostringstream out(std::ios::binary);
    index.save_snapshot(out);
    return out.str();
}
std::vector<OffsetEntry> entries(size_t n) {
    std::vector<OffsetEntry> result;
    for (size_t i=0;i<n;++i) {
        // Repeated SID/span across multiple chunks, including a wide SID
        // and wide byte offsets. Deliberately do not infer IDs from rows.
        const auto file=INT64_C(0x100000000)+int64_t(i)*31;
        const auto sid=INT64_C(0x100000000000)+int64_t(i/3)*101;
        result.push_back({sid,file,file+21,uint32_t(i%3)*15,
                          uint32_t(i%3)*15+20,uint32_t(100+i/3)});
    }
    return result;
}

size_t audit() {
    constexpr std::array<size_t,6> counts{0,17,63,64,65,1};
    constexpr size_t n=210;
    size_t comparisons=0;
    std::mt19937 rng(20261230u);
    for (size_t d : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits : {2u,4u,6u}) {
            const IndexSpec spec{d,bits,20261223u+bits};
            std::vector<float> rows(n*d), q(d);
            for (float& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
            for (float& x : q) x=float(int(rng()%2049)-1024)/2048.0f;
            const auto metadata=entries(n);
            std::vector<std::unique_ptr<BoundSegment>> owners;
            std::vector<const BoundSegment*> segments;
            std::vector<size_t> starts;
            size_t start=0;
            for (size_t count : counts) {
                starts.push_back(start);
                auto index=std::make_shared<const MemoryIndex>(
                    spec,std::span<const float>(rows).subspan(start*d,count*d));
                std::vector<OffsetEntry> offsets(metadata.begin()+start,
                                                metadata.begin()+start+count);
                owners.push_back(std::make_unique<BoundSegment>(index,offsets));
                // Mutating caller-owned metadata cannot affect the binding.
                std::fill(offsets.begin(),offsets.end(),OffsetEntry{});
                segments.push_back(owners.back().get());
                start+=count;
            }
            require(start==n,"fixture shape");
            for (unsigned mode=0;mode<5;++mode) {
                std::vector<std::vector<uint64_t>> words(counts.size());
                std::vector<VisibilityMask> masks(counts.size());
                std::vector<float> retained;
                std::vector<OffsetEntry> expected_offsets;
                for (size_t si=0;si<counts.size();++si) {
                    const size_t count=counts[si];
                    const bool all=mode==0 || (mode==4 && si%2==0);
                    if (!all) words[si].resize(count/64+size_t(count%64!=0));
                    for (size_t r=0;r<count;++r) {
                        const size_t old=starts[si]+r;
                        if (!(all || (mode==2 && old%3!=0) ||
                              (mode==3 && r%47>=5 && r%47<=39) ||
                              (mode==4 && r+1==count))) continue;
                        if (!all) words[si][r/64]|=uint64_t{1}<<(r%64);
                        retained.insert(retained.end(),rows.begin()+old*d,rows.begin()+(old+1)*d);
                        expected_offsets.push_back(metadata[old]);
                    }
                    masks[si]=words[si];
                }
                const MemoryIndex expected(spec,retained);
                const auto merged=BoundSegment::merge_segments(
                    segments,expected.payload_bytes(),masks);
                require(merged.size()==expected_offsets.size() &&
                        snapshot(merged.index())==snapshot(expected),"bound merge bytes/size");
                for (size_t i=0;i<merged.size();++i)
                    require(same(merged.offsets()[i],expected_offsets[i]),"merged offset association");
                const auto hits=BoundSegment::search_segments(segments,q,{5,13},masks);
                const auto oracle=expected.search(q,{5,13});
                require(hits.size()==oracle.size(),"bound hit count");
                for (size_t i=0;i<hits.size();++i) {
                    const auto& hit=hits[i];
                    require(hit.hit.segment<counts.size() &&
                            hit.hit.row<counts[hit.hit.segment],"bound hit locator");
                    require(same(hit.offset,metadata[starts[hit.hit.segment]+hit.hit.row]),
                            "physical hit association");
                    require(same(hit.offset,expected_offsets[oracle[i].row]) &&
                            hit.hit.distance==oracle[i].distance,"bound hit oracle");
                }
                const BoundSegment* one[]{&merged};
                const auto merged_hits=BoundSegment::search_segments(one,q,{5,13});
                require(merged_hits.size()==hits.size(),"merged hit count");
                for (size_t i=0;i<hits.size();++i)
                    require(same(merged_hits[i].offset,hits[i].offset) &&
                            merged_hits[i].hit.distance==hits[i].hit.distance,
                            "search/merge metadata mismatch");
                ++comparisons;
            }
            for (size_t si=0;si<counts.size();++si)
                for (size_t r=0;r<counts[si];++r)
                    require(same(segments[si]->offsets()[r],metadata[starts[si]+r]),
                            "source metadata changed");
        }
    }
    return comparisons;
}

void lifetime_and_invalid() {
    const IndexSpec spec{32,6,42};
    constexpr size_t n=65;
    const auto metadata=entries(n);
    std::vector<float> rows(n*spec.dimension,0.25f), q(spec.dimension,0.5f);
    const auto index=std::make_shared<const MemoryIndex>(spec,rows);
    reject([&]{ BoundSegment bad({},metadata); });
    reject([&]{ BoundSegment bad(index,{}); });
    BoundSegment a(index,metadata);
    const BoundSegment* list[]{&a};
    reject([&]{ (void)BoundSegment::search_segments({},q,{1,1}); });
    reject([&]{ (void)BoundSegment::merge_segments({},0); });
    const BoundSegment* null_list[]{nullptr};
    reject([&]{ (void)BoundSegment::search_segments(null_list,q,{1,1}); });
    reject([&]{ (void)BoundSegment::merge_segments(null_list,0); });
    const uint64_t bad_bits[]{0,2};
    const VisibilityMask bad_mask[]{bad_bits};
    reject([&]{ (void)BoundSegment::search_segments(list,q,{1,1},bad_mask); });
    reject([&]{ (void)BoundSegment::merge_segments(list,index->payload_bytes(),bad_mask); });
    reject([&]{ (void)BoundSegment::merge_segments(list,index->payload_bytes()-1); });
    const auto other=std::make_shared<const MemoryIndex>(IndexSpec{32,6,43},
                                                         std::span<const float>{});
    BoundSegment incompatible(other,{});
    const BoundSegment* mismatched[]{&a,&incompatible};
    reject([&]{ (void)BoundSegment::search_segments(mismatched,q,{1,1}); });
    reject([&]{ (void)BoundSegment::merge_segments(mismatched,index->payload_bytes()); });

    const uint64_t old_bits[]{1,0}, new_bits[]{0,1};
    const VisibilityMask old_mask[]{old_bits}, new_mask[]{new_bits};
    auto old=std::async(std::launch::async,[&]{
        return BoundSegment::search_segments(list,q,{1,1},old_mask); });
    auto now=std::async(std::launch::async,[&]{
        return BoundSegment::search_segments(list,q,{1,1},new_mask); });
    const auto previous=old.get(), current=now.get();
    require(previous.size()==1 && same(previous[0].offset,metadata[0]),"old metadata generation");
    require(current.size()==1 && same(current[0].offset,metadata[64]),"new metadata generation");
    const auto survivor=[&] {
        auto source=std::make_shared<const MemoryIndex>(spec,rows);
        BoundSegment segment(source,metadata);
        source.reset();
        const BoundSegment* local[]{&segment};
        return BoundSegment::merge_segments(local,index->payload_bytes(),new_mask);
    }();
    require(survivor.size()==1 && same(survivor.offsets()[0],metadata[64]),
            "merged metadata lifetime");
    const auto retained=[&] {
        BoundSegment temporary(index,metadata);
        const BoundSegment* local[]{&temporary};
        return BoundSegment::search_segments(local,q,{1,1},new_mask);
    }();
    require(retained.size()==1 && same(retained[0].offset,metadata[64]),"hit lifetime");
}

#if defined(__unix__) || defined(__APPLE__)
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-bound-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path,ec);
    }
};
void write_file(const std::filesystem::path& path,const std::string& bytes) {
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
    out.close();
    require(bool(out),"bundle test file write failed");
}
std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary);
    std::ostringstream out;
    out<<in.rdbuf();
    require(bool(in) && bool(out),"bundle test file read failed");
    return out.str();
}
template<class F> void reject_bundle(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::length_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid bundle accepted");
}
void bundle_persistence() {
    const TempDir tmp;
    const IndexSpec spec{32,6,42};
    constexpr size_t n=17;
    std::vector<float> rows(n*spec.dimension,0.25f), q(spec.dimension,0.5f);
    auto index=std::make_shared<const MemoryIndex>(spec,rows);
    auto metadata=entries(n);
    // The storage layer preserves every field, including signed coordinates
    // and zero values; source-coordinate semantics belong to the caller.
    metadata[0]={std::numeric_limits<int64_t>::min(),-1,
                 std::numeric_limits<int64_t>::max(),0,UINT32_MAX,UINT32_MAX};
    metadata[1]={};
    BoundSegment first(index,metadata);
    const auto path=tmp.path/"first", other=tmp.path/"other";
    const size_t budget=index->payload_bytes(), meta_budget=36*n;
    first.publish_bundle(path,ValidationPolicy::Full);
    require(std::filesystem::file_size(path/"offsets.hoff")==56+meta_budget,
            "bundle metadata size");
    const auto original_meta=read_file(path/"offsets.hoff");
    const auto original_vec=read_file(path/"vectors.hare");
    require(original_meta.substr(0,8)=="HAREOFF1","bundle metadata magic");
    require(static_cast<unsigned char>(original_meta[48+7])==0x80 &&
            static_cast<unsigned char>(original_meta[48+8])==0xff &&
            static_cast<unsigned char>(original_meta[48+23])==0x7f,
            "bundle signed little-endian encoding");
    reject([&]{ first.publish_bundle(path); });
    reject_bundle([&]{ first.publish_bundle(tmp.path/"missing"/"child"); });
    require(read_file(path/"offsets.hoff")==original_meta &&
            read_file(path/"vectors.hare")==original_vec,"existing bundle changed");
    const auto old=BoundSegment::map_bundle(path,budget,meta_budget,
                                           ResidencyPolicy::Pageable,ValidationPolicy::Full);
    require(old.index().is_mapped() && snapshot(old.index())==snapshot(*index),
            "bundle numerical round trip");
    for (size_t i=0;i<n;++i)
        require(same(old.offsets()[i],metadata[i]),"bundle metadata round trip");
    const BoundSegment* list[]{&old};
    const auto hits=BoundSegment::search_segments(list,q,{3,17});
    for (const auto& hit : hits)
        require(same(hit.offset,metadata[hit.hit.row]),"bundle hit association");
    reject_bundle([&]{ (void)BoundSegment::map_bundle(path,budget-1,meta_budget,
                                                      ResidencyPolicy::Pageable); });
    reject_bundle([&]{ (void)BoundSegment::map_bundle(path,budget,meta_budget-1,
                                                      ResidencyPolicy::Pageable); });
    std::fill(rows.begin(),rows.end(),-0.25f);
    auto newer=std::make_shared<const MemoryIndex>(spec,rows);
    BoundSegment second(newer,entries(n));
    second.publish_bundle(other);
    require(read_file(other/"vectors.hare")!=original_vec,"distinct vector fixture");

    // Corruption/mismatched companions are tested in a separate mutable
    // fixture directory, never by editing a published/mapped source inode.
    const auto bad=tmp.path/"bad";
    std::filesystem::create_directory(bad);
    write_file(bad/"vectors.hare",original_vec);
    auto check_bad=[&](const std::string& bytes) {
        write_file(bad/"offsets.hoff",bytes);
        reject_bundle([&]{ (void)BoundSegment::map_bundle(bad,budget,meta_budget,
                                                          ResidencyPolicy::Pageable); });
    };
    check_bad(read_file(other/"offsets.hoff")); // same row count, wrong vectors
    check_bad(original_meta.substr(0,original_meta.size()-1));
    check_bad(original_meta+"X");
    { auto corrupt=original_meta; corrupt[48]^=1; check_bad(corrupt); }
    { auto corrupt=original_meta; corrupt[36]=1; check_bad(corrupt); }
    { auto corrupt=original_meta; corrupt.back()^=1; check_bad(corrupt); }
    write_file(bad/"offsets.hoff",original_meta);
    {
        auto corrupt=original_vec;
        corrupt.back()^=1;
        write_file(bad/"vectors.hare",corrupt);
        reject_bundle([&]{ (void)BoundSegment::map_bundle(bad,budget,meta_budget,
                                                          ResidencyPolicy::Pageable); });
    }
    // A structural numerical open can miss a residual byte error. Full
    // open and republishing such a mapped source must refuse it.
    {
        auto corrupt=original_vec;
        corrupt[corrupt.size()-9]^=1;
        write_file(bad/"vectors.hare",corrupt);
        auto unchecked=BoundSegment::map_bundle(bad,budget,meta_budget,ResidencyPolicy::Pageable);
        reject_bundle([&]{ (void)BoundSegment::map_bundle(bad,budget,meta_budget,
                                    ResidencyPolicy::Pageable,ValidationPolicy::Full); });
        reject_bundle([&]{ unchecked.publish_bundle(tmp.path/"corrupt-output"); });
        require(!std::filesystem::exists(tmp.path/"corrupt-output"),"corrupt bundle published");
    }
    // Retired generation files may be unlinked after readers are pinned.
    std::filesystem::remove_all(path);
    require(snapshot(old.index())==original_vec,"retired bundle numerical lifetime");
    for (size_t i=0;i<n;++i)
        require(same(old.offsets()[i],metadata[i]),"retired bundle metadata lifetime");
    const auto empty_index=std::make_shared<const MemoryIndex>(spec,std::span<const float>{});
    BoundSegment empty(empty_index,{});
    const auto empty_path=tmp.path/"empty";
    empty.publish_bundle(empty_path);
    const auto reopened=BoundSegment::map_bundle(empty_path,0,0,ResidencyPolicy::Pageable,
                                                 ValidationPolicy::Full);
    require(reopened.size()==0 && reopened.index().is_mapped(),"empty bundle");
    for (const auto& file : std::filesystem::directory_iterator(tmp.path))
        require(file.path().filename().string().rfind(".hare-bundle-",0)!=0,
                "abandoned bundle stage");
    std::cout << "HARE bound bundle: atomic new-directory publication, binding, budgets, corruption and retired-reader lifetime passed\n";
}
void mapped_binding() {
    const TempDir tmp;
    const auto path=tmp.path/"rows.hare";
    const IndexSpec spec{32,6,42};
    constexpr size_t n=17;
    std::vector<float> rows(n*spec.dimension,0.25f), q(spec.dimension,0.5f);
    const auto metadata=entries(n);
    const MemoryIndex original(spec,rows);
    original.publish_snapshot(path);
    auto mapped=std::shared_ptr<const MemoryIndex>(new MemoryIndex(
        MemoryIndex::map_snapshot(path,original.payload_bytes(),ResidencyPolicy::Pageable)));
    BoundSegment segment(mapped,metadata);
    mapped.reset();
    std::fill(rows.begin(),rows.end(),-0.25f);
    const auto newer=std::make_shared<const MemoryIndex>(spec,rows);
    newer->publish_snapshot(path);
    auto updated=metadata;
    for (auto& entry : updated) entry.sid+=INT64_C(0x100000000000);
    BoundSegment next(newer,updated);
    const BoundSegment* list[]{&segment,&next};
    const uint64_t old_bits=uint64_t{1}<<16, new_bits=1;
    const VisibilityMask masks[]{VisibilityMask(&old_bits,1),VisibilityMask(&new_bits,1)};
    const auto hits=BoundSegment::search_segments(list,q,{2,2},masks);
    require(hits.size()==2,"mapped binding hit count");
    for (const auto& hit : hits)
        require(hit.hit.segment==0
                ? hit.hit.row==16 && same(hit.offset,metadata[16])
                : hit.hit.segment==1 && hit.hit.row==0 && same(hit.offset,updated[0]),
                "mapped binding metadata");
    const auto merged=BoundSegment::merge_segments(list,2*original.payload_bytes(),masks);
    require(merged.size()==2 && same(merged.offsets()[0],metadata[16]) &&
            same(merged.offsets()[1],updated[0]),"mixed merge association");
    require(snapshot(segment.index())==snapshot(original),"old inode changed");
}
#endif
} // namespace

int main() {
    try {
        const size_t count=audit();
        lifetime_and_invalid();
#if defined(__unix__) || defined(__APPLE__)
        mapped_binding();
        bundle_persistence();
#endif
        std::cout << "HARE bound segments: " << count
                  << " search/merge metadata comparisons; ownership, wide SIDs, duplicate chunks, masks and mapped lifetime passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE bound segment test: " << e.what() << '\n';
        return 1;
    }
}
