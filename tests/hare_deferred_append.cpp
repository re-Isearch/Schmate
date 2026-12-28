// Encoded-on-arrival staging and explicit flush regression gate.
#include "hnswlib/hare/hare_deferred_append.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <future>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
using namespace hnswlib::hare;
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::length_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid deferred append operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-append-test-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path,ec);
    }
};
std::string snapshot(const MemoryIndex& index) {
    std::ostringstream out(std::ios::binary);
    index.save_snapshot(out);
    return out.str();
}
size_t stride(IndexSpec s) {
    return s.dimension/8+16+s.dimension*s.residual_bits/8;
}
bool same(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
           a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
OffsetEntry entry(size_t i) {
    const int64_t start=INT64_C(0x100000000)+int64_t(i)*17;
    return {INT64_C(0x100000000000)+int64_t(i/3),start,start+17,
            uint32_t(i%3)*10,uint32_t(i%3)*10+12,100};
}
size_t encoded_audit() {
    std::mt19937 rng(20261230u);
    size_t comparisons=0;
    for (size_t d : {size_t(8),size_t(32),size_t(1024),size_t(2048)}) {
        for (unsigned bits=2;bits<=6;++bits) {
            for (size_t n : {size_t(0),size_t(1),size_t(15),size_t(16),size_t(17),
                             size_t(33),size_t(65)}) {
                const IndexSpec spec{d,bits,20261223u+bits};
                const size_t width=stride(spec)+8;
                EncodedBatchBuilder batch(spec,n*width);
                std::vector<float> rows(n*d), scratch(d);
                for (auto& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
                const MemoryIndex expected(spec,rows);
                for (size_t i=0;i<n;++i) {
                    require(batch.can_append(),"early staging budget exhaustion");
                    std::copy_n(rows.data()+i*d,d,scratch.data());
                    batch.append(scratch);
                    std::fill(scratch.begin(),scratch.end(),0.0f);
                    require(batch.size()==i+1 &&
                            batch.staged_bytes()==(i+1)*width,"staged row accounting");
                }
                require(!batch.can_append(),"staged budget not enforced");
                reject([&]{ batch.append(scratch); });
                const auto built=batch.build();
                require(snapshot(built)==snapshot(expected),"incremental encoding bytes differ");
                require(snapshot(batch.build())==snapshot(expected),"build consumed staging");
                batch.clear();
                require(batch.size()==0 && batch.staged_bytes()==0 &&
                        batch.build().size()==0,"staging clear");
                require(snapshot(built)==snapshot(expected),"built index borrowed staging");
                if (n) {
                    batch.append(scratch);
                    const MemoryIndex zero(spec,scratch);
                    require(snapshot(batch.build())==snapshot(zero),"staging reuse");
                }
                ++comparisons;
            }
        }
    }
    const IndexSpec spec{32,6,42};
    EncodedBatchBuilder batch(spec,2*(stride(spec)+8));
    std::vector<float> valid(spec.dimension,0.25f), bad=valid;
    batch.append(valid);
    const auto expected=snapshot(batch.build());
    reject([&]{ batch.append(std::span<const float>(valid).first(31)); });
    bad[0]=std::numeric_limits<float>::quiet_NaN();
    reject([&]{ batch.append(bad); });
    std::fill(bad.begin(),bad.end(),std::numeric_limits<float>::max());
    reject([&]{ batch.append(bad); });
    require(batch.size()==1 && snapshot(batch.build())==expected,
            "rejected input changed staged rows");
    return comparisons;
}

void flush_audit() {
    const TempDir tmp;
    const IndexSpec spec{32,6,42};
    constexpr size_t a=17,b=31,n=a+b;
    const size_t width=stride(spec)+8;
    ManifestStore store(tmp.path);
    reject([&]{ DeferredAppend missing(tmp.path,1000,1000); });
    store.initialize(spec);
    DeferredAppend pending(tmp.path,b*width,b*bound_metadata_bytes);
    require(!pending.flush("seg-unused") &&
            store.read().generation==1 &&
            !std::filesystem::exists(tmp.path/"seg-unused"),"empty flush changed index");
    std::vector<float> rows(n*spec.dimension),scratch(spec.dimension),q(spec.dimension,0.25f);
    std::mt19937 rng(75);
    for (float& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
    const auto add=[&](size_t i) {
        std::copy_n(rows.data()+i*spec.dimension,spec.dimension,scratch.data());
        auto metadata=entry(i);
        pending.append(scratch,1000+i*3,metadata);
        std::fill(scratch.begin(),scratch.end(),0.0f);
        metadata={};
    };
    for (size_t i=0;i<a;++i) add(i);
    require(pending.size()==a && pending.staged_bytes()==a*width &&
            pending.staged_metadata_bytes()==a*bound_metadata_bytes,"pending append accounting");
    const auto before=store.pin(0,0,ResidencyPolicy::Pageable);
    require(before.segments().empty(),"unflushed rows visible");
    // Invalid path must not create even an inactive bundle.
    reject([&]{ (void)pending.flush("../seg-invalid"); });
    reject([&]{ (void)pending.flush("seg-invalid",static_cast<ValidationPolicy>(99)); });
    require(!std::filesystem::exists(tmp.path/"seg-invalid") && pending.size()==a &&
            store.read().generation==1,"failed validation changed staging");
    auto first=pending.flush("seg-a",ValidationPolicy::Full);
    require(first && first->generation==2 && first->entries.size()==1 &&
            first->entries[0].rows==a && pending.size()==0 && pending.staged_bytes()==0 &&
            pending.staged_metadata_bytes()==0,"first flush");
    const auto old=store.pin(a*stride(spec),a*bound_metadata_bytes,ResidencyPolicy::Pageable);
    const auto old_bytes=snapshot(old.segments()[0]->index());
    for (size_t i=a;i<n;++i) add(i);
    require(!pending.can_append(),"pending row limit");
    reject([&]{ pending.append(scratch,1000+(n)*3,entry(n)); });
    // Existing name cannot replace an immutable bundle or discard pending data.
    reject([&]{ (void)pending.flush("seg-a"); });
    require(pending.size()==b && store.read().generation==2 &&
            snapshot(old.segments()[0]->index())==old_bytes,"failed flush consumed data");
    auto second=pending.flush("seg-b");
    require(second && second->generation==3 && second->entries.size()==2 &&
            second->entries[1].rows==b && pending.size()==0,"retry flush");
    const auto current=store.pin(n*stride(spec),n*bound_metadata_bytes,ResidencyPolicy::Pageable,
                                 ValidationPolicy::Full);
    const auto merged=BoundSegment::merge_segments(current.segments(),n*stride(spec));
    const MemoryIndex expected(spec,rows);
    require(snapshot(merged.index())==snapshot(expected),"flush changed canonical encoded bytes");
    for (size_t i=0;i<n;++i)
        require(same(merged.offsets()[i],entry(i)) &&
                merged.labels()[i]==1000+i*3,"flush detached offset/label");
    const auto hits=BoundSegment::search_segments(current.segments(),q,{5,13});
    const auto expected_hits=expected.search(q,{5,13});
    require(hits.size()==expected_hits.size(),"flushed hit count");
    for (size_t i=0;i<hits.size();++i)
        require(same(hits[i].offset,entry(expected_hits[i].row)) &&
                hits[i].label==1000+expected_hits[i].row*3 &&
                hits[i].hit.distance==expected_hits[i].distance,"flushed retrieval mismatch");
    require(before.segments().empty() && old.segments().size()==1 &&
            snapshot(old.segments()[0]->index())==old_bytes,"old pin changed");

    // Separate metadata and numeric limits; invalid vector after a valid
    // row must roll back only the attempted row's metadata.
    DeferredAppend limited(tmp.path,3*width,2*bound_metadata_bytes);
    std::fill(scratch.begin(),scratch.end(),0.5f);
    limited.append(scratch,1000+(100)*3,entry(100));
    auto bad=scratch;
    bad[0]=std::numeric_limits<float>::infinity();
    reject([&]{ limited.append(bad,1000+(999)*3,entry(999)); });
    require(limited.size()==1 && limited.staged_metadata_bytes()==bound_metadata_bytes,
            "metadata rollback after failed encoding");
    limited.append(scratch,1000+(101)*3,entry(101));
    require(!limited.can_append(),"metadata budget not enforced");
    reject([&]{ limited.append(scratch,1000+(102)*3,entry(102)); });
    DeferredAppend numeric(tmp.path,width,3*bound_metadata_bytes);
    numeric.append(scratch,1000+(200)*3,entry(200));
    require(!numeric.can_append(),"numeric budget not enforced");
    // Two batches from one initialized store publish concurrently.
    auto f=std::async(std::launch::async,[&]{ return limited.flush("seg-c"); });
    auto g=std::async(std::launch::async,[&]{ return numeric.flush("seg-d"); });
    const auto cm=f.get(),dm=g.get();
    require(cm && dm && std::min(cm->generation,dm->generation)==4 &&
            std::max(cm->generation,dm->generation)==5,"concurrent flush generations");
    const auto final=store.pin((n+3)*stride(spec),(n+3)*bound_metadata_bytes,ResidencyPolicy::Pageable);
    require(final.segments().size()==4 && final.manifest().generation==5,
            "concurrent flush lost segment");
    for (size_t i=2;i<4;++i) {
        const auto* segment=final.segments()[i];
        if (final.manifest().entries[i].name=="seg-c") {
            require(segment->size()==2 && same(segment->offsets()[0],entry(100)) &&
                    same(segment->offsets()[1],entry(101)),"limited flush association");
        } else {
            require(final.manifest().entries[i].name=="seg-d" && segment->size()==1 &&
                    same(segment->offsets()[0],entry(200)),"numeric flush association");
        }
    }
}

void manifest_failure_audit() {
    // Make a valid empty manifest with exhausted generation counter, so
    // bundle publication succeeds but the subsequent manifest commit fails.
    // This fixture edits a private, unpinned test manifest ONLY.
    const TempDir tmp;
    const IndexSpec spec{32,6,42};
    ManifestStore store(tmp.path);
    store.initialize(spec);
    const auto path=tmp.path/"active.hman";
    auto bytes=[&] {
        std::ifstream in(path,std::ios::binary);
        std::ostringstream out;
        out<<in.rdbuf();
        require(bool(in) && bool(out),"manifest fixture read");
        return out.str();
    }();
    require(bytes.size()==72,"empty manifest fixture");
    const auto original=bytes;
    const auto write=[&](const std::string& data) {
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        out.write(data.data(),static_cast<std::streamsize>(data.size()));
        out.close();
        require(bool(out),"manifest fixture write");
    };
    for (size_t i=32;i<40;++i) bytes[i]=char(255);
    uint64_t hash=14695981039346656037ull;
    for (size_t i=0;i<bytes.size()-8;++i) {
        hash^=static_cast<unsigned char>(bytes[i]);
        hash*=1099511628211ull;
    }
    for (size_t i=0;i<8;++i) bytes[bytes.size()-8+i]=static_cast<char>((hash>>(8*i))&255u);
    write(bytes);
    DeferredAppend pending(tmp.path,stride(spec)+8,bound_metadata_bytes);
    std::vector<float> row(spec.dimension,0.25f);
    pending.append(row,1000+(0)*3,entry(0));
    reject([&]{ (void)pending.flush("seg-orphan"); });
    require(pending.size()==1 && pending.staged_metadata_bytes()==bound_metadata_bytes &&
            store.read().generation==UINT64_MAX && store.read().entries.empty() &&
            std::filesystem::is_directory(tmp.path/"seg-orphan"),"failed commit lost pending data");
    // Restore the private fixture and retry under a fresh name.
    write(original);
    const auto retried=pending.flush("seg-retry");
    require(retried && retried->generation==2 && retried->entries.size()==1 &&
            retried->entries[0].name=="seg-retry" && pending.size()==0,
            "retry after manifest failure");
    const auto pin=store.pin(stride(spec),bound_metadata_bytes,ResidencyPolicy::Pageable);
    require(pin.segments().size()==1 && same(pin.segments()[0]->offsets()[0],entry(0)),
            "retry published wrong metadata");
}
} // namespace

int main() {
    try {
        const auto count=encoded_audit();
        flush_audit();
        manifest_failure_audit();
        std::cout << "HARE deferred append: " << count
                  << " canonical encoded batch comparisons; flush, retry, budgets, concurrent publication and old pins passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE deferred append test: " << e.what() << '\n';
        return 1;
    }
}
