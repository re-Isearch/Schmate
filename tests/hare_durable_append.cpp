// Encoded queue, restart and interrupted-publication regression gate.
#include "hnswlib/hare/hare_durable_append.h"
#include "hnswlib/hare/hare_queue_contract.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace hnswlib::hare;
constexpr IndexSpec spec{32,6,42};
constexpr size_t stride=32/8+16+32*6/8, width=stride+8;
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid durable append operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-durable-test-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path,ec);
    }
};
std::filesystem::path queue_path(const std::filesystem::path& root,const std::string& name) {
    return root/(".hare-pending-"+name);
}
std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary);
    std::ostringstream out;
    out<<in.rdbuf();
    require(bool(in) && bool(out),"queue fixture read failed");
    return out.str();
}
void write_file(const std::filesystem::path& path,const std::string& bytes) {
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
    out.close();
    require(bool(out),"queue fixture write failed");
}
std::string snapshot(const MemoryIndex& index) {
    std::ostringstream out(std::ios::binary);
    index.save_snapshot(out);
    return out.str();
}
OffsetEntry entry(size_t i) {
    const auto offset=INT64_C(0x100000000)+int64_t(i)*17;
    return {INT64_C(0x100000000000)+int64_t(i/3),offset,offset+17,
            uint32_t(i%3)*10,uint32_t(i%3)*10+12,100};
}
bool same(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
           a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
std::vector<float> make_rows(size_t n) {
    std::mt19937 rng(75);
    std::vector<float> rows(n*spec.dimension);
    for (float& x : rows) x=float(int(rng()%2049)-1024)/2048.0f;
    return rows;
}
void publish_fixture(const std::filesystem::path& root,const std::string& name,
                     std::span<const float> rows,size_t first=0) {
    auto index=std::make_shared<const MemoryIndex>(spec,rows);
    std::vector<OffsetEntry> offsets;
    std::vector<size_t> labels;
    for (size_t i=0;i<index->size();++i) {
        offsets.push_back(entry(first+i));
        labels.push_back(1000+(first+i)*3);
    }
    BoundSegment segment(std::move(index),std::move(offsets),std::move(labels));
    segment.publish_bundle(root/name);
}
void append_rows(DurableAppend& q,std::span<const float> rows,size_t first=0) {
    for (size_t i=0;i<rows.size()/spec.dimension;++i)
        q.append(rows.subspan(i*spec.dimension,spec.dimension),1000+(first+i)*3,entry(first+i));
}
void check_bundle(const BoundSegment& segment,std::span<const float> rows,size_t first=0) {
    const MemoryIndex expected(spec,rows);
    require(segment.index().same_encoding(expected) &&
            expected.same_encoding(segment.index()) &&
            snapshot(segment.index())==snapshot(expected),"queue replay changed encoding");
    for (size_t i=0;i<segment.size();++i)
        require(same(segment.offsets()[i],entry(first+i)) &&
                segment.labels()[i]==1000+(first+i)*3,"queue replay detached metadata/label");
}
void prepared_audit() {
    const TempDir direct_dir, prepared_dir, other_dir;
    ManifestStore direct_store(direct_dir.path),prepared_store(prepared_dir.path),
                  other_store(other_dir.path);
    direct_store.initialize(spec);
    prepared_store.initialize(spec);
    const IndexSpec different{spec.dimension,spec.residual_bits,spec.transform_seed+1};
    other_store.initialize(different);
    constexpr size_t n=3;
    const auto rows=make_rows(n);
    const auto input=std::span<const float>(rows);
    const std::string name="seg-dq-prepared";
    const auto path=queue_path(prepared_dir.path,name);
    {
        DurableAppend direct(direct_dir.path,n*width,n*bound_metadata_bytes,name);
        DurableAppend queue(prepared_dir.path,n*width,n*bound_metadata_bytes,name);
        DurableAppend other(other_dir.path,n*width,n*bound_metadata_bytes,name);
        append_rows(direct,rows);
        const auto empty=read_file(path);
        auto first=queue.prepare_row(input.first(spec.dimension));
        const auto second=queue.prepare_row(input.subspan(spec.dimension,spec.dimension));
        require(queue.size()==0 && read_file(path)==empty &&
                prepared_store.read().entries.empty(),"preparation changed persistent state");
        const auto foreign=other.prepare_row(input.first(spec.dimension));
        reject([&]{ queue.append_prepared(foreign,1000,entry(0)); });
        reject([&]{ (void)queue.prepare_row(input.first(spec.dimension-1)); });
        auto bad=std::vector<float>(spec.dimension,std::numeric_limits<float>::infinity());
        reject([&]{ (void)queue.prepare_row(bad); });
        require(queue.size()==0 && read_file(path)==empty,"rejected preparation changed queue");
        const auto moved=std::move(first);
        // A moved-from vector's size is unspecified; don't assume any
        // particular implementation empties it. The moved-to row is valid.
        queue.append_prepared(moved,1000,entry(0));
        size_t visited=0;
        queue.visit_pending([&](size_t label,const OffsetEntry& e) {
            require(label==1000 && same(e,entry(0)),"prepared row association");
            ++visited;
        });
        require(visited==1,"prepared pending row missing");
        // visit_pending overwrites the queue's record scratch. The
        // independently owned prepared row must still be correct.
        queue.append_prepared(second,1003,entry(1));
        queue.append(input.last(spec.dimension),1006,entry(2));
        require(queue.size()==n && !queue.can_append() &&
                read_file(path)==read_file(queue_path(direct_dir.path,name)),
                "prepared and direct queue bytes differ");
        const auto complete=read_file(path);
        reject([&]{ queue.append_prepared(second,1009,entry(3)); });
        reject([&]{ (void)queue.prepare_row(input.first(spec.dimension)); });
        require(read_file(path)==complete,"capacity failure changed prepared queue");
        queue.sync();
    }
    {
        DurableAppend resumed(prepared_dir.path,n*width,n*bound_metadata_bytes);
        require(resumed.size()==n,"prepared queue restart lost rows");
        require(bool(resumed.flush(ValidationPolicy::Full)),"prepared queue flush failed");
    }
    const auto pin=prepared_store.pin(n*stride,n*bound_metadata_bytes,
                                       ResidencyPolicy::Pageable,ValidationPolicy::Full);
    check_bundle(*pin.segments()[0],rows);
}

void pending_prefix_audit() {
    using Lock=hnswlib::hare::detail::SourceStateLock;
    const TempDir tmp;
    ManifestStore store(tmp.path);
    store.initialize(spec);
    const auto rows=make_rows(4);
    const auto input=std::span<const float>(rows);
    const std::string name="seg-dq-prefix";
    std::unique_ptr<DurableAppend> queue;
    std::unique_ptr<const DurableAppend::PendingPrefix> first,full;
    {
        const Lock lock(tmp.path,Lock::Mode::SharedTry);
        require(!DurableAppend::pin_pending_prefix(tmp.path,spec,3*width,3*bound_metadata_bytes),
                "missing queue yielded pending prefix");
    }
    {
        const Lock lock(tmp.path,Lock::Mode::Exclusive);
        queue=std::make_unique<DurableAppend>(tmp.path,3*width,3*bound_metadata_bytes,name,true);
        append_rows(*queue,input.first(spec.dimension));
    }
    {
        const Lock lock(tmp.path,Lock::Mode::SharedTry);
        reject([&]{ (void)DurableAppend::pin_pending_prefix(tmp.path,spec,0,3*bound_metadata_bytes); });
        reject([&]{ (void)DurableAppend::pin_pending_prefix(tmp.path,spec,3*width,0); });
        first=DurableAppend::pin_pending_prefix(tmp.path,spec,3*width,3*bound_metadata_bytes);
        require(first && first->name()==name && first->size()==1,"prefix length/name");
    }
    const auto check=[&](const DurableAppend::PendingPrefix& prefix,size_t count,size_t start) {
        size_t visited=0;
        prefix.visit([&](size_t label,const OffsetEntry& e) {
            require(visited<count && label==1000+(start+visited)*3 &&
                    same(e,entry(start+visited)),"pending prefix row association");
            ++visited;
        });
        require(visited==count,"pending prefix visit length");
    };
    {
        const Lock lock(tmp.path,Lock::Mode::Exclusive);
        append_rows(*queue,input.subspan(spec.dimension,2*spec.dimension),1);
    }
    // A later append does not extend an existing captured prefix.
    check(*first,1,0);
    {
        const Lock lock(tmp.path,Lock::Mode::SharedTry);
        full=DurableAppend::pin_pending_prefix(tmp.path,spec,3*width,3*bound_metadata_bytes);
        require(full && full->size()==3,"fresh pending prefix missed suffix");
        size_t visited=0;
        const auto inspected=DurableAppend::inspect_pending(tmp.path,spec,3*width,
            3*bound_metadata_bytes,[&](size_t label,const OffsetEntry& e) {
                require(label==1000+visited*3 && same(e,entry(visited)),"inspection adapter");
                ++visited;
            });
        require(inspected && *inspected==name && visited==3,"inspection adapter length");
    }
    // Publication unlinks the old queue, not its open inode. Starting
    // the next batch must not change either older captured prefix.
    require(bool(queue->flush()),"prefix fixture publish");
    require(!std::filesystem::exists(queue_path(tmp.path,name)),"old pending file not removed");
    {
        const Lock lock(tmp.path,Lock::Mode::Exclusive);
        queue->begin_next();
        append_rows(*queue,input.last(spec.dimension),3);
    }
    check(*first,1,0);
    check(*full,3,0);
    {
        const Lock lock(tmp.path,Lock::Mode::SharedTry);
        const auto next=DurableAppend::pin_pending_prefix(tmp.path,spec,3*width,3*bound_metadata_bytes);
        require(next && next->name()!=name && next->size()==1,"new pending prefix identity");
        check(*next,1,3);
    }
    require(bool(queue->flush()),"second prefix fixture publish");
    queue.reset();
    check(*full,3,0);
}

void pending_block_audit() {
    using Lock=hnswlib::hare::detail::SourceStateLock;
    constexpr size_t record=width+bound_metadata_bytes+8;
    constexpr size_t block_rows=64*1024/record;
    // More than two full blocks and a partial final block. Distinct
    // labels and coordinates expose an incorrect block-local ordinal.
    constexpr size_t n=2*block_rows+3;
    const TempDir tmp;
    ManifestStore store(tmp.path);
    store.initialize(spec);
    const auto rows=make_rows(n+1);
    const auto input=std::span<const float>(rows);
    const std::string name="seg-dq-blocks";
    const auto path=queue_path(tmp.path,name);
    std::unique_ptr<DurableAppend> queue;
    std::unique_ptr<const DurableAppend::PendingPrefix> prefix;
    {
        const Lock lock(tmp.path,Lock::Mode::Exclusive);
        queue=std::make_unique<DurableAppend>(tmp.path,(n+1)*width,
            (n+1)*bound_metadata_bytes,name);
        append_rows(*queue,input.first(n*spec.dimension));
    }
    {
        const Lock lock(tmp.path,Lock::Mode::SharedTry);
        prefix=DurableAppend::pin_pending_prefix(tmp.path,spec,(n+1)*width,
                                                 (n+1)*bound_metadata_bytes);
        require(prefix && prefix->size()==n,"multi-block captured row count");
    }
    // A later row lies beyond the captured final partial block.
    {
        const Lock lock(tmp.path,Lock::Mode::Exclusive);
        append_rows(*queue,input.last(spec.dimension),n);
    }
    const auto check=[&](const DurableAppend::PendingPrefix& p,size_t count) {
        size_t seen=0;
        p.visit([&](size_t label,const OffsetEntry& e) {
            require(seen<count && label==1000+seen*3 && same(e,entry(seen)),
                    "multi-block pending record order or association");
            ++seen;
        });
        require(seen==count,"multi-block pending visit length");
    };
    check(*prefix,n);
    require(bool(queue->flush()),"multi-block fixture publication");
    require(!std::filesystem::exists(path),"multi-block pending inode not unlinked");
    check(*prefix,n);
    queue.reset();
    prefix.reset();

    // Independent corrupt-file fixture. Check failures both after a
    // full block and at the final partial block. All earlier valid
    // callbacks are provisional; the corrupted record is never visited.
    const TempDir bad_dir;
    ManifestStore bad_store(bad_dir.path);
    bad_store.initialize(spec);
    const auto bad_path=queue_path(bad_dir.path,name);
    {
        const Lock lock(bad_dir.path,Lock::Mode::Exclusive);
        DurableAppend q(bad_dir.path,n*width,n*bound_metadata_bytes,name);
        append_rows(q,input.first(n*spec.dimension));
    }
    const auto good=read_file(bad_path);
    for (size_t ordinal : {block_rows,n-1}) {
        auto bad=good;
        bad[64+ordinal*record+width]^=1; // corrupt metadata, keep framing
        write_file(bad_path,bad);
        std::unique_ptr<const DurableAppend::PendingPrefix> damaged;
        {
            const Lock lock(bad_dir.path,Lock::Mode::SharedTry);
            damaged=DurableAppend::pin_pending_prefix(bad_dir.path,spec,n*width,
                                                      n*bound_metadata_bytes);
        }
        require(damaged && damaged->size()==n,"multi-block corruption fixture");
        size_t seen=0;
        reject([&]{ damaged->visit([&](size_t,const OffsetEntry&){++seen;}); });
        require(seen==ordinal,"corrupt multi-block row reached visitor");
    }
}

void restart_audit() {
    const TempDir tmp;
    ManifestStore store(tmp.path);
    store.initialize(spec);
    constexpr size_t n=65;
    const auto rows=make_rows(n);
    const auto path=queue_path(tmp.path,"seg-dq-first");
    {
        DurableAppend q(tmp.path,n*width,n*bound_metadata_bytes,"seg-dq-first");
        append_rows(q,std::span<const float>(rows).first(17*spec.dimension));
        require(q.size()==17 && q.staged_bytes()==17*width &&
                q.staged_metadata_bytes()==17*bound_metadata_bytes,"queue accounting");
        require(std::filesystem::file_size(path)==64+17*(width+bound_metadata_bytes+8),"queue file length");
        const auto before=read_file(path);
        auto bad=std::vector<float>(spec.dimension,std::numeric_limits<float>::infinity());
        reject([&]{ q.append(bad,1000+(999)*3,entry(999)); });
        reject([&]{ q.append(std::span<const float>(rows).first(31),1000+(999)*3,entry(999)); });
        require(q.size()==17 && read_file(path)==before,"rejected row changed queue");
        reject([&]{ DurableAppend competing(tmp.path,n*width,n*bound_metadata_bytes); });
        reject([&]{ DurableAppend competing(tmp.path,n*width,n*bound_metadata_bytes,"seg-dq-other"); });
        q.sync();
    }
    require(store.read().entries.empty(),"destructor published pending rows");
    reject([&]{ DurableAppend small(tmp.path,16*width,n*bound_metadata_bytes); });
    reject([&]{ DurableAppend small(tmp.path,n*width,16*bound_metadata_bytes); });
    reject([&]{ DurableAppend another(tmp.path,n*width,n*bound_metadata_bytes,"seg-dq-other"); });
    {
        DurableAppend q(tmp.path,n*width,n*bound_metadata_bytes);
        require(q.name()=="seg-dq-first" && q.size()==17,"restart discovery");
        append_rows(q,std::span<const float>(rows).subspan(17*spec.dimension),17);
        require(!q.can_append(),"queue capacity not enforced");
        reject([&]{ q.append(std::span<const float>(rows).first(spec.dimension),1000+(n)*3,entry(n)); });
        require(!q.can_append() && q.size()==n,"overflow changed queue");
        const auto published=q.flush(ValidationPolicy::Full);
        require(published && published->generation==2 && published->entries.size()==1 &&
                published->entries[0].rows==n,"queue flush");
        require(!std::filesystem::exists(path) && q.size()==0 && !q.can_append() &&
                !q.flush(),"successful flush did not finish queue");
    }
    reject([&]{ DurableAppend absent(tmp.path,n*width,n*bound_metadata_bytes); });
    const auto pin=store.pin(n*stride,n*bound_metadata_bytes,ResidencyPolicy::Pageable,ValidationPolicy::Full);
    check_bundle(*pin.segments()[0],rows);
    reject([&]{ DurableAppend reused(tmp.path,n*width,n*bound_metadata_bytes,"seg-dq-first"); });
    {
        DurableAppend empty(tmp.path,0,0,"seg-dq-empty");
        require(!empty.can_append() && !empty.flush() &&
                store.read().generation==2,"empty durable flush");
    }
    require(!std::filesystem::exists(queue_path(tmp.path,"seg-dq-empty")),"empty queue remains");
}

void interrupted_publication(bool committed_before_exit) {
    const TempDir tmp;
    ManifestStore store(tmp.path);
    store.initialize(spec);
    constexpr size_t n=17, suffix=3;
    const auto rows=make_rows(n);
    const auto extra=make_rows(suffix);
    const std::string name="seg-dq-interrupted";
    const auto path=queue_path(tmp.path,name);
    {
        DurableAppend q(tmp.path,n*width,n*bound_metadata_bytes,name);
        append_rows(q,rows);
        q.sync();
    }
    // Reproduce the two interruption points with the same already-encoded
    // canonical data and the exact durable commit protocol. The queue stays
    // on disk. No process is allowed to create unrelated reserved bundles.
    publish_fixture(tmp.path,name,rows);
    reject([&]{ (void)store.append(name,n*stride,n*bound_metadata_bytes); });
    if (committed_before_exit)
        require(store.commit_pending(name,n*stride,n*bound_metadata_bytes).generation==2,"fixture commit");
    publish_fixture(tmp.path,"seg-extra",extra,n);
    const auto appended=store.append("seg-extra",suffix*stride,suffix*bound_metadata_bytes);
    if (committed_before_exit) {
        const auto old=store.pin((n+suffix)*stride,(n+suffix)*bound_metadata_bytes,ResidencyPolicy::Pageable);
        const auto merged=BoundSegment::merge_segments(old.segments(),(n+suffix)*stride);
        merged.publish_bundle(tmp.path/"seg-merged");
        // Even a valid, current prefix may not retire a still-pending
        // committed durable segment.
        require(!store.replace_prefix(appended,2,"seg-merged",(n+suffix)*stride,(n+suffix)*bound_metadata_bytes),
                "consolidation removed durable commit evidence");
        require(store.read().generation==appended.generation,"blocked merge changed manifest");
    }
    {
        DurableAppend recovered(tmp.path,n*width,n*bound_metadata_bytes);
        require(recovered.size()==n && !recovered.can_append(),"completed bundle not sealed");
        reject([&]{ recovered.append(std::span<const float>(rows).first(spec.dimension),1000+(999)*3,entry(999)); });
        const auto result=recovered.flush();
        require(result && result->entries.size()==2 &&
                result->generation==appended.generation+(committed_before_exit?0:1),
                "recovery duplicated or lost manifest commit");
    }
    require(!std::filesystem::exists(path),"recovered queue not removed");
    const auto pin=store.pin((n+suffix)*stride,(n+suffix)*bound_metadata_bytes,
                            ResidencyPolicy::Pageable,ValidationPolicy::Full);
    size_t matches=0;
    for (size_t i=0;i<pin.segments().size();++i) {
        if (pin.manifest().entries[i].name==name) {
            check_bundle(*pin.segments()[i],rows);
            ++matches;
        }
    }
    require(matches==1,"recovered durable segment count");
    if (committed_before_exit) {
        const auto merged=store.replace_prefix(pin.manifest(),2,"seg-merged",
                                                (n+suffix)*stride,(n+suffix)*bound_metadata_bytes);
        require(merged && merged->entries.size()==1,"cleaned queue still blocked merge");
    }
    reject([&]{ (void)store.commit_pending(name,n*stride,n*bound_metadata_bytes); });
}

void corruption_audit() {
    const TempDir tmp;
    ManifestStore store(tmp.path);
    store.initialize(spec);
    const auto rows=make_rows(2);
    const std::string name="seg-dq-bad";
    const auto path=queue_path(tmp.path,name);
    {
        DurableAppend q(tmp.path,2*width,2*bound_metadata_bytes,name);
        append_rows(q,rows);
        q.sync();
    }
    const auto good=read_file(path);
    auto malformed=[&](const std::string& bytes) {
        write_file(path,bytes);
        reject([&]{ DurableAppend q(tmp.path,2*width,2*bound_metadata_bytes); });
        require(read_file(path)==bytes,"recovery silently repaired invalid queue");
    };
    malformed(good.substr(0,63));
    malformed(good.substr(0,good.size()-1));
    malformed(good+"x");
    { auto bad=good; bad[24]^=1; malformed(bad); }
    { auto bad=good; bad[64+8]^=1; malformed(bad); }
    { auto bad=good; bad[64+width]^=1; malformed(bad); }
    { auto bad=good; bad[64+width+36]^=1; malformed(bad); }
    { auto bad=good; bad[7]='1'; bad[8]=1; malformed(bad); }
    { auto bad=good; bad.back()^=1; malformed(bad); }
    { auto bad=good;
      const size_t record=width+bound_metadata_bytes+8;
      bad.replace(64,record,good.substr(64+record,record));
      bad.replace(64+record,record,good.substr(64,record));
      malformed(bad); }
    // Capture a structurally valid but corrupt record prefix. Header
    // admission alone must never be treated as full record validation.
    {
        auto bad=good;
        bad[64+width]^=1;
        write_file(path,bad);
        std::unique_ptr<const DurableAppend::PendingPrefix> prefix;
        {
            const hnswlib::hare::detail::SourceStateLock state(tmp.path,
                hnswlib::hare::detail::SourceStateLock::Mode::SharedTry);
            prefix=DurableAppend::pin_pending_prefix(tmp.path,spec,2*width,2*bound_metadata_bytes);
        }
        require(prefix && prefix->size()==2,"corrupt prefix header fixture");
        reject([&]{ prefix->visit([](size_t,const OffsetEntry&){}); });
    }
    write_file(path,good);
    // A valid but unrelated bundle at the fixed name cannot be mistaken
    // for a previous publication, even with identical numerical codes.
    // Same numerical codes and same OffsetEntry values, but wrong slots.
    auto index=std::make_shared<const MemoryIndex>(spec,rows);
    BoundSegment wrong(index,{entry(0),entry(1)},{1001,1004});
    wrong.publish_bundle(tmp.path/name);
    {
        DurableAppend q(tmp.path,2*width,2*bound_metadata_bytes);
        reject([&]{ (void)q.flush(); });
        require(q.size()==2 && !q.can_append(),"conflicting bundle consumed queue");
    }
    require(read_file(path)==good && store.read().entries.empty(),
            "conflicting bundle changed queue or manifest");
    std::filesystem::remove_all(tmp.path/name);
    {
        DurableAppend q(tmp.path,2*width,2*bound_metadata_bytes);
        const auto result=q.flush();
        require(result && result->entries.size()==1,"retry after explicit fixture cleanup");
    }
}

void process_exit_audit() {
    const TempDir tmp;
    ManifestStore store(tmp.path);
    store.initialize(spec);
    const auto rows=make_rows(3);
    const pid_t child=::fork();
    if (child<0) throw std::runtime_error("fork failed");
    if (!child) {
        try {
            DurableAppend q(tmp.path,3*width,3*bound_metadata_bytes,"seg-dq-child");
            append_rows(q,rows);
            q.sync();
            ::_exit(0); // bypass destructors; release locks via process exit
        } catch (...) { ::_exit(1); }
    }
    int status=0;
    pid_t waited;
    do { waited=::waitpid(child,&status,0); } while (waited<0 && errno==EINTR);
    require(waited==child && WIFEXITED(status) && WEXITSTATUS(status)==0,"child queue writer");
    DurableAppend resumed(tmp.path,3*width,3*bound_metadata_bytes);
    require(resumed.size()==3,"process exit lost synced queue");
    require(bool(resumed.flush()),"process recovery flush");
    const auto pin=store.pin(3*stride,3*bound_metadata_bytes,ResidencyPolicy::Pageable);
    check_bundle(*pin.segments()[0],rows);
}
} // namespace

int main() {
    try {
        prepared_audit();
        pending_prefix_audit();
        pending_block_audit();
        restart_audit();
        interrupted_publication(false);
        interrupted_publication(true);
        corruption_audit();
        process_exit_audit();
        std::cout << "HARE durable append: encoded restart, interrupted commit recovery, retirement guard, torn-record rejection and process-exit lock release passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE durable append test: " << e.what() << '\n';
        return 1;
    }
}
