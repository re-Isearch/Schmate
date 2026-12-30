// Model-independent POSIX publication/reader/writer regression gate.
#include "hnswlib/hare/hare_manifest.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

namespace {
using namespace hnswlib::hare;
constexpr IndexSpec spec{32,6,42};
constexpr size_t stride=32/8+16+32*6/8;
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::length_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid manifest operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-manifest-test-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path,ec);
    }
};
struct Fd {
    int fd;
    explicit Fd(const std::filesystem::path& path) : fd(::open(path.c_str(),O_RDWR|O_CLOEXEC)) {
        if (fd<0) throw std::runtime_error("test lock open failed");
    }
    Fd(const Fd&)=delete;
    ~Fd() { if (fd>=0) ::close(fd); }
};
std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary);
    std::ostringstream out;
    out<<in.rdbuf();
    require(bool(in) && bool(out),"manifest test read failed");
    return out.str();
}
void write_file(const std::filesystem::path& path,const std::string& bytes) {
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
    out.close();
    require(bool(out),"manifest test write failed");
}
void put(std::string& bytes,size_t offset,uint64_t value,size_t width) {
    for (size_t i=0;i<width;++i) bytes.at(offset+i)=static_cast<char>((value>>(8*i))&255u);
}
void repair_checksum(std::string& bytes) {
    uint64_t hash=14695981039346656037ull;
    for (size_t i=0;i<bytes.size()-8;++i) {
        hash^=static_cast<unsigned char>(bytes[i]);
        hash*=1099511628211ull;
    }
    put(bytes,bytes.size()-8,hash,8);
}
void publish(const std::filesystem::path& root,const std::string& name,size_t n,
             int64_t sid,float value,IndexSpec codec=spec) {
    std::vector<float> rows(n*codec.dimension,value);
    std::vector<OffsetEntry> offsets;
    std::vector<size_t> labels;
    for (size_t i=0;i<n;++i) {
        offsets.push_back({sid+static_cast<int64_t>(i),0,0,0,16,80});
        labels.push_back(static_cast<size_t>(sid)+i);
    }
    auto index=std::make_shared<const MemoryIndex>(codec,rows);
    BoundSegment segment(index,std::move(offsets),std::move(labels));
    segment.publish_bundle(root/name);
}
std::vector<std::string> names(const SegmentManifest& m) {
    std::vector<std::string> out;
    for (const auto& e : m.entries) out.push_back(e.name);
    return out;
}
void same_hits(const std::vector<BoundSearchHit>& a,const std::vector<BoundSearchHit>& b) {
    require(a.size()==b.size(),"generation changed hit count");
    for (size_t i=0;i<a.size();++i)
        require(a[i].label==b[i].label &&
                a[i].offset.sid==b[i].offset.sid && a[i].offset.span==b[i].offset.span &&
                a[i].offset.file_start==b[i].offset.file_start &&
                a[i].offset.file_end==b[i].offset.file_end &&
                a[i].offset.start_tok==b[i].offset.start_tok &&
                a[i].offset.end_tok==b[i].offset.end_tok &&
                a[i].hit.distance==b[i].hit.distance,"generation changed source hit");
}
void stale_process_lock(const std::filesystem::path& root) {
    const auto path=root/".hare-writer.lock";
    const pid_t child=::fork();
    if (child<0) throw std::runtime_error("fork failed");
    if (!child) {
        const int fd=::open(path.c_str(),O_RDWR|O_CLOEXEC);
        if (fd<0 || ::flock(fd,LOCK_EX|LOCK_NB)!=0) ::_exit(1);
        ::_exit(0); // no explicit unlock, kernel closes descriptor
    }
    int status=0;
    pid_t waited;
    do { waited=::waitpid(child,&status,0); } while (waited<0 && errno==EINTR);
    require(waited==child && WIFEXITED(status) && WEXITSTATUS(status)==0,
            "child lock acquisition failed");
    Fd fd(path);
    require(::flock(fd.fd,LOCK_EX|LOCK_NB)==0,"dead process left locked inode");
}
void malformed_manifests(const std::string& two_entries) {
    const TempDir tmp;
    ManifestStore store(tmp.path);
    const auto path=tmp.path/"active.hman";
    auto bad=[&](const std::string& bytes) {
        write_file(path,bytes);
        reject([&]{ (void)store.read(); });
        reject([&]{ (void)store.initialize(spec); });
        require(read_file(path)==bytes,"invalid manifest overwritten");
    };
    bad(two_entries.substr(0,two_entries.size()-1));
    bad(two_entries+"x");
    { auto bytes=two_entries; bytes.back()^=1; bad(bytes); }
    { auto bytes=two_entries; put(bytes,28,1,4); repair_checksum(bytes); bad(bytes); }
    { auto bytes=two_entries; put(bytes,32,0,8); repair_checksum(bytes); bad(bytes); }
    { auto bytes=two_entries; put(bytes,40,UINT64_MAX,8); repair_checksum(bytes); bad(bytes); }
    { auto bytes=two_entries; put(bytes,64,129,4); repair_checksum(bytes); bad(bytes); }
    { auto bytes=two_entries; put(bytes,72,UINT64_MAX,8); repair_checksum(bytes); bad(bytes); }
    // Both names are exactly five bytes in the fixture; keep the checksum
    // valid to exercise duplicate-name and name-grammar admission.
    require(two_entries.substr(96,5)=="seg-a" && two_entries.substr(133,5)=="seg-b",
            "manifest malformed-input fixture layout");
    { auto bytes=two_entries; bytes.replace(133,5,"seg-a"); repair_checksum(bytes); bad(bytes); }
    { auto bytes=two_entries; bytes.replace(96,5,"../xx"); repair_checksum(bytes); bad(bytes); }
    auto exhausted=two_entries;
    put(exhausted,32,UINT64_MAX,8);
    repair_checksum(exhausted);
    write_file(path,exhausted);
    publish(tmp.path,"seg-extra",1,77,0.25f);
    reject([&]{ (void)store.append("seg-extra",stride,bound_metadata_bytes); });
    require(read_file(path)==exhausted,"generation exhaustion changed manifest");
}
void substituted_metadata(const std::filesystem::path& root,
                          const SegmentManifest& current) {
    const TempDir tmp;
    const auto copy=tmp.path;
    std::filesystem::copy_file(root/"active.hman",copy/"active.hman");
    for (const auto& e : current.entries)
        std::filesystem::copy(root/e.name,copy/e.name,std::filesystem::copy_options::recursive);
    ManifestStore store(copy);
    {
        const auto good=store.pin(63*stride,63*bound_metadata_bytes,ResidencyPolicy::Pageable);
        require(good.segments().size()==2,"copied manifest fixture");
    }
    publish(copy,"seg-substitute",15,INT64_C(0x70000000000),0.5f);
    require(read_file(copy/"seg-c"/"vectors.hare")==
            read_file(copy/"seg-substitute"/"vectors.hare"),"identical numerical fixture");
    std::filesystem::copy_file(copy/"seg-substitute"/"offsets.hoff",
        copy/"seg-c"/"offsets.hoff",std::filesystem::copy_options::overwrite_existing);
    // The pair is internally valid: only the manifest knows that its
    // metadata came from a different published segment.
    {
        const auto pair=BoundSegment::map_bundle(copy/"seg-c",15*stride,15*bound_metadata_bytes,
                                                  ResidencyPolicy::Pageable);
        require(pair.offsets()[0].sid==INT64_C(0x70000000000),"substitution fixture");
    }
    reject([&]{ (void)store.pin(63*stride,63*bound_metadata_bytes,ResidencyPolicy::Pageable); });
}
void audit() {
    const TempDir tmp;
    const auto root=tmp.path;
    ManifestStore store(root);
    reject([&]{ (void)store.read(); });
    const auto initial=store.initialize(spec);
    require(initial.generation==1 && initial.entries.empty(),"initial generation");
    reject([&]{ (void)store.initialize(spec); });
    const auto empty=store.pin(0,0,ResidencyPolicy::Pageable);
    require(empty.segments().empty(),"empty manifest pin");
    reject([&]{ (void)store.pin(0,0,static_cast<ResidencyPolicy>(99)); });

    const auto lock_path=root/".hare-writer.lock";
    struct stat lock_before{}, lock_after{};
    require(::stat(lock_path.c_str(),&lock_before)==0,"missing permanent lock");
    stale_process_lock(root);
    publish(root,"seg-a",17,INT64_C(0x10000000000),0.25f);
    publish(root,"seg-b",31,INT64_C(0x20000000000),-0.25f);
    publish(root,"seg-c",15,INT64_C(0x30000000000),0.5f);
    publish(root,"seg-wrong",1,9,0.5f,IndexSpec{32,6,43});
    const auto a=store.append("seg-a",17*stride,17*bound_metadata_bytes);
    require(a.generation==2 && names(a)==std::vector<std::string>{"seg-a"},"append A");
    reject([&]{ (void)store.append("seg-a",17*stride,17*bound_metadata_bytes); });
    reject([&]{ (void)store.append("../seg-b",31*stride,31*bound_metadata_bytes); });
    reject([&]{ (void)store.append("seg-missing",stride,bound_metadata_bytes); });
    reject([&]{ (void)store.append("seg-wrong",stride,bound_metadata_bytes); });
    reject([&]{ (void)store.append("seg-b",31*stride-1,31*bound_metadata_bytes); });
    require(store.read().generation==2,"failed append changed generation");
    const auto base=store.append("seg-b",31*stride,31*bound_metadata_bytes);
    require(base.generation==3 && names(base)==std::vector<std::string>{"seg-a","seg-b"},
            "append B");
    malformed_manifests(read_file(root/"active.hman"));
    const auto old=store.pin(48*stride,48*bound_metadata_bytes,ResidencyPolicy::Pageable,ValidationPolicy::Full);
    reject([&]{ (void)store.pin(48*stride-1,48*bound_metadata_bytes,ResidencyPolicy::Pageable); });
    reject([&]{ (void)store.pin(48*stride,48*bound_metadata_bytes-1,ResidencyPolicy::Pageable); });
    std::vector<float> q(spec.dimension,0.5f);
    const auto old_hits=BoundSegment::search_segments(old.segments(),q,{5,13});

    // Expensive consolidation happens before acquiring the writer lock.
    const auto merged=BoundSegment::merge_segments(old.segments(),48*stride);
    merged.publish_bundle(root/"seg-ab");
    merged.publish_bundle(root/"seg-stale");
    // Interleaving: C arrives after the merge starts but before publication.
    const auto appended=store.append("seg-c",15*stride,15*bound_metadata_bytes);
    require(appended.generation==4,"append during merge");
    const auto before=store.refresh(old,63*stride,63*bound_metadata_bytes);
    require(before.segments()[0]==old.segments()[0] &&
            before.segments()[1]==old.segments()[1],"append refreshed existing mappings");
    reject([&]{ (void)store.refresh(old,63*stride-1,63*bound_metadata_bytes); });
    reject([&]{ (void)store.refresh(old,63*stride,63*bound_metadata_bytes-1); });
    {
        const TempDir other;
        ManifestStore different(other.path);
        different.initialize(spec);
        reject([&]{ (void)different.refresh(old,63*stride,63*bound_metadata_bytes); });
    }
    const auto expected=BoundSegment::search_segments(before.segments(),q,{10,30});
    reject([&]{ (void)store.replace_prefix(base,2,"seg-c",15*stride,15*bound_metadata_bytes); });
    const auto replacement=store.replace_prefix(base,2,"seg-ab",48*stride,48*bound_metadata_bytes);
    require(replacement && replacement->generation==5 &&
            names(*replacement)==std::vector<std::string>{"seg-ab","seg-c"},
            "merge lost appended suffix");
    const auto now=store.refresh(before,63*stride,63*bound_metadata_bytes);
    require(now.segments()[1]==before.segments()[2] &&
            now.segments()[0]!=before.segments()[0] &&
            now.segments()[0]!=before.segments()[1],"merge did not reuse only surviving bundle");
    const auto unchanged=store.refresh(now,63*stride,63*bound_metadata_bytes);
    require(unchanged.segments()[0]==now.segments()[0] &&
            unchanged.segments()[1]==now.segments()[1],"unchanged generation reopened bundles");
    const auto fresh=store.pin(63*stride,63*bound_metadata_bytes,ResidencyPolicy::Pageable,ValidationPolicy::Full);
    require(fresh.segments()[0]!=now.segments()[0] &&
            fresh.segments()[1]!=now.segments()[1],"explicit fresh pin reused a mapping");
    same_hits(expected,BoundSegment::search_segments(now.segments(),q,{10,30}));
    same_hits(old_hits,BoundSegment::search_segments(old.segments(),q,{5,13}));
    const auto bytes_before_stale=read_file(root/"active.hman");
    require(!store.replace_prefix(base,2,"seg-stale",48*stride,48*bound_metadata_bytes),
            "stale consolidation replaced live prefix");
    require(read_file(root/"active.hman")==bytes_before_stale,"stale merge modified manifest");
    substituted_metadata(root,*replacement);

    // Independent reader opens without acquiring the writer lock. Release
    // before waiting for a failed test to finish, rather than deadlocking.
    {
        Fd fd(lock_path);
        require(::flock(fd.fd,LOCK_EX)==0,"test writer lock failed");
        auto reader=std::async(std::launch::async,[&]{
            const auto pinned=store.pin(63*stride,63*bound_metadata_bytes,ResidencyPolicy::Pageable);
            return pinned.manifest().generation;
        });
        const auto status=reader.wait_for(std::chrono::seconds(5));
        require(::flock(fd.fd,LOCK_UN)==0,"test writer unlock failed");
        const auto generation=reader.get();
        require(status==std::future_status::ready && generation==5,
                "reader waited for manifest writer");
    }
    publish(root,"seg-d",2,INT64_C(0x40000000000),0.125f);
    publish(root,"seg-e",3,INT64_C(0x50000000000),-0.125f);
    auto d=std::async(std::launch::async,[&]{ return store.append("seg-d",2*stride,2*bound_metadata_bytes); });
    auto e=std::async(std::launch::async,[&]{ return store.append("seg-e",3*stride,3*bound_metadata_bytes); });
    const auto dg=d.get().generation, eg=e.get().generation;
    require(std::min(dg,eg)==6 && std::max(dg,eg)==7,"writers not serialized");
    const auto final=store.pin(68*stride,68*bound_metadata_bytes,ResidencyPolicy::Pageable);
    require(final.manifest().generation==7 && final.segments().size()==4,
            "concurrent append lost a segment");
    auto final_names=names(final.manifest());
    require(final_names[0]=="seg-ab" && final_names[1]=="seg-c","live prefix changed");
    std::sort(final_names.begin()+2,final_names.end());
    require(final_names[2]=="seg-d" && final_names[3]=="seg-e","concurrent append suffix");
    require(::stat(lock_path.c_str(),&lock_after)==0 &&
            lock_before.st_dev==lock_after.st_dev && lock_before.st_ino==lock_after.st_ino,
            "writer lock inode replaced");
    // Explicit retirement only after no new reader can still be opening
    // the old list. Already pinned readers retain their immutable mappings.
    std::filesystem::remove_all(root/"seg-a");
    std::filesystem::remove_all(root/"seg-b");
    same_hits(old_hits,BoundSegment::search_segments(old.segments(),q,{5,13}));
    same_hits(expected,BoundSegment::search_segments(before.segments(),q,{10,30}));
    // Release the previous pin immediately after refreshing: shared
    // bundle ownership must survive destruction of the old pin object.
    const auto reused=[&] {
        const auto temporary=store.pin(68*stride,68*bound_metadata_bytes,ResidencyPolicy::Pageable);
        return store.refresh(temporary,68*stride,68*bound_metadata_bytes);
    }();
    same_hits(BoundSegment::search_segments(final.segments(),q,{10,30}),
              BoundSegment::search_segments(reused.segments(),q,{10,30}));
    for (const auto& file : std::filesystem::directory_iterator(root))
        require(file.path().filename().string().rfind(".hare-manifest-",0)!=0,
                "abandoned manifest stage");
}
} // namespace

int main() {
    try {
        audit();
        std::cout << "HARE manifest: concurrent appends, prefix consolidation, stale merge rejection, lock-free pins and incremental refresh, companion identities and process-exit lock release passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE manifest test: " << e.what() << '\n';
        return 1;
    }
}
