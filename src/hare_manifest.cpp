// POSIX manifest publication. Compaction and admission run outside flock.
#include "hnswlib/hare/hare_manifest.h"
#include "hnswlib/hare/hare_queue_contract.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdlib>
#include <cstdio>

namespace hnswlib::hare {
namespace {
constexpr std::array<uint8_t,8> magic={'H','A','R','E','M','A','N','1'};
constexpr size_t header_size=64, trailer_size=8, entry_header_size=32;
constexpr size_t max_name=128, max_entries=16384;
constexpr size_t max_file_size=header_size+max_entries*(entry_header_size+max_name)+trailer_size;
constexpr const char* manifest_name="active.hman";
constexpr const char* lock_name=".hare-writer.lock";
static_assert(sizeof(size_t)<=sizeof(uint64_t));

bool same_spec(IndexSpec a,IndexSpec b) {
    return a.dimension==b.dimension && a.residual_bits==b.residual_bits &&
           a.transform_seed==b.transform_seed;
}
void check_spec(IndexSpec spec) {
    const size_t d=spec.dimension;
    if (d<8 || d>32768 || (d&(d-1)) || spec.residual_bits<2 || spec.residual_bits>6)
        throw std::invalid_argument("invalid HARE manifest codec");
}
void check_name(const std::string& name) {
    if (name.size()<=4 || name.size()>max_name || name.rfind("seg-",0)!=0)
        throw std::invalid_argument("invalid HARE manifest segment name");
    for (unsigned char ch : name)
        if (!((ch>='a' && ch<='z') || (ch>='A' && ch<='Z') ||
              (ch>='0' && ch<='9') || ch=='-' || ch=='_' || ch=='.'))
            throw std::invalid_argument("invalid HARE manifest segment name");
}
size_t add_rows(size_t a,size_t b) {
    if (b>std::numeric_limits<size_t>::max()-a)
        throw std::length_error("HARE manifest row count overflow");
    return a+b;
}
size_t check_manifest(const SegmentManifest& m) {
    check_spec(m.spec);
    if (!m.generation || m.entries.size()>max_entries)
        throw std::invalid_argument("invalid HARE manifest generation or entry count");
    std::unordered_set<std::string> seen;
    size_t rows=0;
    for (const auto& entry : m.entries) {
        check_name(entry.name);
        if (!seen.insert(entry.name).second)
            throw std::invalid_argument("duplicate HARE manifest segment");
        rows=add_rows(rows,entry.rows);
    }
    return rows;
}
void put_le(uint8_t* p,uint64_t v,size_t bytes) {
    for (size_t i=0;i<bytes;++i) p[i]=static_cast<uint8_t>(v>>(8*i));
}
uint64_t get_le(const uint8_t* p,size_t bytes) {
    uint64_t v=0;
    for (size_t i=0;i<bytes;++i) v|=uint64_t(p[i])<<(8*i);
    return v;
}
uint64_t checksum(std::span<const uint8_t> bytes) {
    uint64_t hash=14695981039346656037ull;
    for (uint8_t v : bytes) {
        hash^=v;
        hash*=1099511628211ull;
    }
    return hash;
}
std::vector<uint8_t> encode(const SegmentManifest& m) {
    (void)check_manifest(m);
    size_t payload=0;
    for (const auto& entry : m.entries) payload+=entry_header_size+entry.name.size();
    std::vector<uint8_t> bytes(header_size+payload+trailer_size,0);
    std::copy(magic.begin(),magic.end(),bytes.begin());
    put_le(bytes.data()+8,1,4);
    put_le(bytes.data()+12,header_size,4);
    put_le(bytes.data()+16,m.spec.dimension,4);
    put_le(bytes.data()+20,m.spec.residual_bits,4);
    put_le(bytes.data()+24,m.spec.transform_seed,4);
    put_le(bytes.data()+32,m.generation,8);
    put_le(bytes.data()+40,m.entries.size(),8);
    put_le(bytes.data()+48,payload,8);
    size_t pos=header_size;
    for (const auto& entry : m.entries) {
        put_le(bytes.data()+pos,entry.name.size(),4);
        put_le(bytes.data()+pos+8,entry.rows,8);
        put_le(bytes.data()+pos+16,entry.numerical_checksum,8);
        put_le(bytes.data()+pos+24,entry.metadata_checksum,8);
        pos+=entry_header_size;
        std::copy(entry.name.begin(),entry.name.end(),bytes.begin()+pos);
        pos+=entry.name.size();
    }
    put_le(bytes.data()+pos,checksum(std::span<const uint8_t>(bytes).first(pos)),trailer_size);
    return bytes;
}
SegmentManifest decode(std::span<const uint8_t> bytes) {
    if (bytes.size()<header_size+trailer_size || bytes.size()>max_file_size)
        throw std::invalid_argument("invalid HARE manifest file length");
    const auto* p=bytes.data();
    const size_t end=bytes.size()-trailer_size;
    if (!std::equal(magic.begin(),magic.end(),p) || get_le(p+8,4)!=1 ||
        get_le(p+12,4)!=header_size || get_le(p+28,4)!=0 || get_le(p+56,8)!=0 ||
        get_le(p+48,8)!=end-header_size ||
        get_le(p+end,trailer_size)!=checksum(bytes.first(end)))
        throw std::invalid_argument("invalid HARE manifest header or checksum");
    const uint64_t count=get_le(p+40,8);
    if (count>max_entries || count>(end-header_size)/entry_header_size)
        throw std::invalid_argument("invalid HARE manifest entry count");
    SegmentManifest m{{static_cast<size_t>(get_le(p+16,4)),
                       static_cast<unsigned>(get_le(p+20,4)),
                       static_cast<uint32_t>(get_le(p+24,4))},get_le(p+32,8),{}};
    m.entries.reserve(static_cast<size_t>(count));
    size_t pos=header_size;
    for (uint64_t i=0;i<count;++i) {
        if (end-pos<entry_header_size)
            throw std::invalid_argument("truncated HARE manifest entry");
        const auto len=static_cast<size_t>(get_le(p+pos,4));
        const auto rows=get_le(p+pos+8,8);
        if (!len || len>max_name || len>end-pos-entry_header_size ||
            rows>std::numeric_limits<size_t>::max() || get_le(p+pos+4,4)!=0)
            throw std::invalid_argument("invalid HARE manifest entry");
        m.entries.push_back({std::string(reinterpret_cast<const char*>(p+pos+entry_header_size),len),
                             static_cast<size_t>(rows),get_le(p+pos+16,8),get_le(p+pos+24,8)});
        pos+=entry_header_size+len;
    }
    if (pos!=end) throw std::invalid_argument("trailing HARE manifest bytes");
    (void)check_manifest(m);
    return m;
}

class Fd {
    int fd_;
public:
    explicit Fd(int fd) noexcept : fd_(fd) {}
    Fd(const Fd&)=delete;
    Fd& operator=(const Fd&)=delete;
    ~Fd() { if (fd_>=0) ::close(fd_); }
    int get() const noexcept { return fd_; }
    void close_checked() {
        const int fd=std::exchange(fd_,-1);
        if (::close(fd)!=0)
            throw std::system_error(errno,std::generic_category(),"HARE manifest close");
    }
};
[[noreturn]] void io_error(const char* operation) {
    throw std::system_error(errno,std::generic_category(),operation);
}
struct stat regular_stat(int fd) {
    struct stat st{};
    if (::fstat(fd,&st)!=0) io_error("HARE manifest fstat");
    if (!S_ISREG(st.st_mode)) throw std::invalid_argument("HARE manifest/lock must be a regular file");
    return st;
}
class WriterLock {
    Fd fd_;
public:
    explicit WriterLock(const std::filesystem::path& root)
        : fd_(::open((root/lock_name).c_str(),O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600)) {
        if (fd_.get()<0) io_error("HARE writer lock open");
        (void)regular_stat(fd_.get());
        int rc;
        do { rc=::flock(fd_.get(),LOCK_EX); } while (rc!=0 && errno==EINTR);
        if (rc!=0) io_error("HARE writer flock");
    }
    // Close releases this lock, also on process death once all references
    // to the descriptor are closed. The lock pathname is permanent.
};
void read_exact(int fd,std::span<uint8_t> bytes) {
    size_t pos=0;
    while (pos<bytes.size()) {
        const auto n=::read(fd,bytes.data()+pos,bytes.size()-pos);
        if (n<0 && errno==EINTR) continue;
        if (n<0) io_error("HARE manifest read");
        if (!n) throw std::invalid_argument("truncated HARE manifest");
        pos+=static_cast<size_t>(n);
    }
}
SegmentManifest read_manifest(const std::filesystem::path& root) {
    const Fd fd(::open((root/manifest_name).c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK));
    if (fd.get()<0) io_error("HARE manifest open");
    const auto st=regular_stat(fd.get());
    if (st.st_size<static_cast<off_t>(header_size+trailer_size) ||
        static_cast<uint64_t>(st.st_size)>max_file_size)
        throw std::invalid_argument("invalid HARE manifest file length");
    std::vector<uint8_t> bytes(static_cast<size_t>(st.st_size));
    read_exact(fd.get(),bytes);
    return decode(bytes);
}
void write_exact(int fd,std::span<const uint8_t> bytes) {
    size_t pos=0;
    while (pos<bytes.size()) {
        const auto n=::write(fd,bytes.data()+pos,bytes.size()-pos);
        if (n<0 && errno==EINTR) continue;
        if (n<0) io_error("HARE manifest write");
        if (!n) throw std::runtime_error("short HARE manifest write");
        pos+=static_cast<size_t>(n);
    }
}
void publish_manifest(const std::filesystem::path& root,const SegmentManifest& m) {
    const auto bytes=encode(m);
    const auto dest=root/manifest_name;
    auto pattern=(root/".hare-manifest-XXXXXX").native();
    Fd fd(::mkstemp(pattern.data()));
    if (fd.get()<0) io_error("HARE manifest mkstemp");
    struct Cleanup {
        const char* name;
        bool published=false;
        ~Cleanup() { if (!published) ::unlink(name); }
    } cleanup{pattern.c_str()};
    if (::fcntl(fd.get(),F_SETFD,FD_CLOEXEC)!=0) io_error("HARE manifest cloexec");
    write_exact(fd.get(),bytes);
    int rc;
    do { rc=::fsync(fd.get()); } while (rc!=0 && errno==EINTR);
    if (rc!=0) io_error("HARE manifest fsync");
    fd.close_checked();
    if (::rename(pattern.c_str(),dest.c_str())!=0) io_error("HARE manifest rename");
    cleanup.published=true;
}
void next_generation(SegmentManifest& m) {
    if (m.generation==std::numeric_limits<uint64_t>::max())
        throw std::length_error("HARE manifest generation exhausted");
    ++m.generation;
}
ManifestEntry describe(const std::string& name,const BoundSegment& segment) {
    const auto metadata=segment.mapped_metadata_checksum();
    if (!metadata || !segment.index().is_mapped())
        throw std::logic_error("manifest requires an admitted HARE bundle");
    return {name,segment.size(),segment.index().mapped_snapshot_checksum(),*metadata};
}
struct Admitted {
    ManifestEntry entry;
    IndexSpec spec;
};
Admitted admit(const std::filesystem::path& root,const std::string& name,
               size_t max_payload_bytes,size_t max_metadata_bytes) {
    check_name(name);
    // Full metadata verification, structural numerical verification.
    // Bundle publication already verified sources; diagnostic Full is
    // available on pin. This work never holds WriterLock.
    const auto segment=BoundSegment::map_bundle(root/name,max_payload_bytes,
        max_metadata_bytes,ResidencyPolicy::Pageable);
    return {describe(name,segment),segment.index().spec()};
}
void check_new_entry(const SegmentManifest& m,const Admitted& bundle) {
    if (!same_spec(m.spec,bundle.spec))
        throw std::invalid_argument("incompatible HARE manifest bundle codec");
    for (const auto& entry : m.entries)
        if (entry.name==bundle.entry.name)
            throw std::invalid_argument("HARE manifest bundle name already active");
}
} // namespace

PinnedGeneration::PinnedGeneration(std::filesystem::path root,SegmentManifest manifest,
    ResidencyPolicy residency,ValidationPolicy validation,
    std::vector<std::shared_ptr<const BoundSegment>> owners)
    : root_(std::move(root)),manifest_(std::move(manifest)),residency_(residency),
      validation_(validation),owners_(std::move(owners)) {
    segments_.reserve(owners_.size());
    for (const auto& owner : owners_) segments_.push_back(owner.get());
}

const std::vector<std::vector<uint64_t>>& PinnedGeneration::latest_label_masks() const {
    std::call_once(latest_label_once_,[this] {
        latest_label_words_=BoundSegment::current_label_masks(segments_);
    });
    return latest_label_words_;
}

ManifestStore::ManifestStore(const std::filesystem::path& root)
    : root_(std::filesystem::absolute(root)) {
    if (!std::filesystem::is_directory(std::filesystem::symlink_status(root_)))
        throw std::invalid_argument("HARE manifest root must be a trusted directory");
}
SegmentManifest ManifestStore::initialize(IndexSpec spec) const {
    check_spec(spec);
    const WriterLock lock(root_);
    if (std::filesystem::symlink_status(root_/manifest_name).type()!=std::filesystem::file_type::not_found)
        throw std::invalid_argument("HARE manifest already exists");
    SegmentManifest m{spec,1,{}};
    publish_manifest(root_,m);
    return m;
}
SegmentManifest ManifestStore::read() const {
    return read_manifest(root_);
}

void ManifestStore::visit_metadata(const SegmentManifest& manifest,
    const std::function<void(size_t,const OffsetEntry&)>& visit) const {
    (void)check_manifest(manifest);
    if (!visit) throw std::invalid_argument("missing HARE metadata visitor");
    for (const auto& entry : manifest.entries)
        BoundSegment::visit_bundle_metadata(root_/entry.name,entry.rows,
            entry.numerical_checksum,entry.metadata_checksum,visit);
}
SegmentManifest ManifestStore::append(const std::string& name,size_t max_payload_bytes,
                                      size_t max_metadata_bytes) const {
    if (detail::durable_name(name))
        throw std::invalid_argument("reserved HARE durable batch name");
    auto bundle=admit(root_,name,max_payload_bytes,max_metadata_bytes);
    const WriterLock lock(root_);
    auto m=read_manifest(root_);
    check_new_entry(m,bundle);
    m.entries.push_back(std::move(bundle.entry));
    next_generation(m);
    publish_manifest(root_,m);
    return m;
}
SegmentManifest ManifestStore::publish_append(const std::string& name,
    const BoundSegment& segment,ValidationPolicy validation) const {
    check_name(name);
    if (detail::durable_name(name))
        throw std::invalid_argument("reserved HARE durable batch name");
    if (!same_spec(read().spec,segment.index().spec()))
        throw std::invalid_argument("incompatible HARE append codec");
    if (segment.size()>std::numeric_limits<size_t>::max()/bound_metadata_bytes)
        throw std::length_error("HARE append metadata size overflow");
    segment.publish_bundle(root_/name,validation);
    return append(name,segment.index().payload_bytes(),segment.size()*bound_metadata_bytes);
}
SegmentManifest ManifestStore::commit_pending(const std::string& name,
    size_t max_payload_bytes,size_t max_metadata_bytes) const {
    detail::check_queue_name(name);
    auto bundle=admit(root_,name,max_payload_bytes,max_metadata_bytes);
    const WriterLock lock(root_);
    if (!std::filesystem::is_regular_file(
            std::filesystem::symlink_status(detail::pending_path(root_,name))))
        throw std::invalid_argument("missing HARE durable pending file");
    auto m=read_manifest(root_);
    if (!same_spec(m.spec,bundle.spec))
        throw std::invalid_argument("incompatible HARE durable bundle codec");
    for (const auto& entry : m.entries) {
        if (entry.name!=name) continue;
        if (entry!=bundle.entry)
            throw std::invalid_argument("HARE durable bundle identity mismatch");
        return m; // acknowledged existing commit, not a second append
    }
    m.entries.push_back(std::move(bundle.entry));
    next_generation(m);
    publish_manifest(root_,m);
    return m;
}

std::optional<SegmentManifest> ManifestStore::replace_prefix(
    const SegmentManifest& base,size_t prefix_count,const std::string& name,
    size_t max_payload_bytes,size_t max_metadata_bytes) const {
    (void)check_manifest(base);
    if (detail::durable_name(name))
        throw std::invalid_argument("reserved HARE durable batch name");
    if (!prefix_count || prefix_count>base.entries.size())
        throw std::invalid_argument("invalid HARE consolidation prefix");
    size_t rows=0;
    for (size_t i=0;i<prefix_count;++i) rows=add_rows(rows,base.entries[i].rows);
    auto bundle=admit(root_,name,max_payload_bytes,max_metadata_bytes);
    if (!same_spec(base.spec,bundle.spec) || rows!=bundle.entry.rows)
        throw std::invalid_argument("HARE consolidation must preserve codec and row count");
    const WriterLock lock(root_);
    auto m=read_manifest(root_);
    // Never install a replacement computed for an already retired prefix.
    // Appends do not change the prefix; use the current manifest's suffix.
    if (!same_spec(base.spec,m.spec) || m.generation<base.generation ||
        m.entries.size()<prefix_count ||
        !std::equal(base.entries.begin(),base.entries.begin()+prefix_count,m.entries.begin()))
        return std::nullopt;
    // A committed durable queue may survive process death before unlink.
    // Keep its exact active descriptor available for idempotent recovery.
    // Queue creation precedes commit; its removal is only after commit.
    for (size_t i=0;i<prefix_count;++i) {
        const auto& entry=m.entries[i];
        if (detail::durable_name(entry.name) &&
            detail::path_present(detail::pending_path(root_,entry.name)))
            return std::nullopt;
    }
    check_new_entry(m,bundle);
    m.entries.erase(m.entries.begin(),m.entries.begin()+prefix_count);
    m.entries.insert(m.entries.begin(),std::move(bundle.entry));
    next_generation(m);
    publish_manifest(root_,m);
    return std::optional<SegmentManifest>(std::move(m));
}
PinnedGeneration ManifestStore::pin(size_t max_payload_bytes,size_t max_metadata_bytes,
                                    ResidencyPolicy residency,ValidationPolicy validation) const {
    return pin_impl(max_payload_bytes,max_metadata_bytes,residency,validation,nullptr);
}
PinnedGeneration ManifestStore::refresh(const PinnedGeneration& previous,
    size_t max_payload_bytes,size_t max_metadata_bytes) const {
    if (previous.root_!=root_)
        throw std::invalid_argument("HARE refresh requires a pin of the same root");
    return pin_impl(max_payload_bytes,max_metadata_bytes,
                    previous.residency_,previous.validation_,&previous);
}
PinnedGeneration ManifestStore::pin_impl(size_t max_payload_bytes,size_t max_metadata_bytes,
    ResidencyPolicy residency,ValidationPolicy validation,const PinnedGeneration* previous) const {
    if ((residency!=ResidencyPolicy::LockCoarse && residency!=ResidencyPolicy::LockAll &&
         residency!=ResidencyPolicy::Pageable) ||
        (validation!=ValidationPolicy::Structural && validation!=ValidationPolicy::Full))
        throw std::invalid_argument("invalid HARE generation admission policy");
    auto m=read_manifest(root_);
    const size_t stride=m.spec.dimension/8+16+m.spec.dimension*m.spec.residual_bits/8;
    const size_t rows=check_manifest(m);
    if (rows>max_payload_bytes/stride || rows>max_metadata_bytes/bound_metadata_bytes)
        throw std::length_error("HARE generation exceeds aggregate payload budget");
    std::unordered_map<std::string,size_t> reusable;
    if (previous) {
        const auto& old=previous->manifest_;
        if (!same_spec(m.spec,old.spec) || m.generation<old.generation ||
            (m.generation==old.generation && m.entries!=old.entries))
            throw std::invalid_argument("HARE refresh manifest generation or codec changed unexpectedly");
        reusable.reserve(old.entries.size());
        for (size_t i=0;i<old.entries.size();++i)
            reusable.emplace(old.entries[i].name,i);
    }
    std::vector<std::shared_ptr<const BoundSegment>> owners;
    owners.reserve(m.entries.size());
    for (const auto& entry : m.entries) {
        const auto it=reusable.find(entry.name);
        if (it!=reusable.end()) {
            const size_t i=it->second;
            if (previous->manifest_.entries[i]!=entry)
                throw std::invalid_argument("HARE refresh immutable bundle identity changed");
            owners.push_back(previous->owners_[i]);
            continue;
        }
        auto segment=std::shared_ptr<const BoundSegment>(new BoundSegment(
            BoundSegment::map_bundle(root_/entry.name,entry.rows*stride,entry.rows*bound_metadata_bytes,
                                     residency,validation)));
        if (!same_spec(segment->index().spec(),m.spec) || describe(entry.name,*segment)!=entry)
            throw std::invalid_argument("HARE manifest/bundle identity mismatch");
        owners.push_back(std::move(segment));
    }
    return PinnedGeneration(root_,std::move(m),residency,validation,std::move(owners));
}

} // namespace hnswlib::hare
