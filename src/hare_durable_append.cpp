#include "hnswlib/hare/hare_durable_append.h"
#include "hnswlib/hare/hare_queue_contract.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <random>
#include <cstdlib>
#include <cstdio>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hnswlib::hare {
namespace {
constexpr size_t header_size=64, metadata_size=bound_metadata_bytes, checksum_size=8;
// Bounded record-aligned I/O for read-only pending-prefix inspections.
constexpr size_t pending_read_block_bytes=64*1024;
constexpr std::array<uint8_t,8> magic={'H','A','R','E','Q','U','E','2'};
static_assert(sizeof(size_t)<=sizeof(uint64_t));

[[noreturn]] void io_error(const char* operation) {
    throw std::system_error(errno,std::generic_category(),operation);
}
class Fd {
    int value_=-1;
public:
    Fd()=default;
    explicit Fd(int value) noexcept : value_(value) {}
    Fd(const Fd&)=delete;
    Fd& operator=(const Fd&)=delete;
    Fd(Fd&& other) noexcept : value_(std::exchange(other.value_,-1)) {}
    Fd& operator=(Fd&& other) noexcept {
        if (this!=&other) {
            reset();
            value_=std::exchange(other.value_,-1);
        }
        return *this;
    }
    ~Fd() { reset(); }
    int get() const noexcept { return value_; }
    void reset() noexcept {
        if (value_>=0) ::close(std::exchange(value_,-1));
    }
};
struct stat regular_stat(int fd) {
    struct stat st{};
    if (::fstat(fd,&st)!=0) io_error("HARE queue fstat");
    if (!S_ISREG(st.st_mode))
        throw std::invalid_argument("HARE queue and lock require regular files");
    return st;
}
Fd queue_lock(const std::filesystem::path& root) {
    Fd fd(::open((root/detail::queue_lock_name).c_str(),
        O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600));
    if (fd.get()<0) io_error("HARE deferred lock open");
    (void)regular_stat(fd.get());
    int rc;
    do { rc=::flock(fd.get(),LOCK_EX|LOCK_NB); } while (rc!=0 && errno==EINTR);
    if (rc!=0) io_error("HARE deferred queue already owned or lock failed");
    return fd;
}
void sync_fd(int fd) {
    int rc;
    do { rc=::fsync(fd); } while (rc!=0 && errno==EINTR);
    if (rc!=0) io_error("HARE queue fsync");
}
void read_exact(int fd,off_t offset,std::span<uint8_t> bytes) {
    size_t pos=0;
    while (pos<bytes.size()) {
        const auto n=::pread(fd,bytes.data()+pos,bytes.size()-pos,offset+static_cast<off_t>(pos));
        if (n<0 && errno==EINTR) continue;
        if (n<0) io_error("HARE queue read");
        if (!n) throw std::invalid_argument("truncated HARE queue record");
        pos+=static_cast<size_t>(n);
    }
}
void write_exact(int fd,off_t offset,std::span<const uint8_t> bytes) {
    size_t pos=0;
    while (pos<bytes.size()) {
        const auto n=::pwrite(fd,bytes.data()+pos,bytes.size()-pos,offset+static_cast<off_t>(pos));
        if (n<0 && errno==EINTR) continue;
        if (n<0) io_error("HARE queue write");
        if (!n) throw std::runtime_error("short HARE queue write");
        pos+=static_cast<size_t>(n);
    }
}
void put(uint8_t* p,uint64_t value,size_t bytes) {
    for (size_t i=0;i<bytes;++i) p[i]=static_cast<uint8_t>(value>>(i*8));
}
uint64_t get(const uint8_t* p,size_t bytes) {
    uint64_t value=0;
    for (size_t i=0;i<bytes;++i) value|=uint64_t(p[i])<<(i*8);
    return value;
}
struct Hash {
    uint64_t value=14695981039346656037ull;
    void add(std::span<const uint8_t> bytes) {
        for (auto v : bytes) {
            value^=v;
            value*=1099511628211ull;
        }
    }
};
uint64_t hash_bytes(std::span<const uint8_t> bytes) {
    Hash hash;
    hash.add(bytes);
    return hash.value;
}
std::array<uint8_t,header_size> make_header(IndexSpec spec,const std::string& name,size_t code_width) {
    std::array<uint8_t,header_size> out{};
    std::copy(magic.begin(),magic.end(),out.begin());
    put(out.data()+8,2,4);
    put(out.data()+12,header_size,4);
    put(out.data()+16,spec.dimension,4);
    put(out.data()+20,spec.residual_bits,4);
    put(out.data()+24,spec.transform_seed,4);
    put(out.data()+32,code_width,8);
    put(out.data()+40,code_width+metadata_size+checksum_size,8);
    put(out.data()+48,hash_bytes({reinterpret_cast<const uint8_t*>(name.data()),name.size()}),8);
    put(out.data()+56,hash_bytes(std::span<const uint8_t>(out).first(56)),8);
    return out;
}
uint64_t record_hash(std::span<const uint8_t> payload,uint64_t binding,size_t ordinal) {
    std::array<uint8_t,16> prefix{};
    put(prefix.data(),binding,8);
    put(prefix.data()+8,ordinal,8);
    Hash hash;
    hash.add(prefix);
    hash.add(payload);
    return hash.value;
}
void encode_offset(uint8_t* p,const OffsetEntry& e) {
    put(p,std::bit_cast<uint64_t>(e.sid),8);
    put(p+8,std::bit_cast<uint64_t>(e.file_start),8);
    put(p+16,std::bit_cast<uint64_t>(e.file_end),8);
    put(p+24,e.start_tok,4);
    put(p+28,e.end_tok,4);
    put(p+32,e.span,4);
}
OffsetEntry decode_offset(const uint8_t* p) {
    return {std::bit_cast<int64_t>(get(p,8)),
            std::bit_cast<int64_t>(get(p+8,8)),
            std::bit_cast<int64_t>(get(p+16,8)),
            static_cast<uint32_t>(get(p+24,4)),
            static_cast<uint32_t>(get(p+28,4)),
            static_cast<uint32_t>(get(p+32,4))};
}
bool same_offset(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
        a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
bool same_spec(IndexSpec a,IndexSpec b) {
    return a.dimension==b.dimension && a.residual_bits==b.residual_bits &&
           a.transform_seed==b.transform_seed;
}
std::optional<std::string> find_pending(const std::filesystem::path& root) {
    std::optional<std::string> result;
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
        const auto basename=entry.path().filename().string();
        if (basename.rfind(detail::pending_prefix,0)!=0) continue;
        auto name=basename.substr(std::char_traits<char>::length(detail::pending_prefix));
        detail::check_queue_name(name);
        if (result) throw std::invalid_argument("multiple HARE durable pending files");
        if (!std::filesystem::is_regular_file(entry.symlink_status()))
            throw std::invalid_argument("invalid HARE durable pending file type");
        result=std::move(name);
    }
    return result;
}
size_t check_queue_header(int fd,std::span<const uint8_t> expected,
                          size_t record_width,size_t max_rows) {
    const auto st=regular_stat(fd);
    if (st.st_size<static_cast<off_t>(header_size))
        throw std::invalid_argument("truncated HARE queue header");
    const uint64_t payload=static_cast<uint64_t>(st.st_size)-header_size;
    if (payload%record_width)
        throw std::invalid_argument("torn HARE queue record");
    if (payload/record_width>max_rows)
        throw std::length_error("HARE queue exceeds staging budgets");
    std::array<uint8_t,header_size> actual{};
    read_exact(fd,0,actual);
    if (!std::equal(actual.begin(),actual.end(),expected.begin(),expected.end()))
        throw std::invalid_argument("HARE queue header, codec or batch binding mismatch");
    return static_cast<size_t>(payload/record_width);
}
void validate_checked_record(size_t ordinal,std::span<const uint8_t> record,
                             std::span<const uint8_t> header,const EncodedBatchBuilder& encoder) {
    const auto expected=record_hash(record.first(record.size()-checksum_size),
                                    get(header.data()+56,8),ordinal);
    if (get(record.data()+record.size()-checksum_size,8)!=expected)
        throw std::invalid_argument("HARE queue record checksum mismatch");
    const size_t code_width=encoder.record_bytes();
    encoder.validate_record(record.first(code_width));
    if (get(record.data()+code_width+36,8)>std::numeric_limits<size_t>::max())
        throw std::invalid_argument("HARE queued label exceeds host range");
}
void read_checked_record(int fd,size_t ordinal,std::span<uint8_t> record,
                         std::span<const uint8_t> header,const EncodedBatchBuilder& encoder) {
    const auto offset=static_cast<off_t>(header_size)+
                      static_cast<off_t>(ordinal)*static_cast<off_t>(record.size());
    read_exact(fd,offset,record);
    validate_checked_record(ordinal,record,header,encoder);
}
Fd create_queue(const std::filesystem::path& root,const std::filesystem::path& path,
                std::span<const uint8_t> header) {
    auto pattern=(root/".hare-queue-stage-XXXXXX").native();
    Fd fd(::mkstemp(pattern.data()));
    if (fd.get()<0) io_error("HARE queue mkstemp");
    struct Cleanup {
        const char* name;
        bool committed=false;
        ~Cleanup() { if (!committed) ::unlink(name); }
    } cleanup{pattern.c_str()};
    if (::fcntl(fd.get(),F_SETFD,FD_CLOEXEC)!=0) io_error("HARE queue cloexec");
    write_exact(fd.get(),0,header);
    sync_fd(fd.get());
    // The permanent deferred lock and trusted parent serialize creators.
    if (detail::path_present(path)) throw std::invalid_argument("HARE queue already exists");
    if (::rename(pattern.c_str(),path.c_str())!=0) io_error("HARE queue publish");
    cleanup.committed=true;
    return fd;
}
} // namespace

struct DurableAppend::Impl {
    const std::filesystem::path root;
    const ManifestStore store;
    Fd lock;
    const IndexSpec spec;
    EncodedBatchBuilder encoder; // one-row encoding scratch, no corpus
    const size_t code_width, record_width, code_budget, metadata_budget, max_rows;
    std::string name;
    std::filesystem::path path;
    std::array<uint8_t,header_size> header{};
    std::vector<uint8_t> record;
    Fd file;
    size_t rows=0;
    bool sealed=false, finished=false, poisoned=false;
    const bool retain_owner_lock;

    Impl(const std::filesystem::path& directory,size_t code_limit,size_t metadata_limit,
         std::optional<std::string> new_name,bool retain,OpenMode mode)
        : root(std::filesystem::absolute(directory)),store(root),lock(queue_lock(root)),
          spec(store.read().spec),encoder(spec,code_limit),code_width(encoder.record_bytes()),
          record_width(code_width+metadata_size+checksum_size),
          code_budget(code_limit),metadata_budget(metadata_limit),
          max_rows(std::min({code_limit/code_width,metadata_limit/metadata_size,
              static_cast<size_t>((std::numeric_limits<off_t>::max()-header_size)/record_width)})),
          record(record_width),retain_owner_lock(retain) {
        if (std::endian::native!=std::endian::little ||
            sizeof(float)!=4 || !std::numeric_limits<float>::is_iec559)
            throw std::runtime_error("HARE durable queue requires LE IEEE binary32");
        const auto pending=find_pending(root);
        if (mode==OpenMode::ResumeOrCreate) {
            if (new_name || !retain_owner_lock)
                throw std::invalid_argument("Managed HARE queue requires automatic name and retained owner");
            if (!max_rows) throw std::length_error("Managed HARE batch cannot hold one row");
            if (!pending) new_name=fresh_name();
        } else if (mode!=OpenMode::Explicit) {
            throw std::invalid_argument("Invalid HARE queue open mode");
        }
        if (new_name) {
            detail::check_queue_name(*new_name);
            if (pending) throw std::invalid_argument("HARE durable pending batch already exists");
            name=std::move(*new_name);
            if (detail::path_present(root/name))
                throw std::invalid_argument("HARE durable bundle name already exists");
            for (const auto& e : store.read().entries)
                if (e.name==name)
                    throw std::invalid_argument("HARE durable bundle name already active");
        } else {
            if (!pending) throw std::invalid_argument("no HARE durable pending batch");
            name=*pending;
        }
        path=detail::pending_path(root,name);
        header=make_header(spec,name,code_width);
        if (new_name) {
            file=create_queue(root,path,header);
        } else {
            file=Fd(::open(path.c_str(),O_RDWR|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK));
            if (file.get()<0) io_error("HARE pending queue open");
            rows=check_queue_header(file.get(),header,record_width,max_rows);
            for (size_t i=0;i<rows;++i) read_record(i);
        }
        sealed=detail::path_present(root/name);
    }

    std::string fresh_name() const {
        // Unique names also survive compaction and empty batch flushes.
        // Generate under the deferred owner lock and check active and
        // on-disk names; the namespace must not be independently edited.
        std::random_device random;
        const auto active=store.read();
        static constexpr char hex[]="0123456789abcdef";
        for (unsigned attempt=0;attempt<32;++attempt) {
            std::string candidate="seg-dq-managed-";
            for (unsigned i=0;i<4;++i) {
                const uint32_t word=static_cast<uint32_t>(random());
                for (unsigned j=0;j<8;++j)
                    candidate+=hex[(word>>(j*4))&15];
            }
            if (candidate==name || detail::path_present(root/candidate) ||
                detail::path_present(detail::pending_path(root,candidate))) continue;
            if (std::none_of(active.entries.begin(),active.entries.end(),
                    [&](const auto& entry){return entry.name==candidate;}))
                return candidate;
        }
        throw std::runtime_error("Cannot choose unique managed HARE batch name");
    }

    void begin_next() {
        if (!finished || poisoned || !retain_owner_lock || lock.get()<0)
            throw std::logic_error("HARE next batch requires finished retained owner");
        if (!max_rows) throw std::length_error("HARE batch cannot hold one row");
        if (!same_spec(store.read().spec,spec) || find_pending(root))
            throw std::invalid_argument("HARE next batch state changed unexpectedly");
        // Prepare everything before publishing a new pending inode. The
        // moves below cannot allocate. On failure keep the finished state.
        auto next_name=fresh_name();
        auto next_path=detail::pending_path(root,next_name);
        const auto next_header=make_header(spec,next_name,code_width);
        auto next_file=create_queue(root,next_path,next_header);
        name.swap(next_name);
        path.swap(next_path);
        header=next_header;
        file=std::move(next_file);
        rows=0;
        sealed=false;
        finished=false;
    }

    off_t position(size_t ordinal) const noexcept {
        return static_cast<off_t>(header_size)+
               static_cast<off_t>(ordinal)*static_cast<off_t>(record_width);
    }
    std::span<uint8_t> code() { return std::span<uint8_t>(record).first(code_width); }
    uint64_t expected_hash(size_t ordinal) const {
        return record_hash(std::span<const uint8_t>(record).first(record_width-checksum_size),
                           get(header.data()+56,8),ordinal);
    }
    void read_record(size_t ordinal) {
        read_checked_record(file.get(),ordinal,record,header,encoder);
    }
    void require_open() const {
        if (finished || poisoned)
            throw std::logic_error("HARE durable queue closed or requires recovery");
    }
    void require_append() const {
        require_open();
        if (sealed) throw std::logic_error("HARE durable batch sealed for publication");
        if (rows>=max_rows) throw std::length_error("HARE durable queue staging budget exhausted");
    }

    // The code prefix in record has already been encoded. Bind it to
    // this queue, row ordinal and source metadata, then write once.
    // Both the direct and prepared append paths share rollback semantics.
    void append_record(size_t label,const OffsetEntry& offset) {
        encode_offset(record.data()+code_width,offset);
        put(record.data()+code_width+36,label,8);
        put(record.data()+record_width-checksum_size,expected_hash(rows),8);
        const auto pos=position(rows);
        try {
            write_exact(file.get(),pos,record);
        } catch (...) {
            // Ordinary short/failed writes roll back to the last complete row.
            // If rollback fails, do not allow further writes in this instance.
            int rc;
            do { rc=::ftruncate(file.get(),pos); } while (rc!=0 && errno==EINTR);
            if (rc!=0) poisoned=true;
            throw;
        }
        ++rows;
    }

    void finish() {
        // The pending path protects an active batch against consolidation
        // until this exact unlink. A failed unlink is retryable.
        if (::unlink(path.c_str())!=0) io_error("HARE queue cleanup");
        finished=true;
        rows=0;
        file.reset();
        if (!retain_owner_lock) lock.reset();
    }
};

DurableAppend::DurableAppend(const std::filesystem::path& root,size_t max_staged_bytes,
    size_t max_metadata_bytes,std::optional<std::string> new_name,bool retain_owner_lock,
    OpenMode mode)
    : impl_(std::make_unique<Impl>(root,max_staged_bytes,max_metadata_bytes,
                                   std::move(new_name),retain_owner_lock,mode)) {}
DurableAppend::~DurableAppend()=default;
const std::string& DurableAppend::name() const noexcept { return impl_->name; }
IndexSpec DurableAppend::spec() const noexcept { return impl_->spec; }
size_t DurableAppend::size() const noexcept { return impl_->rows; }
size_t DurableAppend::staged_bytes() const noexcept { return size()*impl_->code_width; }
size_t DurableAppend::staged_metadata_bytes() const noexcept { return size()*metadata_size; }
bool DurableAppend::can_append() const noexcept {
    const auto& d=*impl_;
    return !d.finished && !d.poisoned && !d.sealed && d.rows<d.max_rows;
}
size_t DurableAppend::remaining_rows() const noexcept {
    return can_append()?impl_->max_rows-impl_->rows:0;
}
size_t DurableAppend::batch_capacity() const noexcept { return impl_->max_rows; }
void DurableAppend::begin_next() { impl_->begin_next(); }
void DurableAppend::visit_pending(const std::function<void(size_t,const OffsetEntry&)>& visit) {
    auto& d=*impl_;
    d.require_open();
    if (!visit) throw std::invalid_argument("missing HARE pending visitor");
    for (size_t i=0;i<d.rows;++i) {
        d.read_record(i);
        visit(static_cast<size_t>(get(d.record.data()+d.code_width+36,8)),
              decode_offset(d.record.data()+d.code_width));
    }
}
struct DurableAppend::PendingPrefix::Impl {
    const std::string name;
    const EncodedBatchBuilder encoder;
    const size_t code_width,width;
    const std::array<uint8_t,header_size> header;
    Fd fd;
    size_t rows=0;

    Impl(const std::filesystem::path& root,std::string batch,IndexSpec spec,
         size_t code_budget,size_t metadata_budget)
        : name(std::move(batch)),encoder(spec,code_budget),
          code_width(encoder.record_bytes()),width(code_width+metadata_size+checksum_size),
          header(make_header(spec,name,code_width)),
          fd(::open(detail::pending_path(root,name).c_str(),
                    O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK)) {
        if (fd.get()<0) io_error("HARE pending queue inspection open");
        const size_t max_rows=std::min({code_budget/code_width,
            metadata_budget/metadata_size,
            static_cast<size_t>((std::numeric_limits<off_t>::max()-header_size)/width)});
        // Capture the complete prefix length while the source lock
        // excludes appends. Never reread its length after releasing SH.
        rows=check_queue_header(fd.get(),header,width,max_rows);
    }
};
DurableAppend::PendingPrefix::PendingPrefix(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DurableAppend::PendingPrefix::~PendingPrefix()=default;
const std::string& DurableAppend::PendingPrefix::name() const noexcept { return impl_->name; }
size_t DurableAppend::PendingPrefix::size() const noexcept { return impl_->rows; }

void DurableAppend::PendingPrefix::visit(
    const std::function<void(size_t,const OffsetEntry&)>& visit) const {
    if (!visit) throw std::invalid_argument("missing HARE pending visitor");
    const auto& d=*impl_;
    if (!d.rows) return;
    // Read only complete records within the captured row count, using
    // bounded scratch (at most 64 KiB, or one record if wider). Every
    // record still receives its original absolute-ordinal checksum,
    // native-code validation and host label range check before visiting.
    const size_t block_rows=std::min(d.rows,
        std::max(size_t{1},pending_read_block_bytes/d.width));
    std::vector<uint8_t> block(block_rows*d.width);
    for (size_t first=0;first<d.rows;) {
        const size_t count=std::min(block_rows,d.rows-first);
        auto bytes=std::span<uint8_t>(block).first(count*d.width);
        const auto offset=static_cast<off_t>(header_size)+
                          static_cast<off_t>(first)*static_cast<off_t>(d.width);
        read_exact(d.fd.get(),offset,bytes);
        for (size_t i=0;i<count;++i) {
            const auto record=bytes.subspan(i*d.width,d.width);
            validate_checked_record(first+i,record,d.header,d.encoder);
            visit(static_cast<size_t>(get(record.data()+d.code_width+36,8)),
                  decode_offset(record.data()+d.code_width));
        }
        first+=count;
    }
}

std::unique_ptr<const DurableAppend::PendingPrefix> DurableAppend::pin_pending_prefix(
    const std::filesystem::path& root,IndexSpec spec,
    size_t max_staged_bytes,size_t max_metadata_bytes) {
    auto name=find_pending(root);
    if (!name) return {};
    if (std::endian::native!=std::endian::little ||
        sizeof(float)!=4 || !std::numeric_limits<float>::is_iec559)
        throw std::runtime_error("HARE durable queue requires LE IEEE binary32");
    return std::unique_ptr<const PendingPrefix>(new PendingPrefix(
        std::make_unique<PendingPrefix::Impl>(root,std::move(*name),spec,
                                             max_staged_bytes,max_metadata_bytes)));
}

std::optional<std::string> DurableAppend::inspect_pending(
    const std::filesystem::path& root,IndexSpec spec,
    size_t max_staged_bytes,size_t max_metadata_bytes,
    const std::function<void(size_t,const OffsetEntry&)>& visit) {
    if (!visit) throw std::invalid_argument("missing HARE pending visitor");
    const auto prefix=pin_pending_prefix(root,spec,max_staged_bytes,max_metadata_bytes);
    if (!prefix) return std::nullopt;
    prefix->visit(visit);
    return prefix->name();
}

void DurableAppend::append(std::span<const float> row,size_t label,const OffsetEntry& offset) {
    auto& d=*impl_;
    d.require_append();
    d.encoder.encode_record(row,d.code());
    d.append_record(label,offset);
}

DurableAppend::PreparedRow DurableAppend::prepare_row(std::span<const float> row) {
    auto& d=*impl_;
    d.require_append();
    PreparedRow result(d.spec,d.code_width);
    d.encoder.encode_record(row,result.code_);
    return result;
}

void DurableAppend::append_prepared(const PreparedRow& row,size_t label,const OffsetEntry& offset) {
    auto& d=*impl_;
    d.require_append();
    // The bytes are owned and privately constructed by prepare_row.
    // Reject incompatible or moved-from rows before touching the record.
    if (!same_spec(d.spec,row.spec_) || row.code_.size()!=d.code_width)
        throw std::invalid_argument("HARE prepared row codec or width mismatch");
    std::copy(row.code_.begin(),row.code_.end(),d.code().begin());
    d.append_record(label,offset);
}
void DurableAppend::sync() {
    impl_->require_open();
    sync_fd(impl_->file.get());
}
std::optional<SegmentManifest> DurableAppend::flush(ValidationPolicy validation) {
    auto& d=*impl_;
    if (d.finished) return std::nullopt;
    d.require_open();
    if (validation!=ValidationPolicy::Structural && validation!=ValidationPolicy::Full)
        throw std::invalid_argument("invalid HARE durable flush validation");
    sync();
    const auto current=d.store.read();
    if (!same_spec(current.spec,d.spec))
        throw std::invalid_argument("HARE durable queue codec changed");
    const auto bundle_path=d.root/d.name;
    const bool active=std::any_of(current.entries.begin(),current.entries.end(),
        [&](const auto& e) { return e.name==d.name; });
    const bool exists=detail::path_present(bundle_path);
    if (active && !exists)
        throw std::invalid_argument("HARE durable active bundle missing");
    if (!d.rows) {
        if (exists || active)
            throw std::invalid_argument("empty HARE queue conflicts with bundle");
        d.finish();
        return std::nullopt;
    }
    d.sealed=true;
    EncodedBatchBuilder batch(d.spec,d.code_budget);
    std::vector<OffsetEntry> offsets;
    std::vector<size_t> labels;
    offsets.reserve(d.rows);
    labels.reserve(d.rows);
    for (size_t i=0;i<d.rows;++i) {
        d.read_record(i);
        batch.append_encoded(d.code());
        offsets.push_back(decode_offset(d.record.data()+d.code_width));
        labels.push_back(static_cast<size_t>(get(d.record.data()+d.code_width+36,8)));
    }
    auto index=std::shared_ptr<const MemoryIndex>(new MemoryIndex(batch.build()));
    batch.clear();
    BoundSegment segment(std::move(index),std::move(offsets),std::move(labels));
    if (!exists) segment.publish_bundle(bundle_path,validation);
    // Verify a previously completed bundle against the replayed queue,
    // including all numerical bytes and all six metadata fields. Never
    // accept a same-count or same-name unrelated bundle as a retry.
    const auto mapped=BoundSegment::map_bundle(bundle_path,
        segment.index().payload_bytes(),d.rows*metadata_size,
        ResidencyPolicy::Pageable,ValidationPolicy::Full);
    if (!segment.index().same_encoding(mapped.index()) ||
        mapped.size()!=segment.size() ||
        !std::equal(segment.offsets().begin(),segment.offsets().end(),
                    mapped.offsets().begin(),same_offset) ||
        !std::equal(segment.labels().begin(),segment.labels().end(),mapped.labels().begin()))
        throw std::invalid_argument("HARE durable queue/bundle contents mismatch");
    auto committed=d.store.commit_pending(d.name,segment.index().payload_bytes(),
                                           d.rows*metadata_size);
    d.finish();
    return std::optional<SegmentManifest>(std::move(committed));
}

} // namespace hnswlib::hare
