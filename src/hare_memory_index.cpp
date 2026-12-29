// Keep encoding, refinement, ranking and validation in a precise TU.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE memory index requires precise arithmetic
#endif
#include "hnswlib/hare/hare_memory_index.h"
#include "hnswlib/hare/hare_visibility.h"
#include "hnswlib/hnswlib.h"
#include "hnswlib/space_rabitq_dense.h"
#include <algorithm>
#include <array>
#include <bit>
#include <istream>
#include <ostream>
#include <streambuf>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <cerrno>
#include <system_error>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hnswlib::hare {
namespace {
constexpr size_t header_size=64, trailer_size=8;

class ReadOnlyMapping {
    const uint8_t* data_=nullptr;
    size_t size_=0, locked_=0;
public:
    ReadOnlyMapping(const std::filesystem::path& path,size_t limit) {
#if defined(__unix__) || defined(__APPLE__)
        // NONBLOCK avoids blocking on an accidental FIFO before fstat.
        const int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NONBLOCK);
        if (fd<0) throw std::system_error(errno,std::generic_category(),"HARE open");
        struct Fd { int value; ~Fd() { ::close(value); } } file{fd};
        struct stat st{};
        if (::fstat(fd,&st)!=0)
            throw std::system_error(errno,std::generic_category(),"HARE fstat");
        if (!S_ISREG(st.st_mode) || st.st_size<static_cast<off_t>(header_size+trailer_size))
            throw std::invalid_argument("HARE snapshot requires a regular nontruncated file");
        const uint64_t len=static_cast<uint64_t>(st.st_size);
        if (len>std::numeric_limits<size_t>::max() ||
            len>static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) ||
            len-header_size-trailer_size>limit)
            throw std::length_error("HARE mapping exceeds payload budget or address range");
        const size_t size=static_cast<size_t>(len);
        void* p=::mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        if (p==MAP_FAILED)
            throw std::system_error(errno,std::generic_category(),"HARE mmap");
        if (!p) {
            ::munmap(p,size);
            throw std::runtime_error("HARE mmap returned null address");
        }
        data_=static_cast<const uint8_t*>(p);
        size_=size;
#else
        (void)path; (void)limit;
        throw std::runtime_error("HARE mapping requires POSIX mmap");
#endif
    }
    ReadOnlyMapping(const ReadOnlyMapping&)=delete;
    ReadOnlyMapping& operator=(const ReadOnlyMapping&)=delete;
    ~ReadOnlyMapping() {
#if defined(__unix__) || defined(__APPLE__)
        if (data_) ::munmap(const_cast<uint8_t*>(data_),size_);
#endif
    }
    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t locked() const noexcept { return locked_; }
    void lock_prefix(size_t bytes) {
        if (bytes>size_) throw std::logic_error("invalid HARE lock range");
        if (!bytes) return;
#if defined(__unix__) || defined(__APPLE__)
        // The mapping is page-aligned. POSIX locks the intersecting pages;
        // munmap releases the lock. Never silently degrade to pageable.
        if (::mlock(data_,bytes)!=0)
            throw std::system_error(errno,std::generic_category(),"HARE mlock");
        locked_=bytes;
#else
        throw std::runtime_error("HARE locking requires POSIX mlock");
#endif
    }
};

#if defined(__unix__) || defined(__APPLE__)
// Use the descriptor returned by mkstemp, never reopen a temporary path
// for writing. The parent directory must be trusted and stable.
class StagedSnapshot {
    std::vector<char> name_;
    int fd_=-1;
    bool published_=false;
public:
    explicit StagedSnapshot(const std::filesystem::path& parent) {
        const auto pattern=(parent/".hare-publish-XXXXXX").native();
        name_.assign(pattern.begin(),pattern.end());
        name_.push_back('\0');
        fd_=::mkstemp(name_.data());
        if (fd_<0)
            throw std::system_error(errno,std::generic_category(),"HARE mkstemp");
    }
    StagedSnapshot(const StagedSnapshot&)=delete;
    StagedSnapshot& operator=(const StagedSnapshot&)=delete;
    ~StagedSnapshot() {
        if (fd_>=0) ::close(fd_);
        if (!published_) ::unlink(name_.data());
    }
    int fd() const noexcept { return fd_; }
    const char* path() const noexcept { return name_.data(); }

    void finish() {
        int result;
        do { result=::fsync(fd_); } while (result!=0 && errno==EINTR);
        if (result!=0)
            throw std::system_error(errno,std::generic_category(),"HARE snapshot fsync");
        const int fd=std::exchange(fd_,-1);
        // Do not retry close after EINTR: on some POSIX hosts the
        // descriptor is already closed and may have been reassigned.
        if (::close(fd)!=0)
            throw std::system_error(errno,std::generic_category(),"HARE snapshot close");
    }
    void publish(const std::filesystem::path& destination) {
        if (::rename(name_.data(),destination.c_str())!=0)
            throw std::system_error(errno,std::generic_category(),"HARE snapshot rename");
        // No throwing operation after the commit point.
        published_=true;
    }
};

// Adapt the existing stream serializer to the exclusive staged descriptor.
// No second corpus buffer, and no compiler- or platform-specific fdstream.
class DescriptorOutput final : public std::streambuf {
    int fd_;
protected:
    std::streamsize xsputn(const char* p,std::streamsize n) override {
        std::streamsize done=0;
        while (done<n) {
            const size_t count=static_cast<size_t>(
                std::min(n-done,std::streamsize(1)<<20));
            const ssize_t result=::write(fd_,p+done,count);
            if (result<0 && errno==EINTR) continue;
            if (result<=0)
                throw std::system_error(result<0?errno:EIO,std::generic_category(),
                                        "HARE snapshot write");
            done+=result;
        }
        return done;
    }
public:
    explicit DescriptorOutput(int fd) : fd_(fd) {}
};
#endif

IndexSpec checked_spec(IndexSpec spec) {
    const size_t d=spec.dimension;
    if (d<8 || d>32768 || (d&(d-1)) || spec.residual_bits<2 || spec.residual_bits>6)
        throw std::invalid_argument("invalid HARE dimension or residual bit depth");
    return spec;
}

size_t product(size_t a,size_t b) {
    if (b && a>std::numeric_limits<size_t>::max()/b)
        throw std::length_error("HARE corpus allocation overflow");
    return a*b;
}

struct SegmentShape { IndexSpec spec; size_t total, largest, eligible; };

using detail::mask_at;
using detail::row_eligible;
using detail::checked_eligible;

SegmentShape checked_segments(std::span<const MemoryIndex* const> segments,
                              std::span<const VisibilityMask> visibility) {
    if (segments.empty() || !segments.front())
        throw std::invalid_argument("HARE operation requires at least one non-null segment");
    detail::check_visibility_list(visibility,segments.size());
    SegmentShape shape{segments.front()->spec(),0,0,0};
    for (size_t si=0;si<segments.size();++si) {
        const auto* segment=segments[si];
        if (!segment)
            throw std::invalid_argument("null HARE segment");
        const auto spec=segment->spec();
        if (spec.dimension!=shape.spec.dimension ||
            spec.residual_bits!=shape.spec.residual_bits ||
            spec.transform_seed!=shape.spec.transform_seed)
            throw std::invalid_argument("incompatible HARE segment codec");
        const size_t n=segment->size();
        if (n>std::numeric_limits<size_t>::max()-shape.total)
            throw std::length_error("HARE total segment rows overflow");
        shape.total+=n;
        shape.eligible+=checked_eligible(mask_at(visibility,si),n);
        shape.largest=std::max(shape.largest,n);
    }
    return shape;
}

CoarseBatch encode(SpaceRaBitQDense& codec, IndexSpec spec,
                   std::span<const float> rows, size_t coarse_stride,
                   size_t residual_stride, std::vector<uint8_t>& residuals) {
    if (rows.size()%spec.dimension)
        throw std::invalid_argument("HARE corpus is not a whole number of rows");
    const size_t n=rows.size()/spec.dimension;
    const size_t stride=coarse_stride+residual_stride;
    // Also check the sum of both encoded byte counts.
    product(n,stride);
    std::vector<uint8_t> prefixes(product(n,coarse_stride));
    residuals.resize(product(n,residual_stride));
    std::vector<uint8_t> code(stride);
    for (size_t row=0;row<n;++row) {
        codec.quantize(rows.data()+row*spec.dimension,code.data());
        std::memcpy(prefixes.data()+row*coarse_stride,code.data(),coarse_stride);
        std::memcpy(residuals.data()+row*residual_stride,code.data()+coarse_stride,
                    residual_stride);
    }
    return CoarseBatch(spec.dimension,prefixes);
}
} // namespace

struct MemoryIndex::Impl {
    const IndexSpec spec;
    SpaceRaBitQDense codec;
    const size_t coarse_stride, residual_stride, query_stride;
    std::vector<uint8_t> residuals;
    CoarseBatch coarse;
    std::unique_ptr<ReadOnlyMapping> mapping;
    CoarseView mapped_coarse{};
    std::span<const uint8_t> mapped_residuals{};

    CoarseView coarse_view() const noexcept {
        return mapping ? mapped_coarse : coarse.view();
    }
    std::span<const uint8_t> residual_view() const noexcept {
        return mapping ? mapped_residuals : std::span<const uint8_t>(residuals);
    }

    Impl(IndexSpec s,std::span<const float> rows)
        : spec(checked_spec(s)),
          codec(spec.dimension,false,spec.residual_bits,true,spec.transform_seed),
          coarse_stride(codec.coarse_data_size()),
          residual_stride(codec.get_data_size()-coarse_stride),
          query_stride(codec.get_query_data_size()),
          coarse(encode(codec,spec,rows,coarse_stride,residual_stride,residuals)) {}

    Impl(IndexSpec s,CoarseBatch batch,std::vector<uint8_t> suffixes)
        : spec(checked_spec(s)),
          codec(spec.dimension,false,spec.residual_bits,true,spec.transform_seed),
          coarse_stride(codec.coarse_data_size()),
          residual_stride(codec.get_data_size()-coarse_stride),
          query_stride(codec.get_query_data_size()),
          residuals(std::move(suffixes)),coarse(std::move(batch)) {
        if (coarse.dimension()!=spec.dimension ||
            residuals.size()!=product(coarse.size(),residual_stride))
            throw std::invalid_argument("HARE snapshot payload shape mismatch");
    }

    Impl(IndexSpec s,std::unique_ptr<ReadOnlyMapping> owner,CoarseView view,
         std::span<const uint8_t> suffixes)
        : spec(checked_spec(s)),
          codec(spec.dimension,false,spec.residual_bits,true,spec.transform_seed),
          coarse_stride(codec.coarse_data_size()),
          residual_stride(codec.get_data_size()-coarse_stride),
          query_stride(codec.get_query_data_size()),
          coarse(spec.dimension,{}),mapping(std::move(owner)),
          mapped_coarse(view),mapped_residuals(suffixes) {
        if (!mapping || view.dimension!=spec.dimension ||
            suffixes.size()!=product(view.size(),residual_stride))
            throw std::invalid_argument("HARE mapped payload shape mismatch");
    }
};

MemoryIndex::MemoryIndex(IndexSpec spec,std::span<const float> rows)
    : impl_(std::make_unique<Impl>(spec,rows)) {}
MemoryIndex::MemoryIndex(std::unique_ptr<const Impl> impl) : impl_(std::move(impl)) {}
MemoryIndex::~MemoryIndex() = default;
IndexSpec MemoryIndex::spec() const noexcept { return impl_->spec; }
size_t MemoryIndex::size() const noexcept { return impl_->coarse_view().size(); }
size_t MemoryIndex::payload_bytes() const noexcept {
    const auto v=impl_->coarse_view();
    return v.signs.size()+(v.norms.size()+v.alphas.size())*sizeof(float)+
           impl_->residual_view().size();
}
bool MemoryIndex::is_mapped() const noexcept { return bool(impl_->mapping); }
size_t MemoryIndex::locked_prefix_bytes() const noexcept {
    return impl_->mapping ? impl_->mapping->locked() : 0;
}

namespace {
// HARESNAP-LE v2 puts aligned FP32 arrays before the signs. v1 is
// deliberately rejected, not silently reinterpreted or migrated.
constexpr std::array<uint8_t,8> magic={'H','A','R','E','S','N','A','P'};
constexpr uint32_t version=2, transform=1, metric=1, layout=2;
static_assert(sizeof(size_t)<=sizeof(uint64_t));

void supported_host() {
    // The existing native codec suffix uses host-order FP32 factors.
    // HARESNAP-LE deliberately supports LE IEEE binary32 hosts only.
    if (std::endian::native!=std::endian::little ||
        sizeof(float)!=4 || !std::numeric_limits<float>::is_iec559)
        throw std::runtime_error("HARE snapshot requires little-endian IEEE binary32");
}

void put_le(uint8_t* dst,uint64_t v,size_t bytes) {
    for (size_t i=0;i<bytes;++i) dst[i]=static_cast<uint8_t>(v>>(8*i));
}
uint64_t get_le(const uint8_t* src,size_t bytes) {
    uint64_t v=0;
    for (size_t i=0;i<bytes;++i) v|=uint64_t(src[i])<<(8*i);
    return v;
}

struct SnapshotHash {
    uint64_t value=14695981039346656037ull;
    void add(const uint8_t* p,size_t n) {
        for (size_t i=0;i<n;++i) {
            value^=p[i];
            value*=1099511628211ull;
        }
    }
};

// Bounded I/O counts, even when the corpus exceeds streamsize on a host.
void write_bytes(std::ostream& out,const void* data,size_t n,SnapshotHash* hash=nullptr) {
    const auto* p=static_cast<const uint8_t*>(data);
    while (n) {
        const size_t count=std::min(n,size_t(1)<<20);
        if (!out.write(reinterpret_cast<const char*>(p),static_cast<std::streamsize>(count)))
            throw std::runtime_error("HARE snapshot write failed");
        if (hash) hash->add(p,count);
        p+=count; n-=count;
    }
}
void read_bytes(std::istream& in,void* data,size_t n,SnapshotHash* hash=nullptr) {
    auto* p=static_cast<uint8_t*>(data);
    while (n) {
        const size_t count=std::min(n,size_t(1)<<20);
        if (!in.read(reinterpret_cast<char*>(p),static_cast<std::streamsize>(count)))
            throw std::runtime_error("truncated HARE snapshot");
        if (hash) hash->add(p,count);
        p+=count; n-=count;
    }
}

size_t encoded_stride(IndexSpec spec) {
    return spec.dimension/8+16+spec.dimension*spec.residual_bits/8;
}
size_t residual_width(IndexSpec spec) {
    return 8+spec.dimension*spec.residual_bits/8;
}
std::streamoff file_size(size_t payload) {
    if (payload>std::numeric_limits<size_t>::max()-header_size-trailer_size)
        throw std::length_error("HARE snapshot size overflow");
    const uint64_t total=uint64_t(payload)+header_size+trailer_size;
    if (total>uint64_t(std::numeric_limits<std::streamoff>::max()))
        throw std::length_error("HARE snapshot exceeds stream range");
    return static_cast<std::streamoff>(total);
}

float read_f32(const uint8_t* p) {
    float v;
    std::memcpy(&v,p,sizeof(v));
    return v;
}
bool nonnegative_finite(float v) { return std::isfinite(v) && v>=0.0f; }

struct SnapshotInfo { IndexSpec spec; size_t n, bytes; };
SnapshotInfo parse_header(const uint8_t* header,size_t limit) {
    if (!std::equal(magic.begin(),magic.end(),header) ||
        get_le(header+8,4)!=version ||
        get_le(header+12,4)!=header_size ||
        get_le(header+28,4)!=transform ||
        get_le(header+32,4)!=metric ||
        get_le(header+36,4)!=layout ||
        get_le(header+56,8)!=0)
        throw std::invalid_argument("unsupported HARE snapshot header (rebuild required)");
    const auto spec=checked_spec(IndexSpec{
        static_cast<size_t>(get_le(header+16,4)),
        static_cast<unsigned>(get_le(header+20,4)),
        static_cast<uint32_t>(get_le(header+24,4))});
    const uint64_t count=get_le(header+40,8);
    if (count>std::numeric_limits<size_t>::max())
        throw std::length_error("HARE snapshot row count exceeds host range");
    const size_t n=static_cast<size_t>(count);
    const size_t bytes=product(n,encoded_stride(spec));
    if (get_le(header+48,8)!=bytes)
        throw std::invalid_argument("HARE snapshot payload size mismatch");
    if (bytes>limit)
        throw std::length_error("HARE snapshot exceeds payload budget");
    (void)file_size(bytes);
    return {spec,n,bytes};
}

void check_coarse(CoarseView view) {
    for (size_t i=0;i<view.size();++i)
        if (!nonnegative_finite(view.norms[i]) ||
            !nonnegative_finite(view.alphas[i]))
            throw std::invalid_argument("invalid HARE snapshot coarse factor");
}
void check_residual(const uint8_t* suffix) {
    if (!nonnegative_finite(read_f32(suffix)) ||
        !std::isfinite(read_f32(suffix+4)))
        throw std::invalid_argument("invalid HARE snapshot residual factor");
}
void check_residuals(std::span<const uint8_t> residuals,size_t stride) {
    for (size_t pos=0;pos<residuals.size();pos+=stride)
        check_residual(residuals.data()+pos);
}
void check_checksum(const ReadOnlyMapping& mapping) {
    const size_t n=mapping.size()-trailer_size;
    SnapshotHash hash;
    hash.add(mapping.data(),n);
    if (get_le(mapping.data()+n,trailer_size)!=hash.value)
        throw std::invalid_argument("HARE snapshot checksum mismatch");
}

// Copy a contiguous run of logical signs directly into the T16 destination.
// The two full-block regions can have different lane alignments; the two
// short tails remain unpadded and vector-major. No row-major corpus buffer.
void copy_t16_signs(CoarseView source,std::span<uint8_t> target,
                    size_t first,size_t length,size_t start,size_t total) {
    constexpr size_t block=16;
    const size_t bytes=source.dimension/8, n=source.size();
    const size_t src_full=n/block*block, dst_full=total/block*block;
    const size_t end=first+length;
    size_t row=first;
    while (row<end) {
        const size_t dst=start+(row-first);
        const bool sb=row<src_full, db=dst<dst_full;
        // Common aligned case: copy complete packed blocks in bulk.
        if (sb && db && row%block==0 && dst%block==0 && end-row>=block) {
            const size_t count=std::min({src_full-row,dst_full-dst,end-row})/block*block;
            std::memcpy(target.data()+dst*bytes,
                        source.signs.data()+row*bytes,count*bytes);
            row+=count;
        } else if (sb && db) {
            // Shifted full blocks: each group contains a contiguous lane
            // run, limited by whichever source/destination block ends first.
            const size_t sl=row%block, dl=dst%block;
            const size_t count=std::min({block-sl,block-dl,end-row});
            const auto* src=source.signs.data()+(row-sl)*bytes+sl;
            auto* out=target.data()+(dst-dl)*bytes+dl;
            for (size_t g=0;g<bytes;++g)
                std::memcpy(out+g*block,src+g*block,count);
            row+=count;
        } else if (!sb && !db) {
            // Both are vector-major tails; all remaining rows are contiguous.
            std::memcpy(target.data()+dst*bytes,
                        source.signs.data()+row*bytes,(end-row)*bytes);
            break;
        } else {
            // One tail and one packed block: copy a logical row's signs
            // using the appropriate strides, without decoding any bit.
            const auto* src=source.signs.data()+
                (sb?(row-row%block)*bytes+row%block:row*bytes);
            auto* out=target.data()+
                (db?(dst-dst%block)*bytes+dst%block:dst*bytes);
            for (size_t g=0;g<bytes;++g)
                out[g*(db?block:1)]=src[g*(sb?block:1)];
            ++row;
        }
    }
}

} // namespace

struct EncodedBatchBuilder::Impl {
    const IndexSpec spec;
    SpaceRaBitQDense codec;
    const size_t coarse_stride, residual_stride, row_width, budget;
    std::vector<uint8_t> prefixes, residuals, scratch;

    Impl(IndexSpec s,size_t limit)
        : spec(checked_spec(s)),
          codec(spec.dimension,false,spec.residual_bits,true,spec.transform_seed),
          coarse_stride(codec.coarse_data_size()),
          residual_stride(codec.get_data_size()-coarse_stride),
          row_width(coarse_stride+residual_stride),budget(limit),scratch(row_width) {}
};

EncodedBatchBuilder::EncodedBatchBuilder(IndexSpec spec,size_t max_staged_bytes)
    : impl_(std::make_unique<Impl>(spec,max_staged_bytes)) {}
EncodedBatchBuilder::~EncodedBatchBuilder() = default;
IndexSpec EncodedBatchBuilder::spec() const noexcept { return impl_->spec; }
size_t EncodedBatchBuilder::size() const noexcept {
    return impl_->prefixes.size()/impl_->coarse_stride;
}
size_t EncodedBatchBuilder::staged_bytes() const noexcept {
    return impl_->prefixes.size()+impl_->residuals.size();
}
bool EncodedBatchBuilder::can_append() const noexcept {
    return impl_->row_width<=impl_->budget-staged_bytes();
}
size_t EncodedBatchBuilder::record_bytes() const noexcept { return impl_->row_width; }
void EncodedBatchBuilder::validate_record(std::span<const uint8_t> record) const {
    const auto& d=*impl_;
    if (record.size()!=d.row_width)
        throw std::invalid_argument("HARE encoded staging record width mismatch");
    uint32_t marker=0, base=0;
    std::memcpy(&marker,record.data(),4);
    std::memcpy(&base,record.data()+4,4);
    const size_t bytes=d.spec.dimension/8;
    if (marker!=0x32484452u || base!=0x31514244u ||
        !nonnegative_finite(read_f32(record.data()+8+bytes)) ||
        !nonnegative_finite(read_f32(record.data()+12+bytes)))
        throw std::invalid_argument("invalid HARE staged coarse marker or factor");
    check_residual(record.data()+d.coarse_stride);
}
void EncodedBatchBuilder::encode_record(std::span<const float> row,
                                       std::span<uint8_t> record) const {
    if (row.size()!=impl_->spec.dimension || record.size()!=impl_->row_width)
        throw std::invalid_argument("HARE append row or encoded record dimension mismatch");
    impl_->codec.quantize(row.data(),record.data());
    validate_record(record);
}
void EncodedBatchBuilder::append(std::span<const float> row) {
    if (!can_append())
        throw std::length_error("HARE encoded staging budget exhausted");
    encode_record(row,impl_->scratch);
    append_encoded(impl_->scratch);
}
void EncodedBatchBuilder::append_encoded(std::span<const uint8_t> record) {
    auto& d=*impl_;
    if (!can_append())
        throw std::length_error("HARE encoded staging budget exhausted");
    validate_record(record);
    const size_t previous=d.prefixes.size();
    d.prefixes.insert(d.prefixes.end(),record.begin(),
                      record.begin()+d.coarse_stride);
    try {
        d.residuals.insert(d.residuals.end(),record.begin()+d.coarse_stride,
                           record.end());
    } catch (...) {
        // uint8_t vector insertion has the strong guarantee. Shrinking
        // the first vector restores the prior complete-row association.
        d.prefixes.resize(previous);
        throw;
    }
}
MemoryIndex EncodedBatchBuilder::build() const {
    const auto& d=*impl_;
    CoarseBatch coarse(d.spec.dimension,d.prefixes);
    return MemoryIndex(std::make_unique<MemoryIndex::Impl>(
        d.spec,std::move(coarse),d.residuals));
}
void EncodedBatchBuilder::clear() noexcept {
    std::vector<uint8_t>().swap(impl_->prefixes);
    std::vector<uint8_t>().swap(impl_->residuals);
}

MemoryIndex MemoryIndex::merge_segments(
    std::span<const MemoryIndex* const> segments,size_t max_payload_bytes,
    std::span<const VisibilityMask> visibility) {
    const auto shape=checked_segments(segments,visibility);
    const size_t n=shape.eligible, bytes=shape.spec.dimension/8;
    const size_t stride=residual_width(shape.spec);
    const size_t payload=product(n,encoded_stride(shape.spec));
    if (payload>max_payload_bytes)
        throw std::length_error("HARE merge exceeds destination payload budget");

    // In particular, never turn an unchecked/corrupt mapped source into
    // a new snapshot with a valid checksum. Mappings must remain immutable.
    // Validate every source before allocating the destination arrays.
    for (const auto* segment : segments) {
        const auto& source=*segment->impl_;
        if (source.mapping) check_checksum(*source.mapping);
        check_coarse(source.coarse_view());
        check_residuals(source.residual_view(),stride);
    }
    CoarseBatch coarse(shape.spec.dimension,{});
    coarse.signs_.resize(product(n,bytes));
    coarse.norms_.resize(n);
    coarse.alphas_.resize(n);
    std::vector<uint8_t> residuals(product(n,stride));
    size_t start=0;
    for (size_t si=0;si<segments.size();++si) {
        const auto& source=*segments[si]->impl_;
        const auto view=source.coarse_view();
        const auto mask=mask_at(visibility,si);
        const auto copy_run=[&](size_t first,size_t count) {
            if (!count) return;
            // Copy original binary32 factors and residual codes exactly.
            std::memcpy(coarse.norms_.data()+start,view.norms.data()+first,count*sizeof(float));
            std::memcpy(coarse.alphas_.data()+start,view.alphas.data()+first,count*sizeof(float));
            std::memcpy(residuals.data()+start*stride,
                        source.residual_view().data()+first*stride,count*stride);
            copy_t16_signs(view,coarse.signs_,first,count,start,n);
            start+=count;
        };
        // Metadata compaction shares this traversal, including the
        // unfiltered bulk-copy case and contiguous eligible runs.
        detail::for_each_eligible_run(mask,view.size(),copy_run);
    }
    return MemoryIndex(std::make_unique<Impl>(shape.spec,std::move(coarse),
                                              std::move(residuals)));
}

bool MemoryIndex::same_encoding(const MemoryIndex& other) const noexcept {
    const auto a=spec(), b=other.spec();
    if (a.dimension!=b.dimension || a.residual_bits!=b.residual_bits ||
        a.transform_seed!=b.transform_seed || size()!=other.size()) return false;
    const auto x=impl_->coarse_view(), y=other.impl_->coarse_view();
    const auto equal=[](auto left,auto right) {
        return left.size_bytes()==right.size_bytes() &&
            (left.empty() || std::memcmp(left.data(),right.data(),left.size_bytes())==0);
    };
    return equal(x.signs,y.signs) && equal(x.norms,y.norms) &&
        equal(x.alphas,y.alphas) && equal(impl_->residual_view(),other.impl_->residual_view());
}

uint64_t MemoryIndex::mapped_snapshot_checksum() const {
    if (!impl_->mapping) throw std::logic_error("HARE checksum requires a mapped snapshot");
    const auto& mapping=*impl_->mapping;
    return get_le(mapping.data()+mapping.size()-trailer_size,trailer_size);
}

void MemoryIndex::save_snapshot(std::ostream& out) const {
    supported_host();
    const auto& d=*impl_;
    const auto coarse=d.coarse_view();
    const auto residuals=d.residual_view();
    // Do not turn undetected corruption in a structural-only mapping into
    // a new valid checksum. Mapped export requires full source validation.
    if (d.mapping) {
        check_checksum(*d.mapping);
        check_coarse(coarse);
        check_residuals(residuals,d.residual_stride);
    }
    const size_t n=size(), bytes=payload_bytes();
    if (bytes!=product(n,encoded_stride(d.spec)))
        throw std::logic_error("inconsistent HARE snapshot payload");
    (void)file_size(bytes);
    std::array<uint8_t,header_size> header{};
    std::copy(magic.begin(),magic.end(),header.begin());
    put_le(header.data()+8,version,4);
    put_le(header.data()+12,header_size,4);
    put_le(header.data()+16,d.spec.dimension,4);
    put_le(header.data()+20,d.spec.residual_bits,4);
    put_le(header.data()+24,d.spec.transform_seed,4);
    put_le(header.data()+28,transform,4);
    put_le(header.data()+32,metric,4);
    put_le(header.data()+36,layout,4);
    put_le(header.data()+40,n,8);
    put_le(header.data()+48,bytes,8);
    // Bytes 56..63 are reserved, zero in v2.
    SnapshotHash hash;
    write_bytes(out,header.data(),header.size(),&hash);
    write_bytes(out,coarse.norms.data(),n*sizeof(float),&hash);
    write_bytes(out,coarse.alphas.data(),n*sizeof(float),&hash);
    write_bytes(out,coarse.signs.data(),coarse.signs.size(),&hash);
    write_bytes(out,residuals.data(),residuals.size(),&hash);
    std::array<uint8_t,trailer_size> trailer{};
    put_le(trailer.data(),hash.value,trailer.size());
    write_bytes(out,trailer.data(),trailer.size());
}

void MemoryIndex::publish_snapshot(const std::filesystem::path& path,
                                   ValidationPolicy validation) const {
#if defined(__unix__) || defined(__APPLE__)
    if (validation!=ValidationPolicy::Structural && validation!=ValidationPolicy::Full)
        throw std::invalid_argument("invalid HARE publication validation policy");
    const auto basename=path.filename().native();
    if (basename.empty() || basename=="." || basename==".." ||
        basename.rfind(".hare-publish-",0)==0 ||
        path.native().find('\0')!=std::string::npos)
        throw std::invalid_argument("invalid or reserved HARE destination path");
    const auto destination=std::filesystem::absolute(path);
    StagedSnapshot stage(destination.parent_path());
    if (::fcntl(stage.fd(),F_SETFD,FD_CLOEXEC)==-1)
        throw std::system_error(errno,std::generic_category(),"HARE staged FD_CLOEXEC");
    {
        DescriptorOutput buffer(stage.fd());
        std::ostream out(&buffer);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        save_snapshot(out);
        out.flush();
    }
    stage.finish();
    {
        // Structural is the normal creation gate. Full diagnosis may be
        // requested explicitly; neither path copies the file into a heap
        // buffer or locks another corpus while old readers are active.
        const auto staged=map_snapshot(stage.path(),payload_bytes(),
                                       ResidencyPolicy::Pageable,validation);
        if (staged.payload_bytes()!=payload_bytes() ||
            staged.size()!=size() ||
            staged.spec().dimension!=spec().dimension ||
            staged.spec().residual_bits!=spec().residual_bits ||
            staged.spec().transform_seed!=spec().transform_seed)
            throw std::runtime_error("HARE staged snapshot metadata mismatch");
    }
    stage.publish(destination);
#else
    (void)path; (void)validation;
    throw std::runtime_error("HARE publication requires POSIX file operations");
#endif
}

MemoryIndex MemoryIndex::load_snapshot(std::istream& in,size_t max_payload_bytes) {
    supported_host();
    if (in.tellg()!=std::streampos(0))
        throw std::invalid_argument("HARE snapshot input must be seekable at position zero");
    std::array<uint8_t,header_size> header{};
    SnapshotHash hash;
    read_bytes(in,header.data(),header.size(),&hash);
    const auto [spec,n,bytes]=parse_header(header.data(),max_payload_bytes);
    const auto expected=file_size(bytes);
    in.seekg(0,std::ios::end);
    if (!in || in.tellg()!=std::streampos(expected))
        throw std::invalid_argument("HARE snapshot file length mismatch");
    in.seekg(static_cast<std::streamoff>(header_size),std::ios::beg);
    if (!in) throw std::runtime_error("HARE snapshot seek failed");

    // Allocate only after dimension, checked sizes, caller budget and file
    // length agree. Read directly into the owning packed arrays; no repack.
    CoarseBatch coarse(spec.dimension,{});
    coarse.signs_.resize(product(n,spec.dimension/8));
    coarse.norms_.resize(n);
    coarse.alphas_.resize(n);
    const size_t stride=residual_width(spec);
    std::vector<uint8_t> residuals(product(n,stride));
    read_bytes(in,coarse.norms_.data(),n*sizeof(float),&hash);
    read_bytes(in,coarse.alphas_.data(),n*sizeof(float),&hash);
    read_bytes(in,coarse.signs_.data(),coarse.signs_.size(),&hash);
    read_bytes(in,residuals.data(),residuals.size(),&hash);
    std::array<uint8_t,trailer_size> trailer{};
    read_bytes(in,trailer.data(),trailer.size());
    if (get_le(trailer.data(),trailer.size())!=hash.value)
        throw std::invalid_argument("HARE snapshot checksum mismatch");

    check_coarse(coarse.view());
    check_residuals(residuals,stride);
    // A validated byte layout is not evidence of model/corpus provenance.
    // Return only after all checks; the index owns the loaded bytes.
    return MemoryIndex(std::make_unique<Impl>(spec,std::move(coarse),std::move(residuals)));
}

MemoryIndex MemoryIndex::map_snapshot(const std::filesystem::path& path,
                                      size_t max_payload_bytes,
                                      ResidencyPolicy residency,
                                      ValidationPolicy validation) {
    supported_host();
    if (residency!=ResidencyPolicy::LockCoarse &&
        residency!=ResidencyPolicy::LockAll && residency!=ResidencyPolicy::Pageable)
        throw std::invalid_argument("invalid HARE residency policy");
    if (validation!=ValidationPolicy::Structural && validation!=ValidationPolicy::Full)
        throw std::invalid_argument("invalid HARE validation policy");
    auto mapping=std::make_unique<ReadOnlyMapping>(path,max_payload_bytes);
    const auto* p=mapping->data();
    const auto [spec,n,bytes]=parse_header(p,max_payload_bytes);
    if (mapping->size()!=static_cast<size_t>(file_size(bytes)))
        throw std::invalid_argument("HARE snapshot file length mismatch");

    // v2 guarantees both binary32 factor arrays start at aligned offsets.
    // Supported POSIX/LE IEEE hosts consume these read-only file-backed
    // arrays directly, with no native struct dump or corpus heap copy.
    const size_t factors=n*sizeof(float), signs_size=n*(spec.dimension/8);
    const size_t signs_offset=header_size+2*factors;
    const size_t residual_offset=signs_offset+signs_size;
    const auto* norms=p+header_size;
    const auto* alphas=norms+factors;
    if (reinterpret_cast<uintptr_t>(norms)%alignof(float) ||
        reinterpret_cast<uintptr_t>(alphas)%alignof(float))
        throw std::invalid_argument("unaligned HARE snapshot factor array");
    const CoarseView coarse{spec.dimension,{p+signs_offset,signs_size},
        {reinterpret_cast<const float*>(norms),n},
        {reinterpret_cast<const float*>(alphas),n}};
    const std::span<const uint8_t> residuals(p+residual_offset,n*residual_width(spec));
    if (residency==ResidencyPolicy::LockAll)
        mapping->lock_prefix(mapping->size());
    else if (residency==ResidencyPolicy::LockCoarse && n)
        mapping->lock_prefix(residual_offset);
    check_coarse(coarse);
    if (validation==ValidationPolicy::Full) {
        check_checksum(*mapping);
        check_residuals(residuals,residual_width(spec));
    }
    return MemoryIndex(std::make_unique<Impl>(spec,std::move(mapping),coarse,residuals));
}

std::vector<SearchHit> MemoryIndex::search(std::span<const float> query,
                                            SearchOptions options) const {
    const MemoryIndex* segments[]{this};
    const auto segmented=search_segments(segments,query,options);
    std::vector<SearchHit> hits;
    hits.reserve(segmented.size());
    for (const auto& hit : segmented) hits.push_back({hit.row,hit.distance});
    return hits;
}

std::vector<SegmentSearchHit> MemoryIndex::search_segments(
    std::span<const MemoryIndex* const> segments,
    std::span<const float> query, SearchOptions options,
    std::span<const VisibilityMask> visibility) {
    return search_segments_impl<false>(segments,query,options,visibility,{});
}

std::vector<SegmentSearchHit> MemoryIndex::search_segments_filtered(
    std::span<const MemoryIndex* const> segments,
    std::span<const float> query,SearchOptions options,
    std::span<const VisibilityMask> visibility,const RowFilter& eligible) {
    if (!eligible) throw std::invalid_argument("HARE competitive search requires row predicate");
    return search_segments_impl<true>(segments,query,options,visibility,eligible);
}

template<bool Filtered>
std::vector<SegmentSearchHit> MemoryIndex::search_segments_impl(
    std::span<const MemoryIndex* const> segments,
    std::span<const float> query,SearchOptions options,
    std::span<const VisibilityMask> visibility,const RowFilter& eligible) {
    // Validate the entire segment set and masks before preparing the query.
    // An empty segment still has a codec identity.
    const auto shape=checked_segments(segments,visibility);
    const auto& d=*segments.front()->impl_;
    if (!options.k || options.candidates<options.k || query.size()!=d.spec.dimension)
        throw std::invalid_argument("invalid HARE search shape or candidate budget");
    if (options.policy!=ScorePolicy::Precise && options.policy!=ScorePolicy::Relaxed)
        throw std::invalid_argument("invalid HARE scoring policy");
    const size_t total=shape.eligible, largest=shape.largest;
    for (float v : query)
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite HARE input query");
    std::vector<uint8_t> encoded(d.query_stride);
    d.codec.quantize_query(query.data(),encoded.data());
    const PreparedQuery prepared(d.spec.dimension,encoded);
    const size_t c=std::min(options.candidates,total);
    if (!c) return {};

    // This ordering is exactly the old (score,concatenated row) order,
    // including ties across segment boundaries. Finite scores are checked
    // by PreparedQuery and again after refinement.
    const auto less=[](const SegmentSearchHit& a,const SegmentSearchHit& b) {
        if (a.distance!=b.distance) return a.distance<b.distance;
        if (a.segment!=b.segment) return a.segment<b.segment;
        return a.row<b.row;
    };
    std::vector<float> scores(largest);
    std::vector<SegmentSearchHit> ranked;
    ranked.reserve(c);
    // Keep a single max-heap of the globally best C coarse records. Reuse
    // one score buffer; never retain an O(total rows) selection array.
    // When C covers all eligible rows, no coarse heap is needed.
    for (size_t si=0;si<segments.size();++si) {
        const auto coarse=segments[si]->impl_->coarse_view();
        const auto mask=mask_at(visibility,si);
        const auto output=std::span<float>(scores).first(coarse.size());
        prepared.score(coarse,output,options.policy);
        for (size_t row=0;row<output.size();++row) {
            // Keep the scanner's T16 layout and arithmetic unchanged; apply
            // visibility before either the global budget or residual access.
            if (!row_eligible(mask,row)) continue;
            const SegmentSearchHit hit{si,row,output[row]};
            if (ranked.size()<c) {
                if constexpr (Filtered) {
                    if (!eligible(si,row)) continue;
                }
                ranked.push_back(hit);
                if (ranked.size()==c && c<total)
                    std::make_heap(ranked.begin(),ranked.end(),less);
            } else if (less(hit,ranked.front())) {
                if constexpr (Filtered) {
                    if (!eligible(si,row)) continue;
                }
                std::pop_heap(ranked.begin(),ranked.end(),less);
                ranked.back()=hit;
                std::push_heap(ranked.begin(),ranked.end(),less);
            }
        }
    }

    // The predicate may leave fewer than k eligible rows, including zero.
    const size_t k=std::min(options.k,ranked.size());
    if (!k) return {};
    std::vector<uint8_t> prefix(d.coarse_stride);
    for (auto& hit : ranked) {
        const auto& source=*segments[hit.segment]->impl_;
        source.coarse_view().copy_prefix(hit.row,prefix);
        const auto* suffix=source.residual_view().data()+hit.row*source.residual_stride;
        // Structural opens never inspect the entire residual region.
        // Validate accessed factors even when the first segment is owning.
        if (source.mapping) check_residual(suffix);
        hit.distance=d.codec.split_query_distance(encoded.data(),prefix.data(),suffix);
        if (!std::isfinite(hit.distance))
            throw std::overflow_error("nonfinite HARE refined score");
    }
    std::partial_sort(ranked.begin(),ranked.begin()+k,ranked.end(),less);
    ranked.resize(k);
    return ranked;
}

} // namespace hnswlib::hare
