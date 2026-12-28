// Immutable bound-segment directory publication; no changes to HIX or OBN.
#include "hnswlib/hare/hare_bound_segment.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <cstdio>
#endif

namespace hnswlib::hare {
namespace {
constexpr std::array<uint8_t,8> magic={'H','A','R','E','O','F','F','2'};
constexpr size_t header_size=48, entry_size=bound_metadata_bytes, trailer_size=8;
constexpr uint32_t version=2;
static_assert(sizeof(size_t)<=sizeof(uint64_t));

void put_le(uint8_t* dst,uint64_t v,size_t bytes) {
    for (size_t i=0;i<bytes;++i) dst[i]=static_cast<uint8_t>(v>>(8*i));
}
uint64_t get_le(const uint8_t* src,size_t bytes) {
    uint64_t v=0;
    for (size_t i=0;i<bytes;++i) v|=uint64_t(src[i])<<(8*i);
    return v;
}
struct Hash {
    uint64_t value=14695981039346656037ull;
    void add(const uint8_t* p,size_t n) {
        for (size_t i=0;i<n;++i) {
            value^=p[i];
            value*=1099511628211ull;
        }
    }
};
size_t metadata_bytes(size_t rows,size_t limit) {
    if (rows>(std::numeric_limits<size_t>::max()-header_size-trailer_size)/entry_size ||
        rows>limit/entry_size)
        throw std::length_error("HARE bundle exceeds metadata payload budget");
    return rows*entry_size;
}
void write_bytes(std::ostream& out,const uint8_t* p,size_t n,Hash* hash=nullptr) {
    if (!out.write(reinterpret_cast<const char*>(p),static_cast<std::streamsize>(n)))
        throw std::runtime_error("HARE bundle metadata write failed");
    if (hash) hash->add(p,n);
}
void read_bytes(std::istream& in,uint8_t* p,size_t n,Hash* hash=nullptr) {
    if (!in.read(reinterpret_cast<char*>(p),static_cast<std::streamsize>(n)))
        throw std::runtime_error("truncated HARE bundle metadata");
    if (hash) hash->add(p,n);
}

void write_metadata(const std::filesystem::path& path,
                    std::span<const OffsetEntry> offsets,
                    std::span<const size_t> labels,uint64_t checksum) {
    const size_t bytes=metadata_bytes(offsets.size(),std::numeric_limits<size_t>::max());
    std::array<uint8_t,header_size> header{};
    std::copy(magic.begin(),magic.end(),header.begin());
    put_le(header.data()+8,version,4);
    put_le(header.data()+12,header_size,4);
    put_le(header.data()+16,offsets.size(),8);
    put_le(header.data()+24,checksum,8);
    put_le(header.data()+32,entry_size,4);
    put_le(header.data()+40,bytes,8);
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create HARE bundle metadata");
    Hash hash;
    write_bytes(out,header.data(),header.size(),&hash);
    std::array<uint8_t,entry_size> row{};
    for (size_t i=0;i<offsets.size();++i) {
        const auto& entry=offsets[i];
        put_le(row.data(),std::bit_cast<uint64_t>(entry.sid),8);
        put_le(row.data()+8,std::bit_cast<uint64_t>(entry.file_start),8);
        put_le(row.data()+16,std::bit_cast<uint64_t>(entry.file_end),8);
        put_le(row.data()+24,entry.start_tok,4);
        put_le(row.data()+28,entry.end_tok,4);
        put_le(row.data()+32,entry.span,4);
        put_le(row.data()+36,labels[i],8);
        write_bytes(out,row.data(),row.size(),&hash);
    }
    std::array<uint8_t,trailer_size> trailer{};
    put_le(trailer.data(),hash.value,trailer.size());
    write_bytes(out,trailer.data(),trailer.size());
    out.close();
    if (!out) throw std::runtime_error("HARE bundle metadata close failed");
}

struct ReadMetadata {
    std::vector<OffsetEntry> offsets;
    std::vector<size_t> labels;
    uint64_t checksum;
};
uint64_t visit_metadata(const std::filesystem::path& path,size_t rows,
    uint64_t numerical_checksum,size_t limit,
    const std::function<void(size_t,const OffsetEntry&)>& visit) {
    const size_t bytes=metadata_bytes(rows,limit);
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path)) ||
        std::filesystem::file_size(path)!=header_size+bytes+trailer_size)
        throw std::invalid_argument("HARE bundle metadata file length or type mismatch");
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error("cannot open HARE bundle metadata");
    Hash hash;
    std::array<uint8_t,header_size> header{};
    read_bytes(in,header.data(),header.size(),&hash);
    if (!std::equal(magic.begin(),magic.end(),header.begin()) ||
        get_le(header.data()+8,4)!=version ||
        get_le(header.data()+12,4)!=header_size ||
        get_le(header.data()+16,8)!=rows ||
        get_le(header.data()+24,8)!=numerical_checksum ||
        get_le(header.data()+32,4)!=entry_size ||
        get_le(header.data()+36,4)!=0 ||
        get_le(header.data()+40,8)!=bytes)
        throw std::invalid_argument("HARE bundle metadata header or numerical binding mismatch");
    std::array<uint8_t,entry_size> row{};
    for (size_t i=0;i<rows;++i) {
        OffsetEntry entry{};
        read_bytes(in,row.data(),row.size(),&hash);
        entry.sid=std::bit_cast<int64_t>(get_le(row.data(),8));
        entry.file_start=std::bit_cast<int64_t>(get_le(row.data()+8,8));
        entry.file_end=std::bit_cast<int64_t>(get_le(row.data()+16,8));
        entry.start_tok=static_cast<uint32_t>(get_le(row.data()+24,4));
        entry.end_tok=static_cast<uint32_t>(get_le(row.data()+28,4));
        entry.span=static_cast<uint32_t>(get_le(row.data()+32,4));
        const auto label=get_le(row.data()+36,8);
        if (label>std::numeric_limits<size_t>::max())
            throw std::invalid_argument("HARE bundle label exceeds host range");
        visit(static_cast<size_t>(label),entry);
    }
    std::array<uint8_t,trailer_size> trailer{};
    read_bytes(in,trailer.data(),trailer.size());
    if (get_le(trailer.data(),trailer.size())!=hash.value ||
        in.peek()!=std::char_traits<char>::eof() || in.bad())
        throw std::invalid_argument("HARE bundle metadata checksum or length mismatch");
    return hash.value;
}

ReadMetadata read_metadata(const std::filesystem::path& path,
                           const MemoryIndex& index,size_t limit) {
    (void)metadata_bytes(index.size(),limit);
    ReadMetadata result;
    result.offsets.reserve(index.size());
    result.labels.reserve(index.size());
    result.checksum=visit_metadata(path,index.size(),index.mapped_snapshot_checksum(),limit,
        [&](size_t label,const OffsetEntry& entry) {
            result.offsets.push_back(entry);
            result.labels.push_back(label);
        });
    return result;
}

#if defined(__unix__) || defined(__APPLE__)
class StagedBundle {
    std::string name_;
    bool published_=false;
public:
    explicit StagedBundle(const std::filesystem::path& parent)
        : name_((parent/".hare-bundle-XXXXXX").native()) {
        if (!::mkdtemp(name_.data()))
            throw std::system_error(errno,std::generic_category(),"HARE bundle mkdtemp");
    }
    StagedBundle(const StagedBundle&)=delete;
    StagedBundle& operator=(const StagedBundle&)=delete;
    ~StagedBundle() {
        if (!published_) {
            try {
                std::error_code ec;
                std::filesystem::remove_all(name_,ec);
            } catch (...) {} // best-effort cleanup, never throw from destructor
        }
    }
    std::filesystem::path path() const { return name_; }
    void publish(const std::filesystem::path& destination) {
        // Unique immutable segment names, not an overwrite protocol.
        // Another completed, nonempty bundle cannot be replaced by rename.
        if (std::filesystem::symlink_status(destination).type()!=std::filesystem::file_type::not_found)
            throw std::invalid_argument("HARE bundle destination already exists");
        if (::rename(name_.c_str(),destination.c_str())!=0)
            throw std::system_error(errno,std::generic_category(),"HARE bundle rename");
        published_=true;
    }
};
void sync_metadata(const std::filesystem::path& path) {
    const int fd=::open(path.c_str(),O_RDWR|O_CLOEXEC);
    if (fd<0) throw std::system_error(errno,std::generic_category(),"HARE bundle metadata open");
    int result;
    do { result=::fsync(fd); } while (result!=0 && errno==EINTR);
    const int error=result==0?0:errno;
    const int closed=::close(fd);
    if (error) throw std::system_error(error,std::generic_category(),"HARE bundle metadata fsync");
    if (closed!=0)
        throw std::system_error(errno,std::generic_category(),"HARE bundle metadata close");
}
#endif
} // namespace

void BoundSegment::visit_bundle_metadata(const std::filesystem::path& directory,
    size_t rows,uint64_t numerical_checksum,uint64_t metadata_checksum,
    const std::function<void(size_t,const OffsetEntry&)>& visit) {
    if (!visit || !std::filesystem::is_directory(std::filesystem::symlink_status(directory)))
        throw std::invalid_argument("HARE metadata traversal requires a stable bundle and visitor");
    const auto checksum=visit_metadata(directory/"offsets.hoff",rows,numerical_checksum,
                                      std::numeric_limits<size_t>::max(),visit);
    if (checksum!=metadata_checksum)
        throw std::invalid_argument("HARE manifest metadata identity mismatch");
}

BoundSegment BoundSegment::map_bundle(const std::filesystem::path& directory,
                                      size_t max_payload_bytes,size_t max_metadata_bytes,
                                      ResidencyPolicy residency,ValidationPolicy validation) {
    if (!std::filesystem::is_directory(std::filesystem::symlink_status(directory)))
        throw std::invalid_argument("HARE bundle requires a stable directory");
    const auto vectors=directory/"vectors.hare";
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(vectors)))
        throw std::invalid_argument("HARE bundle missing regular numerical file");
    auto index=std::shared_ptr<const MemoryIndex>(new MemoryIndex(
        MemoryIndex::map_snapshot(vectors,max_payload_bytes,residency,validation)));
    auto metadata=read_metadata(directory/"offsets.hoff",*index,max_metadata_bytes);
    return BoundSegment(std::move(index),std::move(metadata.offsets),
                        std::move(metadata.labels),metadata.checksum);
}

void BoundSegment::publish_bundle(const std::filesystem::path& directory,
                                  ValidationPolicy validation) const {
#if defined(__unix__) || defined(__APPLE__)
    if (validation!=ValidationPolicy::Structural && validation!=ValidationPolicy::Full)
        throw std::invalid_argument("invalid HARE bundle validation policy");
    const auto basename=directory.filename().native();
    if (basename.empty() || basename=="." || basename==".." ||
        basename.rfind(".hare-bundle-",0)==0 ||
        directory.native().find('\0')!=std::string::npos)
        throw std::invalid_argument("invalid HARE bundle destination");
    const auto destination=std::filesystem::absolute(directory);
    if (std::filesystem::symlink_status(destination).type()!=std::filesystem::file_type::not_found)
        throw std::invalid_argument("HARE bundle destination already exists");
    const auto bytes=metadata_bytes(size(),std::numeric_limits<size_t>::max());
    StagedBundle stage(destination.parent_path());
    const auto vectors=stage.path()/"vectors.hare";
    const auto metadata=stage.path()/"offsets.hoff";
    index_->publish_snapshot(vectors,validation);
    {
        const auto mapped=MemoryIndex::map_snapshot(vectors,index_->payload_bytes(),
                                                     ResidencyPolicy::Pageable);
        write_metadata(metadata,offsets_,labels_,mapped.mapped_snapshot_checksum());
    }
    sync_metadata(metadata);
    // Verify staged admission and metadata binding before exposing the
    // directory. Full numerical verification, if requested, was already
    // performed by publish_snapshot; avoid a second full corpus scan.
    {
        const auto staged=map_bundle(stage.path(),index_->payload_bytes(),bytes,
                                     ResidencyPolicy::Pageable);
        if (staged.size()!=size())
            throw std::logic_error("HARE staged bundle row count mismatch");
    }
    stage.publish(destination);
#else
    (void)directory; (void)validation;
    throw std::runtime_error("HARE bundle publication requires POSIX");
#endif
}

} // namespace hnswlib::hare
