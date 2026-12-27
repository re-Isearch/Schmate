// Keep encoding, refinement, ranking and validation in a precise TU.
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error HARE memory index requires precise arithmetic
#endif
#include "hnswlib/hare/hare_memory_index.h"
#include "hnswlib/hnswlib.h"
#include "hnswlib/space_rabitq_dense.h"
#include <algorithm>
#include <array>
#include <bit>
#include <istream>
#include <ostream>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace hnswlib::hare {
namespace {
using Ranked = std::pair<float,size_t>;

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
};

MemoryIndex::MemoryIndex(IndexSpec spec,std::span<const float> rows)
    : impl_(std::make_unique<Impl>(spec,rows)) {}
MemoryIndex::MemoryIndex(std::unique_ptr<const Impl> impl) : impl_(std::move(impl)) {}
MemoryIndex::~MemoryIndex() = default;
IndexSpec MemoryIndex::spec() const noexcept { return impl_->spec; }
size_t MemoryIndex::size() const noexcept { return impl_->coarse.size(); }
size_t MemoryIndex::payload_bytes() const noexcept {
    return impl_->coarse.payload_bytes()+impl_->residuals.size();
}

namespace {
// HARESNAP v1 is a separate experimental format, not a native C++ struct
// dump and not HIX. Every multibyte field is little endian.
constexpr size_t header_size=64, trailer_size=8;
constexpr std::array<uint8_t,8> magic={'H','A','R','E','S','N','A','P'};
constexpr uint32_t version=1, transform=1, metric=1, layout=1;
static_assert(sizeof(size_t)<=sizeof(uint64_t));

void supported_host() {
    // The existing native codec suffix uses host-order FP32 factors.
    // v1 deliberately supports LE IEEE binary32 hosts only.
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

} // namespace

void MemoryIndex::save_snapshot(std::ostream& out) const {
    supported_host();
    const auto& d=*impl_;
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
    // Bytes 56..63 are reserved, zero in v1.
    SnapshotHash hash;
    write_bytes(out,header.data(),header.size(),&hash);
    write_bytes(out,d.coarse.signs_.data(),d.coarse.signs_.size(),&hash);
    write_bytes(out,d.coarse.norms_.data(),n*sizeof(float),&hash);
    write_bytes(out,d.coarse.alphas_.data(),n*sizeof(float),&hash);
    write_bytes(out,d.residuals.data(),d.residuals.size(),&hash);
    std::array<uint8_t,trailer_size> trailer{};
    put_le(trailer.data(),hash.value,trailer.size());
    write_bytes(out,trailer.data(),trailer.size());
}

MemoryIndex MemoryIndex::load_snapshot(std::istream& in,size_t max_payload_bytes) {
    supported_host();
    if (in.tellg()!=std::streampos(0))
        throw std::invalid_argument("HARE snapshot input must be seekable at position zero");
    std::array<uint8_t,header_size> header{};
    SnapshotHash hash;
    read_bytes(in,header.data(),header.size(),&hash);
    if (!std::equal(magic.begin(),magic.end(),header.begin()) ||
        get_le(header.data()+8,4)!=version ||
        get_le(header.data()+12,4)!=header_size ||
        get_le(header.data()+28,4)!=transform ||
        get_le(header.data()+32,4)!=metric ||
        get_le(header.data()+36,4)!=layout ||
        get_le(header.data()+56,8)!=0)
        throw std::invalid_argument("unsupported HARE snapshot header");
    const auto spec=checked_spec(IndexSpec{
        static_cast<size_t>(get_le(header.data()+16,4)),
        static_cast<unsigned>(get_le(header.data()+20,4)),
        static_cast<uint32_t>(get_le(header.data()+24,4))});
    const uint64_t count=get_le(header.data()+40,8);
    if (count>std::numeric_limits<size_t>::max())
        throw std::length_error("HARE snapshot row count exceeds host range");
    const size_t n=static_cast<size_t>(count);
    const size_t bytes=product(n,encoded_stride(spec));
    if (get_le(header.data()+48,8)!=bytes)
        throw std::invalid_argument("HARE snapshot payload size mismatch");
    if (bytes>max_payload_bytes)
        throw std::length_error("HARE snapshot exceeds payload budget");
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
    read_bytes(in,coarse.signs_.data(),coarse.signs_.size(),&hash);
    read_bytes(in,coarse.norms_.data(),n*sizeof(float),&hash);
    read_bytes(in,coarse.alphas_.data(),n*sizeof(float),&hash);
    read_bytes(in,residuals.data(),residuals.size(),&hash);
    std::array<uint8_t,trailer_size> trailer{};
    read_bytes(in,trailer.data(),trailer.size());
    if (get_le(trailer.data(),trailer.size())!=hash.value)
        throw std::invalid_argument("HARE snapshot checksum mismatch");

    for (size_t i=0;i<n;++i) {
        const auto* suffix=residuals.data()+i*stride;
        if (!nonnegative_finite(coarse.norms_[i]) ||
            !nonnegative_finite(coarse.alphas_[i]) ||
            !nonnegative_finite(read_f32(suffix)) ||
            !std::isfinite(read_f32(suffix+4)))
            throw std::invalid_argument("invalid HARE snapshot numerical factor");
    }
    // A validated byte layout is not evidence of model/corpus provenance.
    // Return only after all checks; the index owns the loaded bytes.
    return MemoryIndex(std::make_unique<Impl>(spec,std::move(coarse),std::move(residuals)));
}

std::vector<SearchHit> MemoryIndex::search(std::span<const float> query,
                                            SearchOptions options) const {
    const auto& d=*impl_;
    if (!options.k || options.candidates<options.k || query.size()!=d.spec.dimension)
        throw std::invalid_argument("invalid HARE search shape or candidate budget");
    for (float v : query)
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite HARE input query");
    std::vector<uint8_t> encoded(d.query_stride);
    d.codec.quantize_query(query.data(),encoded.data());
    const PreparedQuery prepared(d.spec.dimension,encoded);
    std::vector<float> scores(size());
    prepared.score(d.coarse,scores,options.policy);
    const size_t c=std::min(options.candidates,size()), k=std::min(options.k,c);
    if (!c) return {};
    std::vector<Ranked> ranked;
    ranked.reserve(size());
    for (size_t row=0;row<size();++row) ranked.emplace_back(scores[row],row);
    // Deliberately retain the lab's deterministic full-score/partial-sort
    // policy. Selection optimizations and bounded scratch are later work.
    std::partial_sort(ranked.begin(),ranked.begin()+c,ranked.end());
    ranked.resize(c);
    std::vector<uint8_t> prefix(d.coarse_stride);
    for (auto& entry : ranked) {
        const size_t row=entry.second;
        d.coarse.copy_prefix(row,prefix);
        entry.first=d.codec.split_query_distance(encoded.data(),prefix.data(),
                                                  d.residuals.data()+row*d.residual_stride);
        if (!std::isfinite(entry.first))
            throw std::overflow_error("nonfinite HARE refined score");
    }
    std::partial_sort(ranked.begin(),ranked.begin()+k,ranked.end());
    std::vector<SearchHit> hits;
    hits.reserve(k);
    for (size_t i=0;i<k;++i) hits.push_back({ranked[i].second,ranked[i].first});
    return hits;
}

} // namespace hnswlib::hare
