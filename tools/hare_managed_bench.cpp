// Retrieval overhead measurement using the actual immutable HARE,
// SourceView, BertIndex and managed reader paths. No model weights or IB.
#include "BertIndexManager.hpp"
#include "hnswlib/hare/hare_source_view.h"
#include "hnswlib/hare/hare_queue_contract.h"
#include "Logger.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error The benchmark driver must retain finite-value checks and precise normalization
#endif

using namespace hnswlib;
using namespace hnswlib::hare;
namespace {
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr unsigned residual_bits=6;
constexpr uint32_t transform_seed=20261223u;
constexpr size_t text_bytes=128;
constexpr size_t max_segments=16384;
constexpr size_t modes=4;

void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
size_t product(size_t a,size_t b) {
    if (b && a>std::numeric_limits<size_t>::max()/b)
        throw std::length_error("benchmark size overflow");
    return a*b;
}
size_t positive(const char* arg) {
    const std::string s(arg);
    if (s.empty() || s.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument("expected positive integer");
    const auto n=std::stoull(s);
    if (!n || n>std::numeric_limits<size_t>::max())
        throw std::invalid_argument("invalid positive integer");
    return static_cast<size_t>(n);
}
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

struct Options {
    size_t n=0,q=0,k=0,c=0,repeats=0,segment_rows=0;
    fs::path base,queries;
    bool pageable=false,samples=false,smoke=false;
};
Options parse(int argc,char** argv) {
    Options o;
    if (argc==2 && std::string(argv[1])=="--smoke") {
        o.n=127; o.q=7; o.k=5; o.c=20; o.repeats=1; o.segment_rows=39;
        o.pageable=true; o.smoke=true;
        return o;
    }
    if (argc<8)
        throw std::invalid_argument(
            "usage: hare_managed_bench N Q k C repeats base.fvecs query.fvecs "
            "[--segment-rows N] [--pageable] [--samples] | --smoke");
    o.n=positive(argv[1]); o.q=positive(argv[2]); o.k=positive(argv[3]);
    o.c=positive(argv[4]); o.repeats=positive(argv[5]);
    o.base=argv[6]; o.queries=argv[7]; o.segment_rows=o.n;
    for (int i=8;i<argc;++i) {
        const std::string flag(argv[i]);
        if (flag=="--segment-rows" && i+1<argc)
            o.segment_rows=positive(argv[++i]);
        else if (flag=="--pageable") o.pageable=true;
        else if (flag=="--samples") o.samples=true;
        else throw std::invalid_argument("unknown or incomplete benchmark option: "+flag);
    }
    if (!(o.k<=o.c && o.c<=o.n))
        throw std::invalid_argument("require k <= C <= N");
    if (1+(o.n-1)/o.segment_rows>max_segments)
        throw std::length_error("too many fixture segments");
    if (o.n>(static_cast<uint64_t>(std::numeric_limits<int64_t>::max())-16)/
        std::max(sizeof(OffsetEntry),text_bytes))
        throw std::length_error("fixture exceeds existing source coordinate range");
    return o;
}

struct Scratch {
    fs::path path;
    Scratch() {
        // Use the caller's working volume, not a potentially small system
        // temp filesystem. Only our unique directory is ever removed.
        auto pattern=(fs::current_path()/".hare-managed-bench-XXXXXX").string();
        if (!::mkdtemp(pattern.data())) throw std::runtime_error("cannot create benchmark scratch");
        path=pattern;
    }
    ~Scratch() { std::error_code ec; fs::remove_all(path,ec); }
    Scratch(const Scratch&)=delete;
    Scratch& operator=(const Scratch&)=delete;
};

class Fvecs {
    std::ifstream input_;
    size_t dimension_=0;
public:
    Fvecs(const fs::path& path,size_t count) : input_(path,std::ios::binary) {
        if (!input_) throw std::runtime_error("cannot open fvecs: "+path.string());
        int32_t d=0;
        if (!input_.read(reinterpret_cast<char*>(&d),sizeof(d)) ||
            d<8 || d>32768 || (d&(d-1)))
            throw std::invalid_argument("fvecs dimension must be a power of two in [8,32768]");
        dimension_=static_cast<size_t>(d);
        const size_t row_bytes=sizeof(int32_t)+product(dimension_,sizeof(float));
        if (count>fs::file_size(path)/row_bytes)
            throw std::runtime_error("not enough fvecs rows: "+path.string());
        input_.seekg(0);
        require(bool(input_),"cannot rewind fvecs");
    }
    size_t dimension() const noexcept { return dimension_; }
    void read(std::span<float> row) {
        int32_t d=0;
        if (row.size()!=dimension_ ||
            !input_.read(reinterpret_cast<char*>(&d),sizeof(d)) ||
            d!=static_cast<int32_t>(dimension_) ||
            !input_.read(reinterpret_cast<char*>(row.data()),
                         static_cast<std::streamsize>(row.size_bytes())))
            throw std::runtime_error("truncated or inconsistent fvecs row");
        // Same normalized FP32 input convention as hare_coarse_lab.
        double squared=0.0;
        for (float v : row) {
            if (!std::isfinite(v)) throw std::invalid_argument("nonfinite fvecs value");
            squared+=double(v)*v;
        }
        if (!(squared>0.0) || !std::isfinite(squared))
            throw std::invalid_argument("zero/nonfinite fvecs norm");
        const double inv=1.0/std::sqrt(squared);
        for (float& v : row) v=static_cast<float>(double(v)*inv);
    }
};
void write_smoke_fvecs(const fs::path& path,size_t rows,uint32_t seed) {
    std::ofstream out(path,std::ios::binary);
    const int32_t dim=32;
    std::mt19937 rng(seed);
    for (size_t i=0;i<rows;++i) {
        out.write(reinterpret_cast<const char*>(&dim),sizeof(dim));
        for (int j=0;j<dim;++j) {
            const float value=float(int(rng()%2049)-1024)/1024.0f;
            out.write(reinterpret_cast<const char*>(&value),sizeof(value));
        }
    }
    out.close();
    require(bool(out),"cannot write smoke fvecs");
}

std::string row_text(size_t label) {
    auto text=std::string("benchmark source row ")+std::to_string(label);
    text.resize(text_bytes,' ');
    return text;
}

// The input vectors are already computed. The mock returns the selected
// query's exact normalized FP32 values through the normal embedding API.
struct FvecEmbedder final : SBertGGML {
    std::span<const float> selected;
    FvecEmbedder(size_t dim) : SBertGGML(dim) {
        name="e5-hare-managed-bench"; arch="bert";
    }
    std::vector<float> encode_text(const std::string&,bool=false) override {
        require(selected.size()==embedding_dim(),"missing benchmark query");
        return {selected.begin(),selected.end()};
    }
};

size_t build_fixture(const Options& o,const std::string& name,Fvecs& base,
    const HnswConfig& cfg,IndexSpec spec,size_t stride) {
    const auto root=fs::path(name+".hare");
    fs::create_directory(root);
    ManifestStore store(root);
    store.initialize(spec);
    require(cfg.save_to_file((root/"config.bin").string()),"cannot save fixture config");
    const hnswlib::hare::detail::SourceStateLock state(root,
        hnswlib::hare::detail::SourceStateLock::Mode::Exclusive);
    // Construction is deliberately outside timings. The exact known
    // fixture size can be allocated once, with no graph or unused slots.
    OffsetFile offsets(name+IndexFileExtensions::offsets,o.n,false,true);
    FileSentenceStore source(name+IndexFileExtensions::sentences);
    std::vector<float> row(spec.dimension);
    size_t segments=0;
    for (size_t first=0;first<o.n;) {
        const size_t count=std::min(o.segment_rows,o.n-first);
        EncodedBatchBuilder builder(spec,product(count,stride+8));
        std::vector<OffsetEntry> metadata;
        std::vector<size_t> labels;
        metadata.reserve(count); labels.reserve(count);
        for (size_t i=0;i<count;++i) {
            const size_t label=first+i;
            base.read(row);
            builder.append(row);
            const auto text=row_text(label);
            const int64_t start=source.append(text);
            require(start==static_cast<int64_t>(product(label,text_bytes)),
                    "unexpected fixture source offset");
            const OffsetEntry e{static_cast<int64_t>(label+1),start,
                start+static_cast<int64_t>(text_bytes),0,1,
                static_cast<uint32_t>(text_bytes)};
            offsets.set(label,e);
            metadata.push_back(e);
            labels.push_back(label);
        }
        source.flush();
        offsets.sync();
        auto index=std::shared_ptr<const MemoryIndex>(new MemoryIndex(builder.build()));
        require(index->payload_bytes()==product(count,stride),"fixture payload stride");
        const BoundSegment segment(std::move(index),std::move(metadata),std::move(labels));
        store.publish_append("seg-bench-"+std::to_string(++segments),segment);
        first+=count;
    }
    return segments;
}

struct Series {
    const char* name;
    std::vector<double> samples;
};

void check_labels(const std::vector<size_t>& labels,std::vector<size_t>& expected,
                  size_t k,size_t n) {
    require(labels.size()==k,"search returned unexpected result count");
    for (size_t label : labels) require(label<n,"out-of-range result label");
    if (expected.empty()) {
        auto sorted=labels;
        std::sort(sorted.begin(),sorted.end());
        require(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),
                "duplicate benchmark result label");
        expected=labels;
    } else {
        require(labels==expected,"ordered labels differ across benchmark paths/repetitions");
    }
}
std::vector<size_t> public_labels(const std::vector<SearchResult>& hits,size_t n) {
    std::vector<size_t> labels;
    labels.reserve(hits.size());
    for (const auto& hit : hits) {
        require(hit.label<n,"public result label outside fixture");
        const int64_t start=static_cast<int64_t>(product(hit.label,text_bytes));
        require(hit.sentence_id==static_cast<int64_t>(hit.label+1) &&
                hit.shard==0 && hit.file_start==start &&
                hit.file_end==start+static_cast<int64_t>(text_bytes) &&
                hit.token_start==0 && hit.token_end==1 &&
                hit.span==static_cast<int32_t>(text_bytes) &&
                hit.text==row_text(hit.label) && std::isfinite(hit.score),
                "public result/source association mismatch");
        labels.push_back(hit.label);
    }
    return labels;
}

double quantile(const std::vector<double>& sorted,double p) {
    const auto rank=std::max(size_t(1),static_cast<size_t>(std::ceil(p*sorted.size())));
    return sorted[rank-1];
}

void run(Options o) {
    if (std::endian::native!=std::endian::little ||
        sizeof(float)!=4 || !std::numeric_limits<float>::is_iec559)
        throw std::runtime_error("benchmark requires little-endian IEEE binary32 fvecs");
    Scratch scratch;
    if (o.smoke) {
        o.base=scratch.path/"base.fvecs";
        o.queries=scratch.path/"query.fvecs";
        write_smoke_fvecs(o.base,o.n,12345);
        write_smoke_fvecs(o.queries,o.q,67890);
    }
    Fvecs base(o.base,o.n),queries(o.queries,o.q);
    const size_t d=base.dimension();
    require(d==queries.dimension(),"base/query dimension mismatch");
    const IndexSpec spec{d,residual_bits,transform_seed};
    const size_t stride=d/8+16+d*residual_bits/8;
    const auto payload=product(o.n,stride);
    const auto metadata=product(o.n,bound_metadata_bytes);
    const size_t warmup=std::min(size_t(20),o.q);
    const size_t measured=product(o.q,o.repeats);
    std::vector<float> query_values(product(o.q,d));
    for (size_t q=0;q<o.q;++q)
        queries.read(std::span<float>(query_values).subspan(q*d,d));
    FvecEmbedder model(d);
    HnswConfig cfg;
    cfg.M=0;
    cfg.set_metric(Metric::L2);
    cfg.max_elements=0;
    cfg.ef_construction=0;
    cfg.ef_search=0;
    cfg.model_name=std::string(model.model_name());
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=transform_seed;
    cfg.hare.search=HareSearch::TwoStage;
    cfg.hare.candidates=o.c;
    cfg.default_k=o.k;
    require(cfg.validate(),"invalid benchmark HARE config");
    const auto name=(scratch.path/"index").string();
    const auto build_start=Clock::now();
    const size_t segment_count=build_fixture(o,name,base,cfg,spec,stride);
    const double build_ms=elapsed(build_start);
    ManifestStore store(name+".hare");
    HareReadLimits limits;
    limits.max_payload_bytes=payload;
    limits.max_metadata_bytes=metadata;
    limits.max_pending_code_bytes=0;
    limits.max_pending_metadata_bytes=0;
    limits.pageable=o.pageable;
    const auto residency=o.pageable?ResidencyPolicy::Pageable:ResidencyPolicy::LockCoarse;
    const SearchOptions options{o.k,o.c,ScorePolicy::Precise};
    std::array<Series,modes> series{{
        {"numeric",{}},{"pinned_public",{}},{"managed_cached",{}},{"managed_uncached",{}}
    }};
    for (auto& s : series) s.samples.reserve(measured);
    std::vector<std::vector<size_t>> expected(o.q);
    std::cout << std::fixed << std::setprecision(6)
              << "HARE managed retrieval benchmark; normalized fvecs, R6, QU8/T16 precise\n"
              << "N=" << o.n << " Q=" << o.q << " D=" << d << " k=" << o.k
              << " C=" << o.c << " repeats=" << o.repeats << " seed=" << transform_seed
              << " segments=" << segment_count << " segment_rows=" << o.segment_rows
              << " residency=" << (o.pageable?"pageable":"lock_coarse")
              << " synthetic_text_bytes=" << text_bytes << " warmup=" << warmup << '\n'
              << "base=" << std::quoted(o.base.string())
              << " query=" << std::quoted(o.queries.string()) << '\n'
              << "payload_bytes=" << payload << " serialized_metadata_bytes=" << metadata
              << " fixture_build_ms=" << build_ms << '\n';

    // Rotate stage order per repetition; only one admitted numerical
    // mapping set at a time (important when coarse pages are locked).
    for (size_t rep=0;rep<o.repeats;++rep) {
        for (size_t turn=0;turn<modes;++turn) {
            const size_t mode=(turn+rep)%modes;
            auto& stage=series[mode];
            auto measure=[&](auto&& search,auto&& labels) {
                auto one=[&](size_t q,bool timed) {
                    const auto query=std::span<const float>(query_values).subspan(q*d,d);
                    model.selected=query;
                    const auto start=Clock::now();
                    const auto hits=search(query);
                    const double ms=elapsed(start);
                    // Validate every result outside the timed interval.
                    check_labels(labels(hits),expected[q],o.k,o.n);
                    if (timed) stage.samples.push_back(ms);
                };
                for (size_t q=0;q<warmup;++q) one(q,false);
                for (size_t q=0;q<o.q;++q) one(q,true);
            };
            const auto admission_start=Clock::now();
            if (mode<2) {
                const auto pin=std::shared_ptr<const PinnedGeneration>(
                    new PinnedGeneration(store.pin(payload,metadata,residency)));
                const auto view=BertIndex::capture_hare_view(name,pin,0,0,
                    [](size_t,const OffsetEntry&){return true;});
                require(view->size()==o.n,"fixture visibility incomplete");
                if (mode==0) {
                    std::vector<const MemoryIndex*> indexes;
                    for (const auto* segment : pin->segments()) indexes.push_back(&segment->index());
                    std::cout << "admission," << rep+1 << ',' << stage.name << ','
                              << elapsed(admission_start) << '\n';
                    measure([&](std::span<const float> query) {
                        return MemoryIndex::search_segments(indexes,query,options,view->visibility());
                    },[&](const std::vector<SegmentSearchHit>& hits) {
                        std::vector<size_t> labels;
                        for (const auto& hit : hits) {
                            require(std::isfinite(hit.distance),"nonfinite numerical result");
                            labels.push_back(pin->segments()[hit.segment]->labels()[hit.row]);
                        }
                        return labels;
                    });
                } else {
                    BertIndex reader(model,cfg,name,BertIndex::HareReadOnly{view});
                    std::cout << "admission," << rep+1 << ',' << stage.name << ','
                              << elapsed(admission_start) << '\n';
                    measure([&](std::span<const float>) {
                        return reader.knn("benchmark query",o.k);
                    },[&](const std::vector<SearchResult>& hits) {
                        return public_labels(hits,o.n);
                    });
                }
            } else {
                BertIndexManager manager(model,cfg,1,true);
                auto mode_limits=limits;
                mode_limits.cache_source_visibility=(mode==2);
                manager.set_hare_read_limits(mode_limits);
                const auto* reader=manager.get(name);
                require(reader && reader->is_hare_reader() && reader->shard_count()==1,
                        "managed benchmark did not select HARE");
                require(reader->hare_source_capture_count()==1,"unexpected initial captures");
                std::cout << "admission," << rep+1 << ',' << stage.name << ','
                          << elapsed(admission_start) << '\n';
                measure([&](std::span<const float>) {
                    return manager.knn(name,"benchmark query",o.k);
                },[&](const std::vector<SearchResult>& hits) {
                    return public_labels(hits,o.n);
                });
                const size_t count=reader->hare_source_capture_count();
                require(count==(mode==2?1:1+warmup+o.q),"unexpected managed full capture count");
                std::cout << "full_captures," << rep+1 << ',' << stage.name << ',' << count << '\n';
            }
        }
    }
    std::cout << "summary,mode,samples,mean_ms,p50_ms,p95_ms,p99_ms,max_ms,qps\n";
    for (const auto& stage : series) {
        auto sorted=stage.samples;
        require(sorted.size()==measured,"missing timing samples");
        std::sort(sorted.begin(),sorted.end());
        const double total=std::accumulate(sorted.begin(),sorted.end(),0.0);
        const double mean=total/sorted.size();
        std::cout << "summary," << stage.name << ',' << sorted.size() << ',' << mean << ','
                  << quantile(sorted,0.5) << ',' << quantile(sorted,0.95) << ','
                  << quantile(sorted,0.99) << ',' << sorted.back() << ','
                  << (mean>0.0?1000.0/mean:0.0) << '\n';
    }
    if (o.samples) {
        std::cout << "sample,mode,repeat,query,ms\n";
        for (const auto& stage : series)
            for (size_t i=0;i<stage.samples.size();++i)
                std::cout << "sample," << stage.name << ',' << i/o.q+1 << ','
                          << i%o.q << ',' << stage.samples[i] << '\n';
    }
    std::cout << "All paths returned identical ordered labels; public source metadata and text verified.\n";
}
} // namespace

int main(int argc,char** argv) {
    try {
        Logger::instance().set_level(LogLevel::WARN);
        run(parse(argc,argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "hare_managed_bench: " << e.what() << '\n';
        return 1;
    }
}
