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
#include <queue>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <cerrno>
#include <csignal>
#include <system_error>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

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
size_t nonnegative(const char* arg) {
    const std::string s(arg);
    if (s.empty() || s.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument("expected positive integer");
    const auto n=std::stoull(s);
    if (n>std::numeric_limits<size_t>::max())
        throw std::invalid_argument("integer outside size_t range");
    return static_cast<size_t>(n);
}
size_t positive(const char* arg) {
    const auto value=nonnegative(arg);
    if (!value) throw std::invalid_argument("expected positive integer");
    return value;
}
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

struct Options {
    size_t n=0,q=0,k=0,c=0,repeats=0,segment_rows=0;
    fs::path base,queries;
    bool pageable=false,samples=false,smoke=false;
    // A nonzero batch count selects the concurrent process workload.
    size_t batches=0,batch_rows=100,recycle_rows=50,pause_ms=25,deadline_seconds=300;
    bool consolidate=false,append_only=false;
    // Fixed live corpus plus synthetic, logically deleted old versions.
    bool tombstone_mode=false,clustered=false;
    size_t dead_rows=0,hot_queries=0;
};
Options parse(int argc,char** argv) {
    Options o;
    if (argc==2 && (std::string(argv[1])=="--smoke" ||
                   std::string(argv[1])=="--concurrent-smoke" ||
                   std::string(argv[1])=="--append-only-smoke" ||
                   std::string(argv[1])=="--tombstone-smoke" ||
                   std::string(argv[1])=="--tombstone-clustered-smoke")) {
        o.n=127; o.q=7; o.k=5; o.c=20; o.repeats=1; o.segment_rows=39;
        o.pageable=true; o.smoke=true;
        const std::string mode(argv[1]);
        if (mode=="--tombstone-smoke" || mode=="--tombstone-clustered-smoke") {
            o.tombstone_mode=true; o.clustered=mode=="--tombstone-clustered-smoke";
            o.dead_rows=64; o.hot_queries=1;
        } else if (mode!="--smoke") {
            o.append_only=std::string(argv[1])=="--append-only-smoke";
            o.batches=3; o.batch_rows=8; o.recycle_rows=o.append_only?0:4;
            o.pause_ms=10; o.consolidate=true; o.deadline_seconds=30;
        }
        return o;
    }
    if (argc<8)
        throw std::invalid_argument(
            "usage: hare_managed_bench N Q k C repeats base.fvecs query.fvecs "
            "[--segment-rows N] [--pageable] [--samples] "
            "[--concurrent-batches B --batch-rows R --recycle-rows R "
            "--pause-ms P --consolidate --deadline-seconds S --append-only] "
            "[--tombstones N --tombstone-pattern scattered|clustered --hot-queries Q] "
            "| --smoke | --concurrent-smoke | --append-only-smoke | --tombstone-smoke | --tombstone-clustered-smoke");
    o.n=positive(argv[1]); o.q=positive(argv[2]); o.k=positive(argv[3]);
    o.c=positive(argv[4]); o.repeats=positive(argv[5]);
    o.base=argv[6]; o.queries=argv[7]; o.segment_rows=o.n;
    for (int i=8;i<argc;++i) {
        const std::string flag(argv[i]);
        if (flag=="--segment-rows" && i+1<argc)
            o.segment_rows=positive(argv[++i]);
        else if (flag=="--pageable") o.pageable=true;
        else if (flag=="--samples") o.samples=true;
        else if (flag=="--concurrent-batches" && i+1<argc) o.batches=positive(argv[++i]);
        else if (flag=="--batch-rows" && i+1<argc) o.batch_rows=positive(argv[++i]);
        else if (flag=="--recycle-rows" && i+1<argc) o.recycle_rows=nonnegative(argv[++i]);
        else if (flag=="--pause-ms" && i+1<argc) o.pause_ms=nonnegative(argv[++i]);
        else if (flag=="--deadline-seconds" && i+1<argc) o.deadline_seconds=positive(argv[++i]);
        else if (flag=="--consolidate") o.consolidate=true;
        else if (flag=="--append-only") o.append_only=true;
        else if (flag=="--tombstones" && i+1<argc) {
            o.tombstone_mode=true; o.dead_rows=nonnegative(argv[++i]);
        } else if (flag=="--tombstone-pattern" && i+1<argc) {
            const std::string pattern(argv[++i]);
            if (pattern!="scattered" && pattern!="clustered")
                throw std::invalid_argument("tombstone pattern must be scattered or clustered");
            o.clustered=pattern=="clustered";
            o.tombstone_mode=true;
        } else if (flag=="--hot-queries" && i+1<argc) {
            o.hot_queries=positive(argv[++i]);
            o.tombstone_mode=true;
        }
        else throw std::invalid_argument("unknown or incomplete benchmark option: "+flag);
    }
    if (!(o.k<=o.c && o.c<=o.n))
        throw std::invalid_argument("require k <= C <= N");
    if (1+(o.n-1)/o.segment_rows>max_segments)
        throw std::length_error("too many fixture segments");
    const auto limit=(static_cast<uint64_t>(std::numeric_limits<int64_t>::max())-16)/
        std::max(sizeof(OffsetEntry),text_bytes);
    if (o.n>limit)
        throw std::length_error("fixture exceeds existing source coordinate range");
    if (o.tombstone_mode) {
        if (o.batches || o.consolidate || o.append_only)
            throw std::invalid_argument("tombstone experiment is static, with implicit append-only policy");
        if (o.dead_rows>limit-o.n || o.dead_rows>std::numeric_limits<size_t>::max()-o.n ||
            1+(o.n+o.dead_rows-1)/o.segment_rows>max_segments)
            throw std::length_error("tombstone fixture exceeds row/segment bounds");
        if (!o.hot_queries) o.hot_queries=std::max(size_t(1),o.q/4);
        if (o.hot_queries>o.q)
            throw std::invalid_argument("hot queries exceed query count");
    }
    if (o.append_only && (!o.batches || o.recycle_rows))
        throw std::invalid_argument("--append-only requires concurrent batches and --recycle-rows 0");
    if (o.batches) {
        if (o.recycle_rows>std::min(o.n-o.k,o.batch_rows))
            throw std::invalid_argument("recycle rows exceed batch or leave fewer than k initial slots");
        const auto updates=product(o.batches,o.batch_rows);
        if (updates>limit-o.n || updates>std::numeric_limits<size_t>::max()-o.n ||
            o.batches>max_segments-(1+(o.n-1)/o.segment_rows))
            throw std::length_error("concurrent fixture exceeds row/segment bounds");
        if (o.pause_ms>60000 || o.deadline_seconds>86400)
            throw std::invalid_argument("pause/deadline outside benchmark bounds");
    } else if (o.consolidate) {
        throw std::invalid_argument("--consolidate requires concurrent batches");
    }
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
    std::vector<std::vector<float>> encode_batch(const std::vector<std::string>& texts,
                                                bool=false) override {
        require(selected.size()==embedding_dim(),"missing benchmark update embedding");
        return std::vector<std::vector<float>>(texts.size(),
                    std::vector<float>(selected.begin(),selected.end()));
    }
};

template<class ReadRow>
size_t build_fixture(const Options& o,const std::string& name,ReadRow&& read_row,
    const HnswConfig& cfg,IndexSpec spec,size_t stride) {
    const auto root=fs::path(name+".hare");
    fs::create_directory(root);
    ManifestStore store(root);
    store.initialize(spec);
    if (o.append_only)
        hnswlib::hare::detail::SourceStateLock::initialize_append_only(root);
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
            read_row(label,row);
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

// Concurrent workload: same fixture, numerical policy and manager API
// as the static benchmark, with an independent process performing actual
// deferred writer operations. No production changes or broad exception
// swallowing. Timing uses the native monotonic clock inherited at fork.
constexpr size_t request_attempts=9;
constexpr auto retry_pause=std::chrono::milliseconds(1);

struct UpdatePlan {
    const Options& o;
    size_t physical_rows() const { return o.n+o.batches*o.batch_rows; }
    size_t live_rows() const { return o.n+o.batches*(o.batch_rows-o.recycle_rows); }
    size_t recycle_label(size_t batch,size_t i) const {
        return (batch*o.recycle_rows+i)%o.n;
    }
    size_t label_for(size_t sid) const {
        if (sid<=o.n) return sid-1;
        const size_t ordinal=sid-o.n-1;
        const size_t batch=ordinal/o.batch_rows,i=ordinal%o.batch_rows;
        if (i<o.recycle_rows) return recycle_label(batch,i);
        return o.n+batch*(o.batch_rows-o.recycle_rows)+i-o.recycle_rows;
    }
    size_t sid_for(size_t batch,size_t i) const {
        return o.n+batch*o.batch_rows+i+1;
    }
    std::string text_for(size_t sid) const {
        if (sid<=o.n) return row_text(sid-1);
        // Exactly one non-whitespace token, same bytes as initial chunks.
        // Never use a hexadecimal/base64/array embedding input here.
        auto text="update-"+std::to_string(sid)+"-source-";
        text.resize(text_bytes,'x');
        return text;
    }
    OffsetEntry offset_for(size_t sid) const {
        const auto start=static_cast<int64_t>(product(sid-1,text_bytes));
        return {static_cast<int64_t>(sid),start,start+static_cast<int64_t>(text_bytes),
                0,1,static_cast<uint32_t>(text_bytes)};
    }
    std::vector<size_t> latest_sids() const {
        std::vector<size_t> latest(live_rows());
        for (size_t i=0;i<o.n;++i) latest[i]=i+1;
        for (size_t sid=o.n+1;sid<=physical_rows();++sid)
            latest[label_for(sid)]=sid;
        return latest;
    }
};

enum class Phase { Open, Mutate, Publish, Consolidate, Count };
constexpr size_t phase_count=static_cast<size_t>(Phase::Count);
constexpr std::array<const char*,phase_count> phase_names{
    "writer_open","mutate","publish","consolidate"
};
struct Event {
    Phase phase;
    size_t batch;
    double start,end;
};

void run_writer(const Options& o,const UpdatePlan& plan,const std::string& name,
    FvecEmbedder& model,HnswConfig& cfg,IndexSpec spec,size_t stride,
    std::span<const float> queries,Clock::time_point epoch,const fs::path& report) {
    std::ofstream out(report,std::ios::trunc);
    require(bool(out),"cannot open writer report");
    out << std::setprecision(17);
    const auto event=[&](Phase phase,size_t batch,auto&& operation) {
        const double start=elapsed(epoch);
        operation();
        const double end=elapsed(epoch);
        out << static_cast<size_t>(phase) << ' ' << batch << ' '
            << start << ' ' << end << '\n';
        out.flush();
        require(bool(out),"cannot write writer event");
    };
    ManifestStore store(name+".hare");
    const auto initial=store.read();
    const auto payload=product(plan.physical_rows(),stride);
    const auto metadata=product(plan.physical_rows(),bound_metadata_bytes);
    {
        BertIndexManager manager(model,cfg,1,false);
        manager.set_hare_write_limits({product(o.batch_rows,stride+8),
                                      product(o.batch_rows,bound_metadata_bytes)});
        ShardedIndex* writer=nullptr;
        event(Phase::Open,0,[&]{
            writer=&manager.getOrCreate(name);
            require(writer->is_hare_writer() && writer->shard_count()==1 &&
                    !writer->get_shard(0).graph_resident(),"writer did not select HARE");
        });
        for (size_t batch=0;batch<o.batches;++batch) {
            // Fixed delay outside the timed writer operations; it gives
            // the reader inter-publication as well as busy observations.
            if (o.pause_ms) std::this_thread::sleep_for(std::chrono::milliseconds(o.pause_ms));
            event(Phase::Mutate,batch+1,[&]{
                for (size_t i=0;i<o.recycle_rows;++i)
                    manager.remove(name,plan.recycle_label(batch,i));
                for (size_t i=0;i<o.batch_rows;++i) {
                    const size_t sid=plan.sid_for(batch,i);
                    model.selected=queries.subspan(((sid-o.n-1)%o.q)*spec.dimension,spec.dimension);
                    manager.append(name,plan.text_for(sid),static_cast<int64_t>(sid),
                                   static_cast<uint32_t>(text_bytes));
                }
                require(writer->get_shard(0).pending_vectors()==o.batch_rows &&
                        writer->get_shard(0).label_count()==o.n+(batch+1)*(o.batch_rows-o.recycle_rows),
                        "unexpected batch capacity/recycling");
            });
            event(Phase::Publish,batch+1,[&]{
                manager.flush(name);
                require(writer->get_shard(0).pending_vectors()==0 &&
                        writer->get_shard(0).size()==o.n+(batch+1)*(o.batch_rows-o.recycle_rows),
                        "unexpected published live count");
            });
        }
        // Keep the write and consolidation phases distinct. Retrieval
        // continues during both. Consolidate only after the last flush;
        // the writer retains ownership and has no pending rows.
        if (o.consolidate) {
            event(Phase::Consolidate,0,[&]{
                const auto pin=store.pin(payload,metadata,ResidencyPolicy::Pageable);
                const auto& base=pin.manifest();
                const auto merged=BoundSegment::merge_segments(pin.segments(),payload);
                require(merged.size()==plan.physical_rows(),"merge dropped physical rows");
                const std::string merged_name="seg-bench-consolidated";
                merged.publish_bundle(fs::path(name+".hare")/merged_name);
                require(bool(store.replace_prefix(base,base.entries.size(),merged_name,
                                                   payload,metadata)),"consolidation prefix changed");
            });
        }
    }
    const auto active=store.read();
    require(active.generation==initial.generation+o.batches+(o.consolidate?1:0) &&
            active.entries.size()==(o.consolidate?1:initial.entries.size()+o.batches),
            "writer manifest generation/segment count mismatch");
    out.close();
    require(bool(out),"cannot close writer report");
}

// Start the writer before opening the reader (no inherited reader maps
// or FILE streams). The pipe releases it only after warmed baseline
// queries have completed. Always reap it on normal/error paths.
class WriterProcess {
    pid_t pid_=-1;
    int start_fd_=-1;
public:
    template<class Work>
    explicit WriterProcess(Work&& work) {
        int gate[2];
        if (::pipe(gate)!=0)
            throw std::system_error(errno,std::generic_category(),"writer gate");
        std::cout.flush();
        std::cerr.flush();
        pid_=::fork();
        if (pid_<0) {
            const int error=errno;
            ::close(gate[0]); ::close(gate[1]);
            throw std::system_error(error,std::generic_category(),"writer fork");
        }
        if (pid_==0) {
            ::close(gate[1]);
            char start=0;
            ssize_t n;
            do { n=::read(gate[0],&start,1); } while (n<0 && errno==EINTR);
            ::close(gate[0]);
            if (n!=1 || start!='s') ::_exit(2);
            try {
                work();
                ::_exit(0);
            } catch (const std::exception& e) {
                std::cerr << "HARE benchmark writer: " << e.what() << '\n';
            } catch (...) {
                std::cerr << "HARE benchmark writer: unexpected exception\n";
            }
            ::_exit(1);
        }
        ::close(gate[0]);
        start_fd_=gate[1];
    }
    WriterProcess(const WriterProcess&)=delete;
    WriterProcess& operator=(const WriterProcess&)=delete;
    ~WriterProcess() {
        if (start_fd_>=0) ::close(start_fd_);
        if (pid_>0) {
            ::kill(pid_,SIGKILL);
            int status;
            while (::waitpid(pid_,&status,0)<0 && errno==EINTR) {}
        }
    }
    void start() {
        const char signal='s';
        ssize_t n;
        do { n=::write(start_fd_,&signal,1); } while (n<0 && errno==EINTR);
        const int error=errno;
        ::close(start_fd_);
        start_fd_=-1;
        if (n!=1) throw std::system_error(error,std::generic_category(),"writer start");
    }
    bool running() {
        if (pid_<=0) return false;
        int status=0;
        pid_t result;
        do { result=::waitpid(pid_,&status,WNOHANG); } while (result<0 && errno==EINTR);
        if (!result) return true;
        if (result<0) throw std::system_error(errno,std::generic_category(),"writer waitpid");
        pid_=-1;
        require(WIFEXITED(status) && WEXITSTATUS(status)==0,"concurrent writer failed");
        return false;
    }
};

enum class Outcome { Success, Busy, Manifest, PendingCleanup };
const char* outcome_name(Outcome o) {
    switch (o) {
        case Outcome::Success: return "ok";
        case Outcome::Busy: return "busy";
        case Outcome::Manifest: return "manifest";
        case Outcome::PendingCleanup: return "pending_cleanup";
    }
    return "invalid";
}
Outcome classify_capture_error(const std::exception& error,const fs::path& root) {
    // Limit retry classification to the existing, specific capture
    // races. Unexpected errors (including corruption, lock/open errors
    // outside these cases, budgets and source mismatches) fail the run.
    const std::string message=error.what();
    if (const auto* io=dynamic_cast<const std::system_error*>(&error)) {
        const auto code=io->code();
        if ((code==std::errc::resource_unavailable_try_again ||
             code==std::errc::operation_would_block) &&
            message.rfind("HARE source state busy or lock failed",0)==0)
            return Outcome::Busy;
        if (code==std::errc::no_such_file_or_directory) {
            if (message.rfind("HARE pending queue inspection open",0)==0)
                return Outcome::PendingCleanup;
            // A directory entry can disappear between enumeration and
            // symlink_status when flush unlinks its committed queue.
            if (const auto* fs_error=dynamic_cast<const fs::filesystem_error*>(&error)) {
                const auto& path=fs_error->path1();
                if (path.parent_path()==root &&
                    path.filename().string().rfind(hnswlib::hare::detail::pending_prefix,0)==0)
                    return Outcome::PendingCleanup;
            }
        }
    }
    if (message=="invalid HARE durable pending file type") {
        // Some standard libraries report not_found as a file type,
        // rather than throwing ENOENT. Only this benchmark's sole
        // cooperating writer can create/unlink pending files. Refuse
        // retry classification if any actual invalid pending file remains.
        for (const auto& entry : fs::directory_iterator(root)) {
            if (entry.path().filename().string().rfind(
                    hnswlib::hare::detail::pending_prefix,0)!=0) continue;
            std::error_code ec;
            const auto status=entry.symlink_status(ec);
            if (ec==std::errc::no_such_file_or_directory ||
                (!ec && status.type()==fs::file_type::not_found)) continue;
            if (ec || !fs::is_regular_file(status)) throw;
        }
        return Outcome::PendingCleanup;
    }
    if (message=="HARE capture requires the current manifest pin" ||
        message=="HARE manifest changed during source capture; refresh and retry")
        return Outcome::Manifest;
    throw; // called only within the search exception handler
}

struct Attempt {
    double start,end;
    size_t query,captures;
    Outcome outcome;
};

std::vector<size_t> concurrent_labels(const std::vector<SearchResult>& hits,
    const UpdatePlan& plan,size_t k,const std::vector<size_t>* latest=nullptr) {
    require(hits.size()==k,"concurrent result count mismatch");
    std::vector<size_t> labels;
    labels.reserve(hits.size());
    for (const auto& hit : hits) {
        require(hit.sentence_id>0 &&
                static_cast<uint64_t>(hit.sentence_id)<=plan.physical_rows(),
                "unexpected source incarnation");
        const size_t sid=static_cast<size_t>(hit.sentence_id);
        const auto e=plan.offset_for(sid);
        require(hit.label==plan.label_for(sid) && hit.shard==0 &&
                hit.file_start==e.file_start && hit.file_end==e.file_end &&
                hit.token_start==static_cast<int>(e.start_tok) &&
                hit.token_end==static_cast<int>(e.end_tok) &&
                hit.span==static_cast<int32_t>(e.span) && std::isfinite(hit.score) &&
                hit.text==plan.text_for(sid),"concurrent source association mismatch");
        if (latest)
            require(hit.label<latest->size() && (*latest)[hit.label]==sid,
                    "quiescent reader returned an obsolete slot");
        labels.push_back(hit.label);
    }
    auto sorted=labels;
    std::sort(sorted.begin(),sorted.end());
    require(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),
            "concurrent search returned duplicate slots");
    return labels;
}

void print_latencies(const std::vector<double>& values) {
    if (values.empty()) {
        std::cout << ",NA,NA,NA,NA,NA";
        return;
    }
    auto sorted=values;
    std::sort(sorted.begin(),sorted.end());
    std::cout << ',' << std::accumulate(sorted.begin(),sorted.end(),0.0)/sorted.size()
              << ',' << quantile(sorted,0.5) << ',' << quantile(sorted,0.95)
              << ',' << quantile(sorted,0.99) << ',' << sorted.back();
}

struct AttemptStats {
    size_t attempts=0,busy=0,manifest=0,pending=0,captures=0;
    std::vector<double> success_ms;
    void add(const Attempt& a) {
        ++attempts;
        captures+=a.captures;
        switch (a.outcome) {
            case Outcome::Success: success_ms.push_back(a.end-a.start); break;
            case Outcome::Busy: ++busy; break;
            case Outcome::Manifest: ++manifest; break;
            case Outcome::PendingCleanup: ++pending; break;
        }
    }
    void print(const char* period) const {
        std::cout << "concurrent_summary," << period << ',' << attempts << ','
                  << success_ms.size() << ',' << busy << ',' << manifest << ','
                  << pending << ',' << captures;
        print_latencies(success_ms);
        std::cout << '\n';
    }
};

std::vector<Event> read_events(const fs::path& path,const Options& o) {
    std::ifstream in(path);
    require(bool(in),"cannot read writer events");
    std::vector<Event> events;
    size_t phase,batch;
    double start,end;
    while (in >> phase >> batch >> start >> end) {
        require(phase<phase_count && std::isfinite(start) && std::isfinite(end) &&
                start>=0 && end>=start && (events.empty() || start>=events.back().end),
                "invalid writer event");
        events.push_back({static_cast<Phase>(phase),batch,start,end});
    }
    require(in.eof() && events.size()==1+2*o.batches+(o.consolidate?1:0),
            "incomplete writer report");
    require(events.front().phase==Phase::Open,"writer open event missing");
    for (size_t b=0;b<o.batches;++b)
        require(events[1+2*b].phase==Phase::Mutate && events[1+2*b].batch==b+1 &&
                events[2+2*b].phase==Phase::Publish && events[2+2*b].batch==b+1,
                "writer batch events out of order");
    if (o.consolidate) require(events.back().phase==Phase::Consolidate,"merge event missing");
    return events;
}

void run_concurrent(const Options& o,const std::string& name,FvecEmbedder& model,
    HnswConfig& cfg,IndexSpec spec,size_t stride,std::span<const float> queries,
    const fs::path& scratch_path) {
    const UpdatePlan plan{o};
    const auto latest=plan.latest_sids();
    const size_t payload=product(plan.physical_rows(),stride);
    const size_t metadata=product(plan.physical_rows(),bound_metadata_bytes);
    HareReadLimits limits;
    limits.max_payload_bytes=payload;
    limits.max_metadata_bytes=metadata;
    limits.max_pending_code_bytes=product(o.batch_rows,stride+8);
    limits.max_pending_metadata_bytes=product(o.batch_rows,bound_metadata_bytes);
    limits.pageable=o.pageable;
    ManifestStore store(name+".hare");
    const auto report=scratch_path/"writer-events.txt";
    const auto epoch=Clock::now();
    // Only this benchmark executable changes its own SIGPIPE handling.
    // If the gated child fails, report EPIPE rather than kill the parent.
    if (std::signal(SIGPIPE,SIG_IGN)==SIG_ERR)
        throw std::runtime_error("cannot set benchmark SIGPIPE handling");
    WriterProcess writer([&]{
        run_writer(o,plan,name,model,cfg,spec,stride,queries,epoch,report);
    });
    BertIndexManager manager(model,cfg,1,true);
    manager.set_hare_read_limits(limits);
    auto* reader=manager.get(name);
    require(reader && reader->is_hare_reader(),"concurrent reader did not select HARE");
    require(reader->is_hare_append_only()==o.append_only,"wrong benchmark source policy");
    const auto one=[&](size_t q,bool allow_retry,const std::vector<size_t>* expected,
                       std::vector<size_t>* returned) {
        model.selected=queries.subspan(q*spec.dimension,spec.dimension);
        const auto before=reader->hare_source_capture_count();
        const double start=elapsed(epoch);
        std::vector<SearchResult> hits;
        Outcome outcome=Outcome::Success;
        double end;
        try {
            hits=manager.knn(name,"benchmark query",o.k);
            end=elapsed(epoch);
        } catch (const std::exception& e) {
            end=elapsed(epoch);
            if (!allow_retry) throw;
            outcome=classify_capture_error(e,fs::path(name+".hare"));
        }
        const auto captures=reader->hare_source_capture_count()-before;
        if (outcome==Outcome::Success) {
            auto labels=concurrent_labels(hits,plan,o.k,expected);
            if (returned) *returned=std::move(labels);
        }
        return Attempt{start,end,q,captures,outcome};
    };
    const size_t warmup=std::min(size_t(20),o.q);
    const size_t measured=product(o.q,o.repeats);
    std::vector<size_t> initial(o.n);
    std::iota(initial.begin(),initial.end(),size_t(1));
    AttemptStats baseline,active,post;
    for (size_t q=0;q<warmup;++q) (void)one(q,false,&initial,nullptr);
    for (size_t i=0;i<measured;++i) baseline.add(one(i%o.q,false,&initial,nullptr));
    require(reader->hare_source_capture_count()==1,"baseline recaptured unchanged source");
    std::cout << "concurrent,batches=" << o.batches << " batch_rows=" << o.batch_rows
              << " recycled_per_batch=" << o.recycle_rows << " pause_ms=" << o.pause_ms
              << " consolidate=" << (o.consolidate?"yes":"no")
              << " source_policy=" << (o.append_only?"append_only":"mutable_slots")
              << " retry_attempts=" << request_attempts << " retry_pause_ms=1"
              << " final_live_rows=" << plan.live_rows()
              << " final_physical_rows=" << plan.physical_rows() << '\n';
    std::cout.flush();

    // An in-flight query owns a consistent view, not a guarantee of
    // seeing the newest OBN state at result-return time. Validate each
    // returned incarnation here, then require latest-slot equality
    // against a fresh full capture after the writer exits.
    std::vector<Attempt> attempts;
    std::vector<double> request_ms;
    size_t failed_requests=0,q=0;
    const auto active_start=Clock::now();
    writer.start();
    while (writer.running()) {
        if (elapsed(active_start)>1000.0*o.deadline_seconds)
            throw std::runtime_error("concurrent workload deadline exceeded");
        const double start=elapsed(epoch);
        bool success=false;
        for (size_t retry=0;retry<request_attempts;++retry) {
            auto a=one(q,true,nullptr,nullptr);
            active.add(a);
            attempts.push_back(a);
            if (a.outcome==Outcome::Success) {
                request_ms.push_back(a.end-start);
                success=true;
                break;
            }
            if (retry+1<request_attempts)
                std::this_thread::sleep_for(retry_pause);
        }
        if (!success) ++failed_requests;
        q=(q+1)%o.q;
    }
    const double active_ms=elapsed(active_start);
    require(!attempts.empty() && !request_ms.empty(),"no successful concurrent queries");
    const auto events=read_events(report,o);

    // Check latest source state independently, including every eligible
    // row and all physical rows, after the child has released ownership.
    // Use pageable admission here to avoid doubling locked coarse pages.
    std::vector<std::vector<size_t>> final_labels(o.q);
    {
        const auto pin=std::shared_ptr<const PinnedGeneration>(
            new PinnedGeneration(store.pin(payload,metadata,ResidencyPolicy::Pageable)));
        const auto view=BertIndex::capture_hare_view(name,pin,limits.max_pending_code_bytes,
            limits.max_pending_metadata_bytes,[](size_t,const OffsetEntry&){return true;});
        require(view->size()==plan.live_rows(),"final full capture live count mismatch");
        std::vector<bool> seen(latest.size(),false);
        size_t rows=0;
        for (size_t si=0;si<pin->segments().size();++si) {
            const auto* segment=pin->segments()[si];
            rows+=segment->size();
            const auto mask=view->visibility()[si];
            for (size_t r=0;r<segment->size();++r) {
                if (!(mask[r/64]&(uint64_t(1)<<(r%64)))) continue;
                const auto label=segment->labels()[r];
                require(label<latest.size() && !seen[label],"final latest slot duplicate/range");
                const auto expected=plan.offset_for(latest[label]);
                const auto e=segment->offsets()[r];
                require(e.sid==expected.sid && e.file_start==expected.file_start &&
                        e.file_end==expected.file_end && e.start_tok==expected.start_tok &&
                        e.end_tok==expected.end_tok && e.span==expected.span,
                        "final latest offset mismatch");
                seen[label]=true;
            }
        }
        require(rows==plan.physical_rows() &&
                std::all_of(seen.begin(),seen.end(),[](bool v){return v;}),
                "final physical rows/latest slots mismatch");
        const SearchOptions options{o.k,o.c,ScorePolicy::Precise};
        for (size_t q=0;q<o.q;++q)
            for (const auto& hit : view->search(queries.subspan(q*spec.dimension,spec.dimension),options))
                final_labels[q].push_back(hit.label);
    }
    // Warm up the final generation before timing again. Full final
    // capture above is an oracle, not included in query timing.
    for (size_t q=0;q<warmup;++q) (void)one(q,false,&latest,nullptr);
    for (size_t i=0;i<measured;++i) {
        std::vector<size_t> returned;
        post.add(one(i%o.q,false,&latest,&returned));
        require(returned==final_labels[i%o.q],"final managed/full-capture results differ");
    }
    require(reader->get_shard(0).size()==latest.size() &&
            reader->get_shard(0).label_count()==latest.size(),
            "final managed population mismatch");
    if (o.append_only) {
        require(!active.busy && !active.pending && !active.manifest && !failed_requests,
                "append-only reader encountered source capture retry");
        require(reader->hare_source_capture_count()<=1+o.batches+size_t(o.consolidate),
                "append-only reader rebuilt an unchanged committed view");
    }

    std::cout << "concurrent_summary,period,attempts,successes,busy,manifest,pending_cleanup,"
                 "full_captures,mean_ms,p50_ms,p95_ms,p99_ms,max_ms\n";
    baseline.print("baseline");
    active.print("during_writer");
    post.print("post_writer");
    std::array<AttemptStats,phase_count> phases;
    AttemptStats idle;
    // Event overlaps are not exclusive. A long query may span several
    // phases; count it once in each overlapping phase, never twice in one.
    for (const auto& a : attempts) {
        std::array<bool,phase_count> overlap{};
        for (const auto& e : events)
            if (a.start<e.end && e.start<a.end)
                overlap[static_cast<size_t>(e.phase)]=true;
        bool any=false;
        for (size_t p=0;p<phase_count;++p) {
            if (overlap[p]) { phases[p].add(a); any=true; }
        }
        if (!any) idle.add(a);
    }
    for (size_t p=0;p<phase_count;++p) phases[p].print(phase_names[p]);
    idle.print("between_phases");
    std::cout << "requests,successes,exhausted,active_wall_ms,success_qps,"
                 "mean_ms,p50_ms,p95_ms,p99_ms,max_ms\n"
              << "requests," << request_ms.size() << ',' << failed_requests << ',' << active_ms
              << ',' << (active_ms>0.0?1000.0*request_ms.size()/active_ms:0.0);
    print_latencies(request_ms);
    std::cout << '\n';
    std::cout << "writer_event,phase,batch,start_ms,end_ms,duration_ms\n";
    for (const auto& e : events)
        std::cout << "writer_event," << phase_names[static_cast<size_t>(e.phase)] << ','
                  << e.batch << ',' << e.start << ',' << e.end << ',' << e.end-e.start << '\n';
    if (o.samples) {
        std::cout << "attempt,query,start_ms,end_ms,outcome,full_captures\n";
        for (const auto& a : attempts)
            std::cout << "attempt," << a.query << ',' << a.start << ',' << a.end << ','
                      << outcome_name(a.outcome) << ',' << a.captures << '\n';
    }
    std::cout << "Concurrent source associations verified; final latest slots and query results "
                 "match independent full capture.\n";
}

// Logical-tombstone workload. The live corpus and its exact nearest
// neighbors never change. Old versions occupy a dense label/GP prefix;
// their simulated MDT deletion status is separate from OBN and the pin.
// Scattered versions choose anchors uniformly in the live corpus;
// clustered versions choose from the exact live top-k of the first H
// query rows. The latter is a deliberate query-conditioned stress test,
// not an unbiased model of document updates or future query frequency.
constexpr uint32_t version_seed=20261229u;
constexpr double version_drift=0.02;
constexpr size_t feedback_retries=8;

struct TombstoneSample {
    double ms=0.0,recall=0.0;
    size_t first_hits=0,first_dead=0,batches=0,dead_hits=0,returned=0,checks=0;
    double known_live_overlap=0.0;
    bool known_live_ordered=false,known_live_scores=false;
    std::vector<size_t> labels;
    std::vector<float> scores;
};

void run_tombstones(const Options& o,const std::string& name,Fvecs& base,
    FvecEmbedder& model,HnswConfig& cfg,IndexSpec spec,size_t stride,
    std::span<const float> queries) {
    const size_t d=spec.dimension,physical=o.n+o.dead_rows;
    const auto payload=product(physical,stride);
    const auto metadata=product(physical,bound_metadata_bytes);
    const auto measured=product(o.q,o.repeats);
    const auto warmup=std::min(size_t(20),o.q);
    const auto residency=o.pageable?ResidencyPolicy::Pageable:ResidencyPolicy::LockCoarse;
    std::vector<std::vector<size_t>> oracle(o.q);
    const auto oracle_start=Clock::now();
    double oracle_ms=0.0,fixture_ms=0.0;
    size_t segments=0,distinct_anchors=0;
    {
        // Raw normalized base vectors are temporary fixture/oracle memory
        // only. Release them before timing; the reader has no FP32 sidecar.
        std::vector<float> live(product(o.n,d));
        for (size_t i=0;i<o.n;++i)
            base.read(std::span<float>(live).subspan(i*d,d));
        const auto live_row=[&](size_t i) {
            return std::span<const float>(live).subspan(i*d,d);
        };
        // Exact squared L2 in FP64 on the normalized FP32 inputs. Ties
        // broken by original live-row ordinal; no HARE scoring involved.
        for (size_t q=0;q<o.q;++q) {
            const auto query=queries.subspan(q*d,d);
            using Neighbor=std::pair<double,size_t>;
            std::priority_queue<Neighbor> nearest;
            for (size_t i=0;i<o.n;++i) {
                const auto row=live_row(i);
                double distance=0.0;
                for (size_t j=0;j<d;++j) {
                    const double delta=double(query[j])-double(row[j]);
                    distance+=delta*delta;
                }
                const Neighbor hit{distance,i};
                if (nearest.size()<o.k) nearest.push(hit);
                else if (hit<nearest.top()) {
                    nearest.pop();
                    nearest.push(hit);
                }
            }
            auto& labels=oracle[q];
            labels.resize(o.k);
            for (size_t i=o.k;i>0;--i) {
                labels[i-1]=nearest.top().second+o.dead_rows;
                nearest.pop();
            }
        }
        oracle_ms=elapsed(oracle_start);
        std::vector<size_t> hot;
        if (o.clustered) {
            hot.reserve(product(o.hot_queries,o.k));
            for (size_t q=0;q<o.hot_queries;++q)
                for (size_t label : oracle[q]) hot.push_back(label-o.dead_rows);
        }
        std::mt19937 rng(version_seed);
        const auto draw=[&](size_t count) {
            const uint64_t bits=(uint64_t(rng())<<32)|uint64_t(rng());
            return static_cast<size_t>(bits%count);
        };
        std::vector<size_t> anchors(o.dead_rows);
        std::vector<bool> used(o.n,false);
        for (auto& i : anchors) {
            i=o.clustered?hot[draw(hot.size())]:draw(o.n);
            if (!used[i]) { used[i]=true; ++distinct_anchors; }
        }
        std::vector<double> noise(d);
        Options fixture=o;
        fixture.n=physical;
        fixture.append_only=true;
        const auto build_start=Clock::now();
        segments=build_fixture(fixture,name,[&](size_t label,std::span<float> row) {
            if (label>=o.dead_rows) {
                const auto original=live_row(label-o.dead_rows);
                std::copy(original.begin(),original.end(),row.begin());
                return;
            }
            const auto original=live_row(anchors[label]);
            // Near duplicates, not identical copies with artificial
            // distance ties. Add a fixed-length random perturbation and
            // renormalize; live vectors themselves are unchanged.
            double noise2=0.0;
            for (double& v : noise) {
                v=double(int(rng()%2049)-1024);
                noise2+=v*v;
            }
            if (noise2==0.0) { noise.front()=1.0; noise2=1.0; }
            const double scale=version_drift/std::sqrt(noise2);
            double norm2=0.0;
            for (size_t j=0;j<d;++j) {
                row[j]=static_cast<float>(double(original[j])+scale*noise[j]);
                norm2+=double(row[j])*row[j];
            }
            const double inv=1.0/std::sqrt(norm2);
            for (float& v : row) v=static_cast<float>(double(v)*inv);
        },cfg,spec,stride);
        fixture_ms=elapsed(build_start);
    }

    ManifestStore store(name+".hare");
    HareReadLimits limits;
    limits.max_payload_bytes=payload;
    limits.max_metadata_bytes=metadata;
    limits.max_pending_code_bytes=0;
    limits.max_pending_metadata_bytes=0;
    limits.pageable=o.pageable;
    std::cout << std::fixed << std::setprecision(6)
              << "HARE logical tombstone benchmark; normalized fvecs, R6, QU8/T16 precise\n"
              << "live_rows=" << o.n << " dead_rows=" << o.dead_rows
              << " physical_rows=" << physical
              << " dead_fraction=" << double(o.dead_rows)/physical
              << " physical_amplification=" << double(physical)/o.n
              << " pattern=" << (o.clustered?"clustered":"scattered")
              << " distinct_version_anchors=" << distinct_anchors
              << " target_queries=" << o.hot_queries
              << " version_seed=" << version_seed << " pre_normalization_drift=" << version_drift << '\n'
              << "Q=" << o.q << " D=" << d << " k=" << o.k << " C=" << o.c
              << " repeats=" << o.repeats << " seed=" << transform_seed
              << " segments=" << segments << " segment_rows=" << o.segment_rows
              << " residency=" << (o.pageable?"pageable":"lock_coarse")
              << " deletion_threshold=" << cfg.deletion_threshold_pc
              << " max_retries=" << feedback_retries << " warmup=" << warmup << '\n'
              << "base=" << std::quoted(o.base.string())
              << " query=" << std::quoted(o.queries.string()) << '\n'
              << "payload_bytes=" << payload << " serialized_metadata_bytes=" << metadata
              << " exact_oracle_ms=" << oracle_ms << " fixture_build_ms=" << fixture_ms << '\n';

    constexpr std::array<const char*,5> names{
        "known_live","filter_only","lazy_retry","retained_shortlist","competitive_heap"};
    std::array<std::vector<TombstoneSample>,names.size()> samples;
    for (auto& s : samples) s.reserve(measured);
    // Rotate stage order. Only one admitted pin at a time, as in the
    // existing managed benchmark. No mutation, OBN reconciliation or
    // previous-query exclusion cache in any timed path.
    for (size_t rep=0;rep<o.repeats;++rep) {
        for (size_t turn=0;turn<names.size();++turn) {
            const size_t mode=(turn+rep)%names.size();
            const auto measure=[&](auto&& search) {
                const auto one=[&](size_t q,bool timed) {
                    model.selected=queries.subspan(q*d,d);
                    TombstoneSample s;
                    const BertIndex::DeletionFeedback feedback=
                        [&](const std::vector<SearchResult>& hits) {
                            std::vector<size_t> deleted;
                            for (const auto& hit : hits) {
                                require(hit.label<physical &&
                                    hit.sentence_id==static_cast<int64_t>(hit.label+1),
                                    "tombstone feedback source association mismatch");
                                // Simulated MDT lookup by source SID,
                                // not physical removal or a mutable slot.
                                if (static_cast<size_t>(hit.sentence_id)<=o.dead_rows)
                                    deleted.push_back(hit.label);
                            }
                            if (!s.batches) {
                                s.first_hits=hits.size();
                                s.first_dead=deleted.size();
                            }
                            ++s.batches;
                            s.checks+=hits.size();
                            s.dead_hits+=deleted.size();
                            return deleted;
                        };
                    const BertIndex::SourceFilter visible=
                        [&](size_t label,const OffsetEntry& e) {
                            require(label<physical && e.sid==static_cast<int64_t>(label+1),
                                    "source-filtered candidate association mismatch");
                            const bool live=static_cast<uint64_t>(e.sid)>o.dead_rows;
                            if (s.checks<o.k) {
                                ++s.first_hits;
                                s.first_dead+=!live;
                            }
                            ++s.checks;
                            s.dead_hits+=!live;
                            return live;
                        };
                    if (mode>=3) s.batches=1; // single numerical pass
                    const auto start=Clock::now();
                    const auto hits=search(feedback,visible);
                    s.ms=elapsed(start);
                    auto labels=public_labels(hits,physical);
                    auto sorted=labels;
                    std::sort(sorted.begin(),sorted.end());
                    require(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),
                            "duplicate live result label");
                    s.returned=labels.size();
                    require(s.batches>=1 && s.batches<=(mode==2?1+feedback_retries:1) &&
                            s.returned<=o.k && s.first_hits==o.k,
                            "unexpected logical deletion search batch");
                    size_t correct=0;
                    for (size_t label : labels) {
                        require(label>=o.dead_rows,"tombstoned row escaped result filtering");
                        correct+=std::find(oracle[q].begin(),oracle[q].end(),label)!=oracle[q].end();
                    }
                    s.recall=double(correct)/o.k;
                    if (mode==0)
                        require(s.returned==o.k && !s.dead_hits,"known-live reference incomplete");
                    if (mode==1)
                        require(s.returned+s.first_dead==o.k,"filter-only count mismatch");
                    if (mode==3)
                        require(s.checks==s.returned+s.dead_hits && s.checks<=o.c &&
                                (s.returned==o.k || s.checks==o.c),
                                "retained shortlist returned early or exceeded C");
                    if (mode==4)
                        require(s.returned==o.k && s.checks<=physical &&
                                s.checks>=s.dead_hits+o.c,
                                "competitive heap failed to fill live C or exceeded corpus");
                    if (!o.dead_rows)
                        require(s.returned==o.k && s.batches==1 && !s.dead_hits,
                                "clean corpus retried or lost a result");
                    if (timed) {
                        s.labels=std::move(labels);
                        s.scores.reserve(hits.size());
                        for (const auto& hit : hits) s.scores.push_back(hit.score);
                        samples[mode].push_back(std::move(s));
                    }
                };
                for (size_t q=0;q<warmup;++q) one(q,false);
                for (size_t q=0;q<o.q;++q) one(q,true);
            };
            const auto admission=Clock::now();
            if (mode==0) {
                const auto pin=std::shared_ptr<const PinnedGeneration>(
                    new PinnedGeneration(store.pin(payload,metadata,residency)));
                if (rep==0) {
                    const auto full=BertIndex::capture_hare_view(name,pin,0,0,
                        [](size_t,const OffsetEntry&){return true;});
                    require(full->size()==physical,"tombstone fixture lost a physical source row");
                }
                const auto view=std::make_shared<const SourceView>(pin,
                    [&](size_t,const OffsetEntry& e) {
                        return static_cast<uint64_t>(e.sid)>o.dead_rows;
                    });
                require(view->size()==o.n,"known-live mask population mismatch");
                BertIndex reader(model,cfg,name,BertIndex::HareReadOnly{view});
                std::cout << "tombstone_admission," << rep+1 << ',' << names[mode] << ','
                          << elapsed(admission) << '\n';
                measure([&](const BertIndex::DeletionFeedback& feedback,
                            const BertIndex::SourceFilter&) {
                    return reader.knn_with_deletion_feedback("benchmark query",feedback,0,o.k);
                });
            } else {
                BertIndexManager manager(model,cfg,1,true);
                manager.set_hare_read_limits(limits);
                auto* reader=manager.get(name);
                require(reader && reader->is_hare_append_only() &&
                        reader->hare_source_capture_count()==1 &&
                        reader->get_shard(0).size()==physical,"wrong tombstone reader policy");
                std::cout << "tombstone_admission," << rep+1 << ',' << names[mode] << ','
                          << elapsed(admission) << '\n';
                measure([&](const BertIndex::DeletionFeedback& feedback,
                            const BertIndex::SourceFilter& visible) {
                    if (mode==3)
                        return reader->search_with_source_filter("benchmark query",visible,o.k);
                    if (mode==4)
                        return reader->search_with_competitive_filter("benchmark query",visible,o.k);
                    return reader->search_with_deletion_feedback("benchmark query",feedback,
                        mode==1?0:feedback_retries,o.k);
                });
                require(reader->hare_source_capture_count()==1,
                        "logical feedback invalidated the committed source view");
            }
        }
    }
    for (const auto& s : samples) require(s.size()==measured,"missing tombstone timing samples");
    for (size_t i=0;i<measured;++i) {
        require(samples[1][i].first_dead==samples[2][i].first_dead &&
                samples[1][i].first_dead==samples[3][i].first_dead,
                "first k numerical hits differ between lazy strategies");
        // Compare to prefiltered HARE as well as independent exact recall.
        // All comparisons occur outside query timings.
        const auto& reference=samples[0][i].labels;
        for (auto& series : samples) {
            auto& s=series[i];
            size_t overlap=0;
            for (size_t label : s.labels)
                overlap+=std::find(reference.begin(),reference.end(),label)!=reference.end();
            s.known_live_overlap=double(overlap)/o.k;
            s.known_live_ordered=s.labels==reference;
            s.known_live_scores=s.known_live_ordered && s.scores==samples[0][i].scores;
            if (!o.dead_rows || &series==&samples[4])
                require(s.known_live_scores && s.recall==samples[0][i].recall,
                        "clean or competitive retrieval differs from known-live labels/scores");
        }
    }
    std::cout << "tombstone_summary,mode,query_group,samples,mean_recall_at_k,"
                 "mean_returned,complete_requests,first_batch_dead_hits,all_dead_hits,"
                 "requests_with_dead_hits,requests_retried,total_retries,max_retries,"
                 "mean_ms,p50_ms,p95_ms,p99_ms,max_ms,source_checks,mean_source_checks,"
                 "shortlist_exhausted,mean_known_live_overlap_at_k,known_live_ordered_matches,"
                 "known_live_score_matches,accepted_source_checks,p95_source_checks,max_source_checks\n";
    for (size_t mode=0;mode<names.size();++mode) {
        for (size_t group=0;group<3;++group) {
            std::vector<double> times,check_counts;
            double recall=0.0,known_live_overlap=0.0;
            size_t returned=0,complete=0,first_dead=0,dead=0,affected=0,retried=0,retries=0,max_retry=0;
            size_t checks=0,exhausted=0,ordered_matches=0,score_matches=0;
            for (size_t i=0;i<measured;++i) {
                const bool target=i%o.q<o.hot_queries;
                if ((group==1 && !target) || (group==2 && target)) continue;
                const auto& s=samples[mode][i];
                times.push_back(s.ms);
                recall+=s.recall; returned+=s.returned; complete+=s.returned==o.k;
                first_dead+=s.first_dead; dead+=s.dead_hits; affected+=s.first_dead!=0;
                retried+=s.batches>1; retries+=s.batches-1;
                max_retry=std::max(max_retry,s.batches-1);
                checks+=s.checks; exhausted+=mode==3 && s.returned<o.k;
                known_live_overlap+=s.known_live_overlap;
                ordered_matches+=s.known_live_ordered;
                score_matches+=s.known_live_scores;
                check_counts.push_back(double(s.checks));
            }
            if (times.empty()) continue;
            std::sort(check_counts.begin(),check_counts.end());
            const size_t count=times.size();
            std::cout << "tombstone_summary," << names[mode] << ','
                      << (group==0?"all":group==1?"target":"other") << ','
                      << count << ',' << recall/count << ',' << double(returned)/count << ','
                      << complete << ',' << first_dead << ',' << dead << ',' << affected << ','
                      << retried << ',' << retries << ',' << max_retry;
            print_latencies(times);
            std::cout << ',' << checks << ',' << double(checks)/count
                      << ',' << exhausted << ',' << known_live_overlap/count
                      << ',' << ordered_matches << ',' << score_matches
                      << ',' << checks-dead << ',' << quantile(check_counts,0.95)
                      << ',' << check_counts.back() << '\n';
        }
    }
    if (o.samples) {
        std::cout << "tombstone_sample,mode,repeat,query,first_hits,first_dead,batches,"
                     "all_dead_hits,returned,recall_at_k,ms,source_checks,shortlist_exhausted,"
                     "known_live_overlap_at_k,known_live_ordered_match,"
                     "known_live_score_match,accepted_source_checks\n";
        for (size_t mode=0;mode<names.size();++mode)
            for (size_t i=0;i<measured;++i) {
                const auto& s=samples[mode][i];
                std::cout << "tombstone_sample," << names[mode] << ',' << i/o.q+1 << ','
                          << i%o.q << ',' << s.first_hits << ',' << s.first_dead << ','
                          << s.batches << ',' << s.dead_hits << ',' << s.returned << ','
                          << s.recall << ',' << s.ms << ',' << s.checks
                          << ',' << (mode==3 && s.returned<o.k)
                          << ',' << s.known_live_overlap << ',' << s.known_live_ordered
                          << ',' << s.known_live_scores << ',' << s.checks-s.dead_hits << '\n';
            }
    }
    std::cout << "Logical tombstone source associations verified; committed views unchanged.\n";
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
    if (o.tombstone_mode) {
        run_tombstones(o,name,base,model,cfg,spec,stride,query_values);
        return;
    }
    const auto build_start=Clock::now();
    const size_t segment_count=build_fixture(o,name,
        [&](size_t,std::span<float> row){ base.read(row); },cfg,spec,stride);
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
    if (o.batches) {
        run_concurrent(o,name,model,cfg,spec,stride,query_values,scratch.path);
        return;
    }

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
