// Managed HARE reader and writer: exercise existing manager/shard APIs
// with actual encoded publication and source-store/OBN visibility.
#include "BertIndexManager.hpp"
#include "VectorDiscovery.hpp"
#include "hnswlib/hare/hare_manifest.h"
#include "hnswlib/hare/hare_queue_contract.h"
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace hnswlib;
using namespace hnswlib::hare;
namespace {
constexpr IndexSpec spec{32,6,42};
constexpr size_t stride=32/8+16+32*6/8, width=stride+8;

void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid managed HARE operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-manager-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() { std::error_code ec; std::filesystem::remove_all(path,ec); }
};
struct MockEmbedder final : SBertGGML {
    size_t calls=0,batch_calls=0;
    MockEmbedder() : SBertGGML(size_t(32)) { name="e5-fixture"; arch="bert"; }
    static std::vector<float> make(const std::string& text) {
        std::vector<float> x(32,0.015625f);
        x[0]=text.find("right")!=std::string::npos?1.0f:-1.0f;
        return x;
    }
    std::vector<float> encode_text(const std::string& text,bool=false) override {
        ++calls; return make(text);
    }
    std::vector<std::vector<float>> encode_batch(const std::vector<std::string>& texts,
                                                bool=false) override {
        ++batch_calls;
        std::vector<std::vector<float>> result;
        for (const auto& text : texts) result.push_back(make(text));
        return result;
    }
};
BertIndex::HareWriteBatch fresh(size_t n,const std::string& name) {
    return {n*width,n*bound_metadata_bytes,name};
}

// Real model-less embedder, both numerical stores, all three encodings.
void audit_raw_vectors() {
    namespace fs=std::filesystem;
    TempDir tmp;
    SBertGGML model(size_t(32));
    require(!model.ctx && model.model_name()==SBertGGML::raw_model_id &&
            model.embedding_dim()==32,"raw embedder identity");
    std::vector<float> right(32,0.0f), left(32,0.0f), other(32,0.0f);
    right[0]=1; left[0]=-1; other[1]=1;
    const auto hex=schmate_util::float32ToHex(right);
    const std::string b64="AACAvwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
    std::string array="[0,1";
    for (size_t i=2;i<32;++i) array+=",0";
    array+="]";
    require(model.encode_text(hex)==right &&
            model.encode_text(b64)==left &&
            model.encode_text(array)==other,"raw encoding dispatch");
    require(model.encode_batch({hex,b64,array})==
            std::vector<std::vector<float>>{right,left,other},"raw batch");
    for (const auto& bad : {std::string("plain text"),std::string("deadbeef"),
                           std::string("[1,2]"),std::string(256,'0'),
                           std::string("7fc00000")+std::string(248,'0')})
        reject([&]{ (void)model.encode_text(bad); });
    for (bool hare : {false,true}) {
        HnswConfig cfg;
        cfg.model_name=SBertGGML::raw_model_id;
        cfg.M=hare?0:4;
        cfg.max_elements=64;
        cfg.ef_construction=32;
        cfg.set_metric(Metric::L2);
        cfg.default_k=1;
        if (hare) {
            cfg.hare.search=HareSearch::Exhaustive;
            cfg.hare.layout=HareLayout::Interleaved;
            cfg.hare.kernel=HareKernel::Scalar;
        }
        const auto name=(tmp.path/(hare?"raw-hare":"raw-hnsw")).string();
        {
            ShardedIndex writer(model,cfg,name,false);
            writer.append(hex,100,256);
            reject([&]{ writer.append("bad vector",999,10); });
            reject([&]{ writer.append("[1,2]",999,5); });
            writer.append(b64,200,static_cast<uint32_t>(b64.size()));
            writer.flush();
        }
        auto identity=schmate::discover_vector_index(name,HnswConfig{});
        require(identity.backend==(hare?schmate::VectorBackend::HARE:
                    schmate::VectorBackend::HNSW) &&
                identity.dimension==32 && identity.config.model_name==SBertGGML::raw_model_id,
                "raw dimension/backend identity did not persist");
        {
            ShardedIndex writer(model,identity.config,name,false);
            writer.append(array,300,static_cast<uint32_t>(array.size()));
            writer.flush();
        }
        identity=schmate::discover_vector_index(name,HnswConfig{});
        HareReadLimits limits;
        limits.pageable=true;
        ShardedIndex reader(model,identity.config,name,true,nullptr,
                            InsertionPolicy::Immediate,limits);
        const auto hit=[&](const std::string& query,int64_t sid) {
            const auto hits=reader.knn(query,1);
            require(hits.size()==1 && hits.front().sentence_id==sid,"raw nearest neighbor");
        };
        hit(hex,100); hit(b64,200); hit(array,300);
        reject([&]{ (void)reader.knn("plain text",1); });
        require(fs::exists(name+".obn"),"raw source offsets missing");
    }
}

void cache_growth() {
    // Mutable weights must be remeasured at existing trim points; never
    // subtract a new weight from a smaller historical total on eviction.
    std::vector<int> evicted;
    LRUCache<int,size_t> cache(3,[&](const int& key,std::shared_ptr<size_t>){
        evicted.push_back(key);
    },10,[](const std::shared_ptr<size_t>& weight){return *weight;});
    auto a=std::make_shared<size_t>(3);
    auto b=std::make_shared<size_t>(3);
    cache.put(1,a);
    cache.put(2,b);
    *a=9;
    require(cache.get(1)==a,"LRU access");
    cache.put(3,std::make_shared<size_t>(1));
    require(evicted==std::vector<int>{2} && cache.contains(1) &&
            cache.contains(3),"LRU did not remeasure grown index");
    *a=20;
    cache.put(4,std::make_shared<size_t>(1));
    require(evicted==std::vector<int>({2,1}) && cache.size()==2 &&
            cache.contains(3) && cache.contains(4),"LRU eviction charge");
}

// A separate process can advance the revision and die before any
// source write. The reader must invalidate, even without a manifest
// change; the kernel releases the lock on exit.
void child_advance_revision(const std::filesystem::path& root) {
    using Lock=hnswlib::hare::detail::SourceStateLock;
    const auto child=::fork();
    if (child<0) throw std::runtime_error("fork failed");
    if (child==0) {
        try {
            const Lock lock(root,Lock::Mode::Exclusive);
            ::_exit(0);
        } catch (...) { ::_exit(1); }
    }
    int status=0;
    pid_t waited;
    do { waited=::waitpid(child,&status,0); } while (waited<0 && errno==EINTR);
    require(waited==child && WIFEXITED(status) && WEXITSTATUS(status)==0,
            "source revision child failed");
}

void audit_source_revision() {
    using Lock=hnswlib::hare::detail::SourceStateLock;
    const TempDir tmp;
    {
        const Lock lock(tmp.path,Lock::Mode::SharedTry);
        require(!lock.revision(),"legacy source lock invented revision");
    }
    {
        const Lock lock(tmp.path,Lock::Mode::Exclusive);
        require(lock.revision()==1,"initial source revision");
    }
    child_advance_revision(tmp.path);
    {
        const Lock lock(tmp.path,Lock::Mode::SharedTry);
        require(lock.revision()==2,"process-exit revision lost");
    }
    // A torn token must not silently reset to an earlier cached value.
    {
        std::ofstream corrupt(tmp.path/hnswlib::hare::detail::source_lock_name,
                              std::ios::binary|std::ios::trunc);
        corrupt.put('x');
    }
    reject([&]{ const Lock lock(tmp.path,Lock::Mode::SharedTry); (void)lock.revision(); });
    reject([&]{ const Lock lock(tmp.path,Lock::Mode::Exclusive); });
    require(std::filesystem::file_size(tmp.path/hnswlib::hare::detail::source_lock_name)==1,
            "invalid source revision was overwritten");
}

void audit_config_creation() {
    namespace fs=std::filesystem;
    const TempDir tmp;
    const auto name=(tmp.path/"configured").string();
    MockEmbedder model;
    HnswConfig cfg;
    require(cfg.set("M",std::string("0")) && cfg.selects_hare(),"M=0 setter");
    require(!cfg.set("M",std::string("0garbage")) &&
            !cfg.set("M",std::string("-0")) && cfg.M==0,"ambiguous backend setter");
    require(!cfg.validate(),"IP HARE config accepted");
    cfg.set_metric(Metric::L2);
    cfg.max_elements=0;
    cfg.ef_construction=0;
    cfg.ef_search=0;
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=8;
    cfg.default_k=1;
    cfg.model_name="/not/the/actual/model.gguf";
    cfg.max_tokens_per_chunk=4;
    require(cfg.validate(),"valid graphless configuration rejected");
    auto invalid=cfg;
    invalid.hare.candidates=0;
    require(!invalid.validate(),"zero candidate budget accepted");
    invalid=cfg; invalid.default_search_mode=SearchModes::Radius;
    require(!invalid.validate(),"unsupported search mode accepted");
    invalid=cfg; invalid.normalize_embeddings=true;
    require(!invalid.validate(),"normalization accepted");
    invalid=cfg; invalid.M=1;
    require(!invalid.validate(),"HNSW zero capacity accepted");
    HareReadLimits read_limits;
    read_limits.pageable=true;
    {
        BertIndexManager reader(model,cfg,1,true);
        require(!reader.get(name),"search-only get created namespace");
        reject([&]{ (void)reader.getOrCreate(name); });
        require(!fs::exists(name+".hare") && !fs::exists(name+".obn"),"read-only create");
    }
    {
        BertIndexManager writer(model,cfg,1,false);
        writer.set_hare_write_limits({2*width,2*bound_metadata_bytes});
        writer.append(name,"right first",101);
        writer.append(name,"left second",102);
        require(writer.getOrCreate(name).is_hare_writer() &&
                writer.shard_count(name)==1 &&
                fs::file_size(name+".obn")==16+2*sizeof(OffsetEntry),
                "configured HARE allocation");
        writer.flush(name);
    }
    require(!fs::exists(name+".hix") && fs::exists(name+".hare/active.hman"),
            "wrong backend created");
    HnswConfig saved;
    require(saved.load_from_file(name+".hare/config.bin") &&
            saved.selects_hare() && saved.model_name==model.model_name() &&
            saved.hare.residual==HareResidual::R6 && saved.hare.seed==42,
            "actual model identity not persisted");
    require(ManifestStore(name+".hare").read().entries[0].rows==2,"configured batch");
    {
        BertIndexManager reader(model,saved,1,true);
        reader.set_hare_read_limits(read_limits);
        require(reader.knn(name,"right",1).front().sentence_id==101,"configured reopen");
    }
    // Discovery also restores HARE when the creation defaults describe
    // an entirely different model, metric, codec and backend.
    {
        HnswConfig defaults;
        defaults.model_name="different-model";
        auto identity=schmate::discover_vector_index(name,defaults);
        require(identity.backend==schmate::VectorBackend::HARE &&
                identity.dimension==32 && identity.config.M==0 &&
                identity.config.metric()==Metric::L2 &&
                identity.config.model_name==model.model_name() &&
                identity.config.hare.residual==HareResidual::R6 &&
                identity.config.hare.seed==42,"HARE discovery lost persisted identity");
        BertIndexManager reader(model,identity.config,1,true);
        reader.set_hare_read_limits(read_limits);
        require(reader.knn(name,"right",1).front().sentence_id==101,
                "metadata-driven HARE reopen");
    }
    {
        HnswConfig defaults;
        auto identity=schmate::discover_vector_index(name,defaults);
        BertIndexManager writer(model,identity.config,1,false);
        writer.append(name,"right third",103);
        writer.flush(name);
    }
    require(!fs::exists(name+".hix") &&
            ManifestStore(name+".hare").read().entries.size()==2,
            "HARE append after discovery changed backend or lost batch");
    // Same-dimensional different models must fail before source writes.
    MockEmbedder wrong; wrong.name="different-model";
    reject([&]{ ShardedIndex bad(wrong,saved,name,true,nullptr,
                                InsertionPolicy::Immediate,read_limits); });
    reject([&]{ ShardedIndex bad(wrong,saved,name,false); });
    auto positive=saved; positive.M=16;
    {
        ShardedIndex reopened(model,positive,name,true,nullptr,
                              InsertionPolicy::Immediate,read_limits);
        require(reopened.is_hare_reader(),"persisted HARE identity lost");
    }
    reject([&]{ ShardedIndex bad(wrong,positive,name,false); });

    const auto untouched=[&](const std::string& base) {
        require(!fs::exists(base+".hare") && !fs::exists(base+".obn") &&
                !fs::exists(base+".txt"),"invalid creation wrote source files");
    };
    const auto bad=(tmp.path/"bad-dimension").string();
    MockEmbedder nonpower; nonpower.n_embd=384;
    reject([&]{ ShardedIndex wrong_dim(nonpower,cfg,bad,false); });
    untouched(bad);
    const auto too_small=(tmp.path/"small-batch").string();
    reject([&]{ ShardedIndex small(model,cfg,too_small,false,nullptr,
            InsertionPolicy::Immediate,read_limits,{0,0}); });
    untouched(too_small);
    const auto bad_id=(tmp.path/"bad-id").string();
    MockEmbedder long_id; long_id.name.assign(HFModelMap::MAX_MODEL_ID_LENGTH,'X');
    reject([&]{ ShardedIndex bad_model(long_id,cfg,bad_id,false); });
    untouched(bad_id);

    // Reject even incomplete graph namespaces and gapped shard files.
    for (const std::string ext : {".hix",".hix.deferred","_s7.hix","_s3.obn"}) {
        const auto base=(tmp.path/"collision").string();
        { std::ofstream out(base+ext); out<<"existing"; }
        reject([&]{ ShardedIndex collision(model,cfg,base,false); });
        untouched(base);
        require(fs::file_size(base+ext)==8,"HIX collision modified old data");
        fs::remove(base+ext);
    }
}

void audit_retirement() {
    namespace fs=std::filesystem;
    const TempDir tmp;
    const auto name=(tmp.path/"field").string();
    const auto root=fs::path(name+".hare");
    const auto neighbor=(tmp.path/"field-other.hare");
    fs::create_directory(neighbor);
    { std::ofstream out(neighbor/"keep"); out<<"unrelated"; }
    require(ShardedIndex::retire(name),"missing retirement not idempotent");
    MockEmbedder model;
    HnswConfig cfg;
    cfg.M=0;
    cfg.set_metric(Metric::L2);
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=8;
    cfg.default_k=1;
    cfg.max_tokens_per_chunk=4;
    {
        BertIndexManager writer(model,cfg,1,false);
        writer.append(name,"right first",101);
        writer.flush(name);
        const auto manifest=ManifestStore(root).read();
        bool refused=false;
        try { (void)ShardedIndex::retire(name); }
        catch (const std::exception&) { refused=true; }
        require(refused && fs::exists(name+".obn") &&
                ManifestStore(root).read().generation==manifest.generation,
                "busy retirement modified namespace");
    }
    bool refused=false;
    try { (void)ShardedIndex::unlink(name); }
    catch (const std::logic_error&) { refused=true; }
    require(refused && fs::exists(root),"ordinary graph unlink retired HARE");
    const auto before=model.calls+model.batch_calls;
    require(ShardedIndex::retire(name) && ShardedIndex::retire(name) &&
            !fs::exists(root) && !fs::exists(name+".obn") &&
            !fs::exists(name+".txt") && fs::exists(neighbor/"keep") &&
            model.calls+model.batch_calls==before,"offline retirement failed");
    {
        BertIndexManager writer(model,cfg,1,false);
        writer.append(name,"left new",202);
        writer.flush(name);
    }
    const auto rebuilt=ManifestStore(root).read();
    require(rebuilt.entries.size()==1 && rebuilt.entries[0].rows==1,
            "rebuild reused old rows");
    {
        BertIndexManager reader(model,cfg,1,true);
        HareReadLimits limits; limits.pageable=true;
        reader.set_hare_read_limits(limits);
        require(reader.knn(name,"left",1).front().sentence_id==202,
                "retired source returned after rebuild");
    }
    const auto bad=(tmp.path/"bad").string();
    fs::create_directory_symlink(neighbor,bad+".hare");
    refused=false;
    try { (void)ShardedIndex::retire(bad); }
    catch (const std::exception&) { refused=true; }
    require(refused && fs::exists(neighbor/"keep"),"retirement followed symlink");
    fs::remove(bad+".hare");
    fs::create_directory(bad+".hare");
    { std::ofstream out(bad+".obn"); out<<"keep"; }
    refused=false;
    try { (void)ShardedIndex::retire(bad); }
    catch (const std::exception&) { refused=true; }
    require(refused && fs::exists(bad+".hare") && fs::exists(bad+".obn"),
            "invalid manifest retirement removed data");
}

void audit_append_only() {
    namespace fs=std::filesystem;
    using Lock=hnswlib::hare::detail::SourceStateLock;
    const TempDir tmp;
    const auto name=(tmp.path/"append-only").string();
    const auto root=fs::path(name+".hare");
    MockEmbedder model;
    HnswConfig cfg;
    cfg.M=0;
    cfg.set_metric(Metric::L2);
    cfg.max_elements=0;
    cfg.ef_construction=0;
    cfg.ef_search=0;
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=8;
    cfg.default_k=1;
    cfg.max_tokens_per_chunk=4;
    HareReadLimits limits;
    limits.pageable=true;
    {
        BertIndexManager writer(model,cfg,1,false);
        writer.set_hare_write_limits({3*width,3*bound_metadata_bytes,true});
        writer.append(name,"right first",101);
        writer.flush(name);
        require(writer.getOrCreate(name).is_hare_append_only() &&
                Lock::is_append_only(root),"append-only creation policy");
        require(fs::file_size(root/hnswlib::hare::detail::source_lock_name)>16,
                "append-only policy must reject revision-only writers");
        BertIndexManager reader(model,cfg,1,true);
        reader.set_hare_read_limits(limits);
        auto* index=reader.get(name);
        require(index && index->is_hare_append_only() &&
                reader.knn(name,"right",1).front().sentence_id==101 &&
                index->hare_source_capture_count()==1,"append-only initial view");
        writer.append(name,"left second",102);
        reject([&]{ writer.remove(name,0); });
        require(writer.getOrCreate(name).get_shard(0).pending_vectors()==1,
                "rejected remove changed pending batch");
        {
            // An exclusive source lock must not exclude an ordinary
            // committed-generation reader, even on first admission.
            const Lock held(root,Lock::Mode::Exclusive);
            require(!held.revision(),"append-only source advanced mutable revision");
            require(reader.knn(name,"right",1).front().sentence_id==101 &&
                    index->hare_source_capture_count()==1 &&
                    index->get_shard(0).size()==1,"append-only reader recaptured pending source");
            BertIndexManager cold(model,cfg,1,true);
            cold.set_hare_read_limits(limits);
            require(cold.knn(name,"right",1).front().sentence_id==101,
                    "append-only first admission took source lock");
        }
        writer.flush(name);
        {
            const Lock held(root,Lock::Mode::Exclusive);
            require(reader.knn(name,"left",1).front().sentence_id==102 &&
                    index->hare_source_capture_count()==2 &&
                    index->get_shard(0).size()==2,"append-only publication refresh");
        }
        index->refresh_hare_reader(); // explicit full OBN audit remains
        require(index->hare_source_capture_count()==3 &&
                index->get_shard(0).size()==2,"append-only audit");
    }
    // A default writer must still obey the persisted policy on reopen.
    {
        BertIndexManager writer(model,cfg,1,false);
        require(writer.getOrCreate(name).is_hare_append_only(),"lost append-only policy");
        reject([&]{ writer.remove(name,0); });
        writer.append(name,"right third",103);
        writer.flush(name);
        require(writer.getOrCreate(name).get_shard(0).label_count()==3,
                "append-only allocation reused a label");
    }
    const auto mutable_name=(tmp.path/"mutable").string();
    {
        BertIndexManager writer(model,cfg,1,false);
        writer.append(mutable_name,"left first",201);
        writer.flush(mutable_name);
    }
    reject([&]{
        ShardedIndex bad(model,cfg,mutable_name,false,nullptr,InsertionPolicy::Immediate,
                         limits,{3*width,3*bound_metadata_bytes,true});
    });
    require(!Lock::is_append_only(mutable_name+".hare"),"adopted existing mutable namespace");

    // Policy is immutable and malformed full-size records fail closed.
    const auto broken=tmp.path/"broken";
    fs::create_directory(broken);
    Lock::initialize_append_only(broken);
    reject([&]{ Lock::initialize_append_only(broken); });
    {
        std::fstream f(broken/hnswlib::hare::detail::source_lock_name,
                       std::ios::binary|std::ios::in|std::ios::out);
        f.put('X');
        require(bool(f),"cannot corrupt policy fixture");
    }
    reject([&]{ (void)Lock::is_append_only(broken); });
    reject([&]{ const Lock lock(broken,Lock::Mode::Exclusive); });
}

void audit_writer() {
    const TempDir tmp;
    const auto a=(tmp.path/"field-a").string();
    const auto b=(tmp.path/"field-b").string();
    std::filesystem::create_directory(a+".hare");
    std::filesystem::create_directory(b+".hare");
    ManifestStore as(a+".hare"),bs(b+".hare");
    as.initialize(spec);
    bs.initialize(spec);
    MockEmbedder model;
    HnswConfig cfg;
    cfg.set_metric(Metric::L2);
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=8;
    cfg.default_k=1;
    cfg.max_elements=1;
    cfg.cache_size=1;
    cfg.insertion_policy=InsertionPolicy::Immediate;
    cfg.max_tokens_per_chunk=4;
    cfg.overlap_percent=0;
    const auto rows=[](const ManifestStore& store) {
        size_t count=0;
        for (const auto& e : store.read().entries) count+=e.rows;
        return count;
    };
    const auto exact=[](const std::string& name,size_t count) {
        require(std::filesystem::file_size(name+".obn")==16+count*sizeof(OffsetEntry),
                "managed OBN grew beyond required slots or shrank");
    };
    // Resume an existing explicitly named queue; a managed open must
    // neither discard it nor invent a new queue when one exists.
    {
        BertIndex writer(model,cfg,a,fresh(2,"seg-dq-resume"));
        writer.append("left pending",101);
    }
    {
        BertIndexManager manager(model,cfg,1,false);
        manager.set_hare_write_limits({2*width,2*bound_metadata_bytes});
        auto& index=manager.getOrCreate(a);
        require(index.is_hare_writer() && !index.is_hare_reader() &&
                index.shard_count()==1 && index.get_shard(0).pending_vectors()==1 &&
                !index.get_shard(0).graph_resident(),"managed writer recovery");
        auto* stable=&index.get_shard(0);
        manager.append(a,"right second",102);
        require(stable->pending_vectors()==2 && rows(as)==0,"batch published early");
        const auto calls=model.batch_calls;
        reject([&]{ manager.append(a,"one two three four five six seven eight nine",999); });
        require(model.batch_calls==calls && stable->pending_vectors()==2 &&
                stable->label_count()==2 && rows(as)==0,"oversize source mutated batch");
        manager.append(a,"left third",103);
        require(rows(as)==2 && stable->pending_vectors()==1 &&
                model.batch_calls==calls+1 && as.read().entries[0].name=="seg-dq-resume",
                "batch rotation or repeated inference");
        manager.flush(a);
        require(rows(as)==3 && stable->pending_vectors()==0,"explicit managed flush");
        reject([&]{ BertIndex other(model,cfg,a,fresh(1,"seg-dq-competing")); });
        manager.append(a,"right fourth",104);
        require(&index.get_shard(0)==stable && stable->pending_vectors()==1 &&
                stable->label_count()==4,"continued append after flush");
        exact(a,4);
        reject([&]{ (void)manager.search(a,"right"); });
        reject([&]{ (void)index.merge(); });
        reject([&]{ index.undelete(0,OffsetEntry{}); });

        // A second field evicts A and publishes only A's current batch.
        manager.append(b,"left field b",201);
        require(rows(as)==4 && rows(bs)==0,"LRU did not flush evicted writer");
        exact(b,1);
        // Temporarily hide an old numerical file. A cold writer open
        // must not map old vectors; restore it before reader admission.
        const auto old=std::filesystem::path(a+".hare")/as.read().entries.front().name/"vectors.hare";
        const auto hidden=std::filesystem::path(old.string()+".test-hidden");
        std::filesystem::rename(old,hidden);
        try {
            manager.append(a,"left fifth",105);
        } catch (...) {
            std::filesystem::rename(hidden,old);
            throw;
        }
        std::filesystem::rename(hidden,old);
        require(rows(bs)==1 && rows(as)==4,"reopen loaded vectors or missed field eviction");
        auto& reopened=manager.getOrCreate(a);
        require(reopened.get_shard(0).label_count()==5 &&
                reopened.get_shard(0).pending_vectors()==1,"reopened labels");
        // Removing a pending label first publishes its current batch;
        // the existing free-list then supplies that exact slot.
        manager.remove(a,4);
        require(rows(as)==5 && reopened.get_sentence_id(4)==-1,
                "managed pending deletion did not seal its batch");
        manager.append(a,"right recycled",106);
        require(reopened.get_sentence_id(4)==106 &&
                reopened.get_shard(0).label_count()==5,"managed recycled slot");
        manager.flush(a);
        require(rows(as)==6 && reopened.get_shard(0).size()==5,"physical/live row accounting");
        exact(a,5);
        manager.append(b,"right field b",202);
        require(rows(bs)==1,"second field published before close");
        // Managed close flushes B, matching the existing manager lifecycle.
    }
    require(rows(bs)==2 && rows(as)==6,"managed close lost pending vectors");
    exact(a,5); exact(b,2);
    HareReadLimits limits;
    limits.pageable=true;
    BertIndexManager reader(model,cfg,1,true);
    reader.set_hare_read_limits(limits);
    require(reader.knn(a,"right",5).size()==5 &&
            reader.get_sentence_id(a,4)==106 &&
            reader.reconstruct_label(a,4)=="right recycled" &&
            reader.knn(b,"right",2).size()==2,"managed publications not searchable");
    require(!std::filesystem::exists(a+".hix") && !std::filesystem::exists(b+".hix"),
            "managed writer created HIX");
}

void audit_sparse_capture() {
    // Explicit bundle producers may use sparse labels. Managed
    // readers must not hide a high slot or copy a huge sparse prefix.
    const TempDir tmp;
    const auto name=(tmp.path/"sparse").string();
    const auto root=name+".hare";
    std::filesystem::create_directory(root);
    ManifestStore store(root);
    store.initialize(spec);
    constexpr size_t label=4096;
    {
        const hnswlib::hare::detail::SourceStateLock state(root,
            hnswlib::hare::detail::SourceStateLock::Mode::Exclusive);
        FileSentenceStore source(name+".txt");
        const std::string text="right sparse";
        const auto start=source.append(text);
        require(start==0,"sparse source append");
        source.flush();
        const OffsetEntry e{901,start,start+static_cast<int64_t>(text.size()),0,2,
                            static_cast<uint32_t>(text.size())};
        OffsetFile offsets(name+".obn",label+1,false,true);
        offsets.set(label,e);
        offsets.sync();
        const auto row=MockEmbedder::make(text);
        auto index=std::make_shared<const MemoryIndex>(spec,row);
        const BoundSegment segment(std::move(index),std::vector<OffsetEntry>{e},
                                   std::vector<size_t>{label});
        store.publish_append("seg-sparse",segment);
    }
    MockEmbedder model;
    HnswConfig cfg;
    cfg.set_metric(Metric::L2);
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=1;
    cfg.default_k=1;
    HareReadLimits limits;
    limits.pageable=true;
    limits.max_payload_bytes=stride;
    limits.max_metadata_bytes=bound_metadata_bytes;
    ShardedIndex reader(model,cfg,name,true,nullptr,InsertionPolicy::Immediate,limits);
    const auto hits=reader.knn("right",1);
    require(hits.size()==1 && hits[0].label==label && hits[0].sentence_id==901 &&
            reader.get_shard(0).label_count()==label+1,
            "sparse label lost in managed capture");
    {
        const hnswlib::hare::detail::SourceStateLock state(root,
            hnswlib::hare::detail::SourceStateLock::Mode::Exclusive);
        OffsetFile offsets(name+".obn",0,false,true);
        offsets.set(label,{});
        offsets.sync();
    }
    require(reader.knn("right",1).empty() && reader.hare_source_capture_count()==2,
            "sparse label deletion not captured");
}

void audit() {
    cache_growth();
    const TempDir tmp;
    const auto name=(tmp.path/"index").string();
    const auto root=name+".hare";
    std::filesystem::create_directory(root);
    ManifestStore store(root);
    store.initialize(spec);
    MockEmbedder model;
    HnswConfig cfg;
    cfg.set_metric(Metric::L2);
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=3;
    cfg.default_k=1;
    cfg.max_elements=1; // not a HARE corpus or shard capacity
    cfg.deletion_threshold_pc=0.2f;
    {
        BertIndex writer(model,cfg,name,fresh(3,"seg-dq-first"));
        require(writer.append("left field",101)==0,"first label");
        require(writer.append("right first",102)==1,"second label");
        require(writer.append("right second",103)==2,"third label");
        writer.flush();
    }
    require(ShardedIndex::Exists(name),"HARE namespace discovery");
    require(!std::filesystem::exists(name+".hix"),"HIX fixture created");
    HareReadLimits limits;
    limits.max_payload_bytes=10*stride;
    limits.max_metadata_bytes=10*bound_metadata_bytes;
    limits.max_pending_code_bytes=3*width;
    limits.max_pending_metadata_bytes=3*bound_metadata_bytes;
    limits.pageable=true; // deterministic admission on the test host
    BertIndexManager manager(model,cfg,3,true);
    manager.set_hare_read_limits(limits);
    require(!manager.get((tmp.path/"missing").string()),"missing index discovered");
    auto* index=manager.get(name);
    require(index && index->is_hare_reader() && index->shard_count()==1 &&
            &manager.getOrCreate(name)==index,"managed HARE cache/identity");
    auto* stable=&index->get_shard(0);
    require(!stable->graph_resident() && stable->size()==3 &&
            stable->label_count()==3,"logical shard population");
    const auto captures=index->hare_source_capture_count();
    require(captures==1,"initial full source capture");
    const auto initial_bytes=index->estimated_resident_bytes();
    require(initial_bytes>=3*stride,"HARE cache accounting omitted vectors");
    const auto first=manager.search(name,"right");
    require(first.size()==1 && first[0].label==1 && first[0].shard==0 &&
            first[0].text=="right first","manager search dispatch");
    require(manager.knn(name,"right",1)[0].label==1 &&
            index->find_labels_by_sid(102)==std::vector<size_t>{1} &&
            index->get_sentence_id(1)==102 &&
            index->get_offset_entry(0,1).sid==102 &&
            index->get_text(first[0])=="right first" &&
            index->reconstruct_sid(102)=="right first","managed source access");

    // Same callback shape as the IB grouped result builder. Retry does
    // not re-embed or tombstone the live OBN slot.
    std::vector<size_t> attempts;
    const auto before=model.calls;
    const auto retry=index->search_with_deletion_feedback("right",
        [&](const std::vector<SearchResult>& hits) {
            require(hits.size()==1 && hits.front().shard==0,"global shortlist");
            attempts.push_back(hits.front().label);
            if (hits.front().sentence_id==102)
                return std::vector<size_t>{hits.front().label};
            return std::vector<size_t>{};
        },2);
    require(attempts==std::vector<size_t>({1,2}) && retry.size()==1 &&
            retry[0].label==2 && model.calls==before+1 &&
            manager.search(name,"right")[0].label==1,"managed deletion feedback");
    attempts.clear();
    const auto filter_before=model.calls;
    const auto filtered=index->search_with_source_filter("right",
        [&](size_t label,const OffsetEntry& e) {
            attempts.push_back(label);
            return e.sid!=102;
        });
    require(attempts==std::vector<size_t>({1,2}) && filtered.size()==1 &&
            filtered[0].label==2 && filtered[0].text=="right second" &&
            model.calls==filter_before+1 &&
            manager.search(name,"right")[0].label==1,
            "managed retained shortlist filtering or inference count");
    attempts.clear();
    const auto competitive_before=model.calls;
    const auto competitive=index->search_with_competitive_filter("right",
        [&](size_t label,const OffsetEntry& e) {
            attempts.push_back(label);
            return e.sid!=102;
        });
    require(attempts==std::vector<size_t>({0,1,2}) && competitive.size()==1 &&
            competitive[0].label==filtered[0].label && competitive[0].score==filtered[0].score &&
            competitive[0].text=="right second" && model.calls==competitive_before+1 &&
            manager.search(name,"right")[0].label==1,
            "managed competitive coarse filter or inference count");
    require(index->hare_source_capture_count()==captures,
            "unchanged query rebuilt source visibility or retained deletion feedback");
    index->refresh_hare_reader();
    require(index->hare_source_capture_count()==captures+1,"explicit refresh did not scan");
    {
        // Even a warm reader must respect the source lock.
        using Lock=hnswlib::hare::detail::SourceStateLock;
        const Lock busy(root,Lock::Mode::Exclusive);
        reject([&]{ (void)manager.search(name,"right"); });
        require(index->hare_source_capture_count()==captures+1,"busy capture installed view");
    }
    require(manager.search(name,"right")[0].label==1 &&
            index->hare_source_capture_count()==captures+2,"exclusive revision not observed");
    child_advance_revision(root);
    require(manager.search(name,"right")[0].label==1 &&
            index->hare_source_capture_count()==captures+3,"cross-process revision not observed");
    auto previous_captures=index->hare_source_capture_count();

    // New pending replacement must not expose old label 1 even though
    // the manifest has not yet changed. After commit the cached reader
    // refreshes, rather than reopening an HNSW graph or adding a shard.
    {
        BertIndex writer(model,cfg,name,fresh(2,"seg-dq-next"));
        writer.remove(1);
        require(writer.append("right replacement",104)==1,"existing free slot");
        require(manager.search(name,"right")[0].label==2 &&
                index->get_sentence_id(1)==-1 && index->get_shard(0).size()==2,
                "same-generation pending visibility");
        require(index->hare_source_capture_count()==previous_captures+1,
                "same-generation pending update missed");
        require(manager.search(name,"right")[0].label==2 &&
                index->hare_source_capture_count()==previous_captures+1,
                "unchanged pending queue rescanned");
        writer.flush();
        const auto all=manager.knn(name,"right",3);
        require(all.size()==3 && index->get_sentence_id(1)==104 &&
                index->reconstruct_label(1)=="right replacement" &&
                index->get_text(first[0]).empty() &&
                &index->get_shard(0)==stable && index->shard_count()==1 &&
                index->estimated_resident_bytes()>initial_bytes,
                "managed refresh after recycle");
        require(index->hare_source_capture_count()==previous_captures+2,
                "published replacement did not refresh");
    }
    previous_captures=index->hare_source_capture_count();
    const auto generation=store.read().generation;
    {
        BertIndex writer(model,cfg,name,fresh(0,"seg-dq-delete-only"));
        writer.remove(2);
        writer.flush();
    }
    require(store.read().generation==generation,"deletion-only manifest changed");
    require(manager.knn(name,"right",3).size()==2 &&
            index->get_sentence_id(2)==-1,"same-generation deleted slot refresh");
    require(index->hare_source_capture_count()==previous_captures+1,
            "deletion-only revision missed");
    require(manager.knn(name,"right",3).size()==2 &&
            index->hare_source_capture_count()==previous_captures+1,
            "unchanged deletion-only view rescanned");
    index->refresh_hare_reader();
    require(index->hare_source_capture_count()==previous_captures+2,
            "forced capture after deletion");
    {
        auto uncached=limits;
        uncached.cache_source_visibility=false;
        ShardedIndex diagnostic(model,cfg,name,true,nullptr,
                                InsertionPolicy::Immediate,uncached);
        require(diagnostic.hare_source_capture_count()==1,"diagnostic initial capture");
        require(diagnostic.knn("right",3).size()==2 &&
                diagnostic.knn("right",3).size()==2 &&
                diagnostic.hare_source_capture_count()==3,"cache opt-out ignored");
    }
    index->flush(); // cache eviction and flush-all are read-only no-ops
#if USE_LRUCACHE
    manager.flush_all();
#endif
    reject([&]{ index->append("write"); });
    reject([&]{ index->remove(1); });
    reject([&]{ index->delete_byAddress(0); });
    reject([&]{ (void)index->merge(); });
    reject([&]{ (void)index->get_offset_entry(0,2); });
    reject([&]{ (void)index->radius("right"); });
    require(!std::filesystem::exists(name+".hix"),"managed route created HIX");

    auto too_small=limits;
    too_small.max_payload_bytes=stride;
    reject([&]{ ShardedIndex insufficient(model,cfg,name,true,nullptr,
                            InsertionPolicy::Immediate,too_small); });
    const auto malformed=(tmp.path/"malformed").string();
    std::filesystem::create_directory(malformed+".hare");
    reject([&]{ (void)manager.get(malformed); });
    require(!std::filesystem::exists(malformed+".hix"),"malformed HARE fell back to HIX");
    // A mixed identity must fail before loading/creating either backend.
    {
        std::ofstream bogus(name+".hix");
        bogus << "not a HIX";
    }
    reject([&]{ ShardedIndex mixed(model,cfg,name,true,nullptr,
                             InsertionPolicy::Immediate,limits); });
    std::filesystem::remove(name+".hix");

    // A legacy empty lock inode permits capture, but not cache reuse
    // until a cooperating writer initializes its revision. Fixture
    // rewrites the lock only BEFORE the first reader opens it.
    const auto legacy=(tmp.path/"legacy").string();
    std::filesystem::create_directory(legacy+".hare");
    ManifestStore(legacy+".hare").initialize(spec);
    {
        BertIndex writer(model,cfg,legacy,fresh(1,"seg-dq-legacy"));
        writer.append("right legacy",200);
        writer.flush();
    }
    std::filesystem::resize_file(std::filesystem::path(legacy+".hare")/
        hnswlib::hare::detail::source_lock_name,0);
    {
        ShardedIndex unversioned(model,cfg,legacy,true,nullptr,
                                  InsertionPolicy::Immediate,limits);
        require(unversioned.knn("right",1).size()==1 &&
                unversioned.knn("right",1).size()==1 &&
                unversioned.hare_source_capture_count()==3,"unversioned lock cached");
        child_advance_revision(legacy+".hare");
        require(unversioned.knn("right",1).size()==1 &&
                unversioned.knn("right",1).size()==1 &&
                unversioned.hare_source_capture_count()==4,"revision initialization not cached");
    }
    // A warm capture may never mask an invalid revision token.
    {
        std::ofstream corrupt(std::filesystem::path(root)/
            hnswlib::hare::detail::source_lock_name,std::ios::binary|std::ios::trunc);
        corrupt.put('x');
    }
    reject([&]{ (void)manager.search(name,"right"); });
}
}
int main() {
    try {
        audit_raw_vectors();
        audit_source_revision();
        audit_sparse_capture();
        audit();
        audit_writer();
        audit_config_creation();
        audit_retirement();
        audit_append_only();
        std::cout << "HARE manager: configured creation, model identity, revision-cached source views, deletion retries, LRU rotation and recycling passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE manager: " << e.what() << '\n';
        return 1;
    }
}
