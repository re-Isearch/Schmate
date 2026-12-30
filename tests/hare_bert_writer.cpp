// Explicit deferred BertIndex route; model-free and graph-free.
#include "BertIndex.hpp"
#include "hnswlib/hare/hare_source_view.h"
#include "hnswlib/hare/hare_durable_append.h"
#include "hnswlib/hare/hare_queue_contract.h"
#include <cerrno>
#include <fstream>
#include <system_error>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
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
    throw std::runtime_error("invalid HARE writer operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-bert-write-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() { std::error_code ec; std::filesystem::remove_all(path,ec); }
};
struct MockEmbedder final : SBertGGML {
    size_t calls=0;
    std::vector<std::string> last_batch;
    MockEmbedder() : SBertGGML(size_t(32)) { name="e5-fixture"; arch="bert"; }
    static std::vector<float> make(const std::string& text) {
        std::vector<float> x(32,0.015625f);
        x[0]=text.find("right")!=std::string::npos?1.0f:-1.0f;
        return x;
    }
    std::vector<float> encode_text(const std::string& text,bool=false) override {
        return make(text);
    }
    std::vector<std::vector<float>> encode_batch(const std::vector<std::string>& texts,
                                                bool=false) override {
        ++calls;
        last_batch=texts;
        std::vector<std::vector<float>> result;
        for (const auto& text : texts) result.push_back(make(text));
        return result;
    }
};
bool same(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
           a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
void exact_obn(const std::string& name,size_t count) {
    require(std::filesystem::file_size(name+".obn")==16+count*sizeof(OffsetEntry),
            "HARE OBN reserved unused capacity or shrank");
}
std::shared_ptr<const PinnedGeneration> pin_at(ManifestStore& store,size_t n) {
    return std::shared_ptr<const PinnedGeneration>(new PinnedGeneration(
        store.pin(n*stride,n*bound_metadata_bytes,ResidencyPolicy::Pageable,
                  ValidationPolicy::Full)));
}
std::shared_ptr<const SourceView> view(ManifestStore& store,const std::string& name,size_t n) {
    auto pin=pin_at(store,n);
    OffsetFile offsets(name+".obn",0,true);
    return std::make_shared<const SourceView>(pin,[&](size_t label,const OffsetEntry& e) {
        OffsetEntry current{};
        return offsets.try_get(label,current) && current.is_valid() && same(current,e);
    });
}
std::shared_ptr<const SourceView> independent(const std::string& name,
        std::shared_ptr<const PinnedGeneration> pin,size_t pending_budget) {
    return BertIndex::capture_hare_view(name,std::move(pin),
        pending_budget*width,pending_budget*bound_metadata_bytes,
        [](size_t,const OffsetEntry&){return true;});
}
// Another process opens a fresh source-state lock and OBN mapping;
// it must not need the deferred-owner lock held by the parent.
template<class F> void child_check(F run) {
    const pid_t child=::fork();
    if (child<0) throw std::runtime_error("fork failed");
    if (child==0) {
        try { run(); ::_exit(0); }
        catch (...) { ::_exit(1); }
    }
    int status=0;
    pid_t waited;
    do { waited=::waitpid(child,&status,0); } while (waited<0 && errno==EINTR);
    require(waited==child && WIFEXITED(status) && WEXITSTATUS(status)==0,
            "independent HARE reader process");
}
BertIndex::HareWriteBatch fresh(size_t n,const std::string& name) {
    return {n*width,n*bound_metadata_bytes,name};
}
BertIndex::HareWriteBatch resume(size_t n) {
    return {n*width,n*bound_metadata_bytes,std::nullopt};
}
void audit() {
    const TempDir tmp;
    const auto name=(tmp.path/"index").string();
    const auto root=name+".hare";
    std::filesystem::create_directory(root);
    ManifestStore store(root);
    store.initialize(spec);
    require(independent(name,pin_at(store,0),0)->size()==0 &&
            !std::filesystem::exists(name+".obn"),"empty independent capture created OBN");
    MockEmbedder model;
    HnswConfig cfg;
    cfg.set_metric(Metric::L2);
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=8;
    cfg.default_k=1;
    cfg.max_elements=500000;
    cfg.max_tokens_per_chunk=4;
    cfg.overlap_percent=25.0f;
    const std::string text="left alpha beta gamma delta";
    {
        BertIndex writer(model,cfg,name,fresh(3,"seg-dq-first"));
        require(writer.is_hare_writer() && !writer.graph_resident() &&
                writer.size()==0 && writer.label_count()==0,"virgin writer");
        exact_obn(name,0);
        require(writer.append(text,42)==1,"existing chunking/label allocation");
        require(model.last_batch==std::vector<std::string>(
            {"passage: left alpha beta gamma","passage: gamma delta"}),
            "existing E5 batch preprocessing");
        require(writer.pending_vectors()==2 && writer.label_count()==2 && writer.size()==0,
                "pending versus published rows");
        exact_obn(name,2);
        reject([&]{ BertIndex competing(model,cfg,name,resume(3)); });
        reject([&]{ BertIndex wrong(model,cfg,name); });
        reject([&]{ (void)writer.knn("right"); });
        reject([&]{ writer.remove(0); });
        reject([&]{ writer.allocate_label(); });
        require(store.read().entries.empty(),"pending rows published early");
        // Close without publication, preserving the encoded queue and OBN.
    }
    exact_obn(name,2);
    require(store.read().entries.empty(),"destructor implicitly published batch");
    OffsetFile older_mapping(name+".obn",0,true);
    const auto original=older_mapping.get(0);
    // A deliberately tiny HNSW maximum must not cap HARE's labels.
    cfg.max_elements=1;
    {
        BertIndex writer(model,cfg,name,resume(3));
        require(writer.pending_vectors()==2 && writer.label_count()==2,
                "restart did not recover pending labels");
        require(writer.append("right field")==2 && writer.get_sentence_id(2)==43,
                "auto SID/label did not resume");
        exact_obn(name,3);
        reject([&]{ writer.append("too many",44); });
        require(writer.pending_vectors()==3 && writer.label_count()==3,"batch budget");
        writer.flush();
        require(writer.size()==3 && writer.pending_vectors()==0 &&
                writer.label_count()==3 && store.read().generation==2,"flush");
        writer.save();
        writer.flush_deferred();
        require(store.read().generation==2,"repeat flush changed generation");
        reject([&]{ writer.append("closed",44); });
        reject([&]{ BertIndex competing(model,cfg,name,fresh(1,"seg-dq-next")); });
        require(!std::filesystem::exists(name+".hix"),"graph created by HARE");
    }
    exact_obn(name,3);
    require(same(older_mapping.get(0),original),"old mapping changed after growth/close");
    const auto old=view(store,name,3);
    BertIndex old_reader(model,cfg,name,BertIndex::HareReadOnly{old});
    require(old_reader.knn("right")[0].label==2 &&
            old_reader.reconstruct_sentence(42)==text,"published retrieval");

    {
        BertIndex writer(model,cfg,name,fresh(2,"seg-dq-next"));
        require(writer.label_count()==3 && writer.size()==3,"next batch label continuation");
        require(writer.append("right second",99,12)==3,"next label");
        require(writer.append("left final",100)==4,"last label");
        exact_obn(name,5);
        writer.flush();
    }
    exact_obn(name,5);
    require(same(older_mapping.get(0),original),"old OBN mapping lost after writer close");
    const auto current=view(store,name,5);
    BertIndex reader(model,cfg,name,BertIndex::HareReadOnly{current});
    require(current->size()==5 && old->size()==3 &&
            old_reader.get_text_by_label(3).empty() &&
            reader.get_text_by_label(3)=="right second","old/new generation source retrieval");
    require(store.read().generation==3 && !std::filesystem::exists(name+".hix"),
            "unexpected graph or generation");
    reject([&]{ (void)BertIndex::unlink(name); });

    // A pending queue with a changed OBN slot is not safely replayable.
    {
        BertIndex writer(model,cfg,name,fresh(1,"seg-dq-pending"));
        require(writer.append("right pending",101)==5,"pending label");
    }
    exact_obn(name,6);
    OffsetEntry saved{};
    {
        OffsetFile edit(name+".obn",0,false,true);
        saved=edit.get(5);
        auto wrong=saved; wrong.sid++;
        edit.set(5,wrong);
        edit.sync();
    }
    reject([&]{ BertIndex inconsistent(model,cfg,name,resume(1)); });
    require(store.read().generation==3,"mismatched pending row published");
    {
        OffsetFile edit(name+".obn",0,false,true);
        edit.set(5,saved);
        edit.sync();
    }
    {
        BertIndex recovered(model,cfg,name,resume(1));
        require(recovered.pending_vectors()==1 && recovered.label_count()==6,"pending recovery");
        recovered.flush();
    }
    exact_obn(name,6);
    require(store.read().generation==4 && view(store,name,6)->size()==6,
            "recovered generation");

    const auto all=[](size_t,const OffsetEntry&){return true;};
    const auto before=pin_at(store,6);
    const auto old_view=view(store,name,6);
    BertIndex prior(model,cfg,name,BertIndex::HareReadOnly{old_view});
    {
        BertIndex writer(model,cfg,name,fresh(2,"seg-dq-recycle"));
        writer.remove(0);
        writer.remove(0); // idempotent; not two free-list entries
        writer.remove(4);
        require(writer.size()==4 && writer.label_count()==6,"cleared slot accounting");
        require(writer.append("right recycled",10000)==0,"free-list front not reused");
        require(writer.pending_vectors()==1 && writer.size()==4 &&
                writer.label_count()==6,"recycled pending accounting");
        exact_obn(name,6);
        reject([&]{ writer.remove(0); });
        reject([&]{ writer.remove(6); });
        const auto during=writer.capture_hare_view(before,all);
        require(during->size()==4 && !during->find_offset(0) && !during->find_offset(4),
                "uncommitted replacement or deleted slot exposed");
        const auto external=independent(name,before,2);
        require(external->size()==4 && !external->find_offset(0) &&
                !external->find_offset(4),"independent capture exposed a pending label");
        reject([&]{ (void)independent(name,before,0); });
        child_check([&]{
            const auto v=independent(name,before,2);
            require(v->size()==4 && !v->find_offset(0) &&
                    !v->find_offset(4),"child capture while owner active");
        });
        {
            // A capture must not observe a half-updated queue/OBN pair.
            const hnswlib::hare::detail::SourceStateLock updating(root,
                hnswlib::hare::detail::SourceStateLock::Mode::Exclusive);
            child_check([&]{
                bool busy=false;
                try { (void)independent(name,before,2); }
                catch (const std::system_error& e) {
                    busy=e.code().value()==EWOULDBLOCK || e.code().value()==EAGAIN;
                }
                require(busy,"reader did not refuse busy source state");
            });
            // A previously captured reader needs no source-state lock.
            require(external->size()==4 && external->search(
                MockEmbedder::make("right"),{1,1}).size()==1,"pinned search blocked");
        }
        require(independent(name,before,2)->size()==4,"source lock not released");
        require(prior.get_text_by_label(0)=="left alpha beta gamma",
                "old view re-resolved recycled label");
    }
    {
        BertIndex writer(model,cfg,name,resume(2));
        require(writer.size()==4 && writer.pending_vectors()==1 &&
                writer.label_count()==6,"restart of recycled and free slots");
        require(writer.append("left recycled",10001)==4,"free slot not recovered");
        exact_obn(name,6);
        writer.flush();
        require(writer.size()==6 && writer.pending_vectors()==0 &&
                writer.label_count()==6,"recycled publication live count");
        const auto now=pin_at(store,8);
        reject([&]{ (void)writer.capture_hare_view(before,all); });
        const auto visible=writer.capture_hare_view(now,all);
        reject([&]{ (void)independent(name,before,2); });
        require(independent(name,now,0)->size()==6,
                "independent capture after committed queue cleanup");
        BertIndex reader(model,cfg,name,BertIndex::HareReadOnly{visible});
        require(reader.get_text_by_label(0)=="right recycled" &&
                reader.get_text_by_label(4)=="left recycled" &&
                reader.size()==6 && prior.get_text_by_label(0)=="left alpha beta gamma",
                "published recycled label association");
    }
    require(store.read().generation==5,"recycled manifest generation");
    {
        BertIndex writer(model,cfg,name,fresh(0,"seg-dq-delete-only"));
        writer.remove(4); // highest SID, but retain historical high water
        writer.flush();
        require(writer.size()==5 && writer.label_count()==6,"delete-only flush");
        require(writer.capture_hare_view(pin_at(store,8),all)->size()==5,
                "delete-only visibility");
    }
    exact_obn(name,6);
    require(store.read().generation==5,"delete-only flush rewrote manifest");
    {
        BertIndex writer(model,cfg,name,fresh(1,"seg-dq-auto-sid"));
        require(writer.size()==5 && writer.label_count()==6,"deleted slot reopen");
        require(writer.append("right auto")==4 && writer.get_sentence_id(4)==10002,
                "recycling regressed automatic SID high water");
        writer.flush();
    }
    exact_obn(name,6);
    require(store.read().generation==6 && view(store,name,9)->size()==6,
            "recovered high-water generation");

    // Reconstruct the interruption state after writing a queued
    // replacement and overwriting a cleared OBN with IDENTICAL metadata
    // (as can occur in an external source backend). No new identity.
    OffsetEntry identical{};
    {
        OffsetFile offsets(name+".obn",0,true);
        identical=offsets.get(2);
    }
    const auto replacement=MockEmbedder::make("left changed vector");
    {
        DurableAppend pending(root,width,bound_metadata_bytes,"seg-dq-identical");
        pending.append(replacement,2,identical);
        pending.sync();
    }
    const auto identical_base=pin_at(store,9);
    {
        const auto v=independent(name,identical_base,1);
        require(v->size()==5 && !v->find_offset(2),
                "independent capture missed identical-coordinate pending replacement");
        const auto queue=std::filesystem::path(root)/".hare-pending-seg-dq-identical";
        // Full pending-record checksum must be checked, not just label bytes.
        {
            std::fstream f(queue,std::ios::in|std::ios::out|std::ios::binary);
            require(bool(f),"open pending corruption fixture");
            f.seekg(-1,std::ios::end);
            char last=0;
            f.read(&last,1);
            require(bool(f),"read pending checksum");
            f.seekp(-1,std::ios::end);
            const char changed=last^1;
            f.write(&changed,1);
            f.flush();
            require(bool(f),"corrupt pending checksum");
            reject([&]{ (void)independent(name,identical_base,1); });
            f.seekp(-1,std::ios::end);
            f.write(&last,1);
            f.flush();
            require(bool(f),"restore pending checksum");
        }
        require(independent(name,identical_base,1)->size()==5,"restored pending inspection");
    }
    {
        BertIndex writer(model,cfg,name,resume(1));
        require(writer.size()==5 && writer.pending_vectors()==1 &&
                writer.label_count()==6,"identical pending replacement count");
        const auto masked=writer.capture_hare_view(identical_base,all);
        require(masked->size()==5 && !masked->find_offset(2),
                "identical metadata exposed superseded vector");
    }
    // Simulate process death after the manifest commit but before the
    // pending file's removal. The writer must not count this slot twice.
    {
        auto numerical=std::make_shared<const MemoryIndex>(spec,replacement);
        BoundSegment segment(numerical,{identical},{2});
        segment.publish_bundle(std::filesystem::path(root)/"seg-dq-identical");
        require(store.commit_pending("seg-dq-identical",stride,bound_metadata_bytes).generation==7,
                "interrupted commit fixture");
    }
    {
        BertIndex writer(model,cfg,name,resume(1));
        require(writer.size()==6 && writer.pending_vectors()==1 &&
                writer.label_count()==6,"already committed recycled slot counted twice");
        const auto committed=pin_at(store,10);
        const auto visible=writer.capture_hare_view(committed,all);
        const auto independent_committed=independent(name,committed,1);
        require(independent_committed->size()==6 &&
                independent_committed->visibility().back()[0]==1,
                "independent capture hid already-committed pending label");
        require(visible->size()==6 && visible->find_offset(2) &&
                same(*visible->find_offset(2),identical) &&
                visible->visibility().back()[0]==1,"committed replacement not visible");
        writer.flush();
        require(writer.size()==6 && writer.pending_vectors()==0 &&
                store.read().generation==7,"committed recycling replay duplicated rows");
    }
    exact_obn(name,6);

    // Metadata-only traversal binds to the manifest descriptor, not just
    // a locally self-consistent companion. No numerical admission needed.
    const auto active=store.read();
    size_t visited=0;
    store.visit_metadata(active,[&](size_t label,const OffsetEntry&) {
        require(label<6,"historical metadata label");
        ++visited;
    });
    require(visited==10,"metadata-only historical row count");
    auto bad=active;
    bad.entries[0].metadata_checksum^=1;
    reject([&]{ store.visit_metadata(bad,[](size_t,const OffsetEntry&){}); });

    // Reproduce a manifest change during capture (ordinary unfiltered
    // consolidation is independent of the source-state lock).
    const auto premerge=pin_at(store,10);
    const auto merged=BoundSegment::merge_segments(premerge->segments(),10*stride);
    merged.publish_bundle(std::filesystem::path(root)/"seg-capture-merge");
    bool changed=false;
    reject([&]{
        (void)BertIndex::capture_hare_view(name,premerge,0,0,
            [&](size_t,const OffsetEntry&){
                if (!changed) {
                    const auto next=store.replace_prefix(premerge->manifest(),
                        premerge->segments().size(),"seg-capture-merge",
                        10*stride,10*bound_metadata_bytes);
                    require(bool(next),"concurrent consolidation fixture");
                    changed=true;
                }
                return true;
            });
    });
    require(changed && store.read().generation==8,"capture missed manifest change");
    require(independent(name,pin_at(store,10),0)->size()==6,
            "capture retry after consolidation");
}
}
int main() {
    try {
        audit();
        std::cout << "HARE BertIndex writer: grow-only OBN, recycled slots, recovery, independent source capture and old readers passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE BertIndex writer: " << e.what() << '\n';
        return 1;
    }
}
