// Explicit append-only BertIndex route; model-free and graph-free.
#include "BertIndex.hpp"
#include "hnswlib/hare/hare_source_view.h"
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
std::shared_ptr<const SourceView> view(ManifestStore& store,const std::string& name,size_t n) {
    auto pin=std::shared_ptr<const PinnedGeneration>(new PinnedGeneration(
        store.pin(n*stride,n*bound_metadata_bytes,ResidencyPolicy::Pageable,
                  ValidationPolicy::Full)));
    OffsetFile offsets(name+".obn",0,true);
    return std::make_shared<const SourceView>(pin,[&](size_t label,const OffsetEntry& e) {
        OffsetEntry current{};
        return offsets.try_get(label,current) && current.is_valid() && same(current,e);
    });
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
}
}
int main() {
    try {
        audit();
        std::cout << "HARE BertIndex writer: exact grow-only OBN, no HNSW capacity reservation, chunking, encoded recovery, publication and old readers passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE BertIndex writer: " << e.what() << '\n';
        return 1;
    }
}
