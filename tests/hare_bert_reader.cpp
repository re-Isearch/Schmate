// Explicit, read-only HARE route through the actual BertIndex API.
#include "BertIndex.hpp"
#include "hnswlib/hare/hare_source_view.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace hnswlib;
using namespace hnswlib::hare;

namespace {
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("unsupported HARE reader operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-bert-test-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path,ec);
    }
};
struct MockEmbedder final : SBertGGML {
    size_t calls=0;
    std::string last;
    MockEmbedder() : SBertGGML(size_t(32)) { name="e5-fixture"; arch="bert"; }
    static std::vector<float> make(const std::string& text) {
        const float sign=text.find("right")!=std::string::npos?1.0f:-1.0f;
        std::vector<float> x(32,0.015625f);
        x[0]=sign;
        return x;
    }
    std::vector<float> encode_text(const std::string& text,bool=false) override {
        ++calls; last=text; return make(text);
    }
};
bool same(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
           a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
void audit() {
    const TempDir tmp;
    const auto name=(tmp.path/"index").string();
    const auto root=tmp.path/"bundles";
    std::filesystem::create_directory(root);
    const IndexSpec spec{32,6,42};
    ManifestStore store(root);
    store.initialize(spec);
    std::vector<OffsetEntry> metadata;
    const std::vector<size_t> labels{7,11,13,21};
    const std::vector<std::string> texts{"left alpha beta","beta gamma left",
                                          "right field","right deleted"};
    std::vector<float> rows;
    {
        auto source=SentenceStoreFactory::CreateFileStore(name+".txt");
        OffsetFile offsets(name+".obn",32);
        for (size_t i=0;i<texts.size();++i) {
            const auto start=source->append(texts[i]);
            require(start>=0,"source write");
            OffsetEntry e{i<2?42:int64_t(99+i),start,
                start+int64_t(texts[i].size()),i==1?2u:0u,i==1?5u:3u,20};
            metadata.push_back(e);
            offsets.set(labels[i],e);
            auto vec=MockEmbedder::make("passage: "+texts[i]);
            rows.insert(rows.end(),vec.begin(),vec.end());
        }
        // Existing OBN is authoritative for the deleted slot.
        offsets.set(21,{});
        source->flush();
        offsets.flush();
    }
    auto numerical=std::make_shared<const MemoryIndex>(spec,rows);
    BoundSegment segment(numerical,metadata,labels);
    store.publish_append("seg-a",segment);
    auto pin=std::shared_ptr<const PinnedGeneration>(new PinnedGeneration(
        store.pin(numerical->payload_bytes(),labels.size()*bound_metadata_bytes,
                  ResidencyPolicy::Pageable)));
    std::shared_ptr<const SourceView> view;
    {
        OffsetFile offsets(name+".obn",0,true);
        view=std::make_shared<const SourceView>(pin,[&](size_t label,const OffsetEntry& e){
            OffsetEntry current{};
            return offsets.try_get(label,current) && current.is_valid() && same(current,e);
        });
    }
    MockEmbedder model;
    HnswConfig cfg;
    cfg.set_metric(Metric::L2);
    cfg.hare.residual=HareResidual::R6;
    cfg.hare.seed=42;
    cfg.hare.candidates=2;
    cfg.default_k=1;
    {
        BertIndex reader(model,cfg,name,BertIndex::HareReadOnly{view});
        require(reader.is_hare_reader() && !reader.graph_resident() &&
                reader.size()==3 && reader.label_count()==22 &&
                reader.pending_vectors()==0 && reader.model_ident().find(":HARE")!=std::string::npos,
                "HARE reader identity");
        const auto hits=reader.knn("right");
        require(model.calls==1 && model.last=="query: right","existing E5 query preprocessing");
        require(hits.size()==1 && hits[0].label==13 && hits[0].text=="right field" &&
                hits[0].sentence_id==101 && hits[0].span==20 &&
                std::isfinite(hits[0].score) && hits[0].score>=0 && hits[0].score<=1,
                "HARE public retrieval");
        const auto raw=view->search(MockEmbedder::make("query: right"),{1,2});
        const float score=1.0f/(1.0f+std::max(0.0f,raw[0].hit.distance));
        require(hits[0].score==score,"squared L2 public score");
        require(reader.search("right")[0].label==13 &&
                reader.find_labels_by_sid(42)==std::vector<size_t>({7,11}) &&
                reader.get_sentence_id(21)==-1 && reader.get_text_by_label(21).empty() &&
                reader.reconstruct_sentence(42)=="left alpha beta gamma left",
                "existing lookup and source reconstruction");
        require(reader.get_text(hits[0])=="right field" &&
                reader.get_text(hits[0],true)=="right field","result retrieval");
        auto foreign=hits[0]; foreign.sentence_id=42;
        require(reader.get_text(foreign).empty(),"foreign result rebound by label");
        require(reader.knn("").empty(),"empty text query");
        reject([&]{ (void)reader.knn("right",3); });
        reject([&]{ (void)reader.knn("right",1,100); });
        cfg.hare.search=HareSearch::Exhaustive;
        require(reader.knn("right",20).size()==3,"exhaustive candidate policy");
        cfg.hare.search=HareSearch::TwoStage;
        cfg.hare.seed=43;
        reject([&]{ (void)reader.knn("right"); });
        cfg.hare.seed=42;
        cfg.default_search_mode=SearchModes::Radius;
        reject([&]{ (void)reader.search("right"); });
        cfg.default_search_mode=SearchModes::Knn;
        reject([&]{ (void)reader.radius("right"); });
        reject([&]{ (void)reader.relative("right"); });
        reject([&]{ (void)reader.adaptive("right"); });
        reject([&]{ (void)reader.epsilon_search("right"); });
        reject([&]{ reader.append("write",900); });
        reject([&]{ reader.append("write"); });
        reject([&]{ reader.remove(13); });
        reject([&]{ reader.undelete(21,metadata[3]); });
        reject([&]{ reader.removeDeletedElements([](size_t){return true;}); });
        reject([&]{ reader.allocate_label(); });
        reject([&]{ reader.clear(); });
        reject([&]{ reader.save(); });
        reject([&]{ reader.flush(); });
        reject([&]{ reader.set_insertion_policy(InsertionPolicy::Deferred); });
        require(reader.get_raw_data(13)==nullptr,"graph pointer exposed");
    }
    require(!std::filesystem::exists(name+".hix") &&
            store.read().generation==2,"read-only HARE created graph or changed manifest");
    reject([&]{ BertIndex invalid(model,cfg,name,BertIndex::HareReadOnly{}); });
    reject([&]{ BertIndex missing(model,cfg,name+"-missing",BertIndex::HareReadOnly{view}); });
    require(!std::filesystem::exists(name+"-missing.txt"),"missing source created");
    cfg.set_metric(Metric::IP);
    reject([&]{ BertIndex wrong(model,cfg,name,BertIndex::HareReadOnly{view}); });
    cfg.set_metric(Metric::L2);
    cfg.hare.residual=HareResidual::R4;
    reject([&]{ BertIndex wrong(model,cfg,name,BertIndex::HareReadOnly{view}); });
    // Ordinary constructor is unchanged and does not infer a graphless
    // backend merely because a HARE manifest exists nearby.
    HnswConfig normal;
    normal.set_metric(Metric::L2);
    normal.max_elements=32;
    normal.lock_on_append=false;
    {
        BertIndex hnsw(model,normal,(tmp.path/"ordinary").string());
        require(!hnsw.is_hare_reader(),"ordinary constructor selected HARE");
    }
}
}
int main() {
    try {
        audit();
        std::cout << "HARE BertIndex reader: explicit opt-in, existing text encoding and results, visibility, reconstruction, config checks and graph-only refusal passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE BertIndex reader: " << e.what() << '\n';
        return 1;
    }
}
