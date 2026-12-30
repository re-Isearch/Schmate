// Reuse existing OBN and source-store contracts without an embedding model.
#include "hnswlib/hare/hare_source_view.h"
#include "SentenceStore.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace {
using namespace hnswlib::hare;
constexpr IndexSpec spec{32,6,42};
constexpr size_t stride=32/8+16+32*6/8;
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid source view operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"hare-source-test-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path,ec);
    }
};
bool same(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
           a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
OffsetEntry add(SentenceStore& source,int64_t sid,uint32_t span,uint32_t start,
                uint32_t end,std::string_view text) {
    const auto file=source.append(text);
    require(file>=0,"source write failed");
    return {sid,file,file+static_cast<int64_t>(text.size()),start,end,span};
}
void publish(ManifestStore& store,const std::string& name,
             std::vector<OffsetEntry> entries,std::vector<size_t> labels) {
    std::vector<float> rows(entries.size()*spec.dimension,0.25f);
    auto index=std::make_shared<const MemoryIndex>(spec,rows);
    BoundSegment segment(std::move(index),std::move(entries),std::move(labels));
    store.publish_append(name,segment);
}
std::shared_ptr<const PinnedGeneration> pin(ManifestStore& store,size_t rows) {
    return std::shared_ptr<const PinnedGeneration>(new PinnedGeneration(
        store.pin(rows*stride,rows*bound_metadata_bytes,ResidencyPolicy::Pageable)));
}
std::shared_ptr<const PinnedGeneration> refresh(ManifestStore& store,
                              const PinnedGeneration& previous,size_t rows) {
    return std::shared_ptr<const PinnedGeneration>(new PinnedGeneration(
        store.refresh(previous,rows*stride,rows*bound_metadata_bytes)));
}

// The IB-like backend owns source retrieval and ignores local file
// coordinates. It gets an exact field once for all matching chunks.
class ExternalStore final : public SentenceStore {
public:
    size_t gets=0,reconstructions=0;
    bool empty=false,include_text=true;
    std::string_view backend_id() const noexcept override { return "test-external"; }
    bool include_search_text() const noexcept override { return include_text; }
    bool open(StoreOpenMode) override { return true; }
    void close() override {}
    int64_t append(std::string_view) override { throw std::logic_error("unexpected write"); }
    int64_t append_from(SentenceStore&) override { throw std::logic_error("unexpected merge"); }
    std::string get(const OffsetEntry&) override {
        ++gets;
        return empty?"":"external content";
    }
    std::string get_source(int64_t sid,const std::vector<OffsetEntry>& chunks) override {
        ++reconstructions;
        require(sid==42 && chunks.size()==2,"external source not complete");
        for (const auto& e : chunks)
            require(e.sid==sid && e.span==0,"mixed external field coordinates");
        return "complete field";
    }
    size_t size() const override { return 0; }
    void flush() override {}
};

void audit() {
    const TempDir tmp;
    ManifestStore store(tmp.path);
    store.initialize(spec);
    const auto empty=pin(store,0);
    const auto all=[](size_t,const OffsetEntry&){return true;};
    const std::vector<float> q(spec.dimension,0.25f);
    require(empty->latest_label_masks().empty(),"empty immutable latest mask");
    SourceView virgin(empty,all);
    require(virgin.size()==0 && virgin.search(q,{1,1}).empty(),"empty manifest search");
    const size_t absent[]{999};
    const auto virgin_filtered=virgin.without_labels(absent);
    require(virgin_filtered->size()==0 && virgin_filtered->search(q,{1,1}).empty(),
            "empty generation deletion feedback");
    reject([&]{ SourceView invalid({},all); });
    reject([&]{ SourceView invalid(empty,{}); });
    reject([&]{ (void)virgin.search(q,{2,1}); });
    reject([&]{ (void)virgin.search(std::span<const float>(q).first(31),{1,1}); });
    auto nan=q;
    nan[0]=std::numeric_limits<float>::quiet_NaN();
    reject([&]{ (void)virgin.search(nan,{1,1}); });

    auto source=SentenceStoreFactory::CreateFileStore((tmp.path/"source.txt").string(),
                                                      StoreOpenMode::Create);
    OffsetFile obn((tmp.path/"source.obn").string(),64);
    const auto a=add(*source,42,0,0,3,"alpha beta gamma");
    const auto b=add(*source,42,0,2,4,"gamma delta");
    const auto c=add(*source,42,99,0,2,"other field");
    const auto deleted=add(*source,88,10,0,1,"deleted");
    source->flush();
    // Distinct labels sharing SID/span represent distinct chunks.
    obn.set(7,a); obn.set(11,b); obn.set(13,c); obn.set(21,deleted);
    publish(store,"seg-a",{a,b,c,deleted},{7,11,13,21});
    const auto first=pin(store,4);
    std::unordered_map<size_t,size_t> calls;
    const auto visible=[&](size_t label,const OffsetEntry& e) {
        ++calls[label];
        const auto current=obn.get(label);
        return label!=21 && current.is_valid() && same(current,e);
    };
    SourceView old(first,visible);
    require(old.size()==3 && calls.size()==4 && calls[7]==1,"initial visibility snapshot");
    require(old.find_labels_by_sid(42)==std::vector<size_t>({7,11,13}) &&
            old.find_labels_by_sid(42,0)==std::vector<size_t>({7,11}),
            "label/SID/span lookup");
    require(old.get_text_by_label(7,*source)=="alpha beta gamma" &&
            old.get_text_by_label(21,*source).empty() &&
            old.get_text_by_label(999,*source).empty(),"label source lookup");
    require(old.reconstruct_source(42,0,*source)=="alpha beta gamma delta" &&
            old.reconstruct_source(42,99,*source)=="other field" &&
            old.reconstruct_source(42,9,*source).empty(),"existing chunk reconstruction");
    reject([&]{ (void)old.reconstruct_source(42,*source); });
    require(old.reconstruct_source(999,*source).empty(),"missing SID reconstruction");
    ExternalStore external;
    require(old.reconstruct_source(42,0,external)=="complete field" &&
            external.reconstructions==1 && external.gets==0,"external reconstruction contract");
    const auto score=[](float d){return 1.0f/(1.0f+std::max(0.0f,d));};
    const auto raw=old.search(q,{3,3});
    const auto results=old.search_results(q,{3,3},*source,score,9);
    require(results.size()==3 && raw.size()==3,"public result count");
    for (size_t i=0;i<results.size();++i) {
        const auto& r=results[i];
        const auto& e=raw[i].offset;
        require(r.label==raw[i].label && r.sentence_id==e.sid &&
                r.span==int32_t(e.span) && r.file_start==e.file_start &&
                r.file_end==e.file_end && r.token_start==int(e.start_tok) &&
                r.token_end==int(e.end_tok) && r.shard==9 &&
                r.score==score(raw[i].hit.distance) && r.text==source->get(e),
                "public SearchResult association");
    }
    external.empty=true;
    require(old.search_results(q,{2,2},external,score).empty() && external.gets==2,
            "empty source result policy");
    reject([&]{ (void)old.search_results(q,{1,1},*source,{}); });
    reject([&]{ (void)old.search_results(q,{1,1},*source,[](float){
        return std::numeric_limits<float>::infinity(); }); });
    require(calls[7]==1,"search re-evaluated source visibility");

    // Retain already refined C candidates; test deletion before reading
    // text, count only the selected k, and do not exceed C when all die.
    external.empty=false;
    external.gets=0;
    std::vector<size_t> checked;
    const auto filtered=old.search_filtered_results(q,{2,3},external,score,
        [&](size_t label,const OffsetEntry& e) {
            checked.push_back(label);
            require(same(e,obn.get(label)),"filter did not see pinned coordinates");
            return label!=7;
        },9);
    require(checked==std::vector<size_t>({7,11,13}) && external.gets==2 &&
            filtered.size()==2 && filtered[0].label==11 && filtered[1].label==13 &&
            filtered[0].shard==9 && filtered[0].sentence_id==42,
            "retained candidates did not replace deleted hit before text read");
    checked.clear();
    external.gets=0;
    const auto exhausted=old.search_filtered_results(q,{1,2},external,score,
        [&](size_t label,const OffsetEntry&) { checked.push_back(label); return false; });
    require(exhausted.empty() && checked==std::vector<size_t>({7,11}) &&
            external.gets==0,"filter exceeded C or fetched deleted text");
    external.empty=true;
    external.gets=0;
    require(old.search_filtered_results(q,{1,3},external,score,all).empty() &&
            external.gets==1,"filter changed empty-source omission semantics");
    external.empty=false;
    reject([&]{(void)old.search_filtered_results(q,{2,1},external,score,all);});
    reject([&]{(void)old.search_filtered_results(q,{1,3},external,score,{});});
    reject([&]{(void)old.search_filtered_results(q,{1,3},external,{},all);});
    const auto clean=old.search_filtered_results(q,{2,3},*source,score,all);
    const auto normal=old.search_results(q,{2,3},*source,score);
    require(clean.size()==2 && normal.size()==2 &&
            clean[0].label==normal[0].label && clean[1].label==normal[1].label &&
            clean[0].score==normal[0].score && clean[1].score==normal[1].score &&
            old.size()==3 && calls[7]==1,"filter changed clean retrieval or cached view");

    // A live heap can replenish its coarse budget even when C is smaller
    // than the prefix of dead rows. Here all rows tie, so callback order
    // and early heap rejection can be asserted exactly.
    checked.clear();
    external.gets=0;
    const auto competitive=old.search_competitive_results(q,{1,1},external,score,
        [&](size_t label,const OffsetEntry& e) {
            require(same(e,obn.get(label)),"competitive filter did not see pinned coordinates");
            checked.push_back(label);
            return label!=7;
        },9);
    require(checked==std::vector<size_t>({7,11}) && external.gets==1 &&
            competitive.size()==1 && competitive.front().label==11 &&
            competitive.front().shard==9,"competitive filter did not replenish C");
    checked.clear();
    external.gets=0;
    require(old.search_competitive_results(q,{1,1},external,score,
        [&](size_t label,const OffsetEntry&) { checked.push_back(label); return false; }).empty() &&
        checked==std::vector<size_t>({7,11,13}) && external.gets==0,
        "all-dead competitive filter did not terminate without text reads");
    require(virgin.search_competitive_results(q,{1,1},external,score,
        [](size_t,const OffsetEntry&)->bool {throw std::logic_error("empty pin predicate");}).empty(),
        "empty pin competitive search");
    reject([&]{(void)old.search_competitive_results(q,{1,1},external,score,{});});
    reject([&]{(void)virgin.search_competitive_results(q,{2,1},external,score,all);});
    const auto competitive_clean=old.search_competitive_results(q,{2,3},*source,score,all);
    require(competitive_clean.size()==normal.size() &&
        competitive_clean[0].label==normal[0].label && competitive_clean[1].label==normal[1].label &&
        competitive_clean[0].score==normal[0].score && competitive_clean[1].score==normal[1].score &&
        old.size()==3 && calls[7]==1,"competitive filter changed captured view");

    // Coordinate-only hosts must not read passages during any search
    // strategy, including when a source read would be empty. Preserve
    // score, order and all public coordinates; explicit retrieval still
    // delegates to the source backend.
    external.include_text=false;
    external.empty=true;
    external.gets=0;
    const auto coordinates=old.search_results(q,{3,3},external,score,9);
    require(coordinates.size()==results.size() && external.gets==0,
            "coordinate-only search fetched text or suppressed hits");
    for (size_t i=0;i<results.size();++i) {
        const auto& a=coordinates[i];
        const auto& b=results[i];
        require(a.label==b.label && a.score==b.score &&
                a.sentence_id==b.sentence_id && a.span==b.span &&
                a.file_start==b.file_start && a.file_end==b.file_end &&
                a.token_start==b.token_start && a.token_end==b.token_end &&
                a.shard==b.shard && a.text.empty(),"coordinate-only result changed metadata");
    }
    const auto live=[](size_t label,const OffsetEntry&){return label!=7;};
    const auto coord_retained=old.search_filtered_results(q,{2,3},external,score,live,9);
    const auto coord_heap=old.search_competitive_results(q,{2,3},external,score,live,9);
    require(coord_retained.size()==2 && coord_heap.size()==2 && external.gets==0,
            "coordinate-only filtered search fetched source text");
    for (size_t i=0;i<coord_retained.size();++i)
        require(coord_retained[i].label==filtered[i].label &&
                coord_heap[i].label==filtered[i].label &&
                coord_retained[i].score==filtered[i].score &&
                coord_heap[i].score==filtered[i].score &&
                coord_retained[i].text.empty() && coord_heap[i].text.empty(),
                "coordinate-only filtered ordering/score");
    external.empty=false;
    require(old.get_text_by_label(7,external)=="external content" &&
            external.gets==1,"coordinate policy disabled explicit retrieval");
    require(old.reconstruct_source(42,0,external)=="complete field" &&
            external.reconstructions==2,"coordinate policy disabled reconstruction");
    external.include_text=true;

    // Model the bridge discovering a deleted record only in its hits.
    // With C=1, suppression must happen BEFORE global selection so the
    // next hit can be returned instead of repeatedly selecting label 7.
    const auto first_hit=old.search_results(q,{1,1},*source,score);
    require(first_hit.size()==1 && first_hit[0].label==7,"feedback fixture first hit");
    const size_t discovered[]{first_hit[0].label,7,21,999};
    const auto retry=old.without_labels(discovered);
    require(&retry->pin()==&old.pin() && retry->size()==2 &&
            old.size()-retry->size()==1 && old.size()==3 &&
            !retry->find_offset(7),"lazy deletion mask or progress");
    const auto second_hit=retry->search_results(q,{1,1},*source,score);
    require(second_hit.size()==1 && second_hit[0].label==11,
            "lazy deletion consumed candidate budget on retry");
    require(retry->without_labels(discovered)->size()==retry->size(),
            "duplicate/unknown feedback falsely reported progress");
    const size_t rest[]{11,13};
    const auto none=retry->without_labels(rest);
    require(none->size()==0 && none->search(q,{1,1}).empty(),
            "all-hit suppression did not terminate");
    require(old.search(q,{1,1})[0].label==7 &&
            same(obn.get(7),a) && calls[7]==1,
            "deletion feedback changed original pin, OBN or predicate");
    // A fresh capture can reflect restoration by the authoritative source.
    const SourceView restored(first,visible);
    require(restored.size()==3 && restored.search(q,{1,1})[0].label==7,
            "fresh source capture inherited local suppression");

    // Recycle label 7 in the real OBN. Old pinned readers must still fetch
    // their previous chunk by copied coordinates, never the current slot.
    const auto replacement=add(*source,99,20,0,2,"new source");
    const auto other=add(*source,101,20,0,2,"new field");
    source->flush();
    obn.set(7,replacement); obn.set(25,other); obn.set(21,{});
    publish(store,"seg-b",{replacement,other},{7,25});
    const auto next=refresh(store,*first,6);
    require(next->segments()[0]==first->segments()[0],"refresh reopened old bundle");
    // First use of a new pin from two independent readers. Their
    // immutable newest-slot claims must share the same cached words.
    auto mask_a=std::async(std::launch::async,[&]{return &next->latest_label_masks();});
    auto mask_b=std::async(std::launch::async,[&]{return &next->latest_label_masks();});
    const auto* cached=mask_a.get();
    require(cached==mask_b.get() &&
            *cached==BoundSegment::current_label_masks(next->segments()) &&
            cached!=&first->latest_label_masks(),"immutable pin mask sharing");
    const auto original_words=*cached;
    calls.clear();
    SourceView current(next,visible);
    require(calls.size()==5 && calls[7]==1 && current.size()==4,
            "predicate evaluated superseded incarnation");
    require(current.get_text_by_label(7,*source)=="new source" &&
            old.get_text_by_label(7,*source)=="alpha beta gamma","recycled slot rebound old hit");
    require(current.find_labels_by_sid(42,0)==std::vector<size_t>{11} &&
            current.find_labels_by_sid(99,20)==std::vector<size_t>{7},
            "recycled label metadata lookup");
    // The retained shortlist must likewise never expose the predecessor
    // when the query-local predicate rejects the current occupant.
    const auto local=current.search_filtered_results(q,{4,4},*source,score,
        [&](size_t label,const OffsetEntry& e) {
            if (label==7) require(same(e,replacement),"filter saw superseded coordinates");
            return label!=7;
        });
    require(local.size()==3 &&
            std::none_of(local.begin(),local.end(),[](const SearchResult& h){return h.label==7;}) &&
            current.find_offset(7) && old.find_offset(7),
            "retained filter resurrected predecessor or mutated pin");
    const auto competitive_local=current.search_competitive_results(q,{4,4},*source,score,
        [&](size_t label,const OffsetEntry& e) {
            if (label==7) require(same(e,replacement),"competitive filter saw superseded coordinates");
            return label!=7;
        });
    require(competitive_local.size()==3 &&
            std::none_of(competitive_local.begin(),competitive_local.end(),
                         [](const SearchResult& h){return h.label==7;}) &&
            current.find_offset(7) && old.find_offset(7),
            "competitive filter resurrected predecessor or mutated pin");
    // The local feedback must also hide a recycled current occupant
    // without uncovering the old row of the same label in an older segment.
    const size_t recycled_deleted[]{7};
    const auto retry_current=current.without_labels(recycled_deleted);
    require(retry_current->size()==3 && !retry_current->find_offset(7) &&
            retry_current->search(q,{1,1})[0].label==11 &&
            current.find_offset(7) && old.find_offset(7) &&
            same(obn.get(7),replacement) && calls[7]==1,
            "lazy suppression resurrected a predecessor or mutated source");
    // Suppress current label 7 without exposing its predecessor. Current
    // and old views retain independent visibility snapshots.
    obn.set(7,{});
    SourceView removed(next,visible);
    require(removed.size()==3 && !removed.find_offset(7) &&
            removed.search(q,{1,1})[0].label==11,"deleted newest slot resurrected predecessor");
    require(current.get_text_by_label(7,*source)=="new source",
            "source mutation changed captured visibility");
    require(&next->latest_label_masks()==cached && *cached==original_words,
            "source predicates or deletion feedback changed immutable mask");
    auto read_old=std::async(std::launch::async,[&]{
        return old.reconstruct_source(42,0,*source); });
    auto read_now=std::async(std::launch::async,[&]{
        return current.get_text_by_label(7,*source); });
    require(read_old.get()=="alpha beta gamma delta" && read_now.get()=="new source",
            "concurrent pinned source retrieval");

    // An unfiltered prefix consolidation must leave the source selection
    // and label semantics unchanged. No source bytes are rewritten.
    const auto merged=BoundSegment::merge_segments(next->segments(),6*stride);
    merged.publish_bundle(tmp.path/"seg-merged");
    require(bool(store.replace_prefix(next->manifest(),2,"seg-merged",
                                      6*stride,6*bound_metadata_bytes)),
            "source view merge publication");
    const auto consolidated=refresh(store,*next,6);
    SourceView after(consolidated,visible);
    require(after.size()==removed.size() && !after.find_offset(7) &&
            after.find_labels_by_sid(42)==removed.find_labels_by_sid(42) &&
            after.get_text_by_label(25,*source)=="new field","merge changed source view");

    // Public coordinates are narrower than OffsetEntry. Preserve raw
    // access but refuse silent overflow when forming a SearchResult.
    const auto wide=OffsetEntry{600,0,1,UINT32_MAX,UINT32_MAX,UINT32_MAX};
    publish(store,"seg-wide",{wide},{60});
    const auto final=refresh(store,*consolidated,7);
    SourceView narrow(final,[](size_t label,const OffsetEntry&){return label==60;});
    require(narrow.search(q,{1,1})[0].offset.span==UINT32_MAX,"wide raw span");
    reject([&]{ (void)narrow.search_results(q,{1,1},external,score); });
}

} // namespace

int main() {
    try {
        audit();
        std::cout << "HARE source view: OBN label recycling, cached visibility, lazy deletion retry, public results, reconstruction and pinned readers passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "HARE source view test: " << e.what() << '\n';
        return 1;
    }
}
