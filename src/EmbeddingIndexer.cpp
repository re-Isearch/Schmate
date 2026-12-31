/*
This is the bridge re-Isearch <--> Schmate. This is the basis for DeepQuarry.
*/

#define VECTOR_INDEX

#define GC_DEL /* Mark deleted re_Isearch to Vector DB */
#define GC_DEL_UPDATE

// Temporary native IB audit: coordinate-only vector retrieval.
#ifndef TRACE_VECTOR_SOURCE_READS
# define TRACE_VECTOR_SOURCE_READS 1
#endif


/* Can't have DEL_UPDATE without the DEL */
#ifdef GC_DEL_UPDATE
# define GC_DEL
#endif

#define MT_DELETE 

#define ENABLE_PASSTHROUGH 1

// Define VECTOR_INDEX is the code is to be used as part of re-Isearch (for coreQuarry). 
#ifdef VECTOR_INDEX

// From re-Isearch
#include "common.hxx"
#include "idb.hxx"

// From Schmate
#include "Logger.hpp"
#include "BertIndexManager.hpp"
#include "ConfigBuilder.hpp"

// Bridge
#include "EmbeddingIndexer.hpp"
#include "unified_hnsw.hpp"
#include "VectorDiscovery.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include "StringEmbedding.hpp"

#ifdef MT_DELETE
#include <future>
#endif

#ifdef BERT_API_VERSION 
static const char default_model[] = "sbert.gguf";
#else
# define BERT_API_VERSION 0
static const char default_model[] = "sbert.ggml";
#endif

#if defined(__APPLE__) && defined(__MACH__)
    #include <TargetConditionals.h>
    #if TARGET_OS_MAC == 1 && TARGET_OS_IPHONE == 0
        #define PLATFORM_MODELS_PATH "/Users/Shared/Models/gguf/:$(GGUF_PATH):~/.ib/models"
    #endif
#elif defined(__linux__)
    #define PLATFORM_MODELS_PATH "/opt/models/gguf/:$(GGUF_PATH):~/.ib/models"
#else
    #define PLATFORM_MODELS_PATH "$(GGUF_PATH)"
#endif

static const char search_path[] = PLATFORM_MODELS_PATH;

#if 1 /* MEMORY DEBUG */
static void log_vector_free_memory(const char *stage)
{
    message_log(LOG_INFO, "[VectorMem] %s: IB free = %llu MiB",
                stage, static_cast<unsigned long long>(_IB_GetFreeMemory() / (1024 * 1024)));
}
#endif

#ifdef DEBUG

// Unified printResults() for all search modes
template <typename ResultVec>
inline void printResults(const ResultVec &results, bool debug = false) {
    using std::cout;
    using std::endl;

#ifdef NO_COLOR 
    bool use_color = false;
#else
    bool use_color = isatty(STDOUT_FILENO);
#endif

// --- Optional ANSI terminal colors  ---
    static const char *COLOR_RESET = "\033[0m";
    static const char *COLOR_ERROR = "\033[31;1;4m";
    static const char *COLOR_SCORE = "\033[38;5;39m";  // blue
    static const char *COLOR_LABEL = "\033[38;5;208m"; // orange
    static const char *COLOR_TEXT  = "\033[38;5;250m"; // gray
    static const char *COLOR_SID   = "\033[38;5;82m";  // green
    static const char *COLOR_NUM   = "\033[38;5;57m";    // strong purple


    if (!use_color)
        COLOR_RESET = COLOR_ERROR = COLOR_SCORE = COLOR_LABEL = COLOR_TEXT = COLOR_SID = "";

    if (results.empty()) {
        cout << " - " << COLOR_ERROR <<  "(no results)" << COLOR_RESET << " -" << endl;
        return;
    }

    cout << "# Got " << COLOR_NUM << results.size() << COLOR_RESET << " hits" << endl;
    for (const auto &r : results) {
        cout << " - [score=" << COLOR_SCORE << std::fixed << std::setprecision(6)
             << r.score << COLOR_RESET
             << ", sid=" << COLOR_SID << r.sentence_id << COLOR_RESET
             << ", label=" << COLOR_LABEL << r.label << COLOR_RESET
             << ", tokens=[" << r.token_start << "," << r.token_end << "]] ";

        cout << COLOR_TEXT << r.text << COLOR_RESET << endl;

        if (debug) {
            cout << "   file=[" << r.file_start << "," << r.file_end << "]";
            // if (r.address) cout << " addr=" << r.address;
            cout << endl;
        }
    }
}
#endif

// To handle multiple embedding models we'll use the Virtual DBs.. each
// DB in the ensemble can have its own model.. Eg. a virtual DB with two
// DBs: A and B. DbA for modelA and DbB for modelB.
// A search of the ensembed A+B would search both each with their own model..

// The existing LRU owns admitted fields. A field owns its effective config
// and ShardedIndex; models are shared by resolved file path while needed.
struct EmbeddingIndexer::State {
    struct Field {
        std::shared_ptr<SBertGGML> model;
        hnswlib::HnswConfig config;
        std::unique_ptr<ShardedIndex> index;

        Field(std::shared_ptr<SBertGGML> embedding,hnswlib::HnswConfig effective,
              const std::string& name,bool search_only,IDBOBJ* parent)
            : model(std::move(embedding)),config(std::move(effective)),
              index(std::make_unique<ShardedIndex>(*model,config,name,
                  search_only,parent,config.insertion_policy)) {}
    };

    IDBOBJ* parent;
    hnswlib::HnswConfig defaults;
    bool search_only;
    const size_t raw_dimension;
    std::unordered_map<std::string,std::weak_ptr<SBertGGML>> models;
    LRUCache<std::string,Field> fields;

    State(IDBOBJ* p,hnswlib::HnswConfig config,bool read_only,size_t dimension=0)
        : parent(p),defaults(std::move(config)),search_only(read_only),
          raw_dimension(dimension),
          fields(read_only && HNSWCacheConfig::get_available_ram_bytes() ? 1000 :
                 defaults.cache_size ? defaults.cache_size :
                 defaults.insertion_policy!=InsertionPolicy::Immediate ? 64 : 3,
                 [](const std::string&,std::shared_ptr<Field> field) {
                     if (field) field->index->flush();
                 },read_only ? static_cast<size_t>(
                     HNSWCacheConfig::get_available_ram_bytes() *
                     HNSWCacheConfig::MAX_RAM_USAGE_RATIO) : 0,
                 [](const std::shared_ptr<Field>& field) {
                     return field->index->estimated_resident_bytes();
                 }) {}

    std::shared_ptr<Field> get(const std::string& name,bool create) {
        if (auto existing=fields.get(name)) return existing;
        auto found=schmate::discover_vector_index(name,defaults);
        const bool persisted=found.backend!=schmate::VectorBackend::None;
        if (!persisted && (!create || search_only)) return {};
        const auto id=found.config.model_name;
        const bool raw=raw_dimension!=0;
        if (persisted && (raw != (id==SBertGGML::raw_model_id) ||
                          (raw && found.dimension!=raw_dimension)))
            throw std::runtime_error("Raw vector identity/dimension differs from saved index: "+name);
        std::string path;
        std::shared_ptr<SBertGGML> model;
        if (raw) {
            path=SBertGGML::raw_model_id;
            model=models[path].lock();
            if (!model) model=std::make_shared<SBertGGML>(raw_dimension);
        } else {
            const auto hint=found.backend==schmate::VectorBackend::HNSW
                ? std::optional{found.config.storage_type()} : std::nullopt;
            auto located=schmate::locate_model(id,search_path,hint,defaults.model_name);
            if (located.second==GGML_TYPE::UNKNOWN)
                throw std::runtime_error("GGML model '"+id+"' not resolved in "+search_path);
#if BERT_API_VERSION == 2
            if (located.second==GGML_TYPE::GGML)
                throw std::runtime_error("Obsolete GGML model: use GGUF");
#endif
            path=std::filesystem::weakly_canonical(located.first).string();
            model=models[path].lock();
            if (!model) {
                model=std::make_shared<SBertGGML>(path);
                parent->RevalidateFileCache();
            }
            if (!model->ctx)
                throw std::runtime_error("Embedding model did not initialize: "+path);
        }
        if (persisted && (model->model_name()!=id ||
                          model->embedding_dim()!=found.dimension))
            throw std::runtime_error("Embedding model differs from saved vector identity: "+name);

        // Weight pass-through is a creation preference, never an override
        // of a persisted representation. HARE has its own numerical codec.
        auto& effective=found.config;
#if ENABLE_PASSTHROUGH
        if (!raw && !persisted && !effective.selects_hare()) {
            const auto q=get_model_quant(id);
            if (q.first!=hnswlib::StorageType::FLOAT32) {
                effective.set_storage_type(q.first);
                effective.set_quantization(hnswlib::QuantMode::NONE);
            }
        }
#endif
        effective.model_name=std::string(model->model_name());
        if (!effective.validate())
            throw std::runtime_error("Invalid vector configuration: "+name);

        if (!search_only && !defaults.cache_size && fields.size()==0 &&
            defaults.insertion_policy==InsertionPolicy::Immediate &&
            !effective.selects_hare())
            fields.set_capacity(std::max<size_t>(1,
                determine_optimal_hnsw_cache_size(effective,model->embedding_dim())));
        auto field=std::make_shared<Field>(model,std::move(effective),name,
                                           search_only,parent);
        models[path]=model;
        fields.put(name,field);
        log_vector_free_memory("after embedding indexer initialization");
        return field;
    }
};

EmbeddingIndexer::EmbeddingIndexer(IDBOBJ *Parent_, size_t Dimension)
    : EmbeddingIndexer(Parent_, STRING("vector_raw"), false, Dimension) {}

EmbeddingIndexer::EmbeddingIndexer(IDBOBJ *Parent_, const STRING& Datatype, bool searchOnly)
    : EmbeddingIndexer(Parent_, Datatype, searchOnly, 0) {}

EmbeddingIndexer::EmbeddingIndexer(IDBOBJ *Parent_, const STRING& Datatype,
                                   bool searchOnly, size_t explicit_dimension)
    : Parent(Parent_) {
    Logger::instance().setPrefix(_globalMessageLogger.get_prefix());
    if (!Parent) return;
    try {
        // The datatype is a model slot, not a backend selector. Preserve
        // both old and new IB spellings during the coordinated rename.
        auto option=[&](const char* key) -> STRING {
            auto first=[&](std::initializer_list<const char*> sections) -> STRING {
                for (const auto* section : sections) {
                    const STRING value=Parent->ProfileGetString(section,key);
                    if (!value.IsEmpty()) return value;
                }
                return STRING();
            };
            switch (INT(FIELDTYPE(Datatype))) {
                case FIELDTYPE::db_hnsw:
                    return first({"VECTOR","HNSW"});
                case FIELDTYPE::db_hnsw2:
                    return first({"VECTOR_2","VECTOR2","HNSW2","HNSW_2"});
                case FIELDTYPE::db_hnsw3:
                    return first({"VECTOR_3","VECTOR3","HNSW3","HNSW_3"});
                case FIELDTYPE::db_hnsw_raw:
                    return first({"VECTOR_RAW","HNSW_RAW"});
                default:
                    return Parent->ProfileGetString(
                        Datatype.IsEmpty() ? STRING("Embedding") : Datatype,key);
            }
        };
        ConfigLoader loader;
        auto defaults=loader.load_for_index(Parent->GetDbFileStem().toStdString(),
                                            option("project").toStdString());
        size_t raw_dimension=0;
        if (INT(FIELDTYPE(Datatype))==FIELDTYPE::db_hnsw_raw) {
            const auto configured=option("dimension").toStdString();
            if (!configured.empty()) {
                const auto parsed=std::from_chars(configured.data(),
                    configured.data()+configured.size(),raw_dimension);
                if (parsed.ec!=std::errc{} || parsed.ptr!=configured.data()+configured.size() ||
                    !raw_dimension || (explicit_dimension && explicit_dimension!=raw_dimension))
                    throw std::invalid_argument("Invalid [VECTOR_RAW] dimension");
            } else raw_dimension=explicit_dimension;
            if (!raw_dimension ||
                raw_dimension>static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument("[VECTOR_RAW] requires a positive dimension");
            defaults.model_name=SBertGGML::raw_model_id;
            dim=raw_dimension;
        } else {
            // Profile model overrides creation defaults, never persisted identity.
            const STRING model=option("model");
            if (!model.IsEmpty()) defaults.model_name=model.toStdString();
            else if (defaults.model_name.empty()) defaults.model_name=default_model;
        }
        state=std::make_unique<State>(Parent,std::move(defaults),searchOnly,raw_dimension);
    } catch (const std::exception& e) {
        message_log(LOG_ERROR,"Cannot initialize vector bridge: %s",e.what());
        Parent->SetErrorCode(2);
    }
}

bool EmbeddingIndexer::Ok() const {
    return Parent && state;
}

// Make deleted in the Vector DB what is deleted in the re-Isearch index
size_t EmbeddingIndexer::deleteDeleted(const STRING& filename) {
    if (!state) return 0;
    try {
        auto field=state->get(filename.toStdString(),false);
        if (!field || field->index->is_hare()) return 0;
        auto* index=field->index.get();
        const size_t count=index->shard_count();
        size_t deleted=0;
#ifdef MT_DELETE
        std::vector<std::future<size_t>> futures;
        futures.reserve(count);
#endif
        for (size_t i=0;i<count;++i) {
            auto sweep=[this,index,i]() {
                return index->removeDeletedElements([this,index,i](size_t label) {
                    const GPTYPE gp=index->get_sentence_id(label,i);
                    return Parent->GetDocumentDeletedByGP(gp);
                },i);
            };
#ifdef MT_DELETE
            futures.push_back(std::async(std::launch::async,sweep));
#else
            deleted+=sweep();
#endif
        }
#ifdef MT_DELETE
        for (auto& f : futures) deleted+=f.get();
#endif
        return deleted;
    } catch (const std::exception& e) {
        message_log(LOG_ERROR,"Vector deletion sweep failed: %s",e.what());
        Parent->SetErrorCode(2);
        return 0;
    }
}

// TODO: Implement the unified code (use TargetName) in the rest of
// the library

PIRSET EmbeddingIndexer::search(const STRING &fieldname, const STRING &query)
{
    if (!state) return nullptr;
    if (state->raw_dimension) {
        try {
            (void)schmate_util::decodeFloat32Vector(query.toStdString(),state->raw_dimension);
        } catch (const std::invalid_argument& e) {
            message_log(LOG_ERROR,"Raw vector query for '%s': %s",fieldname.c_str(),e.what());
            Parent->SetErrorCode(125); // Malformed search term
            return new IRSET(Parent);
        }
    }

    STRING fileStem;
    int field_id = Parent->GetMainDfdt()->GetFileNumber(fieldname);
    if (unified) {
       fileStem = Parent->GetDbFileStem();
    } else if (field_id > 0) {
       fileStem = Parent->ComposeDbFn(field_id);
    } else {
       message_log (LOG_ERROR, "[EmbeddingIndex] Could not get a filename for '%s'. DFD Defect?", fieldname.c_str() );
       Parent->SetErrorCode( 2 ); // "Temporary system error"
       return NULL;
    }
    const hnswlib::TargetName name (fileStem.toStdString(), field_id);
    // We now have both field_id and fileStem (which HNSW to search)
    const float       boost = 1.0f;

    std::shared_ptr<State::Field> field;
    try {
        field=state->get(name.name,false);
    } catch (const std::exception& e) {
        message_log(LOG_ERROR, "EmbeddingIndex::search: cannot open index: %s", e.what());
        Parent->SetErrorCode(2); // Temporary system error
        return nullptr;
    }
    if (!field) {
       message_log (LOG_ERROR, "EmbeddingIndex::search: index '%s' not found", fieldname.c_str()); 
       Parent->SetErrorCode(114); // "Unsupported Use attribute"
       return new IRSET (Parent); // No index -> Nothing to search -> Empty set
    }
    auto* index=field->index.get();
    const auto* cfg=&field->config;
    dim=field->model->embedding_dim();
    IRESULT iresult;
#if 1
    INDEX_ID  idx;
    idx.SetVirtualIndex((UCHR)( Parent->GetVolume(NULL) ) );
#else
    iresult.SetVirtualIndex((UCHR)(Parent->GetVolume(NULL)));
#endif
    iresult.SetMdt(Parent->GetMainMdt());
    iresult.SetHitCount(1);
    iresult.SetAuxCount(1);

#ifdef GC_DEL_UPDATE
    // constexpr float DELETION_THRESHOLD_PCT = cfg.deletion_threshold_pc;  // retry if >% deleted
#endif

    const bool hare=index->is_hare();
#if TRACE_VECTOR_SOURCE_READS
    message_log(LOG_INFO, "[VectorSource] search field=%s backend=%s",
                fieldname.c_str(), hare ? "HARE" : "HNSW");
#endif
    std::vector<SearchResult> results;
    try {
        if (!hare) results=index->search(query.toStdString());
    } catch (const std::exception& e) {
        message_log(LOG_ERROR,"Vector search failed: %s",e.what());
        Parent->SetErrorCode(2);
        return nullptr;
    }

#ifdef DEBUG
    std::cerr << "GOT " << results.size() << " hits" << std::endl;
    printResults(results, true);
#endif
    // For HARE the first candidate batch is supplied by the feedback
    // callback below, so use the configured k as its allocation increment.
    PIRSET pirset = new IRSET(Parent, hare ? std::max(size_t(1),cfg->default_k)
                                        : results.size()+1);

    if (pirset == nullptr) return nullptr; // Make sure allocated.. 

    auto process_results = [&](auto& hits,std::vector<size_t>* feedback=nullptr) -> size_t {
        MDTREC mdtrec;
        IRESULT::hit_type fc;
        size_t deleted_count = 0;
        const PMDT mainMdt = Parent->GetMainMdt();

        pirset->Clear();  // Reuse the allocation.
        // HNSW ranks vectors, not MDT records. Batch by global address first.
        std::sort(hits.begin(), hits.end(), [](const SearchResult& a, const SearchResult& b) {
            if (a.sentence_id != b.sentence_id)
                return a.sentence_id < b.sentence_id;
            return a.span < b.span;
        });

        for (size_t k = 0; k < hits.size();) {
            const GPTYPE gp = hits[k].sentence_id;
            FC recordRange;
            const size_t w = mainMdt->LookupByGp(gp, &recordRange);
            if (w == 0) {
                ++k;
                continue;
            }

            // As in TermSearch, all hits in this record are now adjacent.
            size_t next = k + 1;
            while (next < hits.size() &&
                   hits[next].sentence_id <= recordRange.GetFieldEnd())
                ++next;

            if (!mainMdt->GetEntry(w, &mdtrec)) {
                k = next;
                continue;
            }

            if (mdtrec.GetDeleted()) {
                if (feedback) {
                    // Same MDT grouping and deletion test, but HARE
                    // suppresses only these hits in its pinned retry view.
                    for (size_t n=k;n<next;++n)
                        feedback->push_back(hits[n].label);
                } else {
#ifdef GC_DEL
                    for (size_t n = k; n < next; ++n)
                        index->remove(hits[n].label, hits[n].shard);
#endif
                }
                deleted_count += next - k;
                k = next;
                continue;
            }

            idx.SetMdtIndex(w);
            iresult.SetIndex(idx);
            iresult.ClearHitTable();

            size_t distinct_hits = 0;
            GPTYPE last_gp = 0;
            auto last_span = hits[k].span;
            auto max_score = hits[k].score * boost;
            for (size_t n = k; n < next; ++n) {
                const auto& r = hits[n];
                max_score = std::max(max_score, r.score * boost);
                // Overlapping embedding chunks may refer to the same context.
                if (distinct_hits && r.sentence_id == last_gp && r.span == last_span)
                    continue;

                fc.SetFieldStart(r.sentence_id);
                fc.SetFieldEnd(r.sentence_id + r.span);
                iresult.AddToHitTable(fc);
                ++distinct_hits;
                last_gp = r.sentence_id;
                last_span = r.span;
            }
            iresult.SetHitCount(distinct_hits);
            iresult.SetScore(max_score);
            pirset->FastAddEntry(iresult);
            k = next;
        }

        // GP order does not imply score order (or necessarily MDT index order).
        pirset->SortBy(ByIndex);
        return deleted_count;
    };

    if (hare) {
        try {
            // Keep the existing record builder, including SortBy and
            // duplicate-coordinate handling. Each callback replaces the
            // result set; the final callback supplies the returned IRSET.
#ifdef GC_DEL_UPDATE
            constexpr size_t max_retries=8;
#else
            constexpr size_t max_retries=0;
#endif
            (void)index->search_with_deletion_feedback(query.toStdString(),
                [&](const std::vector<SearchResult>& batch) {
                    auto hits=batch;
                    std::vector<size_t> discarded;
                    (void)process_results(hits,&discarded);
                    return discarded;
                },max_retries);
            return pirset;
        } catch (const std::exception& e) {
            delete pirset;
            message_log(LOG_ERROR, "EmbeddingIndex::search: HARE capture/search failed: %s",e.what());
            Parent->SetErrorCode(2); // busy state, stale manifest or failed admission
            return nullptr;
        }
    }

#ifdef GC_DEL_UPDATE
   const size_t deletion_threshold = std::max(size_t(1),
                static_cast<size_t>(results.size() * cfg->deletion_threshold_pc));
    while (true) {
        size_t deleted = process_results(results);
        if (deleted < deletion_threshold) return pirset;
        results = index->search(query.toStdString());
    }
#else
    process_results(results);
    return pirset;
#endif
}


// We generally call this with buffer, fieldname, GPStart and GPEnd
bool EmbeddingIndexer::Append(const STRING& buffer, const STRING &fieldname, const FC& fc) {
    if (!state) return false;
    STRING fileStem;
    const int field_id=Parent->GetMainDfdt()->GetFileNumber(fieldname);
    if (unified) {
        fileStem=Parent->GetDbFileStem();
    } else if (field_id>0) {
        fileStem=Parent->ComposeDbFn(field_id);
    } else {
        message_log(LOG_ERROR,"[EmbeddingIndex] Could not get a filename for '%s'. DFD Defect?",
                    fieldname.c_str());
        Parent->SetErrorCode(109);
        return false;
    }
    const hnswlib::TargetName name(fileStem.toStdString(),field_id);
    try {
        if (state->raw_dimension)
            (void)schmate_util::decodeFloat32Vector(buffer.toStdString(),state->raw_dimension);
        auto field=state->get(name.name,true);
        if (!field) return false;
        dim=field->model->embedding_dim();
        field->index->append(buffer,fc.GetFieldStart(),(uint32_t)fc.Span());
        return true;
    } catch (const std::exception& e) {
        message_log(LOG_ERROR,"Vector append failed for '%s': %s",fieldname.c_str(),e.what());
        Parent->SetErrorCode(109);
        return false;
    }
}

bool EmbeddingIndexer::Append(const STRING& buffer, uint64_t packed_metadata, const FC& fc) {
    if (!state) return false;

    // 1. Extract the 16-bit field/path ID from the upper bits
    int field_id = static_cast<int>(packed_metadata >> 48);

    STRING fileStem;
    if (unified) {
        fileStem = Parent->GetDbFileStem();
    } else if (field_id > 0) {
        // Look up the physical file mapping via the integer directly (No string lookup required!)
        fileStem = Parent->ComposeDbFn(field_id);
    } else {
        message_log(LOG_ERROR, "[EmbeddingIndex] Invalid field_id '%d' passed.", field_id);
        Parent->SetErrorCode(109);
        return false;
    }

    // 2. Modernize TargetName to our updated IndexScope design
    // We pass both the filesystem metadata and the pre-computed packed metadata block
    hnswlib::IndexScope scope(fileStem.toStdString(), field_id);
    
    // Inject the category block we received from the core engine directly into the scope tracking memory
    // Because we know the field_id came from the top 16 bits, we shift it to map onto our HNSW ceiling layout
    scope.metadata_bits = packed_metadata; 

    // 3. Forward cleanly down to the manager loop
//    manager->append(scope, buffer, fc.GetFieldStart(), (uint32_t)fc.Span());

    return true;
}



bool EmbeddingIndexer::Clear(const STRING &Fieldname) {
    if (!state) return false;
    try {
        auto field=state->get(Fieldname.toStdString(),false);
        if (!field) return false;
        field->index->clear();
        return true;
    } catch (const std::exception& e) {
        message_log(LOG_ERROR,"Vector clear failed: %s",e.what());
        Parent->SetErrorCode(2);
        return false;
    }
}

bool RemoveEmbeddingIndexFile(const STRING& path)
{
    // Called by IB's destructive offline database rebuild, not search
    // or logical record deletion. Do not let an exception escape KillAll.
    try {
        if (ShardedIndex::retire(path.toStdString())) return true;
        message_log(LOG_ERROR,"Could not remove vector index '%s'",path.c_str());
    } catch (const std::exception& e) {
        message_log(LOG_ERROR,"Could not retire vector index '%s': %s",path.c_str(),e.what());
    }
    return false;
}

/*
std::vector<SearchResult> EmbeddingIndexer::search(const std::string &filename, const std::string &query) {
    if (manager) return manager->search(filename, query);
    return {};
}
*/


EmbeddingIndexer::~EmbeddingIndexer() {
    log_vector_free_memory("before deferred replay / field release");
    if (state) {
        try { state->fields.clear(); }
        catch (const std::exception& e) {
            message_log(LOG_ERROR,"Vector close/flush failed: %s",e.what());
        }
        // Each field destroys its index before its config/model.
        state.reset();
    }
    log_vector_free_memory("after numerical fields / model release");
}

const char * EmbeddingIndexer::Description()
{
  return "Embedding .ini Options:\n"
" [VECTOR | VECTOR_2 | VECTOR_3 | VECTOR_RAW]\n"
" project=<directory containing config.bin>\n"
" model=<GGUF model (text vector fields only)>\n"
" dimension=<positive dimension; required for VECTOR_RAW, no model>\n"
" Legacy HNSW section names are accepted. Backend is selected by persisted metadata or M on creation.\n";
}


// Bridge store for re-Isearch.
//
// Unlike the standalone SentenceStore, this does NOT persist text.
// OffsetEntry::sid is the IB GP start and sid + span is the GP end.
// Search returns coordinates only. Explicit content requests retrieve
// passage text directly from the IB engine via GetPeerContent().

class ReIsearchSentenceStore : public SentenceStore {
private:
    IDBOBJ* parent;

public:
    ReIsearchSentenceStore(IDBOBJ* p) : parent(p) {}

    std::string_view backend_id() const noexcept override { return "re-Isearch"; }
    bool include_search_text() const noexcept override { return false; }

    bool open(StoreOpenMode /*mode*/) override {
        // IB owns its source storage and has already supplied the context.
        // IDBOBJ::Ok() is a database-content readiness test: IDB::Ok()
        // requires !IsEmpty(), which is false while indexing the first
        // record into a new database. It cannot be an open prerequisite
        // for the external sentence-store adapter.
        return parent != nullptr;
    }

    // No-ops: The engine manages its own lifecycle and writes
    void close() override {}
    void flush() override {}
    size_t size() const override { return 0; } 

    // This is the "Safety Valve": We don't append via the bridge
    int64_t append(std::string_view /*text*/) override { return 0; }
    
    // Likely a No-op or throws an error in bridge mode
    int64_t append_from(SentenceStore& /*source*/) override { return 0; }

    // Explicit content retrieval; never required for building an IRSET.
    std::string get(const OffsetEntry& e) override {
        if (!parent) return "";
        
        // Construct the FC (Field Coordinates) from sid and span
        // sid is our GPTYPE (Global Pointer)
        FC hit(e.sid, e.sid + e.span);
        
        // The engine fetches the content (tags and all)
#if TRACE_VECTOR_SOURCE_READS
        message_log(LOG_INFO, "[VectorSource] GetPeerContent gp=%lld span=%llu",
                    static_cast<long long>(e.sid),
                    static_cast<unsigned long long>(e.span));
#endif
        STRING res = parent->GetPeerContent(hit);
        return std::string(res.c_str(), res.GetLength());
    }

    std::string get_source(
        int64_t sid, const std::vector<OffsetEntry>& chunks) override {
        if (chunks.empty()) return "";
        // One call to GetPeerContent for the entire logical IB field. The
        // caller must group by (SID, span), never by vector label alone.
        const auto span = chunks.front().span;
        for (const auto& entry : chunks) {
            if (entry.sid != sid || entry.span != span)
                throw std::invalid_argument("Mixed IB field coordinates in get_source");
        }
        return get(chunks.front());
    }
};


std::unique_ptr<SentenceStore> SentenceStoreFactory::CreateBridgeStore(void* ptr) {
    if (!ptr) return nullptr;
    return std::make_unique<ReIsearchSentenceStore>((IDBOBJ*)ptr);
}


#if BERT_API_VERSION > 1

// Custom message handler
// Install as     ggml_log_set(schmate_message_router, nullptr);
static void schmate_message_router(enum ggml_log_level level, const char * text, void * user_data) {
    // user_data can point to an instance of your logger class if needed
    // e.g., MyLogger* logger = static_cast<MyLogger*>(user_data);

    switch (level) {
        case GGML_LOG_LEVEL_ERROR:
	    message_log (LOG_ERROR, text);
            break;
        case GGML_LOG_LEVEL_WARN:
            message_log (LOG_WARN, text);
            break;
        case GGML_LOG_LEVEL_INFO:
        default:
            message_log (LOG_INFO, text);
            break;
    }
}

#endif



#endif // VECTOR_INDEX
