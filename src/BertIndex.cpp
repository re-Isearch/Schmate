
#define USE_FILE_IO 0

#include "BertIndex.hpp"
#include "Util.hpp"
#include "IO.hpp"
#include "OffsetFile.hpp"
#include "Logger.hpp"
#include "StringUtils.hpp"
#include "StringEmbedding.hpp"
#if defined(SCHMATE_ENABLE_HARE_READER)
#include "hnswlib/hare/hare_source_view.h"
#include "hnswlib/hare/hare_durable_append.h"
#include "hnswlib/hare/hare_queue_contract.h"
#endif

#include <sstream>
#include <chrono>
#include <algorithm>
#include <random>
#include <cmath>
#include <limits>
#ifndef _WIN32
#include <sys/wait.h>
#endif


using namespace std;
using namespace hnswlib;

// If you are using a standard distribution of HNSWlib you must set this to 0
// as it ONLY WORKS with our modified code. We added the possibility to save
// and load the graphs to a stream.
#define HNSW_META 1 /* THIS USES OUR MODIFIED HNSWlib !! */


// Vector is just 0s
bool is_zero_vector(const std::vector<float>& v)
{
  return std::all_of(v.begin(), v.end(),
      [](float x) { return x == 0.0f; });
}

// Check if valid query
// ============================================================================
/*
 * Edge cases handled:
 *    - Empty strings
 *    - Whitespace-only (ASCII and some Unicode)
 *    - Punctuation-only
 *    - Mixed ASCII + UTF-8
 *    - Emoji and special characters
 *    - Invalid UTF-8 sequences (graceful degradation)
 */
inline bool is_valid_query(const std::string& query) {
    // Empty check
    if (query.empty()) return false;
    
    // Whitespace-only check
    if (is_empty_or_whitespace_utf8(query)) return false;
    
    // Has meaningful content (works with UTF-8)
    if (!has_printable_content(query)) return false;
    
    return true;
}


const std::string   BertIndex::model_ident() const {
   std::string val;
   val += embedder.model_architecture();
   val += "-";
   val += embedder.model_name();
   val += ":";
   val += (is_hare_reader() || is_hare_writer()) ? std::string("HARE") : index->storage_name();
   return val;
}

//
// ---- Model Specialties
//

// We encode here the know-how about the individual models.

    
struct ChunkConfig {                                            
    int max_tokens;
    int overlap_tokens;
};


inline ChunkConfig model_chunk_config(BertIndex::ModelClass model_class) {
    switch (model_class) {
        // Long-Context Giants (LLM & Native 8K Encoders)
        case BertIndex::ModelClass::E5_MISTRAL:
        case BertIndex::ModelClass::GTE_INSTRUCT:
        case BertIndex::ModelClass::SFR:
        case BertIndex::ModelClass::NOMIC:
        case BertIndex::ModelClass::JINA:
        case BertIndex::ModelClass::BGE_M3:
            return {512, 64}; // Or {1024, 128} depending on documentation verbosity

        // Standard 512-limit BERT Engines
        case BertIndex::ModelClass::BGE:
        case BertIndex::ModelClass::MXBAI:
        case BertIndex::ModelClass::E5:
        case BertIndex::ModelClass::GTE:
	case BertIndex::ModelClass::STELLA:
	case BertIndex::ModelClass::ARCTIC:
	case BertIndex::ModelClass::INSTRUCTOR:
            return {384, 48};

        // Fallback for tight, fast legacy models (like MiniLM)
        case BertIndex::ModelClass::VANILLA:
        default:
            return {256, 32};
    }
}


// Handle Asymentry
inline const char* embedding_prefix(BertIndex::ModelClass model_class, bool is_search) {
    switch (model_class) {
        case BertIndex::ModelClass::NOMIC:
            return is_search ? "search_query: " : "search_document: ";
        case BertIndex::ModelClass::E5: // Old standard BERT-style E5
            return is_search ? "query: " : "passage: ";
        case BertIndex::ModelClass::E5_MISTRAL: // 7B LLM-style E5
            return is_search ? "Instruct: Retrieve relevant passages\nQuery: " : nullptr;
        case BertIndex::ModelClass::BGE:
            return is_search ? "Represent this sentence for searching relevant passages: " : nullptr;
        case BertIndex::ModelClass::GTE_INSTRUCT:
            return is_search ? "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: " : nullptr;
        case BertIndex::ModelClass::SFR:
            return is_search ? "Given a web search query, retrieve relevant passages that answer the query\nQuery: " : nullptr;
	case BertIndex::ModelClass::JINA: // Added Jina's explicit task syntax
	    return is_search ? "retrieval.query" : "retrieval.passage";
	case BertIndex::ModelClass::MXBAI: // Added Mixedbread AI instruction alignment
	    return is_search ? "Represent this sentence for searching relevant passages: " : nullptr;
	case BertIndex::ModelClass::STELLA:
	    return is_search ? "Instruct: Given a web search query, retrieve relevant passages\nQuery: " : nullptr;
	case BertIndex::ModelClass::ARCTIC:
	    return is_search ? "Represent this sentence for searching relevant passages: " : nullptr;
	case BertIndex::ModelClass::INSTRUCTOR:
	    return is_search ? "Represent the query for retrieving relevant documents: "
                     : "Represent the document for retrieval: ";


        case BertIndex::ModelClass::BGE_M3: // BGE-M3 uses no prefix at all — symmetric
	case BertIndex::ModelClass::GTE:
        case BertIndex::ModelClass::VANILLA:
        default:
            return nullptr; 
    }
}

void BertIndex::initialize_model_profile() {
  // Once set we don't need to run it again..
  if (model_profile.model_class == UNKNOWN) {
    string_view name = embedder.model_name();
    string_view arch = embedder.model_architecture();
        
    // 1. Specific sub-variants FIRST to prevent greedy intercept drops
    if      (name.find("e5-mistral") != std::string_view::npos)
	model_profile.model_class = ModelClass::E5_MISTRAL;
    else if (name.find("e5")         != std::string_view::npos)
	model_profile.model_class = ModelClass::E5;
    else if (name.find("gte-qwen")   != std::string_view::npos)
	model_profile.model_class = ModelClass::GTE_INSTRUCT;
    else if (name.find("gte")        != std::string_view::npos)
	model_profile.model_class = ModelClass::GTE;

    else if (name.find("sfr-embed")  != std::string_view::npos)
	model_profile.model_class = ModelClass::SFR;
    else if (name.find("salesforce") != std::string_view::npos)
	model_profile.model_class = ModelClass::SFR;
        
    // 1b. NEW: Jina and Mixedbread intercept lines
    else if (name.find("jina")       != std::string_view::npos)
	model_profile.model_class = ModelClass::JINA;
    else if (name.find("mxbai")      != std::string_view::npos)
	model_profile.model_class = ModelClass::MXBAI;

    // 1c. Generic families and architectures
    else if (name.find("bge-m3")     != std::string_view::npos)
	model_profile.model_class = ModelClass::BGE_M3;
    else if (name.find("bge")        != std::string_view::npos)
	model_profile.model_class = ModelClass::BGE;
    else if (name.find("instructor") != std::string_view::npos)
	model_profile.model_class = ModelClass::INSTRUCTOR;
    else if (arch == "nomic-bert-moe" || arch == "nomic-bert")
	model_profile.model_class = ModelClass::NOMIC;

    else if (name.find("stella")     != std::string_view::npos)
	model_profile.model_class = ModelClass::STELLA;
    else if (name.find("arctic")     != std::string_view::npos)
	model_profile.model_class = ModelClass::ARCTIC;
    
    // 1d. Fallback for standard models requiring no prefix modifications (e.g., MiniLM)
    else  model_profile.model_class = ModelClass::VANILLA;

    // 2. Resolve Max Tokens (Use user-defined override if provided, otherwise
    // fallback to dynamic architecture baseline)
    size_t target_max = (size_t)cfg.max_tokens_per_chunk;
    size_t min_overlap = 0;

    if (target_max == 0) {
        auto dynamic_cfg = model_chunk_config(model_profile.model_class);
        target_max  = dynamic_cfg.max_tokens;
        min_overlap = dynamic_cfg.overlap_tokens;
    }
    model_profile.max_tokens = target_max;

    // 3. Resolve and Lock In Overlap Tokens
    size_t calculated_overlap = (size_t)((cfg.overlap_percent * model_profile.max_tokens) / 100.0);
    model_profile.overlap_tokens = std::max(calculated_overlap, min_overlap);

    // 4. Hard Structural Ceiling Safety Guard
    if (model_profile.overlap_tokens >= model_profile.max_tokens) {
        model_profile.overlap_tokens = model_profile.max_tokens - 1;
    }
  }
};

//
// -- End Model Specialties 
//



// ---------------------------------------------------------------------------
// Convert raw HNSW distance to a normalized score in [0,1]
// Handles cosine, L2, and inner product safely.
// Automatically clamps and guards against NaN/inf values.
// ---------------------------------------------------------------------------
float BertIndex::score_from_dist(float dist) const {
    // Safety first: guard against invalid or extreme distances
    if (!std::isfinite(dist) || dist > 1e6f) return 0.0f;
    if (dist < -1e6f) return 1.0f;

    switch (metric) {
        case Metric::L1:
        case Metric::L2:
            // For L2 distance: smaller = closer. Map inversely.
            // This keeps results in (0,1] for any reasonable range.
            return 1.0f / (1.0f + dist);

        case Metric::Cosine:
        case Metric::IP:
            // For cosine: distance = 1 - cosine_similarity
            // → similarity = 1 - distance
            // Clamp to [0,1] to avoid minor numeric drift.
	    // return (std::clamp(1.0f - dist, 0.0f, 1.0f) + 1.0f)/2.0f;
	    return std::clamp((2.0f - dist)/2.0f, 0.0f, 1.0f);

        default:
            // Unknown metric
            return 0.0f;
    }
}

// n + ext = path of the index 
BertIndex::BertIndex(SBertGGML & emb, HnswConfig & c, const string & n, bool s, void *ptr, InsertionPolicy policy) :
	embedder(emb), cfg(c), name(n), insertion_policy(policy), searchOnly(s), opaque_ptr(ptr)
{
    if (cfg.selects_hare())
        throw std::invalid_argument("M=0 requires managed HARE creation or an explicit HARE constructor");
    // Do not open a dedicated HARE namespace as a virgin HIX.
    const auto hare_root=std::filesystem::path(n+".hare");
    if (std::filesystem::exists(hare_root) || std::filesystem::is_symlink(hare_root))
        throw std::invalid_argument("Explicit HARE open required for "+n);
    size_t max_elements = cfg.max_elements;

    initialize_model_profile();

    // NOTE: We don't need the sentences file if we are running inside re-Isearch
    // as we have the Gp to lookup and have the end address so can read the original
    // We leave these in for now since they help debugging..
    // 
    // May in the future have this via a callback class.. so standalone does a
    // callback to a handling class to store the sentences while when in re-Isearch its just a nullptr..
    // -- similar to the design of the re-Isearch plugin but much simpler 

    sentences_path = full_storage_path(name + IndexFileExtensions::sentences);
    offsets_path   = full_storage_path(name + IndexFileExtensions::offsets);
    index_path     = full_storage_path(name + IndexFileExtensions::hnsw);
    deferred_path  = index_path + ".deferred";


    search_ctrl.adaptive_ef = cfg.auto_tune_ef;
    search_ctrl.adaptive_epsilon = cfg.auto_tune_eps;
    if (cfg.ef_search) search_ctrl.set_ef(cfg.ef_search);

    // The configuration may contain a long model path; the persisted identity
    // must be the embedder's actual (bounded) name, not that path.
    HnswConfig model_cfg = cfg;
    model_cfg.model_name = std::string(emb.model_name());
    UnifiedIndexMeta meta(emb.embedding_dim(), model_cfg);


    LOG_DEBUG_S() << "BertIndex: Storage is " <<  storage_type_to_string(meta.storage_type_) << "\n";
    LOG_DEBUG_S() << "BertIndex: Quantization is " << quantization_to_string(meta.quantization_) << "\n";
    LOG_DEBUG_S() << "BertIndex: Bin_mode is " << bin_mode_to_string(meta.bin_mode_) << "\n";

    if (cfg.mode() == OptBinMode::RABITQ_CENTROID) {
        // New indexes collect corpus samples before graph construction.
        // Existing CRP2 indexes load fitted centers from HIX instead.
        if (cfg.metric() != Metric::L2 ||
            cfg.quantization() != QuantMode::BIN1 ||
            cfg.storage_type() != StorageType::BIN1 ||
            cfg.rabitq_centroid_k == 0 || cfg.rabitq_centroid_k > 1024 ||
            cfg.rabitq_training_sample < cfg.rabitq_centroid_k ||
            cfg.rabitq_training_sample > 1048576)
            throw std::invalid_argument(
                "RaBitQCentroid requires L2/BIN1, K 1..1024 and sample limit K..1048576");
    }
    index = std::make_unique<hnswlib::UnifiedIndex>(meta);
    // An existing HIX must never be treated as a virgin index, even if it is
    // too short to pass index_available(). Validate before opening stores or
    // writing offsets/deferred vectors.
    if (std::filesystem::exists(index_path) ||
        std::filesystem::is_symlink(index_path)) {
        if (!UnifiedIndex::index_available(index_path))
            throw std::runtime_error("Incomplete or corrupt HIX: " + index_path);
        if (searchOnly || insertion_policy == InsertionPolicy::Immediate) {
            if (!index->loadIndex(index_path, searchOnly))
                throw std::runtime_error("Cannot load HIX: " + index_path);
            next_label = size();
            persisted_count = size();
        } else {
            // Deferred/adaptive insertion does not load the graph initially.
            // Still enforce model/dimension/space compatibility before appends.
            index->require_compatible_index(index_path);
        }
    }
    metric = index->get_metric();

    if (index && search_ctrl.adaptive_ef) index->setEf(search_ctrl.get_ef());

   if (!open_sentences())
       throw std::runtime_error("Failed to open sentence-store backend for index: " + name);

  // Try to load offsets if they exist
  // was    load_offsets();
  if (searchOnly) {
     const off_t length = file_size(offsets_path);
     if (length > 0) {
       size_t capacity = OffsetFile::current_capacity(length) ;
       if (capacity) max_elements = capacity; 
     }
  }
  offsets = std::make_unique<OffsetFile>(offsets_path, max_elements, searchOnly);
   if (!searchOnly && !index->has_graph() && UnifiedIndex::index_available(index_path)) {
       // Offset entries provide the reserved labels without loading the graph.
       offsets->for_each([&](size_t label, const OffsetEntry &entry) {
           if (entry.is_valid()) {
               ++persisted_count;
               next_label = std::max(next_label, label + 1);
           }
       });
   }
   const auto queued_bytes = file_size(deferred_path);
   const size_t stride = sizeof(uint64_t) + embedder.n_embd * sizeof(float);
   if (!searchOnly && queued_bytes > 0) {
       if (stride == 0 || static_cast<size_t>(queued_bytes) % stride)
           throw std::runtime_error("Invalid deferred vector queue length: " + deferred_path);
       deferred_count = static_cast<size_t>(queued_bytes) / stride;
       std::ifstream in(deferred_path, std::ios::binary);
       std::vector<float> ignored(embedder.n_embd);
       for (size_t n = 0; n < deferred_count; ++n) {
           uint64_t label = 0;
           in.read(reinterpret_cast<char*>(&label), sizeof(label));
           in.read(reinterpret_cast<char*>(ignored.data()), ignored.size() * sizeof(float));
           if (!in) throw std::runtime_error("Cannot scan deferred vector queue");
           next_label = std::max(next_label, static_cast<size_t>(label + 1));
       }
   }

  if (cfg.debug && !searchOnly && !offsets->validate_offsets(/*fix=*/true))
     LOG_WARN_S() << "Offset file contained invalid entries; they were reset.";

#if 0
   if (cfg.debug) offsets->for_each([](size_t lbl, const OffsetEntry &e){
    LOG_DEBUG_S() << "label=" << lbl << " sid=" << e.sid
              << " file=[" << e.file_start << "," << e.file_end << "]"; });
#endif
}

void BertIndex::require_graph_operation() const {
    if (is_hare_reader() || is_hare_writer())
        throw std::logic_error("Operation is not supported by this explicit HARE route");
}

#if defined(SCHMATE_ENABLE_HARE_READER)
namespace {
// The current numerical backend is fixed QU8/T16 and precise scoring.
// Research layout/kernel/table-precision settings are not runtime selectors.
void check_hare_codec_config(const HnswConfig& cfg,size_t dimension,hare::IndexSpec spec) {
    if (cfg.metric()!=Metric::L2 || cfg.enable_rescoring() ||
        cfg.normalize_embeddings || cfg.matryoshka_dim)
        throw std::invalid_argument("HARE reader requires L2 without extra normalization, truncation or original-vector rescoring");
    if (spec.dimension!=dimension ||
        spec.residual_bits!=static_cast<unsigned>(cfg.hare.residual) ||
        spec.transform_seed!=cfg.hare.seed)
        throw std::invalid_argument("HARE reader configuration/manifest codec mismatch");
    if ((cfg.hare.search!=HareSearch::TwoStage && cfg.hare.search!=HareSearch::Exhaustive) ||
        (cfg.hare.search==HareSearch::TwoStage && !cfg.hare.candidates))
        throw std::invalid_argument("invalid HARE reader candidate policy");
}
// Configuration-created namespaces retain the actual model name in
// the existing binary config format. Legacy explicit roots have no such
// sidecar; their source/model provenance remains caller-established.
void check_hare_model_identity(const std::filesystem::path& root,
    const HnswConfig& cfg,const SBertGGML& model,hare::IndexSpec spec) {
    const auto path=root/"config.bin";
    const auto status=std::filesystem::symlink_status(path);
    if (status.type()==std::filesystem::file_type::not_found) {
        if (cfg.selects_hare())
            throw std::invalid_argument("Configured HARE namespace lacks its creation config; explicit legacy open required");
        return;
    }
    if (!std::filesystem::is_regular_file(status))
        throw std::invalid_argument("Invalid HARE creation config file");
    std::ifstream input(path,std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read HARE creation config");
    HnswConfig saved;
    saved.load(input);
    if (input.peek()!=std::char_traits<char>::eof() || input.bad() ||
        !saved.selects_hare() || saved.model_name!=model.model_name() ||
        saved.hare.residual!=cfg.hare.residual ||
        static_cast<unsigned>(saved.hare.residual)!=spec.residual_bits ||
        saved.hare.seed!=spec.transform_seed)
        throw std::invalid_argument("HARE creation config/model identity mismatch");
}
void check_hare_reader_config(const HnswConfig& cfg,size_t dimension,
                              const hare::SourceView& view) {
    check_hare_codec_config(cfg,dimension,view.pin().manifest().spec);
}
bool same_hare_offset(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
           a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
bool same_hare_manifest(const hare::SegmentManifest& a,const hare::SegmentManifest& b) {
    return a.generation==b.generation && a.entries==b.entries &&
           a.spec.dimension==b.spec.dimension &&
           a.spec.residual_bits==b.spec.residual_bits &&
           a.spec.transform_seed==b.spec.transform_seed;
}
void require_hare_capture_pin(const std::filesystem::path& root,
    const hare::PinnedGeneration& pin,const hare::SegmentManifest& active) {
    if (pin.root()!=std::filesystem::absolute(root))
        throw std::invalid_argument("HARE capture pin belongs to another root");
    if (!same_hare_manifest(pin.manifest(),active))
        throw std::invalid_argument("HARE capture requires the current manifest pin");
}
hare::SearchOptions hare_search_options(const HnswConfig& cfg,size_t k,size_t eligible) {
    if (!k) throw std::invalid_argument("HARE reader requires positive k");
    if (cfg.hare.search==HareSearch::Exhaustive)
        return {k,std::max(k,eligible),hare::ScorePolicy::Precise};
    if (cfg.hare.candidates<k)
        throw std::invalid_argument("HARE candidate budget is smaller than k");
    return {k,cfg.hare.candidates,hare::ScorePolicy::Precise};
}
}
#endif

BertIndex::BertIndex(SBertGGML& emb,HnswConfig& c,const string& n,
                     HareReadOnly reader,void* ptr)
    : embedder(emb),cfg(c),hare_view_(std::move(reader.view)),name(n),
      opaque_ptr(ptr),searchOnly(true) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (!hare_view_)
        throw std::invalid_argument("HARE reader requires a pinned source view");
    check_hare_reader_config(cfg,embedder.embedding_dim(),*hare_view_);
    check_hare_model_identity(hare_view_->pin().root(),cfg,embedder,
        hare_view_->pin().manifest().spec);
    if (cfg.default_search_mode!=SearchModes::Knn)
        throw std::invalid_argument("HARE reader currently supports kNN only");
    initialize_model_profile();
    metric=Metric::L2;
    sentences_path=full_storage_path(name+IndexFileExtensions::sentences);
    offsets_path=full_storage_path(name+IndexFileExtensions::offsets);
    index_path=full_storage_path(name+IndexFileExtensions::hnsw);
    // Do not reopen mutable OBN or load/create an HNSW graph.
    persisted_count=hare_view_->size();
    for (const auto* segment : hare_view_->pin().segments()) {
        for (size_t label : segment->labels()) {
            if (label==std::numeric_limits<size_t>::max())
                throw std::length_error("HARE label exceeds label_count range");
            next_label=std::max(next_label,label+1);
        }
    }
    if (!open_sentences())
        throw std::runtime_error("Cannot open HARE read-only sentence store");
#else
    throw std::logic_error("HARE BertIndex reader was not enabled at build time");
#endif
}

BertIndex::BertIndex(SBertGGML& emb,HnswConfig& c,const string& n,
                     HareWriteBatch batch,void* ptr)
    : embedder(emb),cfg(c),hare_managed_writer_(batch.managed),name(n),
      insertion_policy(InsertionPolicy::Deferred),opaque_ptr(ptr),searchOnly(false) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    initialize_model_profile();
    metric=Metric::L2;
    sentences_path=full_storage_path(name+IndexFileExtensions::sentences);
    offsets_path=full_storage_path(name+IndexFileExtensions::offsets);
    index_path=full_storage_path(name+IndexFileExtensions::hnsw);
    if (std::filesystem::exists(index_path) || std::filesystem::is_symlink(index_path) ||
        std::filesystem::exists(index_path+".deferred") ||
        std::filesystem::is_symlink(index_path+".deferred"))
        throw std::invalid_argument("HARE writer cannot share an existing HIX namespace");
    const auto root=std::filesystem::path(name+".hare");
    hare::ManifestStore store(root);
    const auto spec=store.read().spec;
    check_hare_codec_config(cfg,emb.embedding_dim(),spec);
    check_hare_model_identity(root,cfg,emb,spec);
    // Serialize queue creation and initial OBN admission with independent
    // source capture. Owner acquisition is nonblocking, so a competing
    // writer cannot deadlock with an existing owner waiting for this lock.
    const hare::detail::SourceStateLock state(root,hare::detail::SourceStateLock::Mode::Exclusive);
    hare_append_only_=hare::detail::SourceStateLock::is_append_only(root);
    // Acquire the durable batch owner BEFORE opening the mutable OBN.
    // Keep ownership even after successful queue publication.
    hare_queue_=std::make_shared<hare::DurableAppend>(
        root,batch.max_staged_bytes,batch.max_metadata_bytes,std::move(batch.new_name),true,
        batch.managed?hare::DurableAppend::OpenMode::ResumeOrCreate
                     :hare::DurableAppend::OpenMode::Explicit);
    check_hare_codec_config(cfg,emb.embedding_dim(),hare_queue_->spec());
    const auto manifest=store.read();
    bool already_committed=false;
    for (const auto& entry : manifest.entries) {
        if (entry.name!=hare_queue_->name()) continue;
        if (entry.rows!=hare_queue_->size() || &entry!=&manifest.entries.back())
            throw std::invalid_argument("HARE recovery batch mismatch");
        already_committed=true;
    }
    const auto bytes=file_size(offsets_path);
    // Retained OBN length is the slot high-water mark, including cleared
    // slots. A manifest can have more physical rows than there are labels.
    if (bytes>=0) {
        OffsetFile probe(offsets_path,0,true);
        next_label=OffsetFile::current_capacity(static_cast<size_t>(bytes));
        std::vector<bool> matches(next_label,false);
        // Only metadata companions: do not open, lock or scan the vectors.
        // Later occurrences overwrite earlier matches for the same label.
        // Preserve the auto SID high water even when a slot was deleted.
        size_t committed_rows=0;
        store.visit_metadata(manifest,[&](size_t slot,const OffsetEntry& e) {
            OffsetEntry current{};
            if (!probe.try_get(slot,current) || !e.is_valid())
                throw std::invalid_argument("HARE committed row/OBN label mismatch");
            matches[slot]=current.is_valid() && same_hare_offset(e,current);
            if (hare_append_only_ && (slot!=committed_rows || !matches[slot]))
                throw std::invalid_argument("HARE append-only committed label/OBN mismatch");
            if (hare_append_only_) ++committed_rows;
            auto_sentence_id=std::max(auto_sentence_id.load(),e.sid);
        });
        if (hare_append_only_ && already_committed && hare_queue_->size()>committed_rows)
            throw std::invalid_argument("HARE append-only recovery row count mismatch");
        size_t pending_label=hare_append_only_ && already_committed
            ?committed_rows-hare_queue_->size():committed_rows;
        hare_queue_->visit_pending([&](size_t slot,const OffsetEntry& e) {
            OffsetEntry current{};
            if (!e.is_valid() || !probe.try_get(slot,current) ||
                !same_hare_offset(e,current) ||
                !hare_pending_labels_.insert(slot).second)
                throw std::invalid_argument("HARE pending row/OBN association mismatch");
            if (hare_append_only_ && slot!=pending_label++)
                throw std::invalid_argument("HARE append-only pending label mismatch");
            auto_sentence_id=std::max(auto_sentence_id.load(),e.sid);
        });
        size_t cursor=0;
        probe.for_each([&](size_t slot,const OffsetEntry& e) {
            while (cursor<slot) free_labels.push(cursor++);
            cursor=slot+1;
            const bool pending=hare_pending_labels_.count(slot)!=0;
            if ((!pending || already_committed) && !matches[slot])
                throw std::invalid_argument("HARE occupied OBN slot has no matching current row");
            if (!pending || already_committed) ++persisted_count;
            auto_sentence_id=std::max(auto_sentence_id.load(),e.sid);
        });
        while (cursor<next_label) free_labels.push(cursor++);
        if (hare_append_only_ && (!free_labels.empty() || pending_label!=next_label))
            throw std::invalid_argument("HARE append-only source has holes or unbound labels");
    } else {
        // Even a completely deleted corpus retains its OBN header/slots.
        if (!manifest.entries.empty() || hare_queue_->size())
            throw std::invalid_argument("HARE writer missing retained OBN");
    }
    deferred_count=hare_queue_->size();
    if (!open_sentences())
        throw std::runtime_error("Cannot open HARE writable sentence store");
    offsets=std::make_unique<OffsetFile>(offsets_path,next_label,false,true);
    validate_hare_pending();
#else
    (void)batch;
    throw std::logic_error("HARE BertIndex writer was not enabled at build time");
#endif
}

void BertIndex::ensure_hare_batch(size_t rows) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (!hare_managed_writer_ || !hare_queue_ || hare_batch_poisoned_)
        throw std::logic_error("Managed HARE batch unavailable or requires recovery");
    if (rows>hare_queue_->batch_capacity())
        throw std::length_error("Source exceeds entire HARE batch budget");
    if (!hare_batch_finished_ &&
        (!hare_queue_->can_append() || rows>hare_queue_->remaining_rows()))
        flush(); // bounded, no old numerical corpus admission
    if (hare_batch_finished_) {
        const hare::detail::SourceStateLock state(name+".hare",
            hare::detail::SourceStateLock::Mode::Exclusive);
        hare_queue_->begin_next();
        hare_batch_finished_=false;
    }
#else
    (void)rows;
    throw std::logic_error("HARE writer disabled");
#endif
}

void BertIndex::validate_hare_pending() {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (!hare_queue_ || hare_batch_finished_ || hare_batch_poisoned_)
        throw std::logic_error("HARE batch closed or requires recovery");
    check_hare_codec_config(cfg,embedder.embedding_dim(),hare_queue_->spec());
    if (hare_pending_labels_.size()!=hare_queue_->size())
        throw std::logic_error("HARE pending label count mismatch");
    const bool local=sentences->backend_id()=="file";
    const auto source_bytes=local?sentences->size():0;
    std::unordered_set<size_t> seen;
    hare_queue_->visit_pending([&](size_t slot,const OffsetEntry& e) {
        OffsetEntry current{};
        if (slot>=next_label || !hare_pending_labels_.count(slot) ||
            !seen.insert(slot).second || !e.is_valid() ||
            !offsets->try_get(slot,current) || !same_hare_offset(e,current))
            throw std::invalid_argument("HARE pending row/OBN association mismatch");
        if (local && (e.file_start<0 || e.file_end<=e.file_start ||
                      static_cast<uint64_t>(e.file_end)>source_bytes))
            throw std::invalid_argument("HARE pending source bytes unavailable");
    });
#else
    throw std::logic_error("HARE writer disabled");
#endif
}

size_t BertIndex::append_hare_chunk(const Chunk& chunk,const std::vector<float>& emb,
                                    int64_t sid,uint32_t span) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (!hare_queue_->can_append() || hare_batch_finished_ || hare_batch_poisoned_)
        throw std::logic_error("HARE batch full, closed or sealed");
    if (emb.size()!=embedder.embedding_dim() ||
        chunk.text.empty() || chunk.start_token>UINT32_MAX || chunk.end_token>UINT32_MAX ||
        std::any_of(emb.begin(),emb.end(),[](float v){return !std::isfinite(v);}) ||
        std::all_of(emb.begin(),emb.end(),[](float v){return v==0.0f;}))
        throw std::invalid_argument("Invalid HARE append input");
    // The retained queue owner and serialized shard wrapper exclude
    // other writer operations. Encoding touches only private scratch;
    // a reader can capture while it runs, and failed preparation has
    // not acquired source EX or advanced its revision.
    const auto prepared=hare_queue_->prepare_row(emb);
    const hare::detail::SourceStateLock state(name+".hare",
        hare::detail::SourceStateLock::Mode::Exclusive);
    const bool recycled=!free_labels.empty();
    if (hare_append_only_ && recycled)
        throw std::logic_error("HARE append-only source cannot recycle a label");
    if (!recycled && next_label==std::numeric_limits<size_t>::max())
        throw std::length_error("HARE label range exhausted");
    // Reserve the existing free-list front (or next slot) without
    // consuming it until the queue and offset write have both succeeded.
    const size_t label=recycled?free_labels.front():next_label;
    if (!hare_pending_labels_.insert(label).second)
        throw std::logic_error("HARE allocator selected a pending label");
    bool queued=false;
    try {
        OffsetEntry current{};
        if (offsets->try_get(label,current) && current.is_valid())
            throw std::logic_error("HARE allocator selected an occupied label");
        const int64_t start=sentences->append(chunk.text);
        if (start<0 || chunk.text.size()>static_cast<size_t>(std::numeric_limits<int64_t>::max()-start))
            throw std::runtime_error("Cannot append HARE source chunk");
        const OffsetEntry e{sid,start,start+static_cast<int64_t>(chunk.text.size()),
            static_cast<uint32_t>(chunk.start_token),static_cast<uint32_t>(chunk.end_token),span};
        // Leave the OBN slot cleared until the replacement is encoded
        // in the queue. Otherwise death before queue append could expose
        // an old vector whose source coordinates happen to be identical.
        hare_queue_->append_prepared(prepared,label,e);
        queued=true;
        deferred_count=hare_queue_->size();
        offsets->set(label,e);
    } catch (...) {
        // If a checked queue record was written but its slot write failed,
        // keep the evidence and refuse further operations until recovery.
        // Failed encoding/source writes leave the free slot unconsumed.
        if (queued) hare_batch_poisoned_=true;
        else hare_pending_labels_.erase(label);
        throw;
    }
    (void)allocate_label_internal();
    ++dirty_count;
    if (cfg.flush_offsets_each) offsets->flush(label);
    return label;
#else
    (void)chunk; (void)emb; (void)sid; (void)span;
    throw std::logic_error("HARE writer disabled");
#endif
}

std::shared_ptr<const hare::SourceView> BertIndex::capture_hare_view(
    std::shared_ptr<const hare::PinnedGeneration> pin,
    const std::function<bool(size_t,const OffsetEntry&)>& visible) const {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (!hare_queue_ || hare_batch_poisoned_ || !pin || !visible)
        throw std::invalid_argument("HARE capture requires an intact writer, pin and visibility predicate");
    const auto root=std::filesystem::absolute(name+".hare");
    hare::ManifestStore store(root);
    const hare::detail::SourceStateLock state(root,hare::detail::SourceStateLock::Mode::SharedTry);
    const auto active=store.read();
    require_hare_capture_pin(root,*pin,active);
    const bool committed=std::any_of(active.entries.begin(),active.entries.end(),
        [&](const auto& entry){ return entry.name==hare_queue_->name(); });
    auto result=std::make_shared<const hare::SourceView>(std::move(pin),
        [&](size_t label,const OffsetEntry& e) {
            // Merely comparing OBN coordinates is insufficient when
            // an unpublished replacement has identical metadata.
            if (!committed && hare_pending_labels_.count(label)) return false;
            OffsetEntry current{};
            return offsets->try_get(label,current) && current.is_valid() &&
                   same_hare_offset(current,e) && visible(label,e);
        });
    if (!same_hare_manifest(active,store.read()))
        throw std::runtime_error("HARE manifest changed during source capture; refresh and retry");
    return result;
#else
    (void)pin; (void)visible;
    throw std::logic_error("HARE writer disabled");
#endif
}

std::shared_ptr<const hare::SourceView> BertIndex::capture_hare_view(
    const std::string& name,std::shared_ptr<const hare::PinnedGeneration> pin,
    size_t max_staged_bytes,size_t max_metadata_bytes,
    const std::function<bool(size_t,const OffsetEntry&)>& visible) {
    std::optional<uint64_t> revision;
    return capture_hare_view_impl(name,std::move(pin),max_staged_bytes,
                                  max_metadata_bytes,visible,{},revision,std::nullopt);
}

std::shared_ptr<const hare::SourceView> BertIndex::capture_hare_view_impl(
    const std::string& name,std::shared_ptr<const hare::PinnedGeneration> pin,
    size_t max_staged_bytes,size_t max_metadata_bytes,
    const std::function<bool(size_t,const OffsetEntry&)>& visible,
    const std::shared_ptr<const hare::SourceView>& previous,
    std::optional<uint64_t>& revision,std::optional<size_t> copy_prefix) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (!pin || !visible)
        throw std::invalid_argument("HARE capture requires a pin and visibility predicate");
    const auto root=std::filesystem::absolute(name+".hare");
    hare::ManifestStore store(root);
    std::optional<hare::detail::SourceStateLock> state(std::in_place,root,
        hare::detail::SourceStateLock::Mode::SharedTry);
    const auto active=store.read();
    require_hare_capture_pin(root,*pin,active);
    const auto current_revision=state->revision();
    if (previous && &previous->pin()==pin.get() &&
        current_revision && current_revision==revision) {
        // Source state is stable under the shared lock. The current
        // manifest read and revision establish the capture point.
        // Publication after that read cannot invalidate this old pin.
        return previous;
    }
    const auto pending=hare::DurableAppend::pin_pending_prefix(root,active.spec,
        max_staged_bytes,max_metadata_bytes);
    std::unordered_set<size_t> pending_labels;
    const auto collect_pending=[&] {
        if (!pending) return;
        pending->visit([&](size_t label,const OffsetEntry& e) {
            if (!e.is_valid() || !pending_labels.insert(label).second)
                throw std::invalid_argument("Invalid or repeated pending HARE label");
        });
        // A committed but not yet removed pending file is not a visibility
        // barrier. The manifest binds the immutable committed bundle.
        for (const auto& entry : active.entries) {
            if (entry.name!=pending->name()) continue;
            if (entry.rows!=pending_labels.size() || &entry!=&active.entries.back())
                throw std::invalid_argument("HARE committed pending descriptor mismatch");
            // Refuse an inconsistent committed pending label set.
            for (size_t label : pin->segments().back()->labels())
                if (pending_labels.erase(label)!=1)
                    throw std::invalid_argument("HARE committed pending label mismatch");
            if (!pending_labels.empty())
                throw std::invalid_argument("HARE committed pending label mismatch");
            break;
        }
    };
    // Preserve the public arbitrary-predicate and sparse capture path:
    // all queue validation and source traversal still occur under SH.
    if (!copy_prefix) collect_pending();
    const auto path=name+IndexFileExtensions::offsets;
    std::unique_ptr<OffsetFile> snapshot;
    if (std::filesystem::exists(path) || std::filesystem::is_symlink(path))
        snapshot=std::make_unique<OffsetFile>(path,0,true);
    else if (!active.entries.empty())
        throw std::invalid_argument("HARE source capture missing retained OBN");
    const auto verify_manifest=[&] {
        // Publication/cleanup of an immutable pending queue does not
        // require the source lock. Validate the capture's generation
        // before allowing it to escape.
        if (!same_hare_manifest(active,store.read()))
            throw std::runtime_error("HARE manifest changed during source capture; refresh and retry");
    };
    std::vector<OffsetEntry> copied;
    if (copy_prefix) {
        // Managed dense-label reader: the caller proved this prefix
        // covers every label of the pin and is bounded by physical rows.
        // Pin the complete pending prefix and copy the OBN under SH,
        // then release SH before scanning records and building masks.
        if (snapshot) copied=snapshot->snapshot_prefix(*copy_prefix);
        snapshot.reset();
        verify_manifest();
        state.reset();
        // Subsequent source mutation cannot alter copied offsets, the
        // captured complete record prefix, or this immutable pin. The
        // saved token identifies the capture point, not the end of mask
        // construction. The descriptor remains readable after unlink.
        collect_pending();
    }
    if (copy_prefix) {
        // Fold pending suppression into the private dense snapshot
        // once, rather than doing a hash lookup for every latest row.
        // Committed pending labels have already been removed above.
        for (size_t label : pending_labels)
            if (label<copied.size()) copied[label]=OffsetEntry{};
    }
    auto result=std::make_shared<const hare::SourceView>(std::move(pin),
        [&](size_t label,const OffsetEntry& e) {
            if (copy_prefix) {
                if (label>=copied.size()) return false;
                const auto& current=copied[label];
                return current.is_valid() && same_hare_offset(current,e) && visible(label,e);
            }
            if (pending_labels.count(label)) return false;
            OffsetEntry current{};
            return snapshot && snapshot->try_get(label,current) &&
                   current.is_valid() && same_hare_offset(current,e) && visible(label,e);
        });
    // Public arbitrary predicates and sparse-label fallback retain the
    // original protected traversal and end-of-capture validation.
    if (state) verify_manifest();
    revision=current_revision;
    return result;
#else
    (void)name; (void)pin; (void)max_staged_bytes; (void)max_metadata_bytes; (void)visible;
    (void)previous; (void)revision; (void)copy_prefix;
    throw std::logic_error("HARE reader disabled");
#endif
}

// TODO: add a reset_search_ctrl()
//
// This would reset the epsilon and ef to the values in the main
// configuration
//

void BertIndex::clear() {
    require_graph_operation();
    if (searchOnly) {
       LOG_INFO_S() << "[clear] Can't clear  " << name << " as its set searchOnly";
       return;
    }
    acquire_lock(); // 🔒 Ensure no one else writes
    ScopedLock guard([&]() { release_lock(); }); // auto-unlock

    if (cfg.debug)
        LOG_INFO_S() << "[clear] Resetting index at " << name;

    // --- Step 1: Close open resources ---
    if (offsets) {
        offsets->flush();
        offsets.reset();
    }

    close_sentences();

    drop_deferred();

    // --- Step 2: Remove existing files ---
    auto try_remove = [&](const std::string &path) {
        std::error_code ec;
        if (std::filesystem::exists(path)) {
            std::filesystem::remove(path, ec);
            if (ec && cfg.debug)
                LOG_WARN_S() << "[clear] Could not remove " << path << ": " << ec.message();
        }
    };

    try_remove(index_path);       // e.g., default.hnsw
    try_remove(offsets_path);     // e.g., default.off
    try_remove(sentences_path);   // e.g., default.sfs

    // Need to remove our adaptive tuning files too
    try_remove( full_storage_path(name + IndexFileExtensions::tuner));
    try_remove( full_storage_path(name + IndexFileExtensions::eps));

    // Reset to HNSWConfig values
    search_ctrl.set_ef(cfg.ef_search);
    search_ctrl.set_epsilon(0.0f);

    // --- Step 3: Reinitialize new, empty files ---
    offsets = std::make_unique<OffsetFile>(offsets_path, cfg.max_elements);
#if 0
    sentences_file.open(sentences_path, std::ios::out | std::ios::trunc | std::ios::binary);
    sentences_file.close(); // leave empty
#endif

    // Recreate an empty HNSW index
    if (index) index->clear();

    // --- Step 4: Reset runtime counters ---
    next_label = 0;
    while (!free_labels.empty()) free_labels.pop();  // clear all recycled labels
    dirty_count = 0;
    persisted_count = 0;
    auto_sentence_id = 0;

    // --- Step 5: Optionally persist meta, hyperparameters etc ---
    // save_meta();

    if (cfg.debug)
        LOG_INFO_S() << "[clear] Index \"" << name << "\" successfully reset.";
}




BertIndex::~BertIndex() {
    if (hare_managed_writer_) {
        // Preserve the manager's existing best-effort close semantics.
        // A failed publish keeps its pending recovery evidence.
        try { flush(); }
        catch (const std::exception& e) {
            LOG_ERROR_S() << "HARE managed close could not publish " << name << ": " << e.what();
        } catch (...) {}
    }
    if (!searchOnly && !is_hare_writer()) {
        try {
            search_ctrl.save(name);
            flush(); // Replay queued points and persist before closing.
            remove_lockfile();
        } catch (...) {
            // destructor should not throw
        }
    }
    close_sentences();
}


// --- chunking ---

#if 0

std::vector<Chunk> BertIndex::chunk_tokens(std::string_view sentence, ModelClass model_class, double overlap_percent) {
    std::vector<Chunk> chunks;

    // 1. Tokenize into string_views (Zero-copy stack scan)
    std::vector<std::string_view> tokens;
    tokens.reserve(256); // Optimized buffer allocation size for modern context lengths

    size_t i = 0;
    const size_t n = sentence.size();

    while (i < n) {
        while (i < n && std::isspace((unsigned char)sentence[i])) i++;
        size_t start = i;

        while (i < n && !std::isspace((unsigned char)sentence[i])) i++;

        if (start < i) {
            tokens.emplace_back(sentence.data() + start, i - start);
        }
    }

    size_t n_tokens = tokens.size();
    if (n_tokens == 0) return chunks;

    // 2. Fetch dynamic thresholds based on the loaded GGUF model properties
    ChunkConfig dynamic_cfg = model_chunk_config(model_class);
    size_t max_tokens = dynamic_cfg.max_tokens;
    
    // Protected by your validation trap [0, 1), guaranteeing overlap < max_tokens
    size_t overlap = (size_t)(overlap_percent * max_tokens); 

    // 3. Sliding Window Chunking Execution Loop
    size_t start_tok = 0;
    while (start_tok < n_tokens) {
        size_t end_tok = std::min(start_tok + max_tokens, n_tokens);

        // Build chunk string layout with a single continuous reservation
        std::string text;
        size_t approx_len = 0;
        for (size_t t = start_tok; t < end_tok; t++) {
            approx_len += tokens[t].size() + 1;
        }
        text.reserve(approx_len);

        for (size_t t = start_tok; t < end_tok; t++) {
            if (!text.empty()) text.push_back(' ');
            text.append(tokens[t].data(), tokens[t].size());
        }

        // std::move transfers the buffer pointer, bypassing deep character copies
        chunks.push_back({std::move(text), start_tok, end_tok});

        if (end_tok == n_tokens) break;
        
        // Window sliding logic
        size_t next_start = end_tok - overlap;
        start_tok = (next_start <= start_tok) ? start_tok + 1 : next_start; 
    }

    return chunks;
}

#endif

#if 1

// --- chunking (zero-copy tokenization & direct memory slicing) ---
std::vector<Chunk> BertIndex::chunk_tokens(std::string_view sentence) {
    std::vector<Chunk> chunks;
    
    // 1. Tokenize into string_views (Zero-copy stack scan)
    std::vector<std::string_view> tokens;

    // Hyper-optimized buffer allocation heuristic to prevent heap reallocations
    size_t estimated_tokens = sentence.size() / 4;
    tokens.reserve(std::max(estimated_tokens, model_profile.max_tokens));

    size_t i = 0;
    const size_t n = sentence.size();

    while (i < n) {
        // Skip whitespace
        while (i < n && std::isspace((unsigned char)sentence[i])) i++;
        size_t start = i;

        // Read token
        while (i < n && !std::isspace((unsigned char)sentence[i])) i++;

        if (start < i) {
            tokens.emplace_back(sentence.data() + start, i - start);
        }
    }

    size_t n_tokens = tokens.size();
    // Guard: If there is no text or no tokens, exit immediately
    if (n_tokens == 0) return chunks;

    // 2. Synchronize configuration boundaries using your optimized profile state
    size_t max_tokens   = model_profile.max_tokens;
    size_t overlap      = model_profile.overlap_tokens;

    // 3. Sliding Window Chunking Execution Loop
    size_t start_tok = 0;
    while (start_tok < n_tokens) {
        size_t end_tok = std::min(start_tok + max_tokens, n_tokens);

        if (start_tok >= end_tok) break; // Structural failsafe

        // --- THE ZERO-COPY MEMORY SLICE ---
        // Grab the start pointer of the first token in the window
        const char* chunk_start_ptr = tokens[start_tok].data();
        
        // Grab the end pointer of the last token in the window (data start + character length)
        const char* chunk_end_ptr = tokens[end_tok - 1].data() + tokens[end_tok - 1].size();
        
        // Calculate the exact distance between them in memory
        size_t chunk_char_length = chunk_end_ptr - chunk_start_ptr;

        // Instantiate the text string by doing a single, pristine block-copy of that range
        std::string text(chunk_start_ptr, chunk_char_length);

        // Track chunk only if it contains legitimate character data
        if (!text.empty()) {
            chunks.push_back({std::move(text), start_tok, end_tok});
        }

        if (end_tok == n_tokens) break;

        // Window sliding using cached values with guaranteed forward progress
        size_t next_start = end_tok - overlap;
        start_tok = (next_start <= start_tok) ? start_tok + 1 : next_start;
    }

    return chunks;
}


#elif 0


// --- chunking (zero-copy tokenization) ---
std::vector<Chunk> BertIndex::chunk_tokens(std::string_view sentence) {
    std::vector<Chunk> chunks;

    // --- Tokenize into string_views (no allocations) ---
    std::vector<std::string_view> tokens;

#if 0
    tokens.reserve(256); // Was 64. Optimized buffer allocation size for modern context lengths
#else
    // A rough English heuristic is ~4.5 characters per token. 
    // We reserve either the estimated total token count of the whole sentence, 
    // or at least our minimum chunk window size so small strings don't reallocate.
    size_t estimated_tokens = sentence.size() / 4; 
    tokens.reserve(std::max(estimated_tokens, model_profile.max_tokens));
#endif

    size_t i = 0;
    const size_t n = sentence.size();

    while (i < n) {
        // skip whitespace
        while (i < n && std::isspace((unsigned char)sentence[i])) i++;
        size_t start = i;

        // read token
        while (i < n && !std::isspace((unsigned char)sentence[i])) i++;

        if (start < i) {
            tokens.emplace_back(sentence.data() + start, i - start);
        }
    }
    // --- Chunking ---
    size_t n_tokens = tokens.size();
    size_t max_tokens = is_hare_writer()?model_profile.max_tokens:cfg.max_tokens_per_chunk;
    size_t min_overlap = 0;

    size_t overlap   = model_profile.overlap_tokens;
    size_t max_token = model_profile.max_tokens;

    size_t start_tok = 0;
    while (start_tok < n_tokens) {
        size_t end_tok = std::min(start_tok + max_tokens, n_tokens);

        // --- Build chunk text (single allocation) ---
        std::string text;

        // Optional: reserve approximate size
        size_t approx_len = 0;
        for (size_t i = start_tok; i < end_tok; i++) {
            approx_len += tokens[i].size() + 1;
        }
        text.reserve(approx_len);

        for (size_t i = start_tok; i < end_tok; i++) {
            if (!text.empty()) text.push_back(' ');
            text.append(tokens[i].data(), tokens[i].size());
        }

        chunks.push_back({text, start_tok, end_tok});

        if (end_tok == n_tokens) break;
        start_tok = end_tok - overlap;
    }

    return chunks;
}



#else
std::vector<Chunk> BertIndex::chunk_tokens(const std::string &sentence) {
    std::vector<Chunk> chunks;

    // Naive tokenization: split by whitespace
    // (replace with actual tokenizer if available)
    std::istringstream iss(sentence);
    std::vector<std::string> tokens;
    std::string tok;
    while (iss >> tok) {
        tokens.push_back(tok);
    }

    size_t n_tokens = tokens.size();
    size_t max_tokens = cfg.max_tokens_per_chunk;   // configurable
    size_t overlap = (size_t)(cfg.overlap_percent * max_tokens / 100.0);

    size_t start = 0;
    while (start < n_tokens) {
        size_t end = std::min(start + max_tokens, n_tokens);

        // Build chunk text from tokens[start:end)
        std::string text;
        for (size_t i = start; i < end; i++) {
            if (!text.empty()) text += " ";
            text += tokens[i];
        }

        chunks.push_back({text, start, end});

        if (end == n_tokens) break;
        start = end - overlap;  // slide with overlap
    }

    return chunks;
}
#endif


/// 

#if 1

// Append (auto generate sentence_id) -> returns label

size_t BertIndex::append(const string_view sentence) {
    if (!is_hare_writer()) require_graph_operation();
    if (is_hare_writer() && (hare_batch_poisoned_ ||
                            (hare_batch_finished_ && !hare_managed_writer_)))
        throw std::logic_error("HARE batch closed or requires recovery");
   if (auto_sentence_id == 0) {
     // compute max SID
     offsets->for_each([&](size_t, const OffsetEntry &e) {
        if (e.sid > auto_sentence_id) auto_sentence_id = e.sid; });
    }

    if (is_hare_writer() && auto_sentence_id==std::numeric_limits<int64_t>::max())
        throw std::length_error("HARE automatic SID exhausted");
    int64_t sid = ++auto_sentence_id;
    if (cfg.debug)
       LOG_DEBUG_S() << "Append @" << sid << ": " << sentence;
    return append(sentence, sid);
}


bool BertIndex::acquire_lock() const {
    if (!file_lock) {
        std::string lock_path = full_storage_path(name + IndexFileExtensions::lock);
        file_lock = std::make_unique<FileLock>(lock_path);
    }

    if (!file_lock->try_lock()) {
        throw std::runtime_error("Index locked by another process: " + name);
        return false;
    }

    if (cfg.debug)
        LOG_DEBUG_S() << "Lock acquired for write: " << name;
    return true;
}

void BertIndex::release_lock() const {
    if (file_lock) {
        file_lock->unlock();
        if (cfg.debug)
            LOG_DEBUG_S() << "Lock released for write: " << name;
    }
}


#include <signal.h>

// Is the process running by someone else???
static bool pid_active_other(pid_t pid) {
#if defined(_MSDOS) || defined(_WIN32)
  /* Note: Could do better - maybe later.  */
  //Only need to check processes that are no me!
  if(pid == GetCurrentProcessId()) return false;
  HANDLE hProc = NULL;
  if(!(hProc = OpenProcess(PROCESS_QUERY_INFORMATION, FALSE, pid))) return false;
  CloseHandle(hProc);
  return true;
#else
    while(waitpid(-1, 0, WNOHANG) > 0) {
        // Wait for defunct....
    } 
  // Only need to check processes that are not me!
  if (pid <= 0 || pid == ::getpid()) return false; // Its me
  if (kill (pid, 0) == -1 &&  errno == ESRCH)
    return false;
  return true; // Looks OK
#endif  
}       

int BertIndex::wait_lock() const {
    std::string lock_path = full_storage_path(name + IndexFileExtensions::lock);
    if (file_size (lock_path) > 0) {
      std::ifstream ifs(lock_path);
      int pid = -1;
      ifs >> pid;
      if (!pid_active_other(pid))
	return 0; 
      // File locked by another process
      LOG_INFO_S() << "Index \"" << name
	<< "\" locked by another process " << pid << " waiting";
      if (!wait_for_file_removal(lock_path, std::chrono::seconds(60)))
        return pid;
     LOG_INFO_S() << "Index \"" << name << "\" append continuing.";
    }
    if (!acquire_lock()) return -1;
    return 0;
}

bool BertIndex::remove_lockfile() const {
   const std::string lock_path = full_storage_path(name + IndexFileExtensions::lock);
   if (file_exists(lock_path)) {
     return  std::filesystem::remove(lock_path);
   }
   return true;
}

// In BertIndex — batch-encodes with prefix, parallel to encode_text()
std::vector<std::vector<float>>
BertIndex::encode_texts(const std::vector<std::string>& texts, bool search)
{
    const char *prefix = embedding_prefix(model_profile.model_class, search);

    if (prefix == nullptr) {
        // No prefix needed — pass directly to embedder batch
        return embedder.encode_batch(texts);
    }

    // Prepend prefix to each text
    bert_strings prefixed;
    prefixed.reserve(texts.size());
    size_t prefix_len = std::strlen(prefix);
    for (const auto &t : texts) {
        std::string p;
        p.reserve(prefix_len + t.size());
        p = prefix;
        p += t;
        prefixed.push_back(std::move(p));
    }
    return embedder.encode_batch(prefixed);
}


std::vector<float> BertIndex::encode_text(const std::string& text, bool search)
{
   if (text.empty()) return {}; // Empty text 

  // Determine prefix (empty for VANILLA)
  const char *prefix = embedding_prefix(model_profile.model_class, search);

   if (prefix == nullptr)
    {
      // No copy — pass original string directly
      auto vec = embedder.encode_text(text, cfg.debug); // Mutex set in SBert class
#if 0
	// --- DIAGNOSTIC NORMALIZATION CHECK ---
	float dot_product_self = 0.0f;
	for (float val : vec) {
	    dot_product_self += val * val;
	}

	std::cerr << "\n[DIAGNOSTIC] Vector Magnitude Check:\n"
          << " -> Sum of Squares (||v||^2): " << dot_product_self << "\n"
          << " -> L2 Norm Length (||v||):   " << std::sqrt(dot_product_self) << "\n";
	if (std::abs(dot_product_self - 1.0f) > 1e-3f) {
   	 std::cerr << " -> STATUS: ❌ NOT NORMALIZED! (Raw magnitudes are polluting distance math)\n\n";
	} else {
    	std::cerr << " -> STATUS:  PERFECTLY NORMALIZED! (Out-of-the-box IP is safe)\n\n";
	}
#endif
      if (vec.empty() || is_zero_vector(vec))
        return {};
      return vec;
    }

   // Only allocate when prefix needed — reserve exact size
   std::string prefixed;
   prefixed.reserve(strlen(prefix) + text.size());
   prefixed  = prefix;
   prefixed += text;
   return embedder.encode_text(prefixed, cfg.debug); // Mutex set in SBert class
}

// Append with explicit sentence_id -> returns label

// Takes 1) a string of any length. Longer strings get sliced into chunks
// 2) A hex/base64 encoded string representing the Float32 vector of the embedding.
// This can be potentially useful in some edge use cases such as when it is
// desireable to store the embedding vector in the document. A typical application
// is for image retrieval. Its main constraint is that the dimension of the
// vector MUST be the same as the dimension specified for the index. 
// Should something else be desired we'd have to handle that in the ShardedIndex
// class by creating a new shard with the appropriate dimension.  

#if 1

size_t BertIndex::append(const std::string_view sentence, int64_t sentence_id, uint32_t span)
{
    if (searchOnly)
        throw std::logic_error("Cannot append to a read-only index: " + name);
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_queue_) {
        if (hare_batch_poisoned_ || (!hare_managed_writer_ &&
                (hare_batch_finished_ || !hare_queue_->can_append())))
            throw std::logic_error("HARE batch closed, sealed or full");
        check_hare_codec_config(cfg,embedder.embedding_dim(),hare_queue_->spec());
        if (!span && sentence.size()>UINT32_MAX)
            throw std::length_error("HARE source span exceeds existing OffsetEntry range");
        if (!model_profile.max_tokens || model_profile.overlap_tokens>=model_profile.max_tokens)
            throw std::invalid_argument("Invalid HARE chunk window");
    }
#endif

    // std::cerr << "Append \"" << sentence << "\" span=" << span << std::endl;

    if (!is_hare_writer() && cfg.lock_on_append && wait_lock()) {
        LOG_FATAL_S() << "Can't append, other process competing (race).";
        return 0;
    }

    if (span == 0) span = sentence.length();

    bool insert_raw = false;
    std::vector<Chunk> chunks;

    // Detect pre-encoded vector pass-through (hex float32, base64, float array)
    enum { _none, _float32, _base64, _arrays, _hex_int8, _hex_int4, _hex_binary } encoding;

    if (schmate_util::isEncodedFloat32Vector(sentence, embedder.n_embd))
        encoding = _float32;
    else if (schmate_util::isBase64Float32Vector(sentence, embedder.n_embd))
        encoding = _base64;
    else if (schmate_util::isFloatArrayVector(sentence, embedder.n_embd))
        encoding = _arrays;
    else
        encoding = _none;

    if (encoding != _none) {
        chunks.emplace_back(std::string(sentence.data(), sentence.size()), 0, sentence.size());
        insert_raw = true;
    } else {
        chunks = chunk_tokens(sentence);
    }

#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_managed_writer_) {
        if (chunks.empty()) return 0;
        // Reject an oversized logical source before inference or any
        // source writes. Rotate without recomputing its embeddings.
        ensure_hare_batch(chunks.size());
    }
#endif
    // Make sure sentence_id is monotonic
    if (sentence_id > auto_sentence_id) auto_sentence_id = sentence_id;

    // --- Phase 1: Batch-encode all plain-text chunks up front ---
    // Only done for the non-raw path. Raw path decodes its own vectors per-chunk below.
    std::vector<std::vector<float>> embeddings;
    if (!insert_raw && !chunks.empty()) {
        std::vector<std::string> texts;
        texts.reserve(chunks.size());
        for (const auto &chunk : chunks)
            texts.push_back(chunk.text);
        embeddings = encode_texts(texts, /*search=*/false);
    }

    size_t last_label = 0;
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_queue_) {
        // Capacity belongs to this batch, not the HNSW configuration.
        // Preflight all chunks before writing source bytes or offsets.
        const size_t new_slots=chunks.size()>free_labels.size()
            ? chunks.size()-free_labels.size():0;
        if (chunks.size()>hare_queue_->remaining_rows() ||
            new_slots>std::numeric_limits<size_t>::max()-next_label)
            throw std::length_error("HARE batch capacity exhausted");
        if (insert_raw) {
            std::vector<float> emb;
            switch (encoding) {
                case _float32: emb=schmate_util::hexToFloat32(chunks[0].text); break;
                case _base64: emb=schmate_util::base64ToFloat32(chunks[0].text); break;
                case _arrays: emb=schmate_util::floatArrayToFloat32(chunks[0].text); break;
                default: break;
            }
            embeddings.push_back(std::move(emb));
        }
        if (embeddings.size()!=chunks.size())
            throw std::invalid_argument("HARE embedding batch count mismatch");
        for (const auto& emb : embeddings)
            if (emb.size()!=embedder.embedding_dim() || is_zero_vector(emb) ||
                std::any_of(emb.begin(),emb.end(),[](float v){return !std::isfinite(v);}))
                throw std::invalid_argument("Invalid HARE embedding");
        for (size_t i=0;i<chunks.size();++i)
            last_label=append_hare_chunk(chunks[i],embeddings[i],sentence_id,span);
        return last_label;
    }
#endif

    // --- Phase 2: Store chunks and insert into HNSW ---
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        auto &chunk = chunks[ci];

        size_t label = allocate_label();

        // --- Write sentence chunk to sentences store ---
        int64_t file_start = sentences->append(chunk.text);
        if (file_start < 0) {
            // handle error
        }
        int64_t file_end = file_start + chunk.text.size();

        if (file_start == -1 || file_end == -1)
            LOG_ERROR_S() << "BAD Sentence address [" << file_start << "," << file_end << "]\n";

        // --- Embed and insert into HNSW index ---
        if (insert_raw) {
            std::vector<float> emb;
            switch (encoding) {
                case _float32: emb = schmate_util::hexToFloat32(chunk.text);        break;
                case _base64:  emb = schmate_util::base64ToFloat32(chunk.text);     break;
                case _arrays:  emb = schmate_util::floatArrayToFloat32(chunk.text); break;
                default: break;
            }
            add_or_defer(emb.data(), (hnswlib::labeltype)(label));
        } else {
            auto &emb = embeddings[ci];

            if (emb.empty()) {
	      LOG_ERROR_S() << "Safety Intercept: Engine generated an empty vector for chunk: " << chunk.text;
	      return label;
	    }
	    if (emb.size() != embedder.n_embd) {
              LOG_ERROR_S() << "Dimension mismatch. Index expected " << embedder.n_embd << " but received " << emb.size();
	      return label;
	    } 
            if (is_zero_vector(emb)) {
              LOG_ERROR_S() << "Safety Intercept: Engine generated an invalid vector for chunk: " << chunk.text;
	      return label;
            }
	    // OK: Add point
            add_or_defer(emb.data(), (hnswlib::labeltype)(label));
        }

        // --- Write OffsetEntry into mmap ---
        OffsetEntry e{
            sentence_id,
            file_start,
            file_end,
            static_cast<uint32_t>(chunk.start_token),
            static_cast<uint32_t>(chunk.end_token),
            span
        };

        // std::cout << "Set label " << label << "\n";
        offsets->set(label, e); // In-memory only: writes into mmap region directly

        // Incremental durability: offset file always consistent on disk
        // while deferring heavy I/O (HNSW saves) until necessary.
        if (cfg.flush_offsets_each)
            offsets->flush(label); // Syncs only 32 bytes (1 entry)

        if (cfg.debug) {
            LOG_DEBUG_S() << "append label=" << label
                          << " sid=" << sentence_id
                          << " tok=[" << chunk.start_token
                          << "," << chunk.end_token << ")"
                          << " file=[" << file_start
                          << "," << file_end << ")";
        }

        last_label = label;
    }

    dirty_count++;
    if (dirty_count >= cfg.flush_threshold && deferred_count == 0) {
        // Explicit flush/finalization drains the deferred queue.
        flush();
    }

   // } // for
    return last_label; // return last label inserted for convenience
}


#else


size_t BertIndex::append(const std::string_view sentence, int64_t sentence_id, uint32_t span) {

// std::cerr << "Append \"" << sentence << "\"  span=" << span << std::endl;

    if (cfg.lock_on_append && wait_lock()) {
        LOG_FATAL_S() << "Can't append, other process competing (race).";
        return 0;
    }
    if (span == 0) span = sentence.length();


    bool insert_raw = false;
    std::vector<Chunk> chunks;

   // NEW: If the sentence passed is a string containing a hex or base64
   // encoded vector of the right dim then treat as such (pass-through)
   //
   // We've added Base64 since it is the overwhelming standard for binary-in-text formats.
   // Here's the landscape for Base64:
   //  - MongoDB Atlas Vector Search — BSON binary subtype 0x09, exported as base64 in Extended JSON
   //  - Elasticsearch/OpenSearch — dense_vector fields serialized as base64 in bulk API
   //  - PostgreSQL pgvector — binary protocol uses base64 when exported via JSON
   //  - Google Vertex AI Vector Search — base64 in REST API payloads
   //  - Amazon OpenSearch — base64 for binary vector serialization
   //  - Pinecone — base64 in their JSON export format
   //  - Weaviate — base64 for binary vector fields in GraphQL/REST responses
   //  - BSON/MessagePack — binary types always base64 when rendered to JSON/XML
   //
   // And for transport:
   //  - Protocol Buffers over HTTP — bytes fields become base64 in JSON transcoding (per proto3 JSON mapping spec)
   //  - JWT — base64url for all binary payloads
   //  - XML Binary — xs:base64Binary is the W3C standard type for binary in XML Schema
   //
   // The landscape for Hex:
   //  - re-Isearch pipeline — deliberate choice for human readability
   //  - Some assorted (niche) internal research pipelines — easier to eyeball and debug than base64
   //  - Faiss — when manually serializing index entries for debugging
   //  - GeoJSON — sometimes hex for geometry binary extensions (non-standard)
   //  - Ethereum/Web3 — 0x-prefixed hex is the universal binary encoding convention, including for
   // embeddings stored on-chain (a niche use case)

   // For now we ONLY care about Fp32.. Extended should we need it in the future
    enum { _none, _float32, _base64, _arrays, _hex_int8, _hex_int4, _hex_binary } encoding;

    if (schmate_util::isEncodedFloat32Vector(sentence, embedder.n_embd))
       encoding = _float32;
    else if (schmate_util::isBase64Float32Vector(sentence, embedder.n_embd))
       encoding = _base64;
    else if (schmate_util::isFloatArrayVector(sentence, embedder.n_embd))
       encoding = _arrays;
    else
       encoding = _none;

   if (encoding != _none)
     {
       chunks.emplace_back(std::string(sentence.data(), sentence.size()), 0, sentence.size());
       insert_raw = true;
     }
   else
     {
       // Plain text — embed via configured model
       chunks = chunk_tokens(sentence);
     }

    size_t last_label = 0;

    // Make sure monotonic
    if (sentence_id > auto_sentence_id) auto_sentence_id = sentence_id; 

    for (auto &chunk : chunks) {
        size_t label = allocate_label();

//  std::cerr << "GOT A CHUNK = \"" << chunk.text << "\"" << std::endl;
        int64_t file_start = sentences->append(chunk.text);
	if (file_start < 0) {
	  // handle error
	}
	int64_t file_end = file_start + chunk.text.size();
	if (file_start == -1 || file_end == -1)
	  LOG_ERROR_S() << "BAD Sentence address [" << file_start << "," << file_end << "]\n"; 

        // --- Insert into HNSW index ---
        // encode & add
        if (insert_raw)
         {
           std::vector<float> emb;
           switch (encoding)
             {
               case _float32:
                 emb = schmate_util::hexToFloat32(chunk.text);
                 break;
               case _base64:
                 emb = schmate_util::base64ToFloat32(chunk.text);
                 break;
               case _arrays:
                 emb = schmate_util::floatArrayToFloat32(chunk.text);
                 break;
               default: break;
             }
           index->addPoint(emb.data(), (hnswlib::labeltype)(label));
         }
       else
         {
           auto emb = encode_text(chunk.text);

	   if (emb.empty() || emb.data() == nullptr) {
	      LOG_ERROR_S() << "Safety Intercept: Engine generated a null vector for chunk: " << chunk.text;
	      return label; // Halt immediately instead of panicking the engine process!
	   }
	  // Ensure the vector length perfectly satisfies the index design bounds
	  if (emb.size() != embedder.n_embd) {
	      LOG_ERROR_S() << "Dimension mismatch. Index expected " << embedder.n_embd
                      << " but received " << emb.size();
	      return label;
	  }
           index->addPoint(emb.data(), (hnswlib::labeltype)(label));
         }

        // --- Write OffsetEntry into mmap ---
        OffsetEntry e{ sentence_id,
		       file_start,
		       file_end, 
                       static_cast<uint32_t>(chunk.start_token),
                       static_cast<uint32_t>(chunk.end_token),
		       span
                       };
	// std::cout << "Set label " << label << "\n";
        offsets->set(label, e); // In-memory only: Writes into mmap region directly

        // Incremental durability (the offset file is always consistent on disk)
        // while deferring heavy I/O (HNSW saves) until necessary.

        if (cfg.flush_offsets_each)
	   offsets->flush(label); // Syncs only 32 bytes (1 entry) 

        if (cfg.debug) {
             LOG_DEBUG_S() << "append label=" << label
                      << " sid=" << sentence_id
                      << " tok=[" << chunk.start_token
                      << "," << chunk.end_token << ")"
                      << " file=[" << file_start
                      << "," << file_end << ")";
        }

        last_label = label;
    }

    dirty_count++;
    if (dirty_count >= cfg.flush_threshold) {
        // dirty_count  Triggers index flush: Used to throttle HNSW saves
        flush();
    }

    return last_label; // return last label inserted for convenience
}

#endif


// remove / undelete (unchanged except usage)
#if 1


std::vector<size_t> BertIndex::find_labels_by_sid(int64_t sid) const
{
#if defined(SCHMATE_ENABLE_HARE_READER)
  if (hare_view_) return hare_view_->find_labels_by_sid(sid);
#endif
  return offsets->find_labels_by_sid(sid);
}


void BertIndex::remove(size_t label) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_queue_) {
        if (hare_append_only_)
            throw std::logic_error("Physical deletion is not permitted in a HARE append-only namespace");
        if (hare_managed_writer_) {
            if (hare_pending_labels_.count(label)) flush();
            ensure_hare_batch(0);
        }
        if (hare_batch_finished_ || hare_batch_poisoned_)
            throw std::logic_error("HARE batch closed or requires recovery");
        const hare::detail::SourceStateLock state(name+".hare",
            hare::detail::SourceStateLock::Mode::Exclusive);
        if (hare_pending_labels_.count(label))
            throw std::logic_error("Cannot recycle a pending HARE label; publish its batch first");
        OffsetEntry current{};
        if (label>=next_label || !offsets->try_get(label,current))
            throw std::out_of_range("HARE remove label out of range");
        if (!current.is_valid()) return; // already cleared, no duplicate free slot
        if (!persisted_count) throw std::logic_error("HARE live row count underflow");
        // A failed positional write can leave uncertain slot contents.
        try {
            offsets->set(label,{});
            --persisted_count;
            free_labels.push(label);
        } catch (...) { hare_batch_poisoned_=true; throw; }
        ++dirty_count;
        if (cfg.flush_offsets_each) offsets->flush(label);
        return;
    }
#endif
    require_graph_operation();
    if (deferred_count) flush(); // A queued label must exist before it can be deleted.
    ensure_graph(true, std::max<size_t>(1, next_label));
    index->markDelete(label);

    // clear offset entry
    OffsetEntry empty{};
    offsets->set(label, empty);

    // recycle label
    free_labels.push(label);

    if (++dirty_count > cfg.flush_threshold) flush();
}


size_t BertIndex::removeDeletedElements(std::function<bool(size_t)>isDeleted) {
    require_graph_operation();
  if (deferred_count) flush();
  ensure_graph(true, std::max<size_t>(1, next_label));
  const size_t deleted = index->updateDeletedElements(isDeleted);
  if (deleted) {
    LOG_INFO_S() << "Deleted " << deleted << " elements from vector db";
    dirty_count += deleted;
    if (dirty_count > cfg.flush_threshold) flush();
  }
  return deleted;

}


void BertIndex::undelete(size_t label, const OffsetEntry &entry) {
    require_graph_operation();
    if (deferred_count) flush();
    ensure_graph(true, std::max<size_t>(1, next_label));
    // restore offset entry
    offsets->set(label, entry);

    // restore in HNSW graph
    index->unmarkDelete(label);

    if (++dirty_count >= cfg.flush_threshold) flush();
}


#else
    void BertIndex::remove(size_t label) {
        if (index) index->markDelete((hnswlib::labeltype)label);

        // zero offsets (mark deleted persistently)
        fstream ofs(offsets_path, ios::in | ios::out | ios::binary);
        if (ofs) {
            ofs.seekp((streamoff)label * 16);
            write_int64(ofs, 0);
            write_int64(ofs, 0);
            ofs.flush();
        }

        dirty_count++;
    }

    void BertIndex::undelete(size_t label) {
        if (index) index->unmarkDelete((hnswlib::labeltype)label);
        // Note: offsets file still zero for deleted; if you want to undelete you must re-write offsets.
        dirty_count++;
    }

    // accessor: number of labels allocated (next_label)
    size_t BertIndex::label_count() const {
        return next_label;
    }
#endif

#else

void BertIndex::append(const string & sentence) {
    int64_t sid = ++auto_sentence_id;
    append(sentence, sid);
}

void BertIndex::append(const string & sentence, int64_t sentence_id) {
    auto chunks = chunk_tokens(sentence, cfg.max_tokens_per_chunk, cfg.overlap_percent);

    fstream ofs(offsets_path, ios::in|ios::out|ios::binary|ios::app);
    if (!ofs) ofs.open(offsets_path, ios::out|ios::binary);

    ofstream sfs(sentences_path, ios::app|ios::binary);

    for (auto &chunk : chunks) {
        size_t label = next_label++;

        // write text
        sfs.seekp(0, ios::end);
        int64_t start = (int64_t)sfs.tellp();
        sfs.write(chunk.text.data(), chunk.text.size());
        sfs.put('\n');
        int64_t end = (int64_t)sfs.tellp();

        // write offsets
        ofs.seekp(label*16);
        write_int64(ofs, start);
        write_int64(ofs, end);

        // encode & add
        auto emb = encode_text(chunk.text);
        index->addPoint(emb.data(), (hnswlib::labeltype)label);

        chunk_token_map[label] = {chunk.start_token, chunk.end_token};
        chunk_sentence_map[label] = sentence_id;

        if (cfg.debug) {
             LOG_DEBUG_S() << "append label=" << label
                 << " sid=" << sentence_id
                 << " tok=[" << chunk.start_token << "," << chunk.end_token << ")"
                 << " file=[" << start << "," << end << ")";
        }

        if (++dirty_count >= cfg.flush_threshold) flush();
    }
}

///


void BertIndex::remove(size_t label) {
    index->markDelete(label);
    dirty_count++;
}

void BertIndex::undelete(size_t label) {
    index->unmarkDelete(label);
    dirty_count++;
}
#endif

void BertIndex::ensure_graph(bool for_insert, size_t capacity) {
    if (!index) throw std::runtime_error("No unified index");
    if (index->has_graph()) {
        if (for_insert && capacity) index->reserve_capacity(capacity);
        return;
    }
    if (UnifiedIndex::index_available(index_path)) {
        if (!index->loadIndex(index_path, !for_insert, for_insert ? capacity : 0))
            throw std::runtime_error("Cannot reload graph: " + index_path);
    } else if (for_insert) {
        index->reserve_capacity(capacity ? capacity : cfg.max_elements);
    }
    if (index->has_graph()) persisted_count = index->size();
}

void BertIndex::set_insertion_policy(InsertionPolicy policy) {
    require_graph_operation();
    if (searchOnly && policy != InsertionPolicy::Immediate)
        throw std::logic_error("Cannot defer insertions in a search-only index");
    if (policy != insertion_policy && deferred_count)
        flush();
    insertion_policy = policy;
    if (policy == InsertionPolicy::Deferred && index && index->has_graph() && size()) {
        if (!index->flush_and_release(index_path))
            throw std::runtime_error("Cannot release graph after switching to deferred mode");
    }
}

void BertIndex::set_adaptive_defer(bool defer) {
    require_graph_operation();
    if (insertion_policy != InsertionPolicy::Adaptive)
        throw std::logic_error("Adaptive admission is not enabled");
    if (!defer && deferred_count)
        flush();
    adaptive_defer = defer;
}

// Out-of-place fast shard merge: source text and offset coordinates are
// already chunked and the FP32 corpus embedding is reusable for this *same*
// model. No text inference is performed, but graph and per-index CRP2 are
// regenerated from the complete merged FP32 sample.
void BertIndex::append_preembedded(
    std::string_view chunk, const float* embedding,
    const OffsetEntry& source_entry) {
    require_graph_operation();
    if (searchOnly || !sentences || !offsets)
        throw std::logic_error("Cannot merge preembedded vectors into read-only index");
    if (chunk.empty() || !embedding ||
        source_entry.file_end <= source_entry.file_start)
        throw std::invalid_argument("Invalid preembedded shard merge input");
    for (size_t d = 0; d < embedder.n_embd; ++d)
        if (!std::isfinite(embedding[d]))
            throw std::invalid_argument("Nonfinite preembedded merge vector");
    const auto label = allocate_label();
    const int64_t start = sentences->append(chunk);
    if (start < 0 ||
        chunk.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max() - start))
        throw std::runtime_error("Cannot persist merged source chunk");
    add_or_defer(embedding, static_cast<hnswlib::labeltype>(label));
    OffsetEntry e = source_entry;
    e.file_start = start;
    e.file_end = start + static_cast<int64_t>(chunk.size());
    offsets->set(label, e);
    if (cfg.flush_offsets_each) offsets->flush(label);
    ++dirty_count;
    if (dirty_count >= cfg.flush_threshold && deferred_count == 0)
        flush();
}

// Out-of-place packed shard compaction: no embedding inference and no
// encode/decode/quantize pass. Source codec compatibility is checked by
// UnifiedIndex before insertion into the destination graph.
void BertIndex::append_packed(
    std::string_view chunk, const hnswlib::UnifiedIndex& source,
    hnswlib::labeltype source_label, const OffsetEntry& source_entry) {
    require_graph_operation();
    if (searchOnly || !sentences || !offsets || deferred_count ||
        insertion_policy != InsertionPolicy::Immediate)
        throw std::logic_error("Packed merge requires a writable immediate destination");
    if (chunk.empty() || source_entry.file_end <= source_entry.file_start)
        throw std::invalid_argument("Invalid packed shard merge input");
    // Perform compatibility and source-label validation before writing text.
    if (!(index->get_meta() == source.get_meta()) ||
        source.copy_packed_record(source_label).empty())
        throw std::invalid_argument("Incompatible or missing packed shard record");
    ensure_graph(true, cfg.max_elements);
    const auto label = allocate_label();
    const int64_t start = sentences->append(chunk);
    if (start < 0 ||
        chunk.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max() - start))
        throw std::runtime_error("Cannot persist merged packed source chunk");
    index->add_compatible_packed_record(source, source_label,
                                        static_cast<hnswlib::labeltype>(label));
    OffsetEntry e = source_entry;
    e.file_start = start;
    e.file_end = start + static_cast<int64_t>(chunk.size());
    offsets->set(label, e);
    if (cfg.flush_offsets_each) offsets->flush(label);
    ++dirty_count;
    if (dirty_count >= cfg.flush_threshold) flush();
}

void BertIndex::add_or_defer(const float* vector, hnswlib::labeltype label) {
    // Even Immediate insertion must stage its FIRST learned-centroid corpus.
    // Inserting directly before codebook fit would produce incompatible codes.
    // After flush creates HIX, normal Immediate/Deferred/Adaptive semantics resume.
    const bool needs_first_centroid_fit =
        cfg.mode() == OptBinMode::RABITQ_CENTROID &&
        !index->has_graph() && !UnifiedIndex::index_available(index_path);
    const bool defer = needs_first_centroid_fit ||
                       insertion_policy == InsertionPolicy::Deferred ||
                       (insertion_policy == InsertionPolicy::Adaptive && adaptive_defer);
    if (!defer) {
        ensure_graph(true, cfg.max_elements);
        index->addPoint(vector, label);
        return;
    }
    if (!deferred_out.is_open()) {
        deferred_out.open(deferred_path, std::ios::binary | std::ios::app);
        if (!deferred_out) throw std::runtime_error("Cannot open deferred vector queue: " + deferred_path);
    }
    const uint64_t stored_label = static_cast<uint64_t>(label);
    deferred_out.write(reinterpret_cast<const char*>(&stored_label), sizeof(stored_label));
    deferred_out.write(reinterpret_cast<const char*>(vector), embedder.n_embd * sizeof(float));
    if (!deferred_out) throw std::runtime_error("Cannot write deferred vector queue: " + deferred_path);
    ++deferred_count;
}

void BertIndex::replay_deferred() {
    if (!deferred_count) return;
    if (deferred_out.is_open()) {
        deferred_out.flush();
        if (!deferred_out) throw std::runtime_error("Cannot flush deferred vector queue");
        deferred_out.close();
    }
    // A virgin learned-centroid index must train on corpus embeddings before
    // building any graph nodes. The durable deferred file is also the training
    // source; never use end-user queries to fit the centroid codebook.
    if (cfg.mode() == OptBinMode::RABITQ_CENTROID &&
        !index->has_graph() && !UnifiedIndex::index_available(index_path)) {
        // Limit the resident training reservoir to 128 MiB regardless of a
        // generous user sample limit. Full deferred FP32 corpus stays on disk.
        const size_t bytes_per_vector = embedder.n_embd * sizeof(float);
        const size_t max_by_memory =
            bytes_per_vector ? (size_t(128) << 20) / bytes_per_vector : 0;
        if (!max_by_memory)
            throw std::runtime_error("RaBitQ centroid training dimension exceeds memory budget");
        const size_t budget =
            std::min(cfg.rabitq_training_sample, max_by_memory);
        std::vector<std::vector<float>> reservoir;
        reservoir.reserve(std::min(budget, deferred_count));
        std::mt19937_64 rng(0x524142495451ULL);
        std::ifstream samples(deferred_path, std::ios::binary);
        if (!samples) throw std::runtime_error("Cannot sample deferred RaBitQ corpus");
        std::vector<float> embedding(embedder.n_embd);
        for (size_t n = 0; n < deferred_count; ++n) {
            uint64_t stored_label = 0;
            samples.read(reinterpret_cast<char*>(&stored_label), sizeof(stored_label));
            samples.read(reinterpret_cast<char*>(embedding.data()),
                         embedding.size() * sizeof(float));
            if (!samples) throw std::runtime_error("Truncated deferred RaBitQ training corpus");
            for (float v : embedding)
                if (!std::isfinite(v))
                    throw std::runtime_error("Nonfinite deferred RaBitQ corpus vector");
            if (n < budget) reservoir.push_back(embedding);
            else {
                const size_t slot =
                    std::uniform_int_distribution<size_t>(0, n)(rng);
                if (slot < budget) reservoir[slot] = embedding;
            }
        }
        if (reservoir.empty())
            throw std::runtime_error("Cannot train centroid RaBitQ from empty corpus");
        // Small indexes use fewer centers than the provisional K target.
        // Actual K is stored in the CRP2 codebook and recovered on reopen.
        const size_t actual_k = std::min(cfg.rabitq_centroid_k, reservoir.size());
        index->fit_centroid_rabitq(actual_k, reservoir);
        if (cfg.debug)
            LOG_INFO_S() << "Trained RaBitQCentroid on " << reservoir.size()
                         << " corpus embeddings, K=" << actual_k;
    }
    ensure_graph(true, std::max<size_t>(1, std::min(cfg.max_elements, next_label)));
    std::ifstream in(deferred_path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot read deferred vector queue: " + deferred_path);
    std::vector<float> vector(embedder.n_embd);
    for (size_t n = 0; n < deferred_count; ++n) {
        uint64_t label = 0;
        in.read(reinterpret_cast<char*>(&label), sizeof(label));
        in.read(reinterpret_cast<char*>(vector.data()), vector.size() * sizeof(float));
        if (!in) throw std::runtime_error("Truncated deferred vector queue: " + deferred_path);
        index->addPoint(vector.data(), static_cast<hnswlib::labeltype>(label));
    }
}

void BertIndex::drop_deferred() {
    if (deferred_out.is_open()) deferred_out.close();
    if (deferred_count) {
        std::error_code ec;
        std::filesystem::remove(deferred_path, ec);
        if (ec) {
            LOG_ERROR_S() << "Cannot remove deferred vector queue " << deferred_path << ": " << ec.message();
            return;
        }
        deferred_count = 0;
    }
}

void BertIndex::flush_deferred() { flush(); }

void BertIndex::flush() {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_queue_) {
        if (hare_batch_finished_) return;
        if (hare_batch_poisoned_) throw std::logic_error("HARE batch requires recovery");
        {
            const hare::detail::SourceStateLock state(name+".hare",
                hare::detail::SourceStateLock::Mode::Exclusive);
            sentences->flush();
            offsets->sync();
            validate_hare_pending();
        }
        // No more source/queue writes by this serialized batch owner.
        // Build and publish the immutable numerical bundle without the
        // source lock. Capture checks the manifest again after reading
        // pending records; publication/cleanup races cause retry.
        (void)hare_queue_->flush();
        // All occupied slots now have a committed row, including a
        // recovered already-published pending batch. Physical row count
        // can exceed this live count after slot recycling.
        persisted_count=next_label-free_labels.size();
        hare_pending_labels_.clear();
        deferred_count=0;
        dirty_count=0;
        hare_batch_finished_=true;
        return;
    }
#endif
    require_graph_operation();
  if (dirty_count || deferred_count) {
    // Flush offsets ONLY if not already sync'd 
    if (!cfg.flush_offsets_each && offsets)
      offsets->flush(); // msync during add

    if (sentences) sentences->flush();
    save();

    if (cfg.debug)  LOG_DEBUG_S() <<  "Flushed index + sentences to disk";
  } else if (size() == 0) {
    // Nothing done but also no contents so we can delete its droppings
  }
}

void BertIndex::save() {
    if (is_hare_writer()) { flush(); return; }
    require_graph_operation();
  if (deferred_count) replay_deferred();
  const bool deferred = insertion_policy == InsertionPolicy::Deferred ||
                        (insertion_policy == InsertionPolicy::Adaptive && adaptive_defer);
  if (size() > 0) {
     if (dirty_count && !index->has_graph()) ensure_graph(true, cfg.max_elements);
     const size_t count = index->has_graph() ? index->size() : persisted_count;
     const bool ok = deferred ? index->flush_and_release(index_path)
                              : index->saveIndex(index_path);
     if (!ok) {
         LOG_ERROR_S() << "Could not save index " << index_path;
         release_lock();
         return;
     }
     persisted_count = count;
  } else if (file_size(index_path) >= 0 && !deferred_count) {
      unlink(index_path.c_str());
  }
  if (deferred_count) drop_deferred();
  dirty_count = 0;
  if (cfg.debug) LOG_DEBUG_S() << "saved index " << index_path;
  release_lock();
}

/*
void BertIndex::load() {
    string idx_path = name + "_index.bin";
    ifstream f(idx_path);
    if (!f.good()) return;
    f.close();

    index = make_unique<hnswlib::HierarchicalNSW<float>>(space.get(), idx_path, false);
    next_label = index->cur_element_count;
    if (cfg.debug)  LOG_DEBUG_S() << "loaded index " << idx_path
                        << " with " << next_label << " items";
}
*/


/// Search Methods

template<typename FilterFn>
std::vector<SearchResult> BertIndex::filter_knn_results(const std::string &query,
                                                        size_t max_k,
                                                        FilterFn filter, size_t ef_override) {
    return format_knn_results(search_candidates(query, max_k, ef_override), filter);
}

std::vector<std::pair<float, hnswlib::labeltype>> BertIndex::search_candidates(
    const std::string& query, size_t max_k, size_t ef_override) {
    require_graph_operation();
    if (size() == 0 || !is_valid_query(query))
        return {}; // Nothing to do
    ensure_graph(false); 

    BaseFilterFunctor* isIdAllowed = nullptr; // No filter at this time
    // std::cerr << "QUERY=" << query << std::endl;
    std::vector<float> emb = encode_text(query, /*search=*/true);
    if (emb.size() != embedder.embedding_dim() || emb.empty()) return {};

    // Preserve the original precedence: BertIndex adaptive ef overrides shard ef.
    const bool tune_ef = search_ctrl.adaptive_ef;
    const size_t query_ef = tune_ef ? search_ctrl.get_ef() : ef_override;

    auto beg = std::chrono::high_resolution_clock::now();

    auto candidates = query_ef
        ? index->searchKnnCloserFirstWithEf(emb.data(), max_k, query_ef, isIdAllowed)
        : index->searchKnnCloserFirst(emb.data(), max_k, isIdAllowed);
    auto end = std::chrono::high_resolution_clock::now();
    const double latency_ms = std::chrono::duration<double, std::milli>(end - beg).count();
    if (tune_ef)
        search_ctrl.update_after_knn(latency_ms, cfg.debug, size());
    return candidates;
}

template<typename FilterFn>
std::vector<SearchResult> BertIndex::format_knn_results(
    const std::vector<std::pair<float, hnswlib::labeltype>>& candidates, FilterFn filter) {

    std::vector<SearchResult> results;
    results.reserve(candidates.size());

    for (auto &[dist, label] : candidates) {
        float score = score_from_dist(dist);
//std::cerr << "DIST=" << dist << "  score=" << score << std::endl;
        if (!filter(score)) continue;

        OffsetEntry e = offsets->get(label);
        if (!is_valid_entry(e)) continue;

        if (cfg.debug) LOG_DEBUG_S() << "label=" << label << " sid=" << e.sid
              << " score=" << score << " file=[" << e.file_start << "," << e.file_end << "]";
        SearchResult r;
        r.score      = score;
        r.label      = label;
        r.sentence_id= e.sid;
        r.token_start= e.start_tok;
        r.token_end  = e.end_tok;
        r.file_start = e.file_start;
        r.file_end   = e.file_end;
        r.span       = e.span;
        r.shard      = 0;

        // Coordinate-only hosts do not require a successful text read.
        // Text-bearing standalone results retain the empty-read rule.
        if (sentences && sentences->populate_search_text(e,r.text))
            results.push_back(std::move(r));
    }


    std::sort(results.begin(), results.end(),
          [](const SearchResult &a, const SearchResult &b) {
              return a.score > b.score; // All public scores are higher-is-better.
          });

    return results;
}


std::vector<SearchResult> BertIndex::search(const std::string &query, size_t ef_override) {
  if (is_hare_reader() && cfg.default_search_mode!=SearchModes::Knn)
      throw std::logic_error("HARE reader currently supports kNN only");
  switch(cfg.default_search_mode) {
	case SearchModes::Knn:      return knn(query, 0, ef_override);
        case SearchModes::Radius:   return radius(query, -1.0f, ef_override);
        case SearchModes::Relative: return relative(query, -1.0f, 0, ef_override);
        case SearchModes::Adaptive: return adaptive(query, -1.0f, 0, 0, -1.0f, ef_override);
        case SearchModes::Epsilon:  return epsilon_search(query);
  }
  LOG_ERROR_S() << "Unknown default search mode for BertIndex::search()";
  return {};
}


std::vector<SearchResult> BertIndex::knn(const std::string &query, size_t k, size_t ef_override) {
    if (k <= 0) k = cfg.default_k;
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_view_) {
        if (ef_override) throw std::invalid_argument("HNSW ef override is not a HARE candidate budget");
        return hare_knn_impl(query,k,nullptr,0);
    }
#endif
    return filter_knn_results(query, k, [](float) { return true; }, ef_override);
}

std::vector<SearchResult> BertIndex::knn_with_deletion_feedback(
    const std::string& query,const DeletionFeedback& deleted_labels,
    size_t max_retries,size_t k) {
    if (!deleted_labels)
        throw std::invalid_argument("HARE deletion feedback callback is required");
    return hare_knn_impl(query,k?k:cfg.default_k,&deleted_labels,max_retries);
}

std::vector<SearchResult> BertIndex::knn_with_source_filter(
    const std::string& query,const SourceFilter& visible,size_t k) {
    return hare_knn_source_filter_impl(query,visible,k,false);
}

std::vector<SearchResult> BertIndex::knn_with_competitive_filter(
    const std::string& query,const SourceFilter& visible,size_t k) {
    return hare_knn_source_filter_impl(query,visible,k,true);
}

std::vector<SearchResult> BertIndex::hare_knn_source_filter_impl(
    const std::string& query,const SourceFilter& visible,size_t k,bool competitive) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (!visible)
        throw std::invalid_argument("HARE source filter callback is required");
    auto current=hare_view_;
    if (!current)
        throw std::logic_error("Source filtering requires an explicit HARE reader");
    check_hare_reader_config(cfg,embedder.embedding_dim(),*current);
    const auto options=hare_search_options(cfg,k?k:cfg.default_k,current->size());
    if (!current->size() || !is_valid_query(query)) return {};
    const auto embedding=encode_text(query,/*search=*/true);
    if (embedding.empty() || embedding.size()!=embedder.embedding_dim()) return {};
    const auto score=[this](float dist){return score_from_dist(std::max(0.0f,dist));};
    if (competitive)
        return current->search_competitive_results(embedding,options,*sentences,score,visible);
    return current->search_filtered_results(embedding,options,*sentences,score,visible);
#else
    (void)query; (void)visible; (void)k; (void)competitive;
    throw std::logic_error("HARE reader disabled");
#endif
}

std::vector<SearchResult> BertIndex::hare_knn_impl(const std::string& query,size_t k,
    const DeletionFeedback* feedback,size_t max_retries) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    auto current=hare_view_;
    if (!current)
        throw std::logic_error("Deletion feedback requires an explicit HARE reader");
    check_hare_reader_config(cfg,embedder.embedding_dim(),*current);
    const auto options=hare_search_options(cfg,k,current->size());
    const float ratio=cfg.deletion_threshold_pc;
    if (feedback && (!std::isfinite(ratio) || ratio<0.0f || ratio>1.0f))
        throw std::invalid_argument("HARE deletion_threshold_pc must be in [0,1]");

    // Inference once; even a retry after all candidates are deleted uses
    // the same numerical generation and never reopens source visibility.
    std::vector<float> embedding;
    if (current->size() && is_valid_query(query))
        embedding=encode_text(query,/*search=*/true);
    const bool usable=!embedding.empty() && embedding.size()==embedder.embedding_dim();
    const auto score=[this](float dist) {
        // Clamp estimator noise only at the public score boundary.
        return score_from_dist(std::max(0.0f,dist));
    };
    size_t threshold=0;
    for (;;) {
        auto hits=usable && current->size()
            ? current->search_results(embedding,options,*sentences,score)
            : std::vector<SearchResult>{};
        if (!feedback) return hits;
        // Match the bridge's first-batch threshold, not a shrinking
        // threshold that changes during successive retry attempts.
        if (!threshold)
            threshold=std::max(size_t(1),static_cast<size_t>(
                static_cast<long double>(hits.size())*ratio));

        const auto discovered=(*feedback)(hits);
        if (discovered.empty()) return hits;
        std::unordered_set<size_t> excluded(discovered.begin(),discovered.end());
        // Accept only labels from this actual batch. Do not mask an
        // arbitrary/recycled slot based on feedback from another search.
        std::vector<size_t> labels;
        labels.reserve(std::min(excluded.size(),hits.size()));
        for (const auto& hit : hits)
            if (excluded.erase(hit.label)) labels.push_back(hit.label);
        if (!excluded.empty())
            throw std::invalid_argument("HARE deletion feedback refers to a label outside this result batch");

        const std::unordered_set<size_t> rejected(labels.begin(),labels.end());
        hits.erase(std::remove_if(hits.begin(),hits.end(),[&](const SearchResult& hit) {
            return rejected.count(hit.label)!=0;
        }),hits.end());
        if (labels.size()<threshold || !max_retries) return hits;
        auto next=current->without_labels(labels);
        if (next->size()>=current->size()) return hits; // no retry without progress
        current=std::move(next);
        --max_retries;
    }
#else
    (void)query; (void)k; (void)feedback; (void)max_retries;
    throw std::logic_error("HARE reader disabled");
#endif
}



// radius, relative, adaptive are similar; stubbed for brevity

std::vector<SearchResult> BertIndex::radius(const std::string &query, float r, size_t ef_override) {
    if (r<0) r = cfg.default_radius;
    return filter_knn_results(query, cfg.max_elements, [r](float score) {
        return score >= r;
    }, ef_override);
}


std::vector<SearchResult> BertIndex::relative(const std::string &query, float alpha, size_t max_k, size_t ef_override) {
    if (alpha<0) alpha = cfg.default_alpha;
    if (max_k <=0) max_k = cfg.default_k*cfg.knn_lookahead_scale;

    auto topk = search_candidates(query, max_k, ef_override);
    if (topk.empty()) return {};

    float best = score_from_dist(topk.front().first);
    float threshold = best * alpha;

    // reuse the helper but with captured threshold
    return format_knn_results(topk, [threshold](float score) {
        return score >= threshold;
    });
}


std::vector<SearchResult> BertIndex::adaptive(const std::string &query,
                                                     float alpha,
                                                     size_t minN,
                                                     size_t lookahead,
                                                     float gapDelta, size_t ef_override) {
    if (alpha<0) alpha=cfg.default_alpha;
    if (minN==0) minN=cfg.default_minN;
    if (lookahead==0) lookahead=cfg.default_lookahead;
    if (gapDelta<0) gapDelta=cfg.default_gapDelta;
    auto topk = search_candidates(query, lookahead, ef_override);
    if (topk.empty()) return {};

    float last_score = score_from_dist(topk.front().first);
    const float threshold = last_score * alpha;
    size_t count = 0;
    for (const auto& [distance, _] : topk) {
        const float score = score_from_dist(distance);
        if (count >= minN && (score < threshold || last_score - score > gapDelta))
            break;
        last_score = score;
        count++;
    }

    if (count == 0)
        return {};

    topk.resize(count);
    return format_knn_results(topk, [](float) { return true; });
}


/*

In epsilon search we don't tune the ef_search!

| Search Type          | Stopping Criterion                  | ef_search relevance                       |
| -------------------- | ----------------------------------- | ----------------------------------------- |
| **kNN**              | after collecting *k* best items     | ⚡ high (controls recall/latency)          |
| **radius / epsilon** | after exploring all within distance | ⚠️ limited (distance threshold dominates) |

*/


std::vector<SearchResult> BertIndex::epsilon_search(const std::string &query, float epsilon) {
    require_graph_operation();

    BaseFilterFunctor* isIdAllowed = nullptr; // No filter at this time

    size_t cur_count = size(); // index->cur_element_count;
    if (cur_count == 0 || !is_valid_query(query) )
        return {}; // Empty index or invalid query
    ensure_graph(false);

    size_t min_candidates = std::min(cfg.min_candidates, cur_count);
    size_t max_candidates = cfg.max_candidates_cap > 0
                        ? std::min(cfg.max_candidates_cap, cur_count)
                        : cur_count;

    if (cfg.auto_tune_eps) epsilon = search_ctrl.get_epsilon();
    if (epsilon <= 0.0f)   epsilon = cfg.get_epsilon();
 
    if (!cfg.auto_tune_eps && metric == Metric::L2) epsilon = epsilon * epsilon; 

    if (max_candidates == min_candidates && max_candidates > 3) min_candidates = max_candidates - 2;

#if 0
    if (cfg.debug) LOG_DEBUG_S() << "BEFORE SEARCH: query=" << query << " min_candidates=" << min_candidates
              << " max_candidates=" << max_candidates
              << " epsilon=" << epsilon;
#endif

    std::vector<float> emb = encode_text(query, /*search=*/true);
    if (emb.size() != embedder.embedding_dim() || emb.empty()) return {};

/*
KEY PARAMETERS EXPLAINED:

epsilon: Distance threshold
  - Only candidates with distance <= epsilon are returned
  - Squared distance for L2Space, so epsilon should be squared distance

min_candidates: Minimum number of results to return
  - If fewer than min_candidates are within epsilon, search expands
  - Set to 0 for strict epsilon search (may return empty)
  - Set to 1+ to guarantee at least N results

max_candidates: Maximum number of results to return
  - Caps the number of returned candidates
  - Prevents returning too many results
  - Set high (e.g., max_elements) for unbounded search

TYPICAL USE CASES:
1. Strict radius search: min=0, max=high, appropriate epsilon
2. Flexible search: min=k, max=high, epsilon as soft threshold
3. Bounded search: min=k, max=k*10, epsilon for quality control
*/

#if 1 /* Use new unified code */
    auto candidates = index->searchWithStopCondition(emb.data(), epsilon, min_candidates,
	max_candidates, isIdAllowed);
#else
    // Create a stop condition
    hnswlib::EpsilonSearchStopCondition<float> stop_condition( epsilon, min_candidates, max_candidates);
    auto candidates = index->searchStopConditionClosest(emb.data(), stop_condition);
#endif

    // Update tuner based on result density
/*
    | Situation                          | Behavior                             |
    | ---------------------------------- | ------------------------------------ |
    | Too few results (<80% of target)   | Increase ε slightly (expand radius). |
    | Too many results (>120% of target) | Shrink ε slightly (tighten radius).  |
    | Stable result density              | ε converges.                         |
*/
    search_ctrl.update_after_epsilon(candidates.size(), cfg.debug);

#if 0
    LOG_DEBUG_S() << "=== RAW candidates from searchStopConditionClosest ===";
    LOG_DEBUG_S() << "Returned " << candidates.size() << " candidates";
    for (size_t i = 0; i < candidates.size(); i++) {
        LOG_DEBUG_S() << "  [" << i << "] dist=" << candidates[i].first 
                  << " label=" << candidates[i].second;
    }
#endif

    std::vector<SearchResult> results;
    results.reserve(candidates.size());

    for (auto &[dist, label] : candidates) {

        if (cfg.debug) LOG_DEBUG_S() << "dist=" << dist << " epsilon = " << epsilon
		  << " metric=" << static_cast<int>(metric)
                  << " score(before clamp)=" << (1.0f - dist);

        if (metric == Metric::L2) dist = sqrt(dist);
        float score = score_from_dist(dist);
        
        OffsetEntry e = offsets->get(label);
        if (!is_valid_entry(e)) continue;
        
        if (cfg.debug) LOG_DEBUG_S() << "label=" << label << " sid=" << e.sid
              << " score=" << score << " file=[" << e.file_start << "," << e.file_end << "]";
        SearchResult r;
        r.score      = score;
        r.label      = label;
        r.sentence_id= e.sid;
        r.token_start= e.start_tok;
        r.token_end  = e.end_tok;
        r.file_start = e.file_start;
        r.file_end   = e.file_end;
        r.span       = e.span;
        r.shard      = 0; 
        // Match the ordinary kNN result policy, including IB coordinates.
        if (sentences && sentences->populate_search_text(e,r.text))
            results.push_back(std::move(r));
    }
    std::sort(results.begin(), results.end(),
              [](auto &a, auto &b) { return a.score > b.score; });

    return results;
}

///
// The storage backend owns reconstruction semantics. The standalone backend
// assembles persisted chunks; the IB backend retrieves the original field.
std::string BertIndex::reconstruct_sentence(int64_t sid) const {
    if (!sentences) return "";
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_view_) return hare_view_->reconstruct_source(sid,*sentences);
#endif
    auto matches = offsets->find_by_sid(sid);
    if (matches.empty()) return "";

    std::vector<OffsetEntry> chunks;
    chunks.reserve(matches.size());
    for (const auto& match : matches) chunks.push_back(match.second);
    return sentences->get_source(sid, chunks);
}


std::string BertIndex::get_text_by_label(size_t label) const {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_view_) return hare_view_->get_text_by_label(label,*sentences);
#endif
    OffsetEntry entry{};
    if (sentences && offsets && offsets->try_get(label, entry))
        return sentences->get(entry);
    return "";
}

/* OLD CODE */
/*
std::string BertIndex::get_text_by_label(size_t label) const {
    auto it = chunk_token_map.find(label);
    if (it == chunk_token_map.end()) return "";

    int64_t sid = -1;
    auto sid_it = chunk_sentence_map.find(label);
    if (sid_it != chunk_sentence_map.end())
        sid = sid_it->second;

    std::ifstream ifs(sentences_path, std::ios::binary);
    if (!ifs.is_open()) return "";

    // look up start/end offsets from offsets file
    std::ifstream ofs(offsets_path, std::ios::binary);
    if (!ofs.is_open()) return "";

    ofs.seekg(label * 16); // two int64_t per entry
    int64_t start = read_int64(ofs);
    int64_t end   = read_int64(ofs);

    if (start == 0 && end == 0) {
        // deleted entry
        return "";
    }

    ifs.seekg(start);
    std::string text(end - start, '\0');
    ifs.read(&text[0], end - start);

    return text;
}
*/



int64_t BertIndex::get_sentence_id(size_t label) const {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_view_) {
        const auto e=hare_view_->find_offset(label);
        return e ? e->sid : -1;
    }
#endif
    // The active append path stores SIDs in the mmap-backed OffsetFile.
    // chunk_sentence_map belongs to the older, inactive append implementation.
    OffsetEntry entry{};
    return offsets && offsets->try_get(label, entry) && entry.is_valid()
        ? entry.sid : -1;
}


std::string BertIndex::get_text(const SearchResult &r, bool full_sentence) const {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_view_) {
        const auto e=hare_view_->find_offset(r.label);
        if (!e || e->sid!=r.sentence_id || e->file_start!=r.file_start ||
            e->file_end!=r.file_end || r.span<0 || e->span!=uint32_t(r.span) ||
            r.token_start<0 || r.token_end<0 ||
            e->start_tok!=uint32_t(r.token_start) || e->end_tok!=uint32_t(r.token_end))
            return ""; // not a result of this source view
        return full_sentence ? hare_view_->reconstruct_source(e->sid,e->span,*sentences)
                             : sentences->get(*e);
    }
#endif
    if (full_sentence && r.sentence_id >= 0) {
        return reconstruct_sentence(r.sentence_id);
    }

    if (r.sentence_id >= 0) {
        // If we have a sentence_id, prefer full reconstruction unless told not to
        return full_sentence ? reconstruct_sentence(r.sentence_id)
                             : get_text_by_label(r.label);
    }

    // Fallback: just chunk text
    return get_text_by_label(r.label);
}

size_t BertIndex::allocate_label() {
    require_graph_operation();
    return allocate_label_internal();
}

size_t BertIndex::allocate_label_internal() {
    if (!free_labels.empty()) {
        size_t lbl = free_labels.front();
        free_labels.pop();
        return lbl;
    }

    if (is_hare_writer()) {
        // No graph reservation. Reuse the same free-label queue first.
        if (next_label==std::numeric_limits<size_t>::max())
            throw std::length_error("HARE label range exhausted");
    } else if (next_label >= cfg.max_elements) {
        throw std::runtime_error("allocate_label: HNSW capacity exceeded");
    }

    return next_label++;
}


// accessor: number of labels allocated (next_label)
size_t BertIndex::label_count() const {
  return next_label;
} 

/*

OffsetEntry e = offsets->get(label);
result.sentence_id = e.sid;
result.start_tok   = e.start_tok;
result.end_tok     = e.end_tok;
result.file_start  = e.file_start;
result.file_end    = e.file_end;


*/


bool BertIndex::set_storage_path_dir(const std::string new_path) {
    require_graph_operation();
    namespace fs = std::filesystem;

    // --- Guard: reject relative "escape" paths ---
    // Normalize to an absolute, canonical-style path first (without requiring it to exist yet)
    fs::path abs_new = fs::weakly_canonical(fs::absolute(new_path));

    // Reject if it resolves to the current working directory itself
    if (abs_new == fs::weakly_canonical(fs::current_path())) {
	LOG_DEBUG_S() << "BertIndexManager::set_storage_path: path must not resolve to the current working directory. Not set.\n";
	return false;
    }

    // Reject if it is a parent of (or equal to) the cwd — e.g. "../", "../../"
    fs::path cwd = fs::weakly_canonical(fs::current_path());
    for (fs::path p = cwd; !p.empty() && p != p.parent_path(); p = p.parent_path()) {
        if (abs_new == p.parent_path()) {
	    LOG_ERROR_S() << "BertIndexManager::set_storage_path: path must not resolve to a parent of the working directory\n";
	    return false;
        }
    }

    // Reject empty or bare-root paths  e.g. "/"  "C:\"
    if (new_path.empty() || abs_new == abs_new.root_path()) {
        LOG_ERROR_S() << "BertIndexManager::set_storage_path: path must not be empty or a filesystem root.\n";
	return false;
    }

    // --- Clean up the OLD path ---
    if (!path_dir.empty()) {
        fs::path abs_old = fs::weakly_canonical(fs::absolute(path_dir));
        if (fs::exists(abs_old)) {
            if (!fs::is_directory(abs_old)) {
                throw std::runtime_error("Old path '" + abs_old.string() + "' exists but is not a directory.");
            }
            if (fs::is_empty(abs_old)) {
                fs::remove(abs_old);
            }
        }
    }

    // --- Validate / prepare the NEW path ---
    if (fs::exists(abs_new)) {
        if (!fs::is_directory(abs_new)) {
            throw std::runtime_error("New path '" + abs_new.string() + "' exists but is not a directory.");
        }
        // Already a valid directory — nothing to do
    } else {
        if (!fs::create_directories(abs_new)) {
            throw std::runtime_error("Failed to create directory '" + abs_new.string() + "'.");
        }
        fs::permissions(abs_new,
                        fs::perms::owner_read  | fs::perms::owner_write  | fs::perms::owner_exec |
                        fs::perms::group_read  | fs::perms::group_exec   |
                        fs::perms::others_read | fs::perms::others_exec,
                        fs::perm_options::replace);
    }

    path_dir = abs_new.string();   // store the normalised absolute path
    return true;
}

std::string BertIndex::full_storage_path(const std::string& filename) const {
    namespace fs = std::filesystem;

    if (path_dir.empty()) return filename; // 
    return (fs::path(path_dir) / filename).string();
}

int BertIndex::unlink(const std::string &path)
{
    // Do not remove the shared source files of a dedicated HARE root
    // via the old HIX removal API.
    if (std::filesystem::exists(path+".hare") || std::filesystem::is_symlink(path+".hare"))
        throw std::logic_error("Explicit HARE retirement required");
    int errors = 0;
    int saw    = 0;

    for (const auto &ext : {
            IndexFileExtensions::sentences,
            IndexFileExtensions::offsets,
            IndexFileExtensions::hnsw })
    {
        std::string s = path + ext;
	if (file_exists(s)) {
	  saw++;
          if (::unlink(s.c_str()) == -1)
            errors++;
        }
    }

    const std::string queue = path + IndexFileExtensions::hnsw + ".deferred";
    if (file_exists(queue)) {
        ++saw;
        if (::unlink(queue.c_str()) == -1) ++errors;
    }

    if (saw == 0) return -1;
    return errors;
}

bool BertIndex::open_sentences() {
    // Offset entries, not the mere existence of a HIX, tell us whether
    // previously indexed content needs an existing backing store.
    // This preflight is strictly read-only; a failed store open must not
    // manufacture or alter the index's offset file.
    bool has_source_entries = false;
    if (!searchOnly) {
        const auto offset_bytes = file_size(offsets_path);
        if (offset_bytes > 0) {
            OffsetFile probe(offsets_path, cfg.max_elements, /*read_only=*/true);
            has_source_entries = probe.has_entries();
        }
        if (hnswlib::UnifiedIndex::index_available(index_path) &&
            offset_bytes < 0) {
            throw std::runtime_error(
                "Existing HIX has no offset file: " + offsets_path);
        }
    }

    // The chosen backend, not BertIndex, interprets the location/context.
    // For a virgin index (or empty offsets) a standalone store may be created.
    // For populated offsets the existing source is required.
    const auto mode = searchOnly ? StoreOpenMode::ReadOnly :
                      has_source_entries ? StoreOpenMode::ExistingReadWrite :
                                           StoreOpenMode::Create;
    sentences = SentenceStoreFactory::Create(sentences_path, opaque_ptr, mode);
    return bool(sentences);
}

void BertIndex::close_sentences() {
  if (sentences) sentences->close();
}


#if 0
// Add to BertIndex
int64_t BertIndex::append_from(BertIndex& source) {
    // 1. Lock check: Caller should have locked these, but we can verify
    
    // 2. Physical File Append
    fseek(this->sentences_fd, 0, SEEK_END);
    int64_t delta = ftell(this->sentences_fd);

    fseek(source.sentences_fd, 0, SEEK_SET);
    char buffer[1024 * 1024]; 
    size_t bytes;
    while ((bytes = fread(buffer, 1, sizeof(buffer), source.sentences_fd)) > 0) {
        fwrite(buffer, 1, bytes, this->sentences_fd);
    }
    fflush(this->sentences_fd);

    // 3. Metadata Migration
    // We iterate the source, allocate new labels in 'this', 
    // and write the shifted OffsetEntries.
    source.offsets->for_each([&](size_t old_label, const OffsetEntry& e) {
        size_t new_label = this->allocate_label();
        
        // Use the pipeline method we added to the struct
        this->offsets->set(new_label, OffsetEntry(e).add_offset(delta));
        
        // 4. HNSW Injection
        // Note: Since addPoint needs the raw vector, we still need 
        // access to the source's storage.
        const void* raw_vec = source.get_raw_data(old_label);
        index->rawAddPoint(raw_vec, new_label);
    });

    return delta; 
}
#endif

#if 0

bool merge_fast(BertIndex& source) {
    // 1. DNA Check (Safety first)
    if (!(this->meta == source.meta)) return false;

    // The "Heavy" transfer
    int64_t delta = this->sentences->append_from(*source.sentences);
    if (delta < 0) return false;

    // The "Metadata" transfer
    source.offsets.for_each([&](size_t old_label, const OffsetEntry& e) {
       size_t new_label = this->allocate_label();
            
       // Shift the offsets but keep the SID identity
       this->offsets.set(new_label, OffsetEntry(e).add_offset(delta));

       // Link the graph
       void* raw_bits = source.index->get_raw_data(old_label);
       this->index->rawAddPoint(raw_bits, new_label);
    });
    this->offsets.flush(0);
    return true;
}

#endif
