#pragma once

#define HNSWLIB_ERR_OVERRIDE LOG_ERROR_S()

#include "SBertGGML.hpp"
#include "HnswConfig.hpp"
#include "Util.hpp"
#include "unified_hnsw.hpp"
#include "FileLock.hpp"
#include "OffsetFile.hpp"
#include "AdaptiveSearchController.hpp"
#include "FileStreamCache.hpp"
#include "SentenceStore.hpp"
#include "SearchResult.hpp"

#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <string>
#include <fstream>
#include <iostream>
#include <atomic>
#include <cstdint>
#include <vector>
#include <optional>
#include <fstream>

namespace hnswlib::hare { class SourceView; class DurableAppend; class PinnedGeneration; }

struct Chunk {
    std::string text;
    size_t start_token;
    size_t end_token;
};

/* To use instead Llama.cpp instead of bert.cpp

// Previously:
SBertGGML embedder("sbert.ggml");

// Now:
LlamaEmbedder embedder("llama-2-7b.Q4_K_M.gguf");

*/

class BertIndex {
friend class ShardedIndex;
    SBertGGML & embedder;
    hnswlib::HnswConfig & cfg;

    hnswlib::Metric metric = hnswlib::Metric::L2;

    std::unique_ptr<hnswlib::UnifiedIndex> index;
    // Identical class layout with or without the optional reader library.
    std::shared_ptr<const hnswlib::hare::SourceView> hare_view_;
    // Queue ownership outlives the source/offset handles declared below.
    std::shared_ptr<hnswlib::hare::DurableAppend> hare_queue_;
    bool hare_batch_finished_=false;
    bool hare_managed_writer_=false;
    bool hare_append_only_=false;
    void ensure_hare_batch(size_t rows);
    bool hare_batch_poisoned_=false;
    std::unordered_set<size_t> hare_pending_labels_;
    void require_graph_operation() const;
    size_t allocate_label_internal();
    void validate_hare_pending();
    // Cache reuse is private to the managed reader's fixed all-true
    // source predicate and unchanged admission limits. Public captures
    // always evaluate their supplied predicate afresh under the source
    // lock. A managed dense-label capture may copy a bounded OBN prefix
    // and finish mask construction after releasing that lock.
    static std::shared_ptr<const hnswlib::hare::SourceView> capture_hare_view_impl(
        const std::string& name,
        std::shared_ptr<const hnswlib::hare::PinnedGeneration> pin,
        size_t max_staged_bytes,size_t max_metadata_bytes,
        const std::function<bool(size_t,const OffsetEntry&)>& visible,
        const std::shared_ptr<const hnswlib::hare::SourceView>& previous,
        std::optional<uint64_t>& revision,
        std::optional<size_t> copy_prefix);
    size_t append_hare_chunk(const Chunk& chunk,const std::vector<float>& embedding,
                            int64_t sid,uint32_t span);

    std::string path_dir; // Directory
    std::string name;

    hnswlib::TargetName target; 

    std::string sentences_path;
    std::string offsets_path;
    std::string index_path;

    size_t next_label = 0;
    std::queue<size_t> free_labels;    // pool of reusable labels

    std::unordered_map<size_t, std::pair<int,int>> chunk_token_map;
    std::unordered_map<size_t,int64_t> chunk_sentence_map;
    std::atomic<int64_t> auto_sentence_id{0};

    std::vector<Chunk> chunk_tokens(const std::string_view sentence);

    size_t dirty_count = 0;

    InsertionPolicy insertion_policy = InsertionPolicy::Immediate;
    bool adaptive_defer = false; // Chosen by the caller before admitting a graph.
    std::string deferred_path;
    size_t deferred_count = 0;
    size_t persisted_count = 0;
    void ensure_graph(bool for_insert, size_t capacity = 0);
    std::ofstream deferred_out;
    void add_or_defer(const float* vector, hnswlib::labeltype label);
    // Merge-only: insert one existing chunk with its original FP32 embedding,
    // preserving its SID/span/token coordinates without invoking the model.
    // Called only by ShardedIndex on a fresh output namespace.
    void append_preembedded(std::string_view chunk, const float* embedding,
                            const OffsetEntry& source_entry);
    // Merge-only: copy a compatible stored packed record directly into a
    // fresh HNSW graph and relocate standalone source-text byte offsets.
    void append_packed(std::string_view chunk, const hnswlib::UnifiedIndex& source,
                       hnswlib::labeltype source_label, const OffsetEntry& source_entry);
    void replay_deferred();
    void drop_deferred();

    void *opaque_ptr = nullptr; // This is for the SentenceStore;

public:
    BertIndex(SBertGGML & emb, hnswlib::HnswConfig & c, const std::string & n,
	bool searchOnly = false, void *ptr = nullptr,
        InsertionPolicy policy = InsertionPolicy::Immediate);

    // Explicit read-only route. Caller supplies a consistent source view
    // and establishes model, preprocessing and source provenance.
    struct HareReadOnly {
        std::shared_ptr<const hnswlib::hare::SourceView> view;
    };
    BertIndex(SBertGGML& emb,hnswlib::HnswConfig& c,const std::string& n,
              HareReadOnly reader,void* ptr=nullptr);
    bool is_hare_reader() const noexcept { return bool(hare_view_); }
    // Explicit deferred batch in a dedicated name+".hare" root already
    // initialized by ManifestStore. nullopt resumes a pending batch.
    // One owner until destruction; flush finishes the batch.
    // Published slots may be cleared/recycled; pending slots are protected.
    // No implicit destructor flush, undelete or writer search.
    struct HareWriteBatch {
        size_t max_staged_bytes;
        size_t max_metadata_bytes;
        std::optional<std::string> new_name;
        // Managed mode atomically resumes or creates under the owner
        // lock. Flush can be followed by another append; rotate only at
        // whole-source boundaries. Explicit batch behavior is unchanged.
        bool managed=false;
    };
    BertIndex(SBertGGML& emb,hnswlib::HnswConfig& c,const std::string& n,
              HareWriteBatch batch,void* ptr=nullptr);
    bool is_hare_writer() const noexcept { return bool(hare_queue_); }

    // Capture a current numerical pin and OBN visibility at a safe point
    // of this single-writer batch (no concurrent operations on it).
    // Pending, not-yet-published labels are suppressed even when their
    // replacement has identical source coordinates. The caller supplies
    // source-level visibility and guarantees source lifetime as before.
    std::shared_ptr<const hnswlib::hare::SourceView> capture_hare_view(
        std::shared_ptr<const hnswlib::hare::PinnedGeneration> pin,
        const std::function<bool(size_t,const OffsetEntry&)>& visible) const;

    // Independent reader capture of a dedicated writable HARE namespace.
    // Pin numerical bundles first, outside the source-state lock. This
    // call attempts a shared lock, validates the current manifest and
    // pending queue, and copies visibility from a fresh read-only OBN.
    // Busy state or a changed manifest requires retry/refresh. No owner
    // lock and no mutation of the queue, OBN or manifest. The permanent
    // source lock inode may be created on its first use.
    // Budgets apply to pending code/metadata, not the pinned corpus.
    // Caller establishes external source consistency/lifetime; the
    // predicate must not reenter writer operations while capture runs.
    static std::shared_ptr<const hnswlib::hare::SourceView> capture_hare_view(
        const std::string& name,
        std::shared_ptr<const hnswlib::hare::PinnedGeneration> pin,
        size_t max_staged_bytes,size_t max_metadata_bytes,
        const std::function<bool(size_t,const OffsetEntry&)>& visible);
    ~BertIndex();

    const std::string      model_ident() const;
    const std::string_view model_name() const { return embedder.model_name(); }

    //  instruction-tuned or asymmetric embedding
    enum ModelClass { VANILLA, BGE, NOMIC, E5, E5_MISTRAL, GTE, GTE_INSTRUCT,
                INSTRUCTOR, SFR, JINA, MXBAI, BGE_M3, STELLA, ARCTIC, UNKNOWN};
    struct ModelProfile {
	ModelClass model_class = ModelClass::UNKNOWN;
	size_t max_tokens = 0;
	size_t overlap_tokens = 0;
    };
    ModelProfile model_profile;

    // Remove the index bits from the disk..
    // return -1 for none found, 0 for OK, >=1 for experienced error
    static int unlink(const std::string& path);

    std::string full_storage_path(const std::string& filename) const;
    std::string get_storage_path_dir() const { return path_dir; }
    bool set_storage_path_dir(const std::string new_path);

    size_t get_data_size() { return index ? index->get_data_size() : 0;}

    void* get_raw_data(hnswlib::labeltype label) const {
	if (index) return index->get_raw_data(label);
	return nullptr;
    }

    void set_opaque_ptr(void *ptr) {
      if (ptr == opaque_ptr) return;
      require_graph_operation();
      close_sentences();
      opaque_ptr = ptr; // Select the new backend before recreating the store.
      if (!open_sentences())
          throw std::runtime_error("Cannot switch sentence-store backend");
    }

#if 1

    // append returns the label assigned to the new chunk
    size_t append(const std::string_view sentence);
    size_t append(const std::string_view sentence, int64_t sentence_id, uint32_t span = 0);


    //
    std::vector<size_t> find_labels_by_sid(int64_t sid) const;
    // removal
    void remove(size_t label);
    void undelete(size_t label, const OffsetEntry &entry);

    size_t removeDeletedElements(std::function<bool(size_t)>isDeleted);

    void delete_byAddress(const std::string &name, int64_t address, size_t shard = 0);
    void undelete_byAddress(const std::string &name, int64_t address, size_t shard = 0);

    // accessors used by merge/reconstruct
    size_t label_count() const;               // how many labels were allocated (next_label)

#else
    void append(const std::string & sentence);
    void append(const std::string & sentence, int64_t sentence_id);

    void remove(size_t label);
    void undelete(size_t label);
#endif

    size_t allocate_label();

    std::vector<SearchResult> search(const std::string & query, size_t ef_override=0); // Use config

    std::vector<SearchResult> knn(const std::string & query, size_t k=0, size_t ef_override=0);

    // Explicit HARE-only lazy source deletion feedback. Inspect each
    // batch of public hits (e.g. group by IB MDT record) and return only
    // labels discarded from that batch. The callback also sees an empty
    // batch on exhaustion. No writes or persistent deletion state.
    // Retry at the existing deletion_threshold_pc, fixed from the first
    // batch; max_retries counts additional searches (zero = filter only).
    // The query embedding and generation stay fixed for the whole call.
    // Feedback is call-local; do not mutate cfg or reenter the reader
    // from the callback. Ordinary HNSW retrieval does not use this API.
    using DeletionFeedback=std::function<std::vector<size_t>(
        const std::vector<SearchResult>&)>;
    std::vector<SearchResult> knn_with_deletion_feedback(
        const std::string& query,const DeletionFeedback& deleted_labels,
        size_t max_retries,size_t k=0);

    // Explicit HARE-only retained-shortlist experiment. Source eligibility
    // is checked on pinned coordinates before text retrieval, in refined
    // order, until k eligible hits or exhaustion of the configured C.
    // One embedding and numerical scan; no persistent suppression. The
    // callback must not reenter the reader or mutate its configuration.
    using SourceFilter=std::function<bool(size_t,const OffsetEntry&)>;
    std::vector<SearchResult> knn_with_source_filter(
        const std::string& query,const SourceFilter& visible,size_t k=0);
    // Source-aware coarse selection: one scan and one inference, with
    // the same stable query-local callback contract as above. The callback
    // sees competitive coarse rows in physical order, not ranked results.
    std::vector<SearchResult> knn_with_competitive_filter(
        const std::string& query,const SourceFilter& visible,size_t k=0);
private:
    std::vector<SearchResult> hare_knn_source_filter_impl(
        const std::string& query,const SourceFilter& visible,size_t k,bool competitive);
    std::vector<SearchResult> hare_knn_impl(const std::string& query,size_t k,
        const DeletionFeedback* feedback,size_t max_retries);
public:
    std::vector<SearchResult> radius(const std::string & query, float minScore=-1.0f, size_t ef_override=0);
    std::vector<SearchResult> relative(const std::string & query, float alpha=-1.0f, size_t maxK= 0, size_t ef_override=0);
    std::vector<SearchResult> adaptive(const std::string & query, float alpha=-1.0f,
                                       size_t minN=0, size_t lookahead=0, float gapDelta=-1.0f, size_t ef_override=0);
    std::vector<SearchResult> epsilon_search(const std::string &query, float epsilon=-1.0f);


    std::string reconstruct_sentence(int64_t sentence_id) const;

    void clear(); // Zap the contents and reset everything

    void set_insertion_policy(InsertionPolicy policy);
    InsertionPolicy get_insertion_policy() const { return insertion_policy; }
    void set_adaptive_defer(bool defer);
    size_t pending_vectors() const { return deferred_count; }
    bool graph_resident() const { return index && index->has_graph(); }
    void flush_deferred();
    void flush();
    void save();
//  void load();

    size_t size() const { return index && index->has_graph() ? index->size() : persisted_count; }

    std::string get_text_by_label(size_t label) const;
    std::string reconstruct_label(size_t label) const { return get_text_by_label(label);}

    int64_t get_sentence_id(size_t label) const;

    // Get text for a search result (chunk or sentence-level)
    // If full_sentence==true, always reconstruct the sentence.
    // Otherwise return chunk text (unless sentence_id is set).
    std::string get_text(const SearchResult &r, bool full_sentence=false) const;

    // Auto-tuning
//    EfSearchTuner tuner;
//    EpsilonTuner eps_tuner;
    AdaptiveSearchController search_ctrl;


   int64_t append_from(BertIndex& source);

private:
   std::vector<std::pair<float, hnswlib::labeltype>> search_candidates(
       const std::string& query, size_t max_k, size_t ef_override=0);
   template<typename FilterFn>
   std::vector<SearchResult> format_knn_results(
       const std::vector<std::pair<float, hnswlib::labeltype>>& candidates, FilterFn filter);
   template<typename FilterFn>
   std::vector<SearchResult> filter_knn_results(const std::string &query,
        size_t max_k, FilterFn filter, size_t ef_override=0);
    inline bool is_valid_entry(const OffsetEntry &e) const {
      return !(e.sid == 0 || e.file_end <= e.file_start);
    }

   mutable std::unique_ptr<FileLock> file_lock;
   bool acquire_lock() const;
   void release_lock() const;
   int  wait_lock() const;
   bool remove_lockfile() const;

   void initialize_model_profile();
   std::vector<float> encode_text(const std::string& text, bool search = false);
   // Batch version of above
   std::vector<std::vector<float>> encode_texts(const std::vector<std::string>& texts, bool search = false);

   // convert raw hnsw distance to a score 
   float score_from_dist(float dist) const;

   // I/O
   bool open_sentences();
   void close_sentences();

//    bool write_offsets(size_t, int64_t, size_t, size_t, int64_t, int64_t) ;
//    bool load_offsets();
    std::unique_ptr<OffsetFile> offsets;


#if USE_FILEIO
   FILE *sentences_fd = nullptr;
#else
   std::unique_ptr<SentenceStore> sentences; // Replacement sentences_fd
#endif
   bool searchOnly;
};


