
#pragma once
#include "BertIndex.hpp"
#include "EfSearchTuner.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <limits>
#include <optional>
#include <cstdint>

// Both strategies write a NEW index namespace; neither rewrites source
// shards or silently publishes a replacement of live .hix/.obn/.txt files.
enum class ShardMergePath {
    FastReuseFp32 = 0,  // Same embedding model; no inference, new HNSW/codebook
    RebuildWithModel = 1, // Reconstruct source text and run target embedder anew
    FastReusePacked = 2   // Compatible PASS packed bytes; no requantization or inference
};

// Runtime admission limits for existing HARE namespaces. No HNSW
// max_elements reservation or serialized config fields. Defaults add no
// cap beyond format/address-space checks. Coarse locking is the default.
struct HareReadLimits {
    size_t max_payload_bytes=std::numeric_limits<size_t>::max();
    size_t max_metadata_bytes=std::numeric_limits<size_t>::max();
    size_t max_pending_code_bytes=std::numeric_limits<size_t>::max();
    size_t max_pending_metadata_bytes=std::numeric_limits<size_t>::max();
    bool pageable=false;
    // Reuse a source capture only with unchanged manifest and revision.
    // Disable for diagnostic scans or if an older writer can still open
    // this namespace (all normal cooperating writers are revision-aware).
    bool cache_source_visibility=true;
};

// Runtime budgets for one encoded batch, never for the entire corpus.
struct HareWriteLimits {
    size_t max_staged_bytes=64u*1024u*1024u;
    size_t max_metadata_bytes=8u*1024u*1024u;
    // Opt in on creation, or require an existing append-only namespace.
    // Default callers still honor a persisted append-only policy.
    bool append_only=false;
};

class ShardedIndex {
    SBertGGML & embedder;
    hnswlib::HnswConfig & cfg;
    std::string base_name;
    std::string base_dir;

    std::vector<std::unique_ptr<BertIndex>> shards;
    std::vector<std::unique_ptr<EfSearchTuner>> shard_tuners;

    void *opaque_ptr = nullptr; // This is passed to each BertIndex
    InsertionPolicy insertion_policy = InsertionPolicy::Immediate;
    bool adaptive_defer = false;

    mutable std::mutex mtx;
    // One logical shard, with a stable BertIndex object across refresh.
    bool hare_reader_=false;
    bool hare_writer_=false;
    bool hare_append_only_=false;
    HareReadLimits hare_limits_;
    std::shared_ptr<const hnswlib::hare::PinnedGeneration> hare_pin_;
    std::optional<uint64_t> hare_source_revision_;
    size_t hare_source_captures_=0;
    void refresh_hare_reader_locked(bool force=false);
    void require_graph_shards() const;

public:
    ShardedIndex(SBertGGML & emb, hnswlib::HnswConfig & c, const std::string & name,
	bool searchOnly = false, void *ptr = nullptr,
        InsertionPolicy policy = InsertionPolicy::Immediate);
    ShardedIndex(SBertGGML& emb,hnswlib::HnswConfig& c,const std::string& name,
        bool searchOnly,void* ptr,InsertionPolicy policy,HareReadLimits limits,
        HareWriteLimits write_limits={});
    bool is_hare_reader() const noexcept { return hare_reader_; }
    bool is_hare_writer() const noexcept { return hare_writer_; }
    bool is_hare() const noexcept { return hare_reader_ || hare_writer_; }
    bool is_hare_append_only() const noexcept { return hare_append_only_; }

    // Search and kNN refresh automatically. Direct get_shard() use must
    // not race with refresh or search; wrapper calls serialize HARE.
    // Explicit refresh always performs a full source/queue capture.
    void refresh_hare_reader();
    // Number of successful views installed in this reader. For mutable
    // slots these are full captures; append-only cached readers install
    // committed-generation views. Explicit refresh still audits OBN.
    size_t hare_source_capture_count() const;
    std::vector<SearchResult> search_with_deletion_feedback(
        const std::string& query,const BertIndex::DeletionFeedback& feedback,
        size_t max_retries,size_t k=0);
    // Opt-in retained-shortlist filtering; ordinary search/feedback unchanged.
    std::vector<SearchResult> search_with_source_filter(
        const std::string& query,const BertIndex::SourceFilter& visible,size_t k=0);
    // Opt-in source-aware coarse heap with the same managed pin/lock rules.
    std::vector<SearchResult> search_with_competitive_filter(
        const std::string& query,const BertIndex::SourceFilter& visible,size_t k=0);

    BertIndex & current_shard();
    BertIndex & get_shard(size_t i) const;
    size_t shard_count() const;
    size_t estimated_resident_bytes() const;

    void set_base_dir(std::string &dir) { base_dir = dir;  }
    std::string get_base_dir() const    { return base_dir; }

    static bool Exists(const std::string &name);

    void clear();
    // unlink files (naive, brute-force
    static bool unlink(const std::string &path);

    // Explicit destructive OFFLINE rebuild: all readers/writers must
    // have closed the namespace and no new opens may race retirement.
    // Missing files are success; errors are reported or thrown. No model.
    static bool retire(const std::string &path);


    // Pass the pointer to our shards...
    void set_opaque_ptr(void *ptr) {
std::cerr << "Setting OPAQUE POINTER to " << (long long) ptr << std::endl;
      if (is_hare() && ptr!=opaque_ptr)
          throw std::logic_error("Cannot switch a managed HARE source context");
      if (is_hare()) return;
      opaque_ptr = ptr;
      for (auto &shard : shards)
        shard->set_opaque_ptr(ptr);
    }

    void set_insertion_policy(InsertionPolicy policy);
    void set_adaptive_defer(bool defer);
    void append(const std::string_view sentence);
    void append(const std::string_view sentence, int64_t sentence_id, uint32_t span = 0);

    std::vector<size_t> find_labels_by_sid(int64_t sid, size_t shard = 0) const;

    int64_t get_sentence_id(size_t label, size_t shard = 0);

    void remove(size_t label);
    void remove(size_t label, size_t shard);
    void undelete(size_t label, const OffsetEntry &entry, size_t shard=0);

    size_t removeDeletedElements(std::function<bool(size_t)>isDeleted, size_t shard =0);

    void delete_byAddress(int64_t address, size_t shard=0);
    void undelete_byAddress(int64_t address, size_t shard=0);

    std::vector<SearchResult> search(const std::string & query); // Use config

    std::vector<SearchResult> knn(const std::string & query, size_t k=0);
    std::vector<SearchResult> radius(const std::string & query, float minScore=-1.0f);
    std::vector<SearchResult> relative(const std::string & query, float alpha=-1.0f);
    std::vector<SearchResult> adaptive(const std::string & query,
                                       float alpha=-1.0f, size_t minN=0,
                                       size_t lookahead=0, float gapDelta=-1.0f);
    std::vector<SearchResult> epsilon_search(const std::string & query, float epsilon=-1.0f);

    std::string reconstruct_sid(int64_t sid);

    std::string reconstruct_label(size_t label);

    std::string get_text(const SearchResult &r, bool full_sentence=false) const;

    std::string shard_basename(int shard = -1) const;

    void flush();

    bool merge(); // Merge all the way
    bool merge_last_two();
    // Explicit, out-of-place merge/rebuild. FastReuseFp32 requires retained
    // FP32 originals. FastReusePacked uses identical deterministic PASS codecs,
    // does not require originals, and copies stored bytes without requantizing.
    // Both require the *same* embedder instance; neither copies learned
    // RaBitQ codebooks across independently fitted shards.
    // RebuildWithModel re-embeds reconstructed source text using a target
    // embedder/config and can change dimensionality or quantization.
    // The output is a NEW DIRECTORY containing index.hix, index.obn,
    // index.txt (and additional index_sN shards if the new model re-chunks).
    // A same-parent staging directory is atomically renamed after validation.
    // The returned value is the new number of indexed vectors (which may
    // differ on model change due to target-model re-chunking).
    size_t export_merged(const std::string& output_directory,
                         ShardMergePath path,
                         SBertGGML& target_embedder,
                         hnswlib::HnswConfig target_config);
    // Source-only model migration: opens persisted standalone .obn/.txt
    // and validates HIX headers, but does NOT load the former embedding model
    // or decode old vector codes. Group source chunks by SID and re-embed
    // natural-language text with the supplied new target model.
    static size_t rebuild_stored(const std::string& source_shard_basename,
                                 const std::string& output_directory,
                                 SBertGGML& target_embedder,
                                 hnswlib::HnswConfig target_config);

    OffsetEntry get_offset_entry(size_t shard, size_t label);
private:

template <typename Fn>
    std::vector<SearchResult> parallel_search(std::vector<std::unique_ptr<BertIndex>> &shards,
                                               Fn fn, bool tune_ef = true);

    // merge shard n and shard n-1 into a new shard n-1 and remove n
    // When this works the number of shards gets decremented.
    bool merge_two_parallel(size_t n);
    bool merge_two_serial(size_t n);

    void add_shard(size_t i, bool searchOnly = false);
    size_t discover_shards(const std::string &base_name) const;
};


