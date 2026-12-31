
#include "ShardedIndex.hpp"
#include "VectorDiscovery.hpp"
#include <set>
#if defined(SCHMATE_ENABLE_HARE_READER)
#include "hnswlib/hare/hare_source_view.h"
#include "hnswlib/hare/hare_queue_contract.h"
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <system_error>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <thread>
#include <future>
#include <algorithm>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <cmath>

#include "Logger.hpp"
#include "StringUtils.hpp" // detect source records that are already encoded vectors
#include "StringEmbedding.hpp" // FP32 vector pass-through detection
#include "SentenceStore.hpp" // source-only rebuild from standalone text files
#include <unordered_map>
using namespace std;
using namespace hnswlib;


// FORMAT   name_NN  where NN is the number of the shard

#define SHARD0 0

#define SHARD(x) "_s" + to_string(x)

std::string ShardedIndex::shard_basename(int shard) const
{
#if !SHARD0
  if (shard <= 0)
    return base_name;
#endif
  return base_name + SHARD(shard);
}

size_t ShardedIndex::discover_shards(const std::string &base_name) const {
    size_t count = 0;
    while (true) {
	// We look at the HNSW index file and offset file
	if (!file_exists(shard_basename(count) + IndexFileExtensions::hnsw ) ||
		!file_exists(shard_basename(count) + IndexFileExtensions::offsets )) break;
        count++;
    }
    // TODO: Look for simple holes: 1 2 4 5...

    return count;
}

void ShardedIndex::add_shard(size_t id, bool searchOnly) {
    auto shard = make_unique<BertIndex>(embedder, cfg, shard_basename(id), searchOnly, opaque_ptr, insertion_policy) ;
    shard->set_insertion_policy(insertion_policy);
    if (insertion_policy == InsertionPolicy::Adaptive) shard->set_adaptive_defer(adaptive_defer);
    if (!base_dir.empty()) shard->set_storage_path_dir(base_dir);
    shards.emplace_back(std::move(shard));
    // For the shard based auto-tuner
    shard_tuners.emplace_back(std::make_unique<EfSearchTuner>(cfg.ef_search));
}

#if defined(SCHMATE_ENABLE_HARE_READER)
namespace {
bool path_present(const std::filesystem::path& path) {
    return std::filesystem::symlink_status(path).type()!=std::filesystem::file_type::not_found;
}

// Do not adopt a partial or older graph namespace, even if a shard is
// missing or its HIX header is unreadable. A new HARE root also requires
// virgin source filenames. Existing HARE roots legitimately own the
// base OBN and source file. Only exact base/shard names are considered.
bool conflicting_hare_files(const std::string& name,bool creating) {
    namespace fs=std::filesystem;
    const auto base=fs::absolute(name);
    const auto stem=base.filename().string();
    for (const auto& entry : fs::directory_iterator(base.parent_path())) {
        const auto filename=entry.path().filename().string();
        if (filename.rfind(stem,0)!=0) continue;
        auto suffix=filename.substr(stem.size());
        bool shard=false;
        if (suffix.rfind("_s",0)==0) {
            const auto end=suffix.find_first_not_of("0123456789",2);
            if (end==2 || end==std::string::npos) continue;
            suffix.erase(0,end);
            shard=true;
        }
        if (suffix==IndexFileExtensions::hnsw ||
            suffix==std::string(IndexFileExtensions::hnsw)+".deferred") return true;
        if ((creating || shard) &&
            (suffix==IndexFileExtensions::offsets ||
             suffix==IndexFileExtensions::sentences ||
             suffix==IndexFileExtensions::lock ||
             suffix==IndexFileExtensions::tuner ||
             suffix==IndexFileExtensions::eps ||
             suffix==IndexFileExtensions::hyparam ||
             suffix==".hare")) return true;
    }
    return false;
}

void create_hare_namespace(const std::string& name,const HnswConfig& cfg,
    const SBertGGML& model,const HareWriteLimits& limits) {
    namespace fs=std::filesystem;
    if (name.empty() || !cfg.selects_hare() || !cfg.validate())
        throw std::invalid_argument("Invalid M=0 HARE creation configuration");
    const auto dim=model.embedding_dim();
    const auto bits=static_cast<unsigned>(cfg.hare.residual);
    if (dim<8 || dim>32768 || (dim&(dim-1)) || bits<2 || bits>6)
        throw std::invalid_argument("HARE requires power-of-two embedding dimension 8..32768 and residual depth 2..6");
    const size_t code_width=dim/8+16+dim*bits/8+8;
    if (limits.max_staged_bytes<code_width ||
        limits.max_metadata_bytes<hare::bound_metadata_bytes)
        throw std::length_error("HARE batch budgets cannot hold one row");
    // Use the same identifier contract as HIX and the HF mapper.
    if (model.model_name().size()>=HFModelMap::MAX_MODEL_ID_LENGTH ||
        model.model_name().find('\0')!=std::string_view::npos)
        throw std::invalid_argument("Invalid HARE model identifier");
    const auto root=fs::absolute(name+".hare");
    if (conflicting_hare_files(name,true) || path_present(root))
        throw std::invalid_argument("HARE creation requires a virgin namespace: "+name);

    // Stage both the creation config and the empty manifest as siblings
    // of the final root. Do not publish a root with missing identity.
    auto pattern=(root.parent_path()/".hare-create-XXXXXX").string();
    if (!::mkdtemp(pattern.data()))
        throw std::system_error(errno,std::generic_category(),"HARE creation staging directory");
    const fs::path stage(pattern);
    struct Cleanup {
        const fs::path& path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path,ec); }
    } cleanup{stage};
    HnswConfig saved=cfg;
    saved.model_name=std::string(model.model_name());
    // The HIX storage specification is not HARE's codec. Persist the
    // FP32 input/L2 contract and the actual HARE codec preferences.
    saved.specification=SpecificationString{};
    saved.set_metric(Metric::L2);
    const auto config_path=stage/"config.bin";
    {
        std::ofstream out(config_path,std::ios::binary|std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write HARE creation config");
        saved.save(out);
        out.close();
        if (!out) throw std::runtime_error("Cannot finish HARE creation config");
    }
    const int fd=::open(config_path.c_str(),O_RDWR|O_CLOEXEC|O_NOFOLLOW);
    if (fd<0) throw std::system_error(errno,std::generic_category(),"HARE creation config open");
    int synced;
    do { synced=::fsync(fd); } while (synced!=0 && errno==EINTR);
    const int error=errno;
    ::close(fd);
    if (synced!=0) throw std::system_error(error,std::generic_category(),"HARE creation config sync");
    hare::ManifestStore(stage).initialize({dim,bits,cfg.hare.seed});
    if (limits.append_only)
        hare::detail::SourceStateLock::initialize_append_only(stage);
    // Cooperating creators publish complete nonempty directories; an
    // existing namespace wins. Never replace or clean it on failure.
    if (conflicting_hare_files(name,true) || path_present(root))
        throw std::invalid_argument("HARE namespace appeared during creation: "+name);
    fs::rename(stage,root);
}
}
#endif

// Creator
ShardedIndex::ShardedIndex(SBertGGML & emb, HnswConfig & c, const string & name,
    bool searchOnly, void *ptr, InsertionPolicy policy)
    : ShardedIndex(emb,c,name,searchOnly,ptr,policy,HareReadLimits{}) {}

ShardedIndex::ShardedIndex(SBertGGML& emb,HnswConfig& c,const string& name,
    bool searchOnly,void* ptr,InsertionPolicy policy,HareReadLimits limits,
    HareWriteLimits write_limits)
    : embedder(emb),cfg(c),base_name(name),opaque_ptr(ptr),
      insertion_policy(policy),hare_limits_(limits) {
    const auto root=std::filesystem::path(name+".hare");
    const bool existing_hare=std::filesystem::exists(root) || std::filesystem::is_symlink(root);
    if (existing_hare || cfg.selects_hare()) {
        // Persisted HARE identity, or explicit M=0 creation. Never
        // interpret an existing graph as HARE or fall back to HNSW.
#if defined(SCHMATE_ENABLE_HARE_READER)
        if (!existing_hare) {
            if (searchOnly)
                throw std::invalid_argument("Search-only HARE open requires an existing namespace");
            create_hare_namespace(name,cfg,embedder,write_limits);
        } else if (cfg.selects_hare() && !cfg.validate()) {
            throw std::invalid_argument("Invalid M=0 HARE configuration");
        }
        if (!std::filesystem::is_directory(std::filesystem::symlink_status(root)) ||
            conflicting_hare_files(name,false))
            throw std::invalid_argument("Invalid or mixed HARE/HIX namespace: "+name);
        hare_append_only_=hare::detail::SourceStateLock::is_append_only(root);
        if (!searchOnly && write_limits.append_only && !hare_append_only_)
            throw std::invalid_argument("Append-only HARE requires a new or already append-only namespace");
        if (searchOnly) {
            hare_reader_=true;
            refresh_hare_reader_locked();
        } else {
            // Resume or create under the existing owner lock. Do not
            // admit any committed numerical mapping on writer open.
            auto writer=std::make_unique<BertIndex>(embedder,cfg,base_name,
                BertIndex::HareWriteBatch{write_limits.max_staged_bytes,
                    write_limits.max_metadata_bytes,std::nullopt,true},opaque_ptr);
            hare_writer_=true;
            insertion_policy=InsertionPolicy::Deferred;
            shards.emplace_back(std::move(writer));
        }
        return;
#else
        throw std::logic_error("HARE backend was not enabled at build time");
#endif
    }
    size_t found = discover_shards(base_name);
    if (found == 0) {
        if (searchOnly) {
	   LOG_ERROR_S() << "No Shards in \"" << name << "\". SearchOnly was set to true!";
	   return;
        }
        // No shards exist yet, create one
        add_shard(0);
        if (cfg.debug) LOG_INFO_S() << "Created initial shard: 0";
    } else {
        if (cfg.debug) LOG_INFO_S() << "Found " << found << " existing shards";
        for (size_t i = 0; i < found; ++i) {
            add_shard(i, searchOnly);
        }
    }
}


void ShardedIndex::require_graph_shards() const {
    if (is_hare())
        throw std::logic_error("Operation is not supported by this managed HARE route");
}

void ShardedIndex::refresh_hare_reader_locked(bool force) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    hare::ManifestStore store(base_name+".hare");
    const auto& limits=hare_limits_;
    auto next=hare_pin_;
    const auto active=store.read();
    if (!next) {
        next=std::shared_ptr<const hare::PinnedGeneration>(new hare::PinnedGeneration(
            store.pin(limits.max_payload_bytes,limits.max_metadata_bytes,
                      limits.pageable?hare::ResidencyPolicy::Pageable:hare::ResidencyPolicy::LockCoarse)));
    } else {
        const auto& old=next->manifest();
        if (active.generation!=old.generation || active.entries!=old.entries ||
            active.spec.dimension!=old.spec.dimension ||
            active.spec.residual_bits!=old.spec.residual_bits ||
            active.spec.transform_seed!=old.spec.transform_seed) {
            next=std::shared_ptr<const hare::PinnedGeneration>(new hare::PinnedGeneration(
                store.refresh(*next,limits.max_payload_bytes,limits.max_metadata_bytes)));
        }
    }
    // The append-only policy protects committed source associations even
    // while a writer holds source EX. A manifest read is the capture
    // point; a subsequent publication cannot invalidate the old pin.
    // Keep explicit refresh and cache-disabled mode as full OBN audits.
    const bool immutable_view=hare_append_only_ && limits.cache_source_visibility && !force;
    if (immutable_view && next==hare_pin_) return;
    // Determine the admitted label high-water mark outside source SH.
    // Normally retained OBN slots are dense and high <= physical rows.
    // An explicitly constructed sparse label namespace may not satisfy
    // that bound; retain its per-slot checked capture instead of copying
    // an arbitrarily large prefix of a sparse file.
    size_t high=shards.empty()?0:shards.front()->next_label;
    if (next!=hare_pin_) {
        // Compute immutable incarnation selection before taking source
        // SH, even when the namespace needs the sparse-slot fallback.
        (void)next->latest_label_masks();
        size_t expected_label=0;
        for (const auto* segment : next->segments()) {
            for (size_t label : segment->labels()) {
                if (label==std::numeric_limits<size_t>::max())
                    throw std::length_error("HARE label exceeds label_count range");
                if (hare_append_only_ && label!=expected_label++)
                    throw std::invalid_argument("HARE append-only committed labels must be dense and ordered");
                high=std::max(high,label+1);
            }
        }
    }
    size_t physical_rows=0;
    for (const auto& entry : next->manifest().entries) {
        if (entry.rows>std::numeric_limits<size_t>::max()-physical_rows)
            throw std::length_error("HARE physical row count overflow");
        physical_rows+=entry.rows;
    }
    const auto copy_prefix=high<=physical_rows?std::optional<size_t>(high):std::nullopt;
    // An unchanged manifest alone is not enough: deletions and pending
    // recycled slots can change OBN visibility without a publication.
    const auto old_view=shards.empty()
        ?std::shared_ptr<const hare::SourceView>{}:shards.front()->hare_view_;
    auto revision=hare_source_revision_;
    std::shared_ptr<const hare::SourceView> view;
    if (immutable_view) {
        // Only committed bundles are visible. The immutable pin owns
        // all source coordinates; no pending label can replace them.
        view=std::make_shared<const hare::SourceView>(next,
            [](size_t,const OffsetEntry&){return true;});
        revision.reset();
    } else {
        view=BertIndex::capture_hare_view_impl(base_name,next,
            limits.max_pending_code_bytes,limits.max_pending_metadata_bytes,
            [](size_t,const OffsetEntry&){return true;},
            (!force && limits.cache_source_visibility)?old_view:nullptr,revision,copy_prefix);
    }
    if (hare_append_only_ && view->size()!=physical_rows)
        throw std::invalid_argument("HARE append-only source visibility mismatch");
    if (view==old_view) return; // identical pin and revision
    if (shards.empty()) {
        auto reader=std::make_unique<BertIndex>(
            embedder,cfg,base_name,BertIndex::HareReadOnly{view},opaque_ptr);
        shards.emplace_back(std::move(reader));
    } else {
        auto& reader=*shards.front();
        // All admission succeeded before updating the stable reader.
        reader.next_label=high;
        reader.persisted_count=view->size();
        reader.hare_view_=std::move(view);
    }
    hare_pin_=std::move(next);
    hare_source_revision_=revision;
    if (hare_source_captures_!=std::numeric_limits<size_t>::max())
        ++hare_source_captures_;
#else
    (void)force;
    throw std::logic_error("HARE reader disabled");
#endif
}

void ShardedIndex::refresh_hare_reader() {
    if (!hare_reader_) throw std::logic_error("Not a HARE reader");
    std::lock_guard<std::mutex> guard(mtx);
    refresh_hare_reader_locked(true);
}

size_t ShardedIndex::hare_source_capture_count() const {
    if (!hare_reader_) throw std::logic_error("Not a HARE reader");
    std::lock_guard<std::mutex> guard(mtx);
    return hare_source_captures_;
}

void ShardedIndex::clear() {
    require_graph_shards();
    for (auto &shard : shards) {
        shard->clear();
    }
    shards.clear();
    shard_tuners.clear();
}


BertIndex & ShardedIndex::current_shard() {
    lock_guard<mutex> lock(mtx);
    if (hare_writer_) return *shards.front();
    require_graph_shards();
    if (shards.empty()) throw runtime_error("No shards");
    auto &sh = shards.back();
    if (sh->label_count() >= cfg.max_elements) {
        // A virgin learned-centroid shard can still consist entirely of
        // deferred FP32 corpus embeddings. Fit and checkpoint its CRP2
        // codebook before it stops being the active shard; otherwise a
        // restart would not discover the shard (no HIX file exists yet).
        if (cfg.mode() == OptBinMode::RABITQ_CENTROID) {
            if (sh->pending_vectors() > 0) sh->flush();
            if (sh->pending_vectors() != 0 ||
                !UnifiedIndex::index_available(sh->index_path))
                throw std::runtime_error(
                    "Cannot roll over RaBitQ centroid shard without persisted HIX");
        }
        add_shard(shards.size());
    }
    return *shards.back();
}

BertIndex & ShardedIndex::get_shard(size_t i) const {
    lock_guard<mutex> lock(mtx);
    if (i>=shards.size()) throw runtime_error("Invalid shard");
    return *shards[i];
}

size_t ShardedIndex::shard_count() const {
    return shards.size();
}

size_t ShardedIndex::estimated_resident_bytes() const {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_reader_) {
        std::lock_guard<std::mutex> guard(mtx);
        // Conservative mapped payload + copied metadata estimate, not RSS.
        size_t total=0;
        const auto add=[&](size_t value) {
            total=value>std::numeric_limits<size_t>::max()-total
                ? std::numeric_limits<size_t>::max():total+value;
        };
        if (hare_pin_) {
            for (const auto* segment : hare_pin_->segments()) {
                add(segment->index().payload_bytes());
                const size_t row_bytes=sizeof(OffsetEntry)+sizeof(size_t);
                add(segment->size()>std::numeric_limits<size_t>::max()/row_bytes
                    ?std::numeric_limits<size_t>::max():segment->size()*row_bytes);
                // One immutable latest-incarnation mask in the pin and
                // one mutable-source selection snapshot in the view.
                const size_t mask_bytes=(segment->size()/64+
                    size_t(segment->size()%64!=0))*sizeof(uint64_t);
                add(mask_bytes);
                add(mask_bytes);
            }
        }
        return total;
    }
#endif
    if (hare_writer_) {
        std::lock_guard<std::mutex> guard(mtx);
        // Conservative OBN + free-label bookkeeping estimate, not RSS.
        const auto& writer=*shards.front();
        const size_t per_slot=sizeof(OffsetEntry)+sizeof(size_t);
        return writer.label_count()>std::numeric_limits<size_t>::max()/per_slot
            ?std::numeric_limits<size_t>::max():writer.label_count()*per_slot;
    }
    size_t total = 0;
    for (const auto& shard : shards) {
        // Search-only loads allocate for actual population, not cfg.max_elements.
        if (shard->index && shard->index->has_graph()) total += shard->index->bytes_per_index();
        total += shard->size() * sizeof(OffsetEntry);
    }
    return total;
}

void ShardedIndex::set_insertion_policy(InsertionPolicy policy) {
    if (hare_writer_ && policy==InsertionPolicy::Deferred) return;
    require_graph_shards();
    for (auto& shard : shards) shard->set_insertion_policy(policy);
    insertion_policy = policy;
}

void ShardedIndex::set_adaptive_defer(bool defer) {
    require_graph_shards();
    if (insertion_policy != InsertionPolicy::Adaptive)
        throw std::logic_error("Adaptive admission is not enabled");
    for (auto& shard : shards) shard->set_adaptive_defer(defer);
    adaptive_defer = defer;
}

void ShardedIndex::append(const string_view sentence) {
    if (hare_writer_) {
        std::lock_guard<std::mutex> guard(mtx);
        shards.front()->append(sentence);
        return;
    }
    current_shard().append(sentence);
}
void ShardedIndex::append(const string_view sentence, int64_t sid, uint32_t span) {
    if (hare_writer_) {
        std::lock_guard<std::mutex> guard(mtx);
        shards.front()->append(sentence,sid,span);
        return;
    }
    current_shard().append(sentence, sid, span);
}

void ShardedIndex::remove(size_t label) {
    if (hare_writer_) {
        std::lock_guard<std::mutex> guard(mtx);
        shards.front()->remove(label);
        return;
    }
    require_graph_shards();
   for (auto &sh : shards) {
     sh->remove(label);
   }
}


std::vector<size_t> ShardedIndex::find_labels_by_sid(int64_t sid, size_t shard) const {
  if (is_hare()) {
      std::lock_guard<std::mutex> guard(mtx);
      if (shard!=0) throw std::out_of_range("Invalid HARE shard");
      return shards.front()->find_labels_by_sid(sid);
  }
  return get_shard(shard).find_labels_by_sid(sid);
}


void ShardedIndex::remove(size_t label, size_t shard) {
    if (hare_writer_) {
        if (shard!=0) throw std::out_of_range("Invalid HARE shard");
        remove(label);
        return;
    }
    require_graph_shards();
    get_shard(shard).remove(label);
}
void ShardedIndex::undelete(size_t label, const OffsetEntry &entry, size_t shard) {
    require_graph_shards();
    get_shard(shard).undelete(label, entry);
}

size_t ShardedIndex::removeDeletedElements(std::function<bool(size_t)>isDeleted, size_t shard)
{
    require_graph_shards();
    return get_shard(shard).removeDeletedElements(isDeleted);
}

/*
void ShardedIndex::delete_byAddress(int64_t addr, size_t shard) {
    auto &sh = get_shard(shard);
    // brute: scan offsets
    // simplified
    cerr << "[WARN] delete_byAddress not fully implemented\n";
}



void ShardedIndex::undelete_byAddress(int64_t addr, size_t shard) {
    cerr << "[WARN] undelete_byAddress not fully implemented\n";
}
*/

// --- parallel search helper ---
#include "ShardedIndex.hpp"
#ifdef USE_THREADPOOL
#include "ThreadPool.hpp"
static ThreadPool pool;  // global cached pool
#endif

// --- smarter parallel_search with optional (compile-time) thread-pool ---
template <typename Fn>
std::vector<SearchResult> ShardedIndex::parallel_search(std::vector<std::unique_ptr<BertIndex>> &shards, Fn fn, bool tune_ef) {
    if (shards.empty()) {
        return {};
    }

    std::vector<std::future<std::vector<SearchResult>>> futs;
    futs.reserve(shards.size());

    for (size_t i = 0; i < shards.size(); ++i) {
       auto shard_ptr = shards[i].get();
       auto tuner_ptr = shard_tuners[i].get();
#ifdef USE_THREADPOOL
       futs.push_back(pool.enqueue([=, &fn]()
#else
       futs.push_back(std::async(std::launch::async, [=, &fn]()
#endif
       {
          // BertIndex's adaptive controller owns ef when enabled.
          const bool use_shard_ef = tune_ef && !shard_ptr->search_ctrl.adaptive_ef;
          const size_t query_ef = use_shard_ef ? tuner_ptr->current_ef : 0;
          auto start = std::chrono::high_resolution_clock::now();
          auto results = fn(*shard_ptr, query_ef);
          auto end = std::chrono::high_resolution_clock::now();

          // Tag each result with its shard number
          for (auto& r : results) r.shard = i;

          double elapsed = std::chrono::duration<double, std::milli>(end - start).count();
          if (use_shard_ef)
             tuner_ptr->update_after_query(elapsed, shard_ptr->size(), shard_ptr->cfg.debug);
          return results;
         }));
    }

    std::vector<SearchResult> all;
    for (auto &f : futs) {
        auto part = f.get();
        all.insert(all.end(), part.begin(), part.end());
    }

    std::sort(all.begin(), all.end(), [](auto &a, auto &b){ return a.score > b.score; });
    return all;
}



// search variants

vector<SearchResult> ShardedIndex::search(const string & query) {
    if (hare_writer_) throw std::logic_error("Search requires a search-only HARE manager");
    if (hare_reader_) {
        std::lock_guard<std::mutex> guard(mtx);
        refresh_hare_reader_locked();
        return shards.front()->search(query,0);
    }
    return parallel_search(shards, [&](BertIndex &sh, size_t ef){return sh.search(query,ef);},
                           cfg.default_search_mode != SearchModes::Epsilon);
}
vector<SearchResult> ShardedIndex::knn(const string & query, size_t k) {
    if (hare_writer_) throw std::logic_error("Search requires a search-only HARE manager");
    if (hare_reader_) {
        std::lock_guard<std::mutex> guard(mtx);
        refresh_hare_reader_locked();
        return shards.front()->knn(query,k,0);
    }
    return parallel_search(shards, [&](BertIndex &sh, size_t ef){return sh.knn(query,k,ef);});
}
std::vector<SearchResult> ShardedIndex::search_with_deletion_feedback(
    const std::string& query,const BertIndex::DeletionFeedback& feedback,
    size_t max_retries,size_t k) {
    if (!hare_reader_)
        throw std::logic_error("Deletion feedback requires a managed HARE reader");
    std::lock_guard<std::mutex> guard(mtx);
    if (cfg.default_search_mode!=SearchModes::Knn)
        throw std::invalid_argument("HARE reader currently supports kNN only");
    refresh_hare_reader_locked();
    return shards.front()->knn_with_deletion_feedback(query,feedback,max_retries,k);
}

std::vector<SearchResult> ShardedIndex::search_with_source_filter(
    const std::string& query,const BertIndex::SourceFilter& visible,size_t k) {
    if (!hare_reader_)
        throw std::logic_error("Source filtering requires a managed HARE reader");
    std::lock_guard<std::mutex> guard(mtx);
    if (cfg.default_search_mode!=SearchModes::Knn)
        throw std::invalid_argument("HARE reader currently supports kNN only");
    refresh_hare_reader_locked();
    return shards.front()->knn_with_source_filter(query,visible,k);
}

std::vector<SearchResult> ShardedIndex::search_with_competitive_filter(
    const std::string& query,const BertIndex::SourceFilter& visible,size_t k) {
    if (!hare_reader_)
        throw std::logic_error("Source filtering requires a managed HARE reader");
    std::lock_guard<std::mutex> guard(mtx);
    if (cfg.default_search_mode!=SearchModes::Knn)
        throw std::invalid_argument("HARE reader currently supports kNN only");
    refresh_hare_reader_locked();
    return shards.front()->knn_with_competitive_filter(query,visible,k);
}

vector<SearchResult> ShardedIndex::radius(const string & query, float minScore) {
    require_graph_shards();
    return parallel_search(shards, [&](BertIndex &sh, size_t ef){return sh.radius(query,minScore,ef);});
}
vector<SearchResult> ShardedIndex::relative(const string & query, float alpha) {
    require_graph_shards();
    return parallel_search(shards, [&](BertIndex &sh, size_t ef){return sh.relative(query,alpha,0,ef);});
}
vector<SearchResult> ShardedIndex::adaptive(const string & query,
                                            float alpha, size_t minN,
                                            size_t lookahead, float gapDelta) {
    require_graph_shards();
    return parallel_search(shards, [&](BertIndex &sh, size_t ef){return sh.adaptive(query,alpha,minN,lookahead,gapDelta,ef);});
}
vector<SearchResult> ShardedIndex::epsilon_search(const string & query, float epsilon) {
    require_graph_shards();
    return parallel_search(shards, [&](BertIndex &sh, size_t){return sh.epsilon_search(query, epsilon);}, false);
} 


string ShardedIndex::reconstruct_sid(int64_t sid) {
    std::unique_lock<std::mutex> guard(mtx,std::defer_lock);
    if (is_hare()) guard.lock();
    for (auto &sh : shards) {
        string s = sh->reconstruct_sentence(sid);
        if (!s.empty()) return s;
    }
    return "";
}

string ShardedIndex::reconstruct_label(size_t label) {
    std::unique_lock<std::mutex> guard(mtx,std::defer_lock);
    if (is_hare()) guard.lock();
    for (auto &sh : shards) { 
        string s = sh->reconstruct_label(label);
        if (!s.empty()) return s;
    }   
    return "";
}


#if 1

// TODO:
// We need to remove shard B and replace shard A with merged
// when finished.
// Probably need to lock while renaming.
//

#include <future>
#include <thread>

static void remove_safe(const std::string &fname) {
    using namespace std::filesystem;
    try {
        if (exists(fname)) remove(fname);
    } catch (const std::exception &e) {
         LOG_WARN_S() << "remove failed for " << fname << ": " << e.what();
    }
}

static void remove_safe_indexes(const std::string &shard_prefix) {
  remove_safe(shard_prefix + IndexFileExtensions::sentences);
  remove_safe(shard_prefix + IndexFileExtensions::offsets);
  remove_safe(shard_prefix + IndexFileExtensions::hnsw);
}

// Read only the identity files. Directory enumeration also catches a
// graph shard or deferred queue without a root HIX, rather than silently
// creating another backend at the same physical stem.
schmate::VectorDiscovery schmate::discover_vector_index(
    const std::string& name,const HnswConfig& defaults) {
    namespace fs=std::filesystem;
    if (name.empty()) throw std::invalid_argument("Empty vector namespace");
    const auto base=fs::absolute(name);
    const auto stem=base.filename().string();
    const auto dir=base.parent_path();
    std::map<size_t,fs::path> graphs;
    std::set<size_t> queues,offsets;
    bool hare=false;
    const auto invalid=[&](const char* reason) {
        throw std::runtime_error(std::string(reason)+": "+name);
    };
    if (fs::exists(dir)) for (const auto& entry : fs::directory_iterator(dir)) {
        const auto filename=entry.path().filename().string();
        if (filename.compare(0,stem.size(),stem)!=0) continue;
        auto suffix=filename.substr(stem.size());
        size_t shard=0;
        bool sharded=false;
        if (suffix.rfind("_s",0)==0) {
            const auto end=suffix.find_first_not_of("0123456789",2);
            if (end==2 || end==std::string::npos) continue;
            const auto number=suffix.substr(2,end-2);
            suffix.erase(0,end);
            if (suffix!=IndexFileExtensions::hnsw &&
                suffix!=std::string(IndexFileExtensions::hnsw)+".deferred" &&
                suffix!=IndexFileExtensions::offsets && suffix!=".hare") continue;
            const auto n=std::stoull(number);
            if (!n || n>std::numeric_limits<size_t>::max() ||
                number!=std::to_string(n)) invalid("Invalid vector shard name");
            shard=static_cast<size_t>(n);
            sharded=true;
        }
        if (suffix==".hare") {
            if (sharded) invalid("Unexpected sharded HARE namespace");
            hare=true;
        } else if (suffix==IndexFileExtensions::hnsw) {
            graphs.emplace(shard,entry.path());
        } else if (suffix==std::string(IndexFileExtensions::hnsw)+".deferred") {
            queues.insert(shard);
        } else if (suffix==IndexFileExtensions::offsets) {
            offsets.insert(shard);
        }
    }
    if (hare) {
        if (!graphs.empty() || !queues.empty() ||
            (!offsets.empty() && *offsets.rbegin()!=0))
            invalid("Mixed HIX/HARE namespace");
#if defined(SCHMATE_ENABLE_HARE_READER)
        auto saved=read_hare_creation_config(name);
        if (!saved || saved->model_name.empty())
            invalid("Missing HARE model identity");
        const auto manifest=hnswlib::hare::ManifestStore(name+".hare").read();
        if (manifest.spec.residual_bits!=static_cast<unsigned>(saved->hare.residual) ||
            manifest.spec.transform_seed!=saved->hare.seed)
            invalid("HARE creation config/manifest codec mismatch");
        if (!manifest.entries.empty() &&
            !fs::is_regular_file(name+IndexFileExtensions::offsets))
            invalid("Missing HARE offsets");
        return {VectorBackend::HARE,*saved,manifest.spec.dimension};
#else
        invalid("HARE backend was not enabled at build time");
#endif
    }
    for (const auto shard : queues)
        if (!graphs.count(shard)) invalid("Deferred graph queue lacks HIX identity");
    for (const auto shard : offsets) {
        if (graphs.count(shard)) continue;
        // A legacy unused base OBN is not a backend identity. Do not
        // adopt a populated or orphaned shard as a new field.
        if (shard || !graphs.empty()) invalid("Orphan vector offsets");
        const auto path=name+IndexFileExtensions::offsets;
        if (!fs::is_regular_file(path) || fs::file_size(path)<16)
            invalid("Invalid unassociated vector offsets");
        OffsetFile probe(path,1,true);
        if (probe.has_entries()) invalid("Populated vector offsets lack backend identity");
    }
    if (graphs.empty()) return {VectorBackend::None,defaults,0};
    std::optional<UnifiedIndexMeta> first;
    size_t centroid_k=0,expected=0;
    for (const auto& [shard,path] : graphs) {
        if (shard!=expected++) invalid("Gapped HIX shard namespace");
        auto offset_path=path;
        offset_path.replace_extension(IndexFileExtensions::offsets);
        if (!offsets.count(shard) || !fs::is_regular_file(path) ||
            !fs::is_regular_file(offset_path))
            invalid("Incomplete HIX shard");
        std::ifstream in(path,std::ios::binary);
        UnifiedIndexMeta meta;
        if (!meta.load(in) || !meta.M_ || meta.identifier().empty())
            invalid("Invalid HIX metadata or missing model identity");
        if (meta.normalize_!=(meta.metric_==Metric::Cosine) ||
            static_cast<unsigned>(meta.quantization_)>static_cast<unsigned>(QuantMode::BF16) ||
            static_cast<unsigned>(meta.bin_mode_)>static_cast<unsigned>(OptBinMode::RABITQ_EXTENDED) ||
            static_cast<unsigned>(meta.storage_type_)>static_cast<unsigned>(StorageType::FLOAT64))
            invalid("Unsupported HIX metadata");
        size_t k=0;
        if (meta.bin_mode_==OptBinMode::RABITQ_CENTROID)
            k=SpaceCentroidRaBitQ::read_centroid_count(in,meta.dim_);
        if (!first) {
            first=meta;
            centroid_k=k;
        } else if (meta.identifier()!=first->identifier() || meta.dim_!=first->dim_ ||
                   meta.metric_!=first->metric_ || meta.normalize_!=first->normalize_ ||
                   meta.quantization_!=first->quantization_ || meta.bin_mode_!=first->bin_mode_ ||
                   meta.storage_type_!=first->storage_type_ ||
                   meta.matryoshka_dim_!=first->matryoshka_dim_ ||
                   meta.enable_rescoring_!=first->enable_rescoring_) {
            invalid("Incompatible HIX shard identities");
        }
    }
    auto config=config_for_index(defaults,first);
    // A HARE creation template's research settings are irrelevant to HIX.
    if (defaults.selects_hare()) config.hare=HareConfig{};
    if (!config.ef_search) config.ef_search=first->ef_ ? first->ef_ : 64;
    if (centroid_k) {
        config.rabitq_centroid_k=centroid_k;
        config.rabitq_training_sample=std::max(config.rabitq_training_sample,centroid_k);
    }
    if (!config.validate()) invalid("Invalid effective HIX configuration");
    return {VectorBackend::HNSW,config,first->dim_};
}

bool ShardedIndex::Exists(const string &name)
{
  const auto root=std::filesystem::path(name+".hare");
  return std::filesystem::exists(root) || std::filesystem::is_symlink(root) ||
         file_exists(name+IndexFileExtensions::hnsw);
}


#include <future>
#include <thread>

// Rebuild from source *files*, not from a source model instance. This is the
// intended path when a checkpoint is being retired: we only require old
// standalone HIX headers, offset files and the original source text.
// No old HNSW graph or old embedding weights are opened or executed.
size_t ShardedIndex::rebuild_stored(
    const std::string& source_shard_basename,
    const std::string& output_directory,
    SBertGGML& target_embedder, HnswConfig target_config) {
    namespace fs = std::filesystem;
    if (source_shard_basename.empty() || output_directory.empty())
        throw std::invalid_argument("Source shard name and new output directory required");
    if (!target_config.validate())
        throw std::invalid_argument("Invalid target model/index configuration");

    fs::path finished = fs::absolute(fs::path(output_directory)).lexically_normal();
    // Normalize "output/" and "output" to the same sibling staging target.
    if (finished.filename().empty()) finished = finished.parent_path();
    fs::path staging = finished;
    staging += ".merge-staging";
    if (fs::exists(finished) || fs::exists(staging))
        throw std::runtime_error("Rebuild output or staging directory already exists");
    if (!fs::is_directory(finished.parent_path()))
        throw std::runtime_error("Model rebuild output parent directory does not exist");

    struct SourceFiles {
        std::string prefix;
        size_t dimension = 0;
    };
    std::vector<SourceFiles> sources;
    std::string source_model_identity;
    size_t live_entries = 0;
    // The usual root shard is source_base, then source_base_s1, _s2, ...
    // Validate *all* source filenames/metadata before creating any output.
    for (size_t shard = 0;; ++shard) {
        const std::string prefix =
            source_shard_basename + (shard ? "_s" + std::to_string(shard) : "");
        const std::string hix = prefix + IndexFileExtensions::hnsw;
        const std::string offsets_path = prefix + IndexFileExtensions::offsets;
        const std::string sentences_path = prefix + IndexFileExtensions::sentences;
        if (!fs::is_regular_file(hix)) {
            if (shard == 0)
                throw std::runtime_error("No saved source HIX at given base path");
            break;
        }
        if (!fs::is_regular_file(offsets_path) ||
            !fs::is_regular_file(sentences_path))
            throw std::runtime_error("Source shard lacks persisted text or offsets");

        std::ifstream input(hix, std::ios::binary);
        UnifiedIndexMeta meta;
        if (!meta.load(input))
            throw std::runtime_error("Cannot read source HIX metadata");
        const auto model_id = meta.identifier();
        if (shard == 0) source_model_identity = model_id;
        else if (model_id != source_model_identity)
            throw std::runtime_error("Source shard collection mixes model identities");

        OffsetFile offset_file(offsets_path, 1, true); // read-only, real size in header
        offset_file.for_each([&](size_t, const OffsetEntry& e) {
            if (e.is_valid() && e.file_end > e.file_start) ++live_entries;
        });
        sources.push_back({prefix, meta.dim_});
        if (shard == std::numeric_limits<size_t>::max())
            throw std::length_error("Source shard count overflow");
    }
    if (!live_entries) throw std::runtime_error("No live source documents to rebuild");

    target_config.insertion_policy = InsertionPolicy::Deferred;
    target_config.model_name = std::string(target_embedder.model_name());
    if (!fs::create_directory(staging))
        throw std::runtime_error("Cannot claim unique shard merge staging directory");
    const std::string staged_name = (staging / "index").string();
    size_t written = 0;
    try {
        {
            ShardedIndex result(target_embedder, target_config, staged_name,
                                false, nullptr, InsertionPolicy::Deferred);
            for (const auto& source : sources) {
                FileSentenceStore store(source.prefix + IndexFileExtensions::sentences,
                                        StoreOpenMode::ReadOnly);
                OffsetFile offset_file(source.prefix + IndexFileExtensions::offsets,
                                       1, true);

                // Re-chunk logical source documents for the TARGET model:
                // each SID in this standalone source shard corresponds to one
                // source document with potentially several old vector chunks.
                struct Document {
                    int64_t sid = 0;
                    uint32_t span = 0;
                    std::vector<OffsetEntry> chunks;
                };
                std::vector<Document> docs;
                std::unordered_map<int64_t, size_t> by_sid;
                offset_file.for_each([&](size_t, const OffsetEntry& e) {
                    if (!e.is_valid() || e.file_end <= e.file_start) return;
                    auto [it, created] = by_sid.emplace(e.sid, docs.size());
                    if (created) docs.push_back({e.sid, e.span, {}});
                    docs[it->second].chunks.push_back(e);
                });

                for (auto& doc : docs) {
                    // A SID should describe one logical source. Multiple
                    // independent fields can also share an SID in some
                    // backends, but this standalone reconstruction cannot
                    // infer those boundaries. Reject ambiguous spans/token
                    // starts instead of concatenating unrelated fields.
                    std::unordered_set<uint32_t> seen_token_starts;
                    for (const auto& part : doc.chunks) {
                        if (part.span != doc.span ||
                            !seen_token_starts.insert(part.start_tok).second)
                            throw std::runtime_error(
                                "Ambiguous multiple source fields share a SID; "
                                "cannot safely re-embed as one document");
                    }
                    auto text = store.get_source(doc.sid, doc.chunks);
                    if (text.empty())
                        throw std::runtime_error(
                            "Cannot reconstruct text for model-change rebuild");
                    // The generic append() recognizes and passes through
                    // serialized FP32 vectors; those are not original text.
                    if (schmate_util::isEncodedFloat32Vector(text, source.dimension) ||
                        schmate_util::isBase64Float32Vector(text, source.dimension) ||
                        schmate_util::isFloatArrayVector(text, source.dimension))
                        throw std::runtime_error(
                            "Cannot migrate vector-only source without natural-language text");
                    result.append(text, doc.sid, doc.span);
                }
            }
            result.flush();
            if (!target_config.save_to_file((staging / "index.hyp").string()))
                throw std::runtime_error("Cannot save target model configuration");
            for (size_t i = 0; i < result.shard_count(); ++i)
                written += result.get_shard(i).size();
            if (!written)
                throw std::runtime_error("Model rebuild emitted no indexed vectors");
        }
        {
            ShardedIndex verification(target_embedder, target_config,
                                      staged_name, true, nullptr,
                                      InsertionPolicy::Immediate);
            size_t reopened_count = 0;
            for (size_t i = 0; i < verification.shard_count(); ++i)
                reopened_count += verification.get_shard(i).size();
            if (reopened_count != written)
                throw std::runtime_error(
                    "Model rebuild failed full HIX/text/offset reopen");
        }
        // Prevent deliberately overwriting a directory created meanwhile.
        // A cross-process no-replace publication primitive remains future work.
        if (fs::exists(finished))
            throw std::runtime_error("Merge destination appeared during staging");
        fs::rename(staging, finished);
        return written;
    } catch (...) {
        std::error_code cleanup_error;
        fs::remove_all(staging, cleanup_error);
        throw;
    }
}

// An explicit two-path export is separate from the legacy destructive
// merge_last_two() implementation. It writes one new index namespace inside
// a sibling staging directory, validates the HIX reopening there, then
// publishes the entire directory in a single rename. Live sources stay in
// place, even if training, inference, or graph construction fails.
//
// FastReuseFp32 is "fast" in the sense of NO MODEL INFERENCE. It still
// constructs a new HNSW graph and (for RaBitQCentroid) retrains one codebook
// on the merged corpus. Raw code-copy across independently fitted centroids
// would be incorrect. No FP32 original corpus? Explicitly refuse this path.
size_t ShardedIndex::export_merged(
    const std::string& output_directory, ShardMergePath path,
    SBertGGML& target_embedder, HnswConfig target_config) {
    require_graph_shards();
    namespace fs = std::filesystem;
    if (path != ShardMergePath::FastReuseFp32 &&
        path != ShardMergePath::FastReusePacked &&
        path != ShardMergePath::RebuildWithModel)
        throw std::invalid_argument("Unknown shard merge path");
    if (output_directory.empty() || shards.empty())
        throw std::invalid_argument("Shard merge requires an output directory and source");
    if (path == ShardMergePath::RebuildWithModel) {
        for (const auto& source : shards)
            if (source->pending_vectors() || source->dirty_count)
                throw std::runtime_error(
                    "Flush and checkpoint source shards before model rebuild");
        const std::string hix_path = shards.front()->index_path;
        const std::string extension = IndexFileExtensions::hnsw;
        if (hix_path.size() < extension.size() ||
            hix_path.compare(hix_path.size() - extension.size(),
                             extension.size(), extension) != 0)
            throw std::runtime_error("Cannot determine old source shard base path");
        return rebuild_stored(hix_path.substr(0, hix_path.size() - extension.size()),
                              output_directory, target_embedder, target_config);
    }
    if (!target_config.validate())
        throw std::invalid_argument("Invalid target shard merge configuration");
    if (&target_embedder != &embedder ||
        target_embedder.embedding_dim() != embedder.embedding_dim() ||
        target_config.metric() != cfg.metric())
        throw std::invalid_argument(
            "Fast shard merge must reuse the same embedding model and metric");

    fs::path finished = fs::absolute(fs::path(output_directory)).lexically_normal();
    // Normalize "output/" and "output" to the same sibling staging target.
    if (finished.filename().empty()) finished = finished.parent_path();
    fs::path staging = finished;
    staging += ".merge-staging";
    if (fs::exists(finished) || fs::exists(staging))
        throw std::runtime_error(
            "Merge output or staging directory exists; refusing to overwrite");
    const auto parent = finished.parent_path();
    if (!fs::is_directory(parent))
        throw std::runtime_error("Merge output parent directory does not exist");

    const bool packed_merge = path == ShardMergePath::FastReusePacked;
    if (packed_merge && target_config.mode() != OptBinMode::PASS)
        throw std::invalid_argument("Packed export requires deterministic PASS codec");
    if (packed_merge && target_config.enable_rescoring())
        throw std::invalid_argument("Packed export cannot populate FP32 rescoring storage");
    HnswConfig target_signature_config = target_config;
    target_signature_config.model_name = std::string(target_embedder.model_name());
    UnifiedIndexMeta target_meta(target_embedder.embedding_dim(), target_signature_config);
    target_meta.normalize_ = target_config.metric() == Metric::Cosine;

    // Preflight EVERYTHING before touching the destination. The source must
    // have a saved graph and a local byte-addressable sentence store. A
    // backend-specific external store needs its own snapshot/rebuild protocol.
    // The calling owner must quiesce writes while this export runs.
    size_t active = 0;
    for (auto& holder : shards) {
        BertIndex& source = *holder;
        if (source.pending_vectors() || source.dirty_count)
            throw std::runtime_error(
                "Flush and checkpoint every source shard before merge export");
        if (!source.sentences || source.sentences->backend_id() != "file")
            throw std::runtime_error(
                "Shard merge export requires a standalone file sentence store");
        source.ensure_graph(false);
        if (!source.graph_resident() || !source.index)
            throw std::runtime_error("Source shard graph cannot be read");
        if (packed_merge) {
            if (!(source.index->get_meta() == target_meta) ||
                !source.index->is_quantized() ||
                source.index->get_meta().bin_mode_ != OptBinMode::PASS ||
                source.index->is_rescoring_enabled())
                throw std::runtime_error(
                    "Packed merge requires matching PASS codec metadata without FP32 rescoring");
        } else if (!source.index->is_rescoring_enabled()) {
            throw std::runtime_error(
                "Fast shard merge requires retained original FP32 vectors; "
                "use RebuildWithModel otherwise");
        }
        source.offsets->for_each([&](size_t label, const OffsetEntry& e) {
            if (!e.is_valid() || e.file_end <= e.file_start) return;
            // The OffsetFile scan already holds its read lock. Use the
            // captured entry rather than re-entering through get_text_by_label.
            if (source.sentences->get(e).empty())
                throw std::runtime_error("Shard merge source text is unreadable");
            if (packed_merge) {
                if (source.index->copy_packed_record(label).empty())
                    throw std::runtime_error("Missing packed source vector");
            } else {
                const float* original = source.index->getOriginalVector(label);
                if (!original)
                    throw std::runtime_error("Missing FP32 original for fast shard merge");
                for (size_t d = 0; d < embedder.embedding_dim(); ++d)
                    if (!std::isfinite(original[d]))
                        throw std::runtime_error("Nonfinite original in fast shard merge");
            }
            if (active == std::numeric_limits<size_t>::max())
                throw std::length_error("Shard merge population overflow");
            ++active;
        });
    }
    if (active == 0)
        throw std::runtime_error("No live source vectors to merge");

    // Fast reuse preserves every chunk and produces one destination shard.
    if (active > std::numeric_limits<size_t>::max() - 16)
        throw std::length_error("Merged index capacity overflow");
    target_config.max_elements =
        std::max(target_config.max_elements, active + 16);
    target_config.insertion_policy = packed_merge ? InsertionPolicy::Immediate
                                                   : InsertionPolicy::Deferred;
    target_config.model_name = std::string(target_embedder.model_name());

    if (!fs::create_directory(staging))
        throw std::runtime_error("Cannot claim unique shard merge staging directory");
    const std::string staged_name = (staging / "index").string();
    size_t written = 0;
    try {
        {
            ShardedIndex result(target_embedder, target_config, staged_name,
                                false, nullptr, packed_merge ? InsertionPolicy::Immediate
                                                             : InsertionPolicy::Deferred);
            for (auto& holder : shards) {
                BertIndex& source = *holder;
                source.offsets->for_each([&](size_t label, const OffsetEntry& e) {
                    if (!e.is_valid() || e.file_end <= e.file_start) return;
                    auto text = source.sentences->get(e);
                    if (packed_merge) {
                        result.current_shard().append_packed(
                            text, *source.index, static_cast<hnswlib::labeltype>(label), e);
                    } else {
                        const float* vector = source.index->getOriginalVector(label);
                        result.current_shard().append_preembedded(text, vector, e);
                    }
                });
            }
            result.flush();
            if (!target_config.save_to_file((staging / "index.hyp").string()))
                throw std::runtime_error("Cannot save rebuilt index configuration");
            for (size_t i = 0; i < result.shard_count(); ++i)
                written += result.get_shard(i).size();
            if (!written || written != active)
                throw std::runtime_error(
                    "Staged merge lost vectors while rebuilding the graph");
        }  // Close the text store, mmapped offsets, HIX and tuner state.
        {
            ShardedIndex verification(target_embedder, target_config,
                                      staged_name, true, nullptr,
                                      InsertionPolicy::Immediate);
            size_t reopened_count = 0;
            for (size_t i = 0; i < verification.shard_count(); ++i)
                reopened_count += verification.get_shard(i).size();
            if (reopened_count != written)
                throw std::runtime_error(
                    "Staged merged index did not survive full reopen");
            if (packed_merge) {
                if (verification.shard_count() != 1)
                    throw std::runtime_error("Packed merge published more than one graph");
                BertIndex& merged_shard = verification.get_shard(0);
                size_t destination_label = 0;
                for (auto& holder : shards) {
                    BertIndex& source = *holder;
                    source.offsets->for_each([&](size_t source_label, const OffsetEntry& e) {
                        if (!e.is_valid() || e.file_end <= e.file_start) return;
                        const auto stored = merged_shard.offsets->get(destination_label);
                        if (stored.sid != e.sid || stored.span != e.span ||
                            stored.start_tok != e.start_tok ||
                            stored.end_tok != e.end_tok ||
                            merged_shard.index->copy_packed_record(destination_label) !=
                                source.index->copy_packed_record(source_label))
                            throw std::runtime_error(
                                "Packed merged record or source identity changed after reopen");
                        ++destination_label;
                    });
                }
                if (destination_label != written)
                    throw std::runtime_error("Packed merge verification skipped records");
            }
        }
        // Atomic directory publication (same-parent rename). No original
        // source HIX/.obn/.txt is moved or removed by either strategy.
        // Prevent deliberately overwriting a directory created meanwhile.
        // A cross-process no-replace publication primitive remains future work.
        if (fs::exists(finished))
            throw std::runtime_error("Merge destination appeared during staging");
        fs::rename(staging, finished);
        return written;
    } catch (...) {
        // Only the newly allocated staging namespace is disposable.
        std::error_code cleanup_error;
        fs::remove_all(staging, cleanup_error);
        throw;
    }
}

bool ShardedIndex::merge()
{
    require_graph_shards();
    // Do not report a successful merge or enter the old file-swapping path
    // before codebook-aware atomic rebuilding is implemented for CRP2.
    if (cfg.mode() == OptBinMode::RABITQ_CENTROID && shards.size() >= 2)
        throw std::logic_error(
            "RaBitQCentroid shard merge requires a separately validated atomic rebuild");
   if (shards.size() < 2) return false;
    while (shards.size() > 2) {
      if (merge_last_two()) return false;
    }
   return true;
}

bool ShardedIndex::merge_last_two()
{
    require_graph_shards();
    const size_t n = shards.size();
    if (n < 2) {
        LOG_WARN_S() << "merge_last_two(): need at least 2 shards to merge.";
        return false;
    }
    // Merging changes the corpus distribution and must retrain/freeze a new
    // CRP2 codebook in one atomic checkpoint alongside rebuilt offsets and
    // graph. The existing shard merge file-swapping path is not yet validated
    // for this representation. Fail before mutating any source shard.
    if (cfg.mode() == OptBinMode::RABITQ_CENTROID)
        throw std::logic_error(
            "RaBitQCentroid shard merge requires a separately validated atomic rebuild");
    size_t available_shards = discover_shards(base_name);
    if (n < available_shards) {
      LOG_ERROR_S() << "Another process already merged (" 
	<< available_shards << "<" << n << ") \"" << base_name << "\"";
      return false;
    } else if (n != available_shards) {
      LOG_ERROR_S() << "Another process is appending to new shards on \""
	<< base_name << "\". Merge not available now.";
      return false;
    }

    if (cfg.parallel_merge) return merge_two_parallel(n);
    return merge_two_serial(n);
}

bool  ShardedIndex::merge_two_parallel(size_t n) {
    if (n < 2) return false;

    // O(NlogN) because we are re-inserting into a new HNSW. 

    size_t first = n - 2;
    size_t second = n - 1;
    auto &A = *shards[first];
    auto &B = *shards[second];

#if 0 /* Don't probably need this check. We are now re-generating the embedding */
    if (A.get_data_size() != B.get_data_size()) {
      LOG_WARN_S() << "[merge] Can't merge " << first << " and " << second << " shards as they have different sizes ("
	<< A.get_data_size() << "!=" << B.get_data_size() << "!";
      return false;
    }

    if (A.metric != B.metric) {
      LOG_WARN_S() << "[merge] Can't merge shards made with different metrics ("
	<< metric_to_string(A.metric)
	<< "!="
	<< metric_to_string(B.metric) << ")";
      return false;
    }
#endif

    if (cfg.debug) LOG_INFO_S()  << "Parallel merging shards " << first << " + " << second << "...";

    size_t sizeA = A.size();
    size_t sizeB = B.size();

    HnswConfig merged_cfg = cfg;
    merged_cfg.max_elements = sizeA + sizeB + 1024; // safety margin

    std::string merged_name = base_name + IndexFileExtensions::merge;
    if (file_exists(merged_name)) {
      LOG_ERROR_S() << "Another process is already doing a merge: " << base_name;
      return false;
    }
    auto merged = std::make_unique<BertIndex>(embedder, merged_cfg, merged_name, false, opaque_ptr);

    // Collect entries first to avoid holding locks
    std::vector<std::pair<std::string, int64_t>> items;
    items.reserve(sizeA + sizeB);

    auto collect = [&](BertIndex &idx) {
        idx.offsets->for_each([&](size_t, const OffsetEntry &e) {
            if (e.file_end <= e.file_start) return;
            std::string text = idx.sentences ? idx.sentences->get(e) : std::string{};
            items.emplace_back(std::move(text), e.sid);
        });
    };

    // Collect from both shards in parallel
    auto futA = std::async(std::launch::async, [&]() { collect(A); });
    auto futB = std::async(std::launch::async, [&]() { collect(B); });
    futA.get();
    futB.get();

    if (cfg.debug) LOG_INFO_S() << "Collected " << items.size() << " entries. Building merged shard...";

    // Determine how many threads we can use for appending
    unsigned nthreads = cfg.merge_threads ? cfg.merge_threads
                                      : std::max(2u, std::thread::hardware_concurrency());

    std::atomic<size_t> idx_next{0};

    auto worker = [&]() {
        while (true) {
            size_t i = idx_next.fetch_add(1);
            if (i >= items.size()) break;
            auto &[text, sid] = items[i];
            merged->append(text, sid);
        }
    };

    std::vector<std::thread> threads;
    for (unsigned t = 0; t < nthreads; ++t)
        threads.emplace_back(worker);
    for (auto &t : threads)
        t.join();

    merged->flush();

    if (cfg.debug) LOG_INFO_S()<< "Parallel merge complete. Wrote " << items.size()
              << " items into merged shard.";

    // Replace old shard files
    std::string merged_final_name = shard_basename (first);
    merged->index->saveIndex(merged_final_name);

    shards[first] = std::move(merged);

    // Remove old files
    remove_safe_indexes ( shard_basename(second) );

    shards.pop_back();
    shard_tuners.pop_back();

    if (cfg.debug) LOG_INFO_S() << "Merge done. Total shards now: " << shards.size();
    return true;
}


bool ShardedIndex::merge_two_serial(size_t n) {
    if (n < 2) return false;

    // Identify the shards
    size_t first = n - 2;
    size_t second = n - 1;
    auto &A = *shards[first];
    auto &B = *shards[second];

    if (cfg.debug) LOG_INFO_S() << "Merging shards " << first << " + " << second << "...";

    // Get current sizes
    size_t sizeA = A.size();
    size_t sizeB = B.size();

    // Create a new merged index
    HnswConfig merged_cfg = cfg;
    merged_cfg.max_elements = sizeA + sizeB + 1024; // some headroom

    std::string merged_name = base_name + IndexFileExtensions::merge;
    if (file_exists(merged_name)) {
      LOG_ERROR_S() << "Another process is already doing a merge: " << base_name;
      return false;
    }

    auto merged = std::make_unique<BertIndex>(embedder, merged_cfg, merged_name, false, opaque_ptr);

    // Merge all sentences and offsets from both
    size_t label = 0;
    A.offsets->for_each([&](size_t, const OffsetEntry &e) {
        if (e.file_end <= e.file_start) return; // skip deleted
        std::string text = A.sentences ? A.sentences->get(e) : std::string{};
        merged->append(text, e.sid); // If we had a race the append has it's own lock 
    });
    B.offsets->for_each([&](size_t, const OffsetEntry &e) {
        if (e.file_end <= e.file_start) return; // skip deleted
        std::string text = B.sentences ? B.sentences->get(e) : std::string{};
        merged->append(text, e.sid);
    });

    merged->flush();

    if (cfg.debug) LOG_INFO_S() << "Merged " << sizeA + sizeB << " items into new shard.";

    // Persist the merged shard to its permanent location
    std::string merged_final_name = shard_basename (first);
    merged->index->saveIndex(merged_final_name);

    // Replace the old first shard with the merged one
    shards[first] = std::move(merged);

    // Delete old second shard files

    remove_safe_indexes ( shard_basename(second) );

    // Drop the pointer from the vector
    shards.pop_back();
    shard_tuners.pop_back();

    // Recompute shard count
    if (cfg.debug) LOG_INFO_S() << "Shard merge complete. Now have " << shards.size() << " shards.";
    return true;
}


/*

bool ShardedIndex::merge_last_two() {
    if (shards.size() < 2) {
        LOG_WARN_S() << "Not enough shards to merge";
        return false;
    }

    size_t a_idx = shards.size() - 2;
    size_t b_idx = shards.size() - 1;
    auto &A = *shards[a_idx];
    auto &B = *shards[b_idx];

    size_t total_labels = A.label_count() + B.label_count();
    string merged_name = shard_basename (a_idx) + "_merged";

    HnswConfig newcfg = cfg;
    newcfg.max_elements = max(newcfg.max_elements, total_labels + 100);
    auto merged = std::make_unique<BertIndex>(embedder, newcfg, merged_name);

    // Copy A
    for (size_t label = 0; label < A.label_count(); ++label) {
        string text = A.get_text_by_label(label);
        int64_t sid = A.get_sentence_id(label);

        if (text.empty()) {
            // preserve sentence_id but mark deleted
            size_t newlabel = merged->append("", sid);
            merged->remove(newlabel);
        } else {
            merged->append(text, sid);
        }
    }

    // Copy B
    for (size_t label = 0; label < B.label_count(); ++label) {
        string text = B.get_text_by_label(label);
        int64_t sid = B.get_sentence_id(label);

        if (text.empty()) {
            size_t newlabel = merged->append("", sid);
            merged->remove(newlabel);
        } else {
            merged->append(text, sid);
        }
    }

    merged->flush();

    // Replace A with merged, drop B
    shards[a_idx] = std::move(merged);
    shards.pop_back();
    shard_tuners.pop_back();

    if (cfg.debug)  LOG_INFO_S() << "Merged shards " << a_idx << " + " << b_idx << " -> " << merged_name
         << " (labels ~ " << total_labels << ")";
    return true;
}

*/

#else

void ShardedIndex::merge_last_two() {
    if (shards.size() < 2) {
        cerr << "Not enough shards to merge\n";
        return;
    }

    size_t a_idx = shards.size() - 2;
    size_t b_idx = shards.size() - 1;
    auto &A = *shards[a_idx];
    auto &B = *shards[b_idx];

    size_t total = A.size() + B.size();
    string merged_name = base_name + "_merged" + to_string(a_idx);

    HnswConfig newcfg = cfg;
    newcfg.max_elements = total + 100; // buffer
    auto merged = std::make_unique<BertIndex>(embedder, newcfg, merged_name);

    // --- Step 1: copy from A ---
    for (size_t label = 0; label < A.size(); ++label) {
        string text = A.get_text_by_label(label);
        int64_t sid = A.get_sentence_id(label);

        if (text.empty()) {
            // placeholder for deleted chunk
            size_t new_label = merged->size();
            merged->append("", sid);  // keep same sentence_id
            merged->remove(new_label);
        } else {
            merged->append(text, sid);
        }
    }

    // --- Step 2: copy from B ---
    for (size_t label = 0; label < B.size(); ++label) {
        string text = B.get_text_by_label(label);
        int64_t sid = B.get_sentence_id(label);

        if (text.empty()) {
            size_t new_label = merged->size();
            merged->append("", sid);
            merged->remove(new_label);
        } else {
            merged->append(text, sid);
        }
    }

    merged->flush();

    // Replace shards
    shards[a_idx] = std::move(merged);
    shards.pop_back();
    shard_tuners.pop_back();

    if (cfg.debug)  LOG_INFO_S() << "Compacted shards " << a_idx << " and " << b_idx
         << " into " << merged_name << " (" << total << " items)";
}
#endif

std::string ShardedIndex::get_text(const SearchResult &r, bool full_sentence) const {
    std::unique_lock<std::mutex> guard(mtx,std::defer_lock);
    if (is_hare()) guard.lock();
    // naive: just try each shard until we find a matching label/sentence
    for (auto &sh : shards) {
        std::string txt = sh->get_text(r, full_sentence);
        if (!txt.empty()) return txt;
    }
    return "";
}


OffsetEntry ShardedIndex::get_offset_entry(size_t shard, size_t label) {
#if defined(SCHMATE_ENABLE_HARE_READER)
    if (hare_writer_) {
        std::lock_guard<std::mutex> guard(mtx);
        if (shard!=0) throw std::out_of_range("Invalid HARE shard");
        return shards.front()->offsets->get(label);
    }
    if (hare_reader_) {
        std::lock_guard<std::mutex> guard(mtx);
        if (shard!=0) throw std::out_of_range("Invalid HARE shard");
        const auto entry=shards.front()->hare_view_->find_offset(label);
        if (!entry) throw std::out_of_range("HARE label is not visible");
        return *entry;
    }
#endif
    return shards[shard]->offsets->get(label);
}


void ShardedIndex::delete_byAddress(int64_t address, size_t shard) {
    require_graph_shards();
    if (shard >= shards.size()) {
        throw std::runtime_error("delete_byAddress: invalid shard index");
    }

    auto &index = *shards[shard];
    std::vector<size_t> matches;
    index.offsets->for_each([&](size_t label, const OffsetEntry &e) {
        if (address >= e.file_start && address < e.file_end)
            matches.push_back(label);
    });
    // Do not try to upgrade the scan's shared lock by calling remove
    // inside its callback. Graph mutations must be externally serialized.
    for (size_t label : matches) index.remove(label);
}

void ShardedIndex::undelete_byAddress(int64_t address, size_t shard) {
    require_graph_shards();
    if (shard >= shards.size()) {
        throw std::runtime_error("undelete_byAddress: invalid shard index");
    }

    auto &index = *shards[shard];
    std::vector<std::pair<size_t, OffsetEntry>> matches;
    index.offsets->for_each([&](size_t label, const OffsetEntry &e) {
        if (address >= e.file_start && address < e.file_end)
            matches.emplace_back(label, e);
    });
    // Entries are owned copies; the scan lock has been released.
    for (const auto& [label, entry] : matches) index.undelete(label, entry);
}

void ShardedIndex::flush() {
    if (hare_reader_) return; // clean read-only cache eviction
    if (hare_writer_) {
        std::lock_guard<std::mutex> guard(mtx);
        shards.front()->flush();
        return;
    }
//     std::lock_guard<std::mutex> lock(mu);
    for (auto &sh : shards) sh->flush();
    if (cfg.debug)
        LOG_DEBUG_S() << "Flushed all shards for index '" << base_name << "'";
}


int64_t ShardedIndex::get_sentence_id(size_t label, size_t shard) {
    std::unique_lock<std::mutex> guard(mtx,std::defer_lock);
    if (is_hare()) guard.lock();
   if (shard >= shards.size()) {
        throw std::runtime_error("get_sentence_id: invalid shard index");
    }
   return shards[shard]->get_sentence_id(label);
}


// Brute-force remove garbage
bool ShardedIndex::unlink(const std::string &path) {
  int  result = BertIndex::unlink(path);
  for (size_t i = 0; i < 50; i++) {
     std::string s = path + SHARD(i);
     // -1 means did not see anything
     if (BertIndex::unlink(s) == -1 && i > 3) break;
   }
  return result == 0;
}

// A pin can outlive flock: this is an OFFLINE rebuild, not online GC.
// The caller must quiesce readers, writers and new opens.
bool ShardedIndex::retire(const std::string& path) {
    namespace fs=std::filesystem;
    if (path.empty()) throw std::invalid_argument("Empty vector retirement stem");
    const auto root=fs::path(path+".hare");
    const auto status=fs::symlink_status(root);
    if (status.type()!=fs::file_type::not_found) {
#if defined(SCHMATE_ENABLE_HARE_READER)
        if (!fs::is_directory(status) || conflicting_hare_files(path,false))
            throw std::invalid_argument("Cannot retire invalid or mixed HARE namespace: "+path);
        // Keep the permanent lock inodes until retirement. Fail promptly
        // if a managed owner, source capture or manifest writer is busy.
        const char* names[]={hare::detail::queue_lock_name,
                             hare::detail::source_lock_name,
                             ".hare-writer.lock"};
        struct Locks {
            int fd[3]={-1,-1,-1};
            ~Locks() { for (int f : fd) if (f>=0) ::close(f); }
        } locks;
        (void)hare::ManifestStore(root).read();
        for (size_t i=0;i<3;++i) {
            const auto file=root/names[i];
            auto& fd=locks.fd[i];
            fd=::open(file.c_str(),O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600);
            if (fd<0) throw std::system_error(errno,std::generic_category(),"HARE retirement lock open");
            struct stat st{};
            if (::fstat(fd,&st)!=0)
                throw std::system_error(errno,std::generic_category(),"HARE retirement lock stat");
            if (!S_ISREG(st.st_mode)) throw std::invalid_argument("Invalid HARE retirement lock");
            int rc;
            do { rc=::flock(fd,LOCK_EX|LOCK_NB); } while (rc!=0 && errno==EINTR);
            if (rc!=0)
                throw std::system_error(errno,std::generic_category(),"HARE retirement busy");
        }
        (void)hare::ManifestStore(root).read();
        // These exact sidecars belong to this field, not the original
        // documents. unlink never follows symlinks or removes directories.
        for (const auto& ext : {IndexFileExtensions::offsets,IndexFileExtensions::sentences}) {
            const auto file=path+ext;
            if (::unlink(file.c_str())!=0 && errno!=ENOENT)
                throw std::system_error(errno,std::generic_category(),"HARE retirement: "+file);
        }
        fs::remove_all(root); // includes obsolete segments and pending batches
        return true;
#else
        throw std::logic_error("Cannot retire HARE: backend disabled");
#endif
    }

    // Existing HIX removal behavior, but missing files are success
    // during a rebuild and shard failures must not be hidden.
    if (BertIndex::unlink(path)>0) return false;
    for (size_t i=0;i<50;++i) {
        const int result=BertIndex::unlink(path+SHARD(i));
        if (result>0) return false;
        if (result==-1 && i>3) break;
    }
    return true;
}




#if 0

bool ShardedIndex::merge_two_parallel_fast(size_t src_idx, size_t dst_idx) {
    auto& source = shards[src_idx];
    auto& dest = shards[dst_idx];

    // Lock both
    std::scoped_lock lock(source.rwmutex, dest.rwmutex);

    // DNA Check
    if (!(source.get_meta() == dest.get_meta())) return false;

    // Execute the unified merge
    return dest.append_from(source) >= 0;
}

#endif
