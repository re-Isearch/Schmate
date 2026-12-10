#pragma once

// Standalone sbert_search only. The IB EmbeddingIndexer and BertIndexManager
// still use their existing single-embedder contract; no automatic reindexing.
#include "BertIndexManager.hpp"
#include "unified_hnsw.hpp"
#include "Util.hpp"

#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace schmate_cli {

inline std::optional<hnswlib::UnifiedIndexMeta>
read_index_metadata(const std::string& index_name) {
    namespace fs = std::filesystem;
    const auto path = index_name + hnswlib::IndexFileExtensions::hnsw;
    if (!fs::exists(path) && !fs::is_symlink(path)) return std::nullopt;

    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read existing HIX: " + path);
    hnswlib::UnifiedIndexMeta meta;
    if (!meta.load(input))
        throw std::runtime_error("Incomplete HIX metadata: " + path);
    return meta;
}

// The index's metric and vector encoding are NOT determined by how its GGUF
// *weights* were quantized. The saved HIX is authoritative for these settings.
inline hnswlib::HnswConfig config_for_index(
    hnswlib::HnswConfig defaults,
    const std::optional<hnswlib::UnifiedIndexMeta>& saved) {
    if (!saved) return defaults;
    defaults.model_name = saved->identifier();
    defaults.specification.metric_ = saved->metric_;
    defaults.specification.quantization_ = saved->quantization_;
    defaults.specification.mode_ = saved->bin_mode_;
    defaults.specification.storage_type_ = saved->storage_type_;
    defaults.specification.rescore_ = saved->enable_rescoring_;
    defaults.specification.use_storage_ =
        saved->bin_mode_ == hnswlib::OptBinMode::PASS &&
        saved->storage_type_ != hnswlib::StorageType::FLOAT32;
    defaults.matryoshka_dim = saved->matryoshka_dim_;
    defaults.max_elements = saved->max_elements_;
    defaults.M = saved->M_;
    defaults.ef_construction = saved->ef_construction_;
    // Search parameters are runtime preferences, not an identity check.
    return defaults;
}

// A HIX stores a model ID, which is not necessarily the GGUF filename.
// Prefer the explicit HF mapping or exact file; then common extensions.
// A loose filename-prefix fallback is safe only when it has one unique match.
// Ambiguous quantized GGUF variants require an explicit mapping.
inline std::pair<std::string, GGML_TYPE>
locate_model(const std::string& id, const std::string& search_paths) {
    auto found = find_model(id, search_paths);
    if (found.second != GGML_TYPE::UNKNOWN) return found;

    for (const char* suffix : {".gguf", ".ggml"}) {
        found = find_ggml_model(id + suffix, search_paths);
        if (found.second != GGML_TYPE::UNKNOWN) return found;
    }

    namespace fs = std::filesystem;
    std::optional<std::pair<std::string, GGML_TYPE>> candidate;
    for (const auto& raw_dir : splitPath(search_paths)) {
        try {
            const auto directory = resolvePath(raw_dir);
            if (!fs::is_directory(directory)) continue;
            for (const auto& entry : fs::directory_iterator(directory)) {
                if (!entry.is_regular_file()) continue;
                const auto filename = entry.path().filename().string();
                if (!filename.starts_with(id)) continue;
                if (filename.size() > id.size() && filename[id.size()] != '.' &&
                    filename[id.size()] != '-') continue;
                const auto ext = entry.path().extension();
                if (ext != ".gguf" && ext != ".ggml") continue;
                auto match = find_ggml_model(entry.path().string(), search_paths);
                if (match.second == GGML_TYPE::UNKNOWN) continue;
                match.first = fs::weakly_canonical(match.first).string();
                if (candidate && candidate->first != match.first)
                    throw std::runtime_error(
                        "Ambiguous GGUF files for HIX model '" + id +
                        "'; define an explicit HF model mapping");
                candidate = std::move(match);
            }
        } catch (const fs::filesystem_error&) {
            // Search paths may be absent or inaccessible.
        }
    }
    return candidate.value_or(std::pair{id, GGML_TYPE::UNKNOWN});
}

// Session member order is important: the manager holds references to both
// config and embedder. Its destructor must run before either is released.
struct IndexSession {
    std::string index_name;
    std::shared_ptr<SBertGGML> embedder;
    hnswlib::HnswConfig config;
    std::unique_ptr<BertIndexManager> manager;

    IndexSession(std::string name, std::shared_ptr<SBertGGML> model,
                 hnswlib::HnswConfig cfg)
        : index_name(std::move(name)), embedder(std::move(model)),
          config(std::move(cfg)) {
        if (!embedder) throw std::invalid_argument("Null session model");
#if USE_LRUCACHE
        const size_t max_cached =
            determine_optimal_hnsw_cache_size(config, embedder->embedding_dim());
        manager = std::make_unique<BertIndexManager>(
            *embedder, config, max_cached);
#else
        manager = std::make_unique<BertIndexManager>(*embedder, config);
#endif
        // Validation and opening happen before the caller switches sessions.
        manager->getOrCreate(index_name);
    }
};

// Both caches retain shared_ptrs, so evicting an unused session cannot unload
// a model that is still in use by another cached or active session.
class IndexSessions {
    hnswlib::HnswConfig& defaults_;
    std::string default_model_;
    std::string model_search_paths_;
    LRUCache<std::string, SBertGGML> model_cache_;
    LRUCache<std::string, IndexSession> session_cache_;

public:
    IndexSessions(hnswlib::HnswConfig& defaults,
                  std::string default_model,
                  std::string search_paths,
                  size_t max_models = 3, size_t max_sessions = 3)
        : defaults_(defaults),
          default_model_(std::move(default_model)),
          model_search_paths_(std::move(search_paths)),
          model_cache_(max_models),
          session_cache_(max_sessions) {}

    std::shared_ptr<IndexSession> open(const std::string& name) {
        if (name.empty()) throw std::invalid_argument("Empty index name");
        if (auto cached = session_cache_.get(name)) return cached;

        const auto saved = read_index_metadata(name);
        const auto id = saved ? saved->identifier() : default_model_;
        if (id.empty())
            throw std::runtime_error(
                "HIX has no model identifier; text search cannot select an embedder: " + name);

        auto located = locate_model(id, model_search_paths_);
        if (located.second == GGML_TYPE::UNKNOWN)
            throw std::runtime_error(
                "Cannot resolve GGUF/GGML for model '" + id +
                "'; check model mapping and GGUF_PATH");

        const auto path = std::filesystem::weakly_canonical(located.first).string();
        auto model = model_cache_.get(path);
        if (!model) {
            model = std::make_shared<SBertGGML>(path);
            // Do not cache a different model merely because a mapping matched.
            if (saved && model->model_name() != saved->identifier())
                throw std::runtime_error(
                    "GGUF model identity differs from HIX identifier for " + name);
            model_cache_.put(path, model);
        }
        if (saved) {
            if (model->model_name() != saved->identifier())
                throw std::runtime_error("Cached model identity differs from HIX: " + name);
            if (model->embedding_dim() != saved->dim_)
                throw std::runtime_error(
                    "GGUF dimension differs from HIX for '" + name +
                    "': model " + std::to_string(model->embedding_dim()) +
                    ", index " + std::to_string(saved->dim_));
        }

        auto config = config_for_index(defaults_, saved);
        config.model_name = std::string(model->model_name());
        auto session = std::make_shared<IndexSession>(name, model, std::move(config));
        session_cache_.put(name, session);
        return session;
    }
};

// 'set' may tune runtime search controls. It must not silently mutate the
// representation of an already-open graph or change the embedding producer.
inline bool changes_index_identity(const hnswlib::HnswConfig& previous,
                                   const hnswlib::HnswConfig& next) {
    return !(previous.specification == next.specification) ||
           previous.specification.use_storage_ != next.specification.use_storage_ ||
           previous.model_name != next.model_name ||
           previous.matryoshka_dim != next.matryoshka_dim ||
           previous.normalize_embeddings != next.normalize_embeddings ||
           previous.max_elements != next.max_elements ||
           previous.M != next.M ||
           previous.ef_construction != next.ef_construction ||
           previous.insertion_policy != next.insertion_policy;
}

} // namespace schmate_cli
