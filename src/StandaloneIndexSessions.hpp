#pragma once

// Standalone sbert_search only. The IB EmbeddingIndexer and BertIndexManager
// still use their existing single-embedder contract; no automatic reindexing.
#include "BertIndexManager.hpp"
#include "unified_hnsw.hpp"
#include "Util.hpp"
#include "VectorDiscovery.hpp"

#include <filesystem>
#include <map>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace schmate_cli {

using schmate::read_index_metadata;
using schmate::read_hare_creation_config;
using schmate::config_for_index;
using schmate::locate_explicit_model;
using schmate::gguf_weight_storage;
using schmate::locate_model;

// Session member order is important: the manager holds references to both
// config and embedder. Its destructor must run before either is released.
struct IndexSession {
    std::string index_name;
    std::string model_file; // canonical GGUF path, distinguishes weight variants
    std::shared_ptr<SBertGGML> embedder;
    hnswlib::HnswConfig config;
    std::unique_ptr<BertIndexManager> manager;
    std::unique_ptr<BertIndexManager> hare_reader;

    // The standalone REPL can append and then search in one session.
    // Keep the existing writer/allocator alive; publish its current batch
    // and use a separate read-only manager with retained numerical pins.
    BertIndexManager* search_manager() {
        if (!config.selects_hare()) return manager.get();
        manager->flush(index_name);
        if (!hare_reader) {
#if USE_LRUCACHE
            hare_reader=std::make_unique<BertIndexManager>(*embedder,config,1,true);
#else
            hare_reader=std::make_unique<BertIndexManager>(*embedder,config,true);
#endif
        }
        return hare_reader.get();
    }

    IndexSession(std::string name, std::string path,
                 std::shared_ptr<SBertGGML> model, hnswlib::HnswConfig cfg)
        : index_name(std::move(name)), model_file(std::move(path)),
          embedder(std::move(model)), config(std::move(cfg)) {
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
    // The active session may outlive LRU residency; do not concurrently
    // reopen the same index through a different GGUF while it remains alive.
    std::unordered_map<std::string, std::weak_ptr<IndexSession>> live_sessions_;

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

    std::shared_ptr<IndexSession> open(
        const std::string& name,
        const std::optional<std::string>& explicit_model_file = std::nullopt) {
        if (name.empty()) throw std::invalid_argument("Empty index name");

        // Resolve an explicit path even on a cache hit: the cache key is the
        // index name, so silently ignoring the requested GGUF would mislead.
        std::optional<std::string> chosen_path;
        if (explicit_model_file) {
            const auto candidate =
                locate_explicit_model(*explicit_model_file, model_search_paths_);
            if (candidate.second == GGML_TYPE::UNKNOWN)
                throw std::runtime_error(
                    "Cannot read selected GGUF/GGML '" + *explicit_model_file + "'");
            chosen_path = std::filesystem::weakly_canonical(candidate.first).string();
        }

        const auto reuse = [&](const std::shared_ptr<IndexSession>& existing) {
            if (chosen_path && *chosen_path != existing->model_file)
                throw std::runtime_error(
                    "Index '" + name + "' is already open with GGUF '" +
                    existing->model_file +
                    "'; restart sbert_search to select a different GGUF for it");
            return existing;
        };
        if (auto cached = session_cache_.get(name)) return reuse(cached);
        if (const auto it = live_sessions_.find(name); it != live_sessions_.end()) {
            if (auto pinned = it->second.lock()) {
                auto selected = reuse(pinned);
                session_cache_.put(name, selected);
                return selected;
            }
            live_sessions_.erase(it);
        }

        const auto saved = read_index_metadata(name);
        const auto saved_hare=read_hare_creation_config(name);
        if (saved && saved_hare)
            throw std::invalid_argument("Mixed HIX/HARE namespace: "+name);
        const std::string id=saved_hare?saved_hare->model_name:
            saved?saved->identifier():default_model_;
        if (id.empty())
            throw std::runtime_error(
                "Index has no model identifier; text search cannot select an embedder: " + name);

        auto located = chosen_path
            ? std::pair{*chosen_path, GGML_TYPE::GGUF}
            : locate_model(id, model_search_paths_,
                           saved ? std::optional{saved->storage_type_} : std::nullopt,
                           default_model_);
        if (located.second == GGML_TYPE::UNKNOWN)
            throw std::runtime_error(
                "Cannot resolve GGUF/GGML for model '" + id +
                "'; check model mapping and GGUF_PATH");

        const auto path = std::filesystem::weakly_canonical(located.first).string();
        // An explicit choice is validated by actual model identity, embedding
        // dimension, and the HIX representation guards below; it does not have
        // to use the same encoding for weights as for stored index vectors.
        auto model = model_cache_.get(path);
        const auto check_identity=[&](const SBertGGML& candidate) {
            if ((saved || saved_hare) && candidate.model_name()!=id)
                throw std::runtime_error("GGUF model identity differs from persisted index: "+name);
        };
        if (!model) {
            model = std::make_shared<SBertGGML>(path);
            // Do not cache a different model merely because a mapping matched.
            check_identity(*model);
            model_cache_.put(path, model);
        }
        check_identity(*model);
        if (saved) {
            if (model->embedding_dim() != saved->dim_)
                throw std::runtime_error(
                    "GGUF dimension differs from HIX for '" + name +
                    "': model " + std::to_string(model->embedding_dim()) +
                    ", index " + std::to_string(saved->dim_));
        }

        // Restore the original standalone creation policy for virgin indexes,
        // but never reinterpret or migrate an already persisted HIX.
        auto config = saved_hare ? *saved_hare : config_for_index(defaults_, saved, path);
        config.model_name = std::string(model->model_name());
        auto session = std::make_shared<IndexSession>(name, path, model, std::move(config));
        // Track the successfully opened session, and only then cache it.
        live_sessions_[name] = session;
        session_cache_.put(name, session);
        return session;
    }
};

// Standalone REPL syntax: use <index> [--model <GGUF-path>]. An explicit
// path can contain spaces; everything after --model is the path.
struct UseRequest {
    std::string index_name;
    std::optional<std::string> model_file;
};

inline std::optional<UseRequest> parse_use_args(std::string_view args) {
    const auto trim = [](std::string_view text) -> std::string_view {
        constexpr std::string_view ws = " \t\r\n";
        const auto first = text.find_first_not_of(ws);
        if (first == std::string_view::npos) return {};
        return text.substr(first, text.find_last_not_of(ws) - first + 1);
    };
    args = trim(args);
    if (args.empty()) return std::nullopt;

    UseRequest request;
    const auto marker = args.find(" --model ");
    if (marker == std::string_view::npos) {
        // Missing argument to --model must not be interpreted as index name.
        if (args.ends_with(" --model")) return std::nullopt;
        request.index_name = trim(args);
    } else {
        request.index_name = trim(args.substr(0, marker));
        auto file = trim(args.substr(marker + sizeof(" --model ") - 1));
        if (file.size() >= 2 &&
            ((file.front() == '\'' && file.back() == '\'') ||
             (file.front() == '"' && file.back() == '"')))
            file.remove_prefix(1), file.remove_suffix(1);
        if (file.empty()) return std::nullopt;
        request.model_file = std::string(file);
    }
    if (request.index_name.empty()) return std::nullopt;
    return request;
}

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
           previous.insertion_policy != next.insertion_policy ||
           (previous.selects_hare() &&
            (previous.hare.residual!=next.hare.residual ||
             previous.hare.seed!=next.hare.seed));
}

} // namespace schmate_cli
