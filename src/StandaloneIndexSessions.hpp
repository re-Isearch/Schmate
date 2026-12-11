#pragma once

// Standalone sbert_search only. The IB EmbeddingIndexer and BertIndexManager
// still use their existing single-embedder contract; no automatic reindexing.
#include "BertIndexManager.hpp"
#include "unified_hnsw.hpp"
#include "Util.hpp"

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

// Explicit selection names a file, not a model identity. It is still
// checked against the HIX identifier and dimensions *after* loading.
inline std::pair<std::string, GGML_TYPE>
locate_explicit_model(const std::string& filename, const std::string& search_paths) {
    if (filename.empty()) throw std::invalid_argument("Empty GGUF model path");
    const auto resolved = resolvePath(filename);
    if (std::filesystem::exists(resolved) &&
        std::filesystem::is_regular_file(resolved))
        return find_ggml_model(std::filesystem::absolute(resolved).string(), search_paths);
    return find_ggml_model(filename, search_paths);
}

// Historically standalone sbert_search initialized its HIX vector storage
// from the GGUF weight quantization. For indexes made that way, saved HIX
// storage is a useful candidate-selection hint. This is NOT a general rule
// equating model weights and vector storage, and must never rewrite the HIX.
inline std::optional<hnswlib::StorageType>
gguf_weight_storage(const std::string& path, GGML_TYPE kind) {
    if (kind == GGML_TYPE::GGUF) {
        const auto info = read_gguf_info(path);
        if (!info || info->quant_type.empty() ||
            info->quant_type.starts_with("UNKNOWN"))
            return std::nullopt;
    } else if (kind == GGML_TYPE::GGML) {
        if (!read_ggml_info(path)) return std::nullopt;
    } else {
        return std::nullopt;
    }
    return get_model_quant(path).first;
}

// Explicit --model choices must not bypass the historical standalone index
// convention: its saved vector-storage class came from GGUF weight quantization.
// This check is intentionally scoped to explicit overrides, not to the general
// distinction between independent HIX vector storage and model weight format.
inline void require_explicit_model_variant(
    const std::string& path, GGML_TYPE kind,
    const hnswlib::UnifiedIndexMeta& saved) {
    const auto weight_storage = gguf_weight_storage(path, kind);
    if (!weight_storage)
        throw std::runtime_error(
            "Cannot determine GGUF weight quantization for explicit model '" +
            path + "'; refusing to override existing HIX");
    if (*weight_storage != saved.storage_type_)
        throw std::runtime_error(
            "Explicit GGUF weight quantization " +
            hnswlib::storage_type_to_string(*weight_storage) +
            " differs from saved HIX vector storage " +
            hnswlib::storage_type_to_string(saved.storage_type_) +
            "; this standalone index expects its original model variant");
}

// A HIX records a model ID, which is not necessarily its GGUF filename.
// Explicit HF mapping/exact filename wins; for multiple name-prefix matches,
// filter by the quantization-derived storage type recorded by the old CLI.
// Never guess if no match or more than one candidate remains.
inline std::pair<std::string, GGML_TYPE>
locate_model(const std::string& id, const std::string& search_paths,
             std::optional<hnswlib::StorageType> weight_storage_hint = std::nullopt) {
    // The existing find_model() consults the compiled models.bin map first,
    // then tries an exact filename. Keep that resolver authoritative.
    auto found = find_model(id, search_paths);
    if (found.second != GGML_TYPE::UNKNOWN) return found;
    // Resolve startup paths with tilde/environment expansion as a fallback.
    found = locate_explicit_model(id, search_paths);
    if (found.second != GGML_TYPE::UNKNOWN) return found;

    for (const char* suffix : {".gguf", ".ggml"}) {
        found = find_ggml_model(id + suffix, search_paths);
        if (found.second != GGML_TYPE::UNKNOWN) return found;
    }

    namespace fs = std::filesystem;
    std::map<std::string, GGML_TYPE> matches;  // Canonical paths collapse duplicates.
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
                matches.emplace(fs::weakly_canonical(match.first).string(),
                                match.second);
            }
        } catch (const fs::filesystem_error&) {
            // Search paths may be absent or inaccessible.
        }
    }

    if (matches.empty()) return {id, GGML_TYPE::UNKNOWN};
    if (matches.size() == 1) {
        const auto& [path, kind] = *matches.begin();
        return {path, kind};
    }

    if (weight_storage_hint) {
        std::optional<std::pair<std::string, GGML_TYPE>> selected;
        size_t matching = 0;
        for (const auto& [path, kind] : matches) {
            const auto type = gguf_weight_storage(path, kind);
            if (!type || *type != *weight_storage_hint) continue;
            ++matching;
            selected = std::pair{path, kind};
        }
        if (matching == 1) return *selected;
        if (matching == 0)
            throw std::runtime_error(
                "No GGUF variant for HIX model '" + id +
                "' has matching weight quantization for saved storage " +
                hnswlib::storage_type_to_string(*weight_storage_hint) +
                "; use 'use <index> --model <GGUF-path>' if needed");
    }

    throw std::runtime_error(
        "Ambiguous GGUF variants for HIX model '" + id +
        "'; use 'use <index> --model <GGUF-path>' or an explicit HF mapping");
}

// Session member order is important: the manager holds references to both
// config and embedder. Its destructor must run before either is released.
struct IndexSession {
    std::string index_name;
    std::string model_file; // canonical GGUF path, distinguishes weight variants
    std::shared_ptr<SBertGGML> embedder;
    hnswlib::HnswConfig config;
    std::unique_ptr<BertIndexManager> manager;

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
        const auto id = saved ? saved->identifier() : default_model_;
        if (id.empty())
            throw std::runtime_error(
                "HIX has no model identifier; text search cannot select an embedder: " + name);

        auto located = chosen_path
            ? std::pair{*chosen_path, GGML_TYPE::GGUF}
            : locate_model(id, model_search_paths_,
                           saved ? std::optional{saved->storage_type_} : std::nullopt);
        if (located.second == GGML_TYPE::UNKNOWN)
            throw std::runtime_error(
                "Cannot resolve GGUF/GGML for model '" + id +
                "'; check model mapping and GGUF_PATH");

        const auto path = std::filesystem::weakly_canonical(located.first).string();
        // Unlike regular model resolution, an explicit --model overrides the
        // HIX's automatic GGUF selection. Validate the variant before loading
        // weights or touching the index; never silently reopen with Q4 vs Q8.
        if (saved && explicit_model_file)
            require_explicit_model_variant(path, located.second, *saved);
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
           previous.insertion_policy != next.insertion_policy;
}

} // namespace schmate_cli
