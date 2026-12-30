#pragma once

// Metadata-only discovery and model resolution shared by IB and the CLI.
#include "unified_hnsw.hpp"
#include "Util.hpp"
#include <filesystem>
#include <map>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>

namespace schmate {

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

// Configuration-created HARE namespaces have the same model identifier
// convention as HIX. Reuse the existing binary config reader and resolver;
// the core writer/reader additionally checks the manifest codec.
inline std::optional<hnswlib::HnswConfig>
read_hare_creation_config(const std::string& index_name) {
    namespace fs=std::filesystem;
    const auto root=fs::path(index_name+".hare");
    if (fs::symlink_status(root).type()==fs::file_type::not_found)
        return std::nullopt;
    if (!fs::is_directory(fs::symlink_status(root)))
        throw std::invalid_argument("Invalid HARE namespace: "+index_name);
    const auto path=root/"config.bin";
    if (!fs::is_regular_file(fs::symlink_status(path)))
        throw std::invalid_argument("HARE namespace lacks a valid creation config: "+index_name);
    std::ifstream input(path,std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read HARE creation config");
    hnswlib::HnswConfig saved;
    saved.load(input);
    if (input.peek()!=std::char_traits<char>::eof() || input.bad() ||
        !saved.selects_hare())
        throw std::invalid_argument("Invalid HARE creation config: "+index_name);
    return saved;
}

// Existing HIX metadata is authoritative for vector representation. New
// standalone indexes retain the previous sbert_search convention: if the GGUF
// has non-FP32 weights, initially select the corresponding PASS vector storage.
// This is an index-creation default, not an assertion that weights and output
// embeddings have the same representation or that all clients must do this.
inline hnswlib::HnswConfig config_for_index(
    hnswlib::HnswConfig defaults,
    const std::optional<hnswlib::UnifiedIndexMeta>& saved,
    const std::string& model_file = {}) {
    if (!saved) {
        if (!defaults.selects_hare() && !model_file.empty()) {
            const auto [storage, _] = get_model_quant(model_file);
            if (storage != hnswlib::StorageType::FLOAT32) {
                defaults.set_storage_type(storage);
                defaults.set_quantization(hnswlib::QuantMode::NONE);
            }
        }
        return defaults;
    }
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

// A HIX records a model ID, which is not necessarily its GGUF filename.
// Explicit HF mapping and exact filename win. The launch GGUF is a sensible
// preference when it names the model recorded in the HIX. The HIX vector
// storage type is not GGUF weight quantization: only use a non-FP32 match as a
// legacy tie-breaking hint, never a compatibility requirement.
inline std::pair<std::string, GGML_TYPE>
locate_model(const std::string& id, const std::string& search_paths,
             std::optional<hnswlib::StorageType> weight_storage_hint = std::nullopt,
             const std::string& preferred_model_file = {}) {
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

    // Example: a 384D MiniLM HIX can store FP32 vectors even if it was
    // indexed using a Q6_K GGUF. When the CLI was started with that exact
    // MiniLM variant, prefer it instead of comparing unrelated encodings.
    namespace fs = std::filesystem;
    if (!preferred_model_file.empty()) {
        const auto filename = fs::path(preferred_model_file).filename().string();
        if (filename.compare(0, id.size(), id) == 0 &&
            (filename.size() == id.size() || filename[id.size()] == '-' ||
             filename[id.size()] == '.')) {
            found = locate_explicit_model(preferred_model_file, search_paths);
            if (found.second != GGML_TYPE::UNKNOWN) return found;
        }
    }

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

    // Legacy standalone indexes sometimes copied GGUF quantization into HIX
    // storage. That helps distinguish BGE Q4 and Q8, but FP32 is often simply
    // the configured vector representation (including for MiniLM Q6_K).
    if (weight_storage_hint &&
        *weight_storage_hint != hnswlib::StorageType::FLOAT32) {
        std::optional<std::pair<std::string, GGML_TYPE>> selected;
        size_t matching = 0;
        for (const auto& [path, kind] : matches) {
            const auto type = gguf_weight_storage(path, kind);
            if (!type || *type != *weight_storage_hint) continue;
            ++matching;
            selected = std::pair{path, kind};
        }
        if (matching == 1) return *selected;
        // Zero matching files does not establish incompatibility; HIX vector
        // storage and model-weight quantization may intentionally differ.
    }

    throw std::runtime_error(
        "Ambiguous GGUF variants for persisted model '" + id +
        "'; specify a matching GGUF path or an explicit HF mapping");
}

// Existing metadata determines the numerical representation; defaults
// are used only for new namespaces and parameters not stored in HIX.
// Neither loads a model nor admits numerical payloads.
enum class VectorBackend { None, HNSW, HARE };
struct VectorDiscovery {
    VectorBackend backend;
    hnswlib::HnswConfig config;
    size_t dimension=0;
};
VectorDiscovery discover_vector_index(const std::string& name,
                                      const hnswlib::HnswConfig& defaults);

} // namespace schmate
