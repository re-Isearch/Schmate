// Standalone session policy: HIX representation wins, but no implicit rebuild.
#include "StandaloneIndexSessions.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

using namespace hnswlib;

static void require(bool yes, const char* message) {
    if (!yes) {
        std::cerr << "standalone index sessions: " << message << '\n';
        std::exit(1);
    }
}

// Minimal well-formed GGUF metadata with general.file_type, without weights.
// The production resolver must inspect the metadata, not trust a filename.
static void write_test_gguf(const std::string& path, uint32_t file_type) {
    std::ofstream out(path, std::ios::binary);
    require(bool(out), "cannot create GGUF fixture");
    auto u32 = [&](uint32_t n) {
        for (size_t i = 0; i < 4; ++i) out.put(char((n >> (8 * i)) & 0xff));
    };
    auto u64 = [&](uint64_t n) {
        for (size_t i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    };
    u32(0x46554747); // "GGUF"
    u32(3);          // GGUF format v3
    u64(0);          // no tensors
    u64(2);          // two metadata keys
    auto uint32_entry = [&](const std::string& key, uint32_t value) {
        u64(key.size());
        out.write(key.data(), key.size());
        u32(4); // GGUF_MVT_UINT32
        u32(value);
    };
    uint32_entry("general.file_type", file_type);
    uint32_entry("bert.embedding_length", 1024);
    require(bool(out), "failed to write GGUF fixture");
}

// HFModelMap copies an mmap-backed view through optional/pair return values.
// The backing map must stay valid after the temporary owning object dies.
static void test_compiled_model_map(const std::filesystem::path& directory) {
    namespace fs = std::filesystem;
    const auto source = directory / "hf_models.txt";
    const auto binary = directory / "models.bin";
    {
        std::ofstream out(source);
        out << "bge-large-en-v1.5=local/bge|bge-large-en-v1.5-q8_0.gguf\n";
    }
    require(HFModelMap::compile(source.string(), binary.string()),
            "cannot compile models.bin test fixture");

    std::optional<HFModelMap> retained;
    {
        HFModelMap original(binary.string());
        require(original.Ok(), "compiled models.bin did not open");
        retained.emplace(original); // Copy while temporary owns the mmap.
        auto resolved = original.getModel("bge-large-en-v1.5");
        require(resolved && resolved->second == "bge-large-en-v1.5-q8_0.gguf",
                "compiled mapping does not resolve expected GGUF");
    } // original destructed; the copy must keep the mapping alive.

    auto mapped = retained->getModel("bge-large-en-v1.5");
    require(mapped && mapped->first == "local/bge" &&
            mapped->second == "bge-large-en-v1.5-q8_0.gguf",
            "copied models.bin mapping has a dangling mmap");

    {
        HFModelMap owner(binary.string());
        HFModelMap copy = owner;
        require(!owner.open((directory / "not-found.bin").string()),
                "opening nonexistent mapper unexpectedly succeeded");
        require(!owner.Ok(), "failed reopen retained stale mapper state");
        auto copied = copy.getModel("bge-large-en-v1.5");
        require(copied &&
                copied->second == "bge-large-en-v1.5-q8_0.gguf",
                "reopening one mapper invalidated a copy");
    }

    HFModelMap empty((directory / "not-found.bin").string());
    require(!empty.Ok(), "missing mapper file loaded");
    require(!empty.getModel("bge-large-en-v1.5"),
            "invalid mapper returned a model");

    auto returned = [&]() -> std::optional<HFModelMap> {
        HFModelMap temporary(binary.string());
        return temporary;
    }();
    require(returned && returned->Ok() &&
            returned->getModel("bge-large-en-v1.5") &&
            returned->getModel("bge-large-en-v1.5")->second ==
                "bge-large-en-v1.5-q8_0.gguf",
            "models.bin result lost backing mmap across optional return");
}

int main() {
    namespace fs = std::filesystem;
    const auto home = fs::current_path();
    auto temp = (home / "standalone-sessions-XXXXXX").string();
    require(::mkdtemp(temp.data()) != nullptr, "cannot make temp directory");
    fs::current_path(temp);
    test_compiled_model_map(fs::current_path());

    HnswConfig defaults;
    defaults.model_name = "default-model";
    defaults.set_metric(Metric::IP);
    defaults.max_elements = 17;
    defaults.M = 4;
    defaults.ef_construction = 40;

    // Virgin indexes inherit the startup configuration and never require
    // an HIX header or a model-identity override.
    require(!schmate_cli::read_index_metadata("virgin"),
            "missing HIX unexpectedly exists");
    const auto virgin = schmate_cli::config_for_index(defaults, std::nullopt);
    require(virgin.model_name == "default-model" && virgin.metric() == Metric::IP,
            "virgin configuration changed");

    UnifiedIndexMeta saved(1024, 100, Metric::Cosine, QuantMode::NONE,
                           OptBinMode::PASS, StorageType::INT8, false, 16, 200);
    saved.setIdentifer("bge-large-en-v1.5");
    saved.matryoshka_dim_ = 512;
    saved.ef_ = 64;
    {
        std::ofstream out("other.hix", std::ios::binary);
        require(saved.save(out), "could not save HIX fixture");
    }
    const auto before = fs::file_size("other.hix");
    const auto read = schmate_cli::read_index_metadata("other");
    require(read && read->identifier() == "bge-large-en-v1.5" &&
            read->dim_ == 1024, "failed to inspect HIX identity");

    const auto restored = schmate_cli::config_for_index(defaults, read);
    require(restored.model_name == "bge-large-en-v1.5",
            "model identity not taken from HIX");
    require(restored.metric() == Metric::Cosine,
            "metric not taken from HIX");
    require(restored.storage_type() == StorageType::INT8 &&
            restored.mode() == OptBinMode::PASS &&
            restored.quantization() == QuantMode::NONE,
            "vector representation not taken from HIX");
    require(restored.specification.use_storage_,
            "packed pass-through representation disabled");
    require(restored.matryoshka_dim == 512 &&
            restored.max_elements == 100 &&
            restored.M == 16 &&
            restored.ef_construction == 200,
            "stored graph configuration not preserved");
    require(fs::file_size("other.hix") == before,
            "reading HIX altered its byte length");

    auto next = restored;
    next.default_k = 15;
    next.ef_search = 120;
    require(!schmate_cli::changes_index_identity(restored, next),
            "search-time settings incorrectly treated as reindex");
    next = restored;
    next.set_metric(Metric::IP);
    require(schmate_cli::changes_index_identity(restored, next),
            "changed metric not rejected");
    next = restored;
    next.model_name = "different-model";
    require(schmate_cli::changes_index_identity(restored, next),
            "changed model not rejected");
    next = restored;
    next.max_elements = 200;
    require(schmate_cli::changes_index_identity(restored, next),
            "changed capacity not rejected");
    next = restored;
    next.normalize_embeddings = !restored.normalize_embeddings;
    require(schmate_cli::changes_index_identity(restored, next),
            "changed normalization config not rejected");

    {
        std::ofstream out("bad.hix", std::ios::binary);
        out << "incomplete";
    }
    bool rejected = false;
    try {
        (void)schmate_cli::read_index_metadata("bad");
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, "corrupt index metadata treated as virgin");

    // Neither a missing model nor corrupt metadata may create a new index.
    schmate_cli::IndexSessions sessions(
        defaults, "missing-model.gguf", ".", 2, 2);
    bool missing_rejected = false;
    try {
        (void)sessions.open("untouched");
    } catch (const std::exception&) {
        missing_rejected = true;
    }
    require(missing_rejected && !fs::exists("untouched.hix") &&
            !fs::exists("untouched.obn") && !fs::exists("untouched.txt"),
            "missing GGUF unexpectedly created a new index");
    rejected = false;
    try {
        (void)sessions.open("bad");
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected && !fs::exists("bad.obn") && !fs::exists("bad.txt"),
            "bad HIX was treated as a virgin index");

    // HIX storage INT8 and BGE model name resolve the Q8_0 GGUF variant,
    // not the Q4_K_M variant. Metadata, not filenames, drives this choice.
    write_test_gguf("bge-large-en-v1.5-q4_k_m.gguf", 15); // GGUF Q4_K_M
    const auto unique = schmate_cli::locate_model("bge-large-en-v1.5", ".");
    require(unique.second == GGML_TYPE::GGUF &&
            fs::path(unique.first).filename() == "bge-large-en-v1.5-q4_k_m.gguf",
            "unique model filename variant was not resolved");
    write_test_gguf("bge-large-en-v1.5-q8_0.gguf", 7); // GGUF Q8_0
    require(schmate_cli::gguf_weight_storage(
                "bge-large-en-v1.5-q4_k_m.gguf", GGML_TYPE::GGUF) ==
                StorageType::INT4,
            "GGUF Q4 metadata did not decode as INT4");
    require(schmate_cli::gguf_weight_storage(
                "bge-large-en-v1.5-q8_0.gguf", GGML_TYPE::GGUF) ==
                StorageType::INT8,
            "GGUF Q8 metadata did not decode as INT8");
    // An explicit GGUF override must not bypass legacy HIX variant identity.
    schmate_cli::require_explicit_model_variant(
        "bge-large-en-v1.5-q8_0.gguf", GGML_TYPE::GGUF, *read);
    bool wrong_variant_rejected = false;
    try {
        schmate_cli::require_explicit_model_variant(
            "bge-large-en-v1.5-q4_k_m.gguf", GGML_TYPE::GGUF, *read);
    } catch (const std::runtime_error&) {
        wrong_variant_rejected = true;
    }
    require(wrong_variant_rejected,
            "explicit Q4 GGUF bypassed saved HIX INT8 representation");
    rejected = false;
    try {
        (void)schmate_cli::locate_model("bge-large-en-v1.5", ".");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "two GGUF variants were silently chosen without HIX hint");

    const auto q8 = schmate_cli::locate_model(
        "bge-large-en-v1.5", ".", read->storage_type_);
    require(q8.second == GGML_TYPE::GGUF &&
            fs::path(q8.first).filename() == "bge-large-en-v1.5-q8_0.gguf",
            "HIX INT8 did not select the correct Q8 GGUF");
    const auto q4 = schmate_cli::locate_model(
        "bge-large-en-v1.5", ".", StorageType::INT4);
    require(fs::path(q4.first).filename() == "bge-large-en-v1.5-q4_k_m.gguf",
            "HIX INT4 did not select the Q4 GGUF");

    // If metadata cannot distinguish candidates, fail closed. It must not
    // select whichever file directory_iterator happened to encounter first.
    write_test_gguf("bge-large-en-v1.5-alt-q8_0.gguf", 7);
    rejected = false;
    try {
        (void)schmate_cli::locate_model(
            "bge-large-en-v1.5", ".", StorageType::INT8);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "two same-quantized GGUFs were silently chosen");

    rejected = false;
    try {
        (void)schmate_cli::locate_model(
            "bge-large-en-v1.5", ".", StorageType::FP16);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "unmatched quantization selected an arbitrary GGUF");

    fs::current_path(home);
    fs::remove_all(temp);
    std::cout << "Standalone session policy regressions passed\n";
}
