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

int main() {
    namespace fs = std::filesystem;
    const auto home = fs::current_path();
    auto temp = (home / "standalone-sessions-XXXXXX").string();
    require(::mkdtemp(temp.data()) != nullptr, "cannot make temp directory");
    fs::current_path(temp);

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

    // The HIX name need not be the GGUF filename. A unique filename
    // variant is resolvable, but two variants must never be guessed at.
    {
        std::ofstream out("demo-model-Q4_K_M.gguf", std::ios::binary);
        out.write("GGUF", 4);
    }
    const auto unique = schmate_cli::locate_model("demo-model", ".");
    require(unique.second == GGML_TYPE::GGUF &&
            fs::path(unique.first).filename() == "demo-model-Q4_K_M.gguf",
            "unique model filename variant was not resolved");
    {
        std::ofstream out("demo-model-Q8_0.gguf", std::ios::binary);
        out.write("GGUF", 4);
    }
    rejected = false;
    try {
        (void)schmate_cli::locate_model("demo-model", ".");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "ambiguous GGUF variants were silently chosen");

    fs::current_path(home);
    fs::remove_all(temp);
    std::cout << "Standalone session policy regressions passed\n";
}
