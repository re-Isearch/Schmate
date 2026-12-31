// Standalone session policy: HIX representation wins, but no implicit rebuild.
#include "StandaloneIndexSessions.hpp"
#include "ConfigBuilder.hpp"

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

    // Exercise canonical user config precedence without touching a real home.
    {
        const char* previous=std::getenv("HOME");
        const std::optional<std::string> old_home=previous
            ? std::optional<std::string>(previous) : std::nullopt;
        require(::setenv("HOME",temp.c_str(),1)==0,"test HOME");
        fs::create_directory(".ib");
        HnswConfig legacy;
        legacy.M=4;
        require(legacy.save_to_file(".ib/hnsw_config.bin"),"legacy default save");
        ConfigLoader loader("absent-global.bin");
        require(loader.load_with_project("").M==4,"legacy default fallback");
        HnswConfig canonical;
        canonical.M=0;
        canonical.set_metric(Metric::L2);
        require(loader.save_local(canonical),"canonical default save");
        require(loader.load().M==0,"canonical default did not override legacy");
        if (old_home) ::setenv("HOME",old_home->c_str(),1);
        else ::unsetenv("HOME");
    }

    // Directory overrides follow the physical stem, never the active cwd
    // or a virtual database name. Multiple physical stems may share a config.
    {
        fs::create_directories("physical-a");
        fs::create_directories("physical-b");
        fs::create_directories("project");
        fs::create_directories("no-config");
        HnswConfig global;
        global.M=8;
        global.model_name="global-model";
        require(global.save_to_file("global.bin"),"global config save");
        auto user=global;
        user.M=16;
        user.model_name="user-model";
        require(user.save_to_file("user.bin"),"user config save");
        auto index_a=user;
        index_a.M=0;
        index_a.set_metric(Metric::L2);
        index_a.model_name="index-a-model";
        require(index_a.save_to_file("physical-a/config.bin"),"index A config save");
        auto index_b=user;
        index_b.M=24;
        require(index_b.save_to_file("physical-b/config.bin"),"index B config save");
        auto project=index_a;
        project.M=32;
        project.model_name="project-model";
        require(project.save_to_file("project/config.bin"),"project config save");
        auto cwd=user;
        cwd.M=48;
        require(cwd.save_to_file("config.bin"),"cwd config save");

        ConfigLoader loader("global.bin","user.bin");
        const auto a=loader.load_for_index("physical-a/JUNK");
        require(a.M==0 && a.model_name=="index-a-model",
                "physical index config did not select HARE");
        require(loader.load_for_index("physical-a/OTHER").M==0,
                "same-directory databases did not share config");
        require(loader.load_for_index("physical-b/JUNK").M==24,
                "different physical directory did not select own config");
        const auto p=loader.load_for_index("physical-a/JUNK","project");
        require(p.M==32 && p.model_name=="project-model",
                "explicit project did not override index config");
        require(loader.load_for_index("physical-a/JUNK","no-config").M==0,
                "missing project did not preserve index config");
        require(loader.load_for_index("no-config/JUNK").M==16,
                "missing index config did not preserve user config");
        require(loader.load_for_index("JUNK").M==48,
                "bare physical stem did not use its directory");
        require(loader.load_for_index("").M==16 &&
                loader.load_with_project("").M==16,
                "empty stem or project unexpectedly read cwd config");
        std::ofstream("no-config/config.bin",std::ios::binary) << "invalid";
        require(loader.load_for_index("no-config/JUNK").M==16,
                "invalid index config changed lower-priority values");
        fs::remove("config.bin");
    }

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

    // HARE creation config carries the same identifier, not the weight
    // path, and its codec is independent of GGUF weight quantization.
    auto hare=defaults;
    hare.M=0;
    hare.set_metric(Metric::L2);
    hare.max_elements=0;
    hare.ef_search=0;
    hare.model_name="bge-large-en-v1.5";
    hare.hare.residual=HareResidual::R6;
    hare.hare.seed=42;
    require(hare.validate(),"valid graphless config rejected");
    fs::create_directory("configured.hare");
    require(hare.save_to_file("configured.hare/config.bin"),"HARE config save");
    const auto hare_saved=schmate_cli::read_hare_creation_config("configured");
    require(hare_saved && hare_saved->selects_hare() &&
            hare_saved->model_name==read->identifier() &&
            hare_saved->hare.residual==HareResidual::R6 &&
            hare_saved->hare.seed==42,"HARE model/codec config round trip");
    require(!schmate_cli::read_hare_creation_config("virgin"),"missing HARE config exists");
    auto hare_runtime=*hare_saved;
    hare_runtime.hare.candidates+=10;
    require(!schmate_cli::changes_index_identity(*hare_saved,hare_runtime),
            "candidate tuning changes identity");
    hare_runtime.hare.seed++;
    require(schmate_cli::changes_index_identity(*hare_saved,hare_runtime),
            "HARE transform seed change not rejected");
    fs::create_directory("incomplete.hare");
    rejected=false;
    try { (void)schmate_cli::read_hare_creation_config("incomplete"); }
    catch (const std::exception&) { rejected=true; }
    require(rejected,"incomplete HARE identity treated as virgin");

    // HIX storage INT8 and BGE model name resolve the Q8_0 GGUF variant,
    // not the Q4_K_M variant. Metadata, not filenames, drives this choice.
    write_test_gguf("bge-large-en-v1.5-q4_k_m.gguf", 15); // GGUF Q4_K_M
    const auto hare_virgin=schmate_cli::config_for_index(
        hare,std::nullopt,"bge-large-en-v1.5-q4_k_m.gguf");
    require(hare_virgin.selects_hare() &&
            hare_virgin.storage_type()==StorageType::FLOAT32,
            "GGUF weight quantization selected HARE vector storage");
    const auto unique = schmate_cli::locate_model(hare_saved->model_name, ".");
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
    // An explicitly selected GGUF is not required to have the same weight
    // quantization as HIX vector storage. Identity/dim guards apply on load.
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

    // A MiniLM index can persist FP32 vectors despite using Q6_K GGUF
    // weights. Reopening must not demand an F32 GGUF variant.
    UnifiedIndexMeta minilm(384, 10, Metric::Cosine, QuantMode::NONE,
                            OptBinMode::PASS, StorageType::FLOAT32,
                            false, 16, 200);
    minilm.setIdentifer("all-MiniLM-L6-v2");
    {
        std::ofstream out("minilm.hix", std::ios::binary);
        require(minilm.save(out), "could not save MiniLM FP32 HIX fixture");
    }
    const auto minilm_saved = schmate_cli::read_index_metadata("minilm");
    require(minilm_saved && minilm_saved->storage_type_ == StorageType::FLOAT32,
            "MiniLM FP32 metadata could not be read");
    write_test_gguf("all-MiniLM-L6-v2-Q6_K.gguf", 18); // GGUF Q6_K
    write_test_gguf("all-MiniLM-L6-v2-Q8_0.gguf", 7); // GGUF Q8_0
    require(schmate_cli::gguf_weight_storage(
                "all-MiniLM-L6-v2-Q6_K.gguf", GGML_TYPE::GGUF) == StorageType::INT6,
            "Q6 GGUF fixture did not decode as INT6");
    // Regression: the former standalone CLI used GGUF quantization as its
    // default vector-storage choice when creating an index. The new session
    // path must preserve that policy for virgin indexes, but never retroactively
    // reinterpret an FP32 HIX made before this correction.
    const auto new_minilm = schmate_cli::config_for_index(
        defaults, std::nullopt, "all-MiniLM-L6-v2-Q6_K.gguf");
    require(new_minilm.storage_type() == StorageType::INT6 &&
            new_minilm.mode() == OptBinMode::PASS &&
            new_minilm.quantization() == QuantMode::NONE &&
            new_minilm.specification.use_storage_,
            "virgin MiniLM Q6 GGUF failed to select legacy INT6 PASS storage");
    const auto existing_minilm = schmate_cli::config_for_index(
        defaults, minilm_saved, "all-MiniLM-L6-v2-Q6_K.gguf");
    require(existing_minilm.storage_type() == StorageType::FLOAT32 &&
            existing_minilm.quantization() == QuantMode::NONE &&
            !existing_minilm.specification.use_storage_,
            "existing MiniLM FP32 HIX was incorrectly reinterpreted as INT6");
    const auto chosen = schmate_cli::locate_model(
        "all-MiniLM-L6-v2", ".", minilm_saved->storage_type_,
        "all-MiniLM-L6-v2-Q6_K.gguf");
    require(chosen.second == GGML_TYPE::GGUF &&
            fs::path(chosen.first).filename() == "all-MiniLM-L6-v2-Q6_K.gguf",
            "FP32 MiniLM index did not reuse the chosen Q6 startup model");

    // With no startup preference and two variants, HIX FP32 cannot identify
    // which weight quantization was used. Refuse an arbitrary choice.
    rejected = false;
    try {
        (void)schmate_cli::locate_model(
            "all-MiniLM-L6-v2", ".", minilm_saved->storage_type_);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "HIX FP32 was incorrectly treated as GGUF F32 identity");

    fs::current_path(home);
    fs::remove_all(temp);
    std::cout << "Standalone session policy regressions passed\n";
}
