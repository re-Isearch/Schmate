// Guard against silently reopening an HNSW graph with a different embedding
// producer, dimension, or vector representation. No model weights required.
#include "BertIndex.hpp"
#include "unified_hnsw.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using namespace hnswlib;

static void require(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "Model guard regression: " << message << '\n';
        std::exit(1);
    }
}

struct FixtureEmbedder : SBertGGML {
    FixtureEmbedder(size_t dim, const std::string& model)
        : SBertGGML(dim) {
        name = model;
        arch = "bert";
    }

    std::vector<float> encode_text(const std::string&, bool = false) override {
        std::vector<float> out(n_embd, 0.0f);
        if (!out.empty()) out.front() = 1.0f;
        return out;
    }

    std::vector<std::vector<float>> encode_batch(
        const std::vector<std::string>& texts, bool debug = false) override {
        return BaseEmbedder::encode_batch(texts, debug);
    }
};

static HnswConfig test_config() {
    HnswConfig cfg;
    cfg.set_metric(Metric::IP);
    cfg.max_elements = 16;
    cfg.M = 4;
    cfg.ef_construction = 40;
    cfg.max_tokens_per_chunk = 16;
    cfg.flush_threshold = 10000;
    cfg.lock_on_append = false;
    return cfg;
}

static std::string bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

static void write_bytes(const std::string& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(bool(out), "cannot open corrupt HIX fixture");
    out.write(data.data(), data.size());
    require(bool(out), "cannot write corrupt HIX fixture");
}

static void reject_open(FixtureEmbedder& embedder, HnswConfig cfg,
                        const char* error, bool search_only = false,
                        InsertionPolicy policy = InsertionPolicy::Immediate) {
    bool rejected = false;
    try {
        BertIndex index(embedder, cfg, "original", search_only, nullptr, policy);
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, error);
}

static void reject_corrupt_header(FixtureEmbedder& embedder, HnswConfig cfg,
                                  const std::string& filename,
                                  const std::string& payload,
                                  const char* error) {
    namespace fs = std::filesystem;
    write_bytes(filename + ".hix", payload);
    // A malformed HIX must be rejected before creating missing .obn/.txt.
    require(!fs::exists(filename + ".obn") &&
            !fs::exists(filename + ".txt"),
            "corrupt fixture already has sidecar files");
    bool rejected = false;
    try {
        BertIndex index(embedder, cfg, filename);
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, error);
    require(!fs::exists(filename + ".obn") &&
            !fs::exists(filename + ".txt"),
            "corrupt HIX created sidecar files");
}

int main() {
    namespace fs = std::filesystem;
    const auto previous = fs::current_path();
    auto temp = (previous / "model-guards-XXXXXX").string();
    require(::mkdtemp(temp.data()) != nullptr, "cannot create temp directory");
    fs::current_path(temp);

    FixtureEmbedder same(2, "model-A");
    auto cfg = test_config();
    {
        auto graphless=cfg;
        graphless.M=0;
        graphless.set_metric(Metric::L2);
        require(graphless.validate(),"M=0 configuration rejected");
        bool rejected=false;
        try { BertIndex wrong(same,graphless,"graphless-direct"); }
        catch (const std::exception&) { rejected=true; }
        require(rejected && !fs::exists("graphless-direct.obn") &&
                !fs::exists("graphless-direct.txt") && !fs::exists("graphless-direct.hix"),
                "direct graph constructor accepted M=0");
        rejected=false;
        try { UnifiedIndex wrong(UnifiedIndexMeta(2,graphless)); }
        catch (const std::exception&) { rejected=true; }
        require(rejected,"UnifiedIndex accepted M=0");
    }
    {
        BertIndex index(same, cfg, "original");
        index.append("An original source passage", 101);
        index.flush();
    }
    require(fs::exists("original.hix") && fs::exists("original.obn") &&
            fs::exists("original.txt"), "baseline index not persisted");
    const auto original_hix = bytes("original.hix");
    const auto original_obn = bytes("original.obn");
    const auto original_txt = bytes("original.txt");

    const auto identifier = get_index_identifier("original.hix");
    require(identifier && *identifier == "model-A",
            "header helper lost a valid model identifier");

    // Positive: existing model and vector representation reopen read-only.
    {
        BertIndex reopened(same, cfg, "original", true);
        require(reopened.size() == 1, "correct model failed read-only reopen");
    }
    {
        // Metadata-only preflight must not load a graph.
        UnifiedIndexMeta meta(2, cfg);
        meta.setIdentifer("model-A");
        UnifiedIndex reader(meta);
        reader.require_compatible_index("original.hix");
        require(!reader.has_graph(), "preflight loaded the HNSW graph");
    }

    FixtureEmbedder different_model(2, "model-B");
    reject_open(different_model, cfg,
                "same-dimension different model accepted");
    reject_open(different_model, cfg,
                "read-only model mismatch accepted", true);
    reject_open(different_model, cfg,
                "deferred insertion accepted model mismatch", false,
                InsertionPolicy::Deferred);
    reject_open(different_model, cfg,
                "adaptive insertion accepted model mismatch", false,
                InsertionPolicy::Adaptive);

    FixtureEmbedder different_dimension(3, "model-A");
    reject_open(different_dimension, cfg,
                "larger input vector dimension accepted");
    reject_open(different_dimension, cfg,
                "read-only dimension mismatch accepted", true);
    reject_open(different_dimension, cfg,
                "deferred dimension mismatch accepted", false,
                InsertionPolicy::Deferred);

    auto metric = cfg;
    metric.set_metric(Metric::Cosine);
    reject_open(same, metric, "IP index reopened as cosine");
    reject_open(same, metric, "read-only metric mismatch accepted", true);

    auto storage = cfg;
    storage.set_storage_type(StorageType::FP16);
    storage.set_mode(OptBinMode::PASS);
    reject_open(same, storage, "vector storage mismatch accepted");

    auto quant = cfg;
    quant.set_quantization(QuantMode::INT8);
    reject_open(same, quant, "quantization mismatch accepted");

    auto method = cfg;
    method.set_mode(OptBinMode::BETTER);
    reject_open(same, method, "optimization method mismatch accepted");

    auto matryoshka = cfg;
    matryoshka.matryoshka_dim = 1;
    reject_open(same, matryoshka, "Matryoshka dimension mismatch accepted");

    // Malformed identifiers must never be treated as C strings.
    const size_t id_offset = sizeof(uint32_t) + sizeof(uint8_t);
    const size_t id_size = HFModelMap::MAX_MODEL_ID_LENGTH;
    require(original_hix.size() > id_offset + id_size,
            "HIX fixture lacks model identifier bytes");
    auto unterminated = original_hix;
    std::fill(unterminated.begin() + id_offset,
              unterminated.begin() + id_offset + id_size, 'Z');
    reject_corrupt_header(same, cfg, "unterminated", unterminated,
                          "unterminated saved model identifier accepted");
    require(!get_index_identifier("unterminated.hix"),
            "header helper read an unterminated model identifier");

    const size_t norm_offset = id_offset + id_size +
                               sizeof(Metric) + sizeof(size_t);
    require(original_hix.size() > norm_offset,
            "HIX fixture lacks normalization flag");
    auto invalid_boolean = original_hix;
    invalid_boolean[norm_offset] = char(2);
    reject_corrupt_header(same, cfg, "invalid-boolean", invalid_boolean,
                          "invalid stored normalization boolean accepted");
    require(!get_index_identifier("invalid-boolean.hix"),
            "header helper accepted invalid normalization boolean");

    auto truncated = original_hix.substr(0, id_offset + 8);
    reject_corrupt_header(same, cfg, "truncated", truncated,
                          "truncated metadata accepted");
    require(!get_index_identifier("truncated.hix"),
            "header helper read truncated metadata");

    auto wrong_version = original_hix;
    wrong_version[sizeof(uint32_t)] = char(2);
    reject_corrupt_header(same, cfg, "wrong-version", wrong_version,
                          "unknown metadata version accepted");

    auto wrong_magic = original_hix;
    wrong_magic[0] = char(wrong_magic[0] ^ 0x7f);
    reject_corrupt_header(same, cfg, "wrong-magic", wrong_magic,
                          "wrong metadata magic accepted");

    bool long_id_rejected = false;
    try {
        FixtureEmbedder long_id(2, std::string(id_size, 'Z'));
        BertIndex index(long_id, cfg, "long-identifier");
    } catch (const std::exception&) {
        long_id_rejected = true;
    }
    require(long_id_rejected, "overlong model identifier was truncated");
    bool embedded_nul_rejected = false;
    try {
        FixtureEmbedder invalid_id(2, std::string("model\0hidden", 12));
        BertIndex index(invalid_id, cfg, "nul-identifier");
    } catch (const std::exception&) {
        embedded_nul_rejected = true;
    }
    require(embedded_nul_rejected, "embedded NUL model identifier accepted");
    require(!fs::exists("nul-identifier.hix") &&
            !fs::exists("nul-identifier.txt"),
            "embedded NUL model identifier created an index");
    require(!fs::exists("long-identifier.hix") &&
            !fs::exists("long-identifier.txt"),
            "overlong model identifier created an index");

    require(bytes("original.hix") == original_hix &&
            bytes("original.obn") == original_obn &&
            bytes("original.txt") == original_txt,
            "rejected or read-only opens modified persisted index data");
    require(!fs::exists("original.hix.deferred"),
            "rejected deferred open created queued vectors");

    fs::current_path(previous);
    fs::remove_all(temp);
    std::cout << "Model guard regressions passed\n";
}
