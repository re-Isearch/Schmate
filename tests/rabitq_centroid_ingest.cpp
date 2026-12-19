// Regression: Schmate BertIndex automatically fits an opt-in learned-centroid
// RaBitQ graph from corpus embeddings in its existing durable deferred queue.
// No end-user queries or pre-supplied training set are used for codebook fit.
#include "BertIndex.hpp"
#include "ShardedIndex.hpp"
#include "SentenceStore.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using namespace hnswlib;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
static void reject(Fn&& f, const char* message) {
    bool rejected = false;
    try { f(); } catch (const std::exception&) { rejected = true; }
    require(rejected, message);
}

struct FakeEmbedder final : SBertGGML {
    FakeEmbedder() : SBertGGML(size_t(15)) {
        name = "RaBitQ-centroid-ingest-fixture";
        arch = "bert";
    }
    static std::vector<float> make(const std::string& text) {
        std::vector<float> x(15, 0.0f);
        const bool right = text.find("right") != std::string::npos;
        x[0] = right ? 0.96f : -0.96f;
        for (size_t d = 1; d < x.size(); ++d)
            x[d] = 0.007f * float(int((text.size() * 7 + d * 11) % 17) - 8);
        double sq = 0.0;
        for (float v : x) sq += double(v) * v;
        for (float& v : x) v /= float(std::sqrt(sq));
        return x;
    }
    std::vector<float> encode_text(const std::string& text, bool = false) override {
        return make(text);
    }
    std::vector<std::vector<float>> encode_batch(
        const std::vector<std::string>& texts, bool = false) override {
        std::vector<std::vector<float>> result;
        result.reserve(texts.size());
        for (const auto& text : texts) result.push_back(make(text));
        return result;
    }
};

static HnswConfig config() {
    HnswConfig cfg;
    cfg.set_metric(Metric::L2);
    cfg.set_mode(OptBinMode::RABITQ_CENTROID);
    cfg.max_elements = 64;
    cfg.M = 4;
    cfg.ef_construction = 40;
    cfg.ef_search = 32;
    cfg.flush_threshold = 10000;
    cfg.lock_on_append = false;
    cfg.max_tokens_per_chunk = 16;
    cfg.rabitq_centroid_k = 4;       // Two first-flush vectors -> fitted K=2.
    cfg.rabitq_training_sample = 8; // Bounded deterministic corpus reservoir.
    require(cfg.validate(), "valid RaBitQ centroid config rejected");
    return cfg;
}

static size_t read_k(const std::string& path, size_t dim) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot open persisted centroid HIX");
    UnifiedIndexMeta meta;
    require(meta.load(in), "cannot load persisted HIX metadata");
    require(meta.bin_mode_ == OptBinMode::RABITQ_CENTROID,
            "wrong index mode was persisted");
    return SpaceCentroidRaBitQ::read_centroid_count(in, dim);
}

static void check_immediate_and_reopen(FakeEmbedder& embedder) {
    auto cfg = config();
    {
        BertIndex index(embedder, cfg, "natural");
        index.append("left early passage", 101);
        index.append("right early passage", 102);
        require(index.pending_vectors() == 2 && !index.graph_resident(),
                "virgin Immediate index must stage corpus before training");
        index.flush();
        require(index.pending_vectors() == 0 && index.graph_resident() &&
                index.size() == 2, "first flush did not fit/replay/build");
        require(read_k("natural.hix", embedder.embedding_dim()) == 2,
                "small corpus must fit actual K=min(requested K, sample count)");
        require(!std::filesystem::exists("natural.hix.deferred"),
                "successful first flush left deferred corpus file");
        require(!index.knn("left search", 2).empty(),
                "trained index did not support search");
        index.append("left later passage", 103);
        require(index.pending_vectors() == 0,
                "after codebook fit Immediate insertion must use live graph");
        index.flush();
    }
    {
        BertIndex reopened(embedder, cfg, "natural", true);
        require(reopened.size() == 3 && reopened.graph_resident(),
                "reopen lost learned-centroid graph");
        require(!reopened.knn("right search", 2).empty(),
                "reopened graph did not support query");
        require(read_k("natural.hix", embedder.embedding_dim()) == 2,
                "reopen or append changed immutable centroid K");
    }
    {
        auto wrong = cfg;
        wrong.set_mode(OptBinMode::RABITQ);
        reject([&] { BertIndex bad(embedder, wrong, "natural", true); },
               "legacy zero-centroid config must reject learned-centroid HIX");
    }
}

static void check_deferred_and_small_corpus(FakeEmbedder& embedder) {
    auto cfg = config();
    cfg.rabitq_centroid_k = 10;
    cfg.rabitq_training_sample = 12;
    {
        BertIndex index(embedder, cfg, "deferred", false, nullptr,
                        InsertionPolicy::Deferred);
        index.append("left deferred alpha", 201);
        index.append("right deferred beta", 202);
        require(index.pending_vectors() == 2,
                "Deferred index did not stage original FP32 embeddings");
        index.flush();
        require(index.size() == 2 && !index.graph_resident() &&
                index.pending_vectors() == 0,
                "deferred flush must save and release learned graph");
    }
    require(read_k("deferred.hix", embedder.embedding_dim()) == 2,
            "deferred corpus selected wrong effective K");
    {
        BertIndex reopened(embedder, cfg, "deferred", true);
        require(reopened.size() == 2, "deferred saved graph cannot reopen");
        require(!reopened.knn("right query", 2).empty(),
                "deferred saved graph failed search");
    }
}

static void check_shard_rollover_and_merge_guard(FakeEmbedder& embedder) {
    auto cfg = config();
    cfg.max_elements = 2;
    cfg.rabitq_centroid_k = 3;
    cfg.rabitq_training_sample = 8;
    {
        ShardedIndex shards(embedder, cfg, "rollover");
        shards.append("left shard passage", 301);
        shards.append("right shard passage", 302);
        // The third append rolls to another shard. The first shard must have
        // persisted its learned CRP2 codebook and HNSW before rollover.
        shards.append("left next shard", 303);
        require(shards.shard_count() == 2,
                "learned-centroid shard rollover did not create second shard");
        require(std::filesystem::exists("rollover.hix"),
                "rollover discarded the first shard before CRP2 persistence");
        require(read_k("rollover.hix", embedder.embedding_dim()) == 2,
                "rollover lost the fitted first-shard K");
        shards.flush();
        reject([&] { (void)shards.merge_last_two(); },
               "unvalidated RaBitQ centroid merge_last_two must fail closed");
        reject([&] { (void)shards.merge(); },
               "unvalidated RaBitQ centroid merge must fail closed");
        require(std::filesystem::exists("rollover.hix"),
                "rejected merge mutated source shard");
    }
}

static void check_config_backwards_compat() {
    auto cfg = config();
    cfg.rabitq_centroid_k = 23;
    cfg.rabitq_training_sample = 128;
    require(cfg.save_to_file("centroid_v4.hyp"),
            "cannot write config with RaBitQ training parameters");
    HnswConfig loaded;
    require(loaded.load_from_file("centroid_v4.hyp"),
            "cannot read current RaBitQ tuning config");
    require(loaded.rabitq_centroid_k == 23 &&
            loaded.rabitq_training_sample == 128,
            "current config lost RaBitQ training parameters");

    // Simulate the end of the old v3 serializer: same prior fields, no appended
    // K/sample, and an older version marker. Its values must default safely.
    std::ifstream stream("centroid_v4.hyp", std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(stream)),
                       std::istreambuf_iterator<char>());
    require(bytes.size() > 2 + 2 * sizeof(size_t),
            "serialized config too short for v3 fixture");
    bytes.resize(bytes.size() - 2 * sizeof(size_t));
    const uint16_t old_version = 3;
    std::memcpy(bytes.data(), &old_version, sizeof(old_version));
    {
        std::ofstream out("centroid_v3.hyp", std::ios::binary);
        out.write(bytes.data(), bytes.size());
        require(bool(out), "cannot produce old-config fixture");
    }
    HnswConfig old;
    require(old.load_from_file("centroid_v3.hyp"),
            "previous v3 config should remain readable");
    require(old.rabitq_centroid_k == 10 &&
            old.rabitq_training_sample == 4096,
            "old config did not restore safe default RaBitQ training controls");
}

int main() {
    namespace fs = std::filesystem;
    const auto previous = fs::current_path();
    auto temp = (previous / "rabitq-ingest-XXXXXX").string();
    require(::mkdtemp(temp.data()) != nullptr,
            "cannot create temporary test directory");
    fs::current_path(temp);

    FakeEmbedder embedder;
    check_config_backwards_compat();
    check_immediate_and_reopen(embedder);
    check_deferred_and_small_corpus(embedder);
    check_shard_rollover_and_merge_guard(embedder);

    fs::current_path(previous);
    fs::remove_all(temp);
}
