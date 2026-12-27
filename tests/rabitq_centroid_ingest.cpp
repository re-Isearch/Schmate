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

static void check_config_v5() {
    auto cfg = config();
    cfg.rabitq_centroid_k = 23;
    cfg.rabitq_training_sample = 128;
    cfg.hare = HareConfig{HareResidual::R6, HareLayout::Transposed16,
                          HareKernel::LUT8_B16, HarePrecision::FP32,
                          HareSearch::TwoStage, 37, 1234567u};

    // Exercise the binary HnswConfig serializer, not just the enum validator.
    auto round_trip = [&] (const char* path) {
        require(cfg.validate(), "invalid v5 fixture settings");
        require(cfg.save_to_file(path), "cannot write v5 config");
        HnswConfig loaded;
        require(loaded.load_from_file(path), "cannot read current v5 config");
        require(loaded.mode() == cfg.mode() && loaded.metric() == cfg.metric(),
                "v5 config changed the active centroid codec");
        require(loaded.rabitq_centroid_k == cfg.rabitq_centroid_k &&
                loaded.rabitq_training_sample == cfg.rabitq_training_sample,
                "v5 config lost RaBitQ training parameters");
        require(loaded.hare.residual == cfg.hare.residual &&
                loaded.hare.layout == cfg.hare.layout &&
                loaded.hare.kernel == cfg.hare.kernel &&
                loaded.hare.precision == cfg.hare.precision &&
                loaded.hare.search == cfg.hare.search &&
                loaded.hare.candidates == cfg.hare.candidates &&
                loaded.hare.seed == cfg.hare.seed,
                "v5 config lost HARE preferences");
    };
    round_trip("centroid_v5.hyp");
    // A second valid bundle exercises the non-default search strategy.
    cfg.hare = HareConfig{HareResidual::R4, HareLayout::Interleaved,
                          HareKernel::Scalar, HarePrecision::FP64,
                          HareSearch::Exhaustive, 19, 7654321u};
    round_trip("centroid_v5_exhaustive.hyp");

    std::ifstream stream("centroid_v5.hyp", std::ios::binary);
    require(bool(stream), "cannot open v5 fixture");
    const std::string bytes((std::istreambuf_iterator<char>(stream)),
                            std::istreambuf_iterator<char>());
    // V5 appends five u8 enums, one u64 candidate count, and one u32 seed.
    // V4 added two size_t centroid controls; v2 added policy and cache size.
    constexpr size_t hare_suffix = 5 * sizeof(uint8_t) +
                                   sizeof(uint64_t) + sizeof(uint32_t);
    constexpr size_t centroid_suffix = 2 * sizeof(size_t);
    constexpr size_t policy_suffix = sizeof(uint8_t) + sizeof(size_t);
    require(bytes.size() > sizeof(uint16_t) + hare_suffix +
                           centroid_suffix + policy_suffix,
            "serialized config too short for legacy fixtures");
    uint16_t version = 0;
    std::memcpy(&version, bytes.data(), sizeof(version));
    require(version == 5, "current config did not write version 5");

    auto write_fixture = [](const std::string& path, const std::string& contents) {
        std::ofstream out(path, std::ios::binary);
        require(bool(out), "cannot open config fixture for writing");
        out.write(contents.data(), contents.size());
        out.close();
        require(bool(out), "cannot write config fixture");
    };

    // V5 intentionally rejects v1-v4 rather than silently migrating them.
    // Reconstruct their serialized field lengths, not merely a corrupt v5
    // file, and check that the rejection is specifically at the version gate.
    for (uint16_t old_version : {1, 2, 3, 4}) {
        auto old_bytes = bytes;
        size_t remove = hare_suffix;
        if (old_version < 4) remove += centroid_suffix;
        if (old_version < 2) remove += policy_suffix;
        old_bytes.resize(old_bytes.size() - remove);
        std::memcpy(old_bytes.data(), &old_version, sizeof(old_version));
        const auto path = "centroid_v" + std::to_string(old_version) + ".hyp";
        write_fixture(path, old_bytes);
        HnswConfig old;
        std::ifstream in(path, std::ios::binary);
        require(bool(in), "cannot open legacy config fixture");
        bool rejected = false;
        try {
            old.load(in);
        } catch (const std::runtime_error& e) {
            require(std::string(e.what()) == "Unsupported config version",
                    "legacy config rejected for the wrong reason");
            rejected = true;
        }
        require(rejected, "legacy config accepted by v5 loader");
        require(!old.load_from_file(path), "legacy config accepted by file loader");
    }

    auto truncated = bytes;
    truncated.pop_back();
    write_fixture("centroid_v5_truncated.hyp", truncated);
    HnswConfig bad;
    require(!bad.load_from_file("centroid_v5_truncated.hyp"),
            "truncated v5 HARE preferences accepted");

    auto invalid = bytes;
    invalid[invalid.size() - hare_suffix] = char(7);
    write_fixture("centroid_v5_invalid.hyp", invalid);
    require(!bad.load_from_file("centroid_v5_invalid.hyp"),
            "invalid v5 HARE residual depth accepted");
}

int main() {
    namespace fs = std::filesystem;
    const auto previous = fs::current_path();
    auto temp = (previous / "rabitq-ingest-XXXXXX").string();
    require(::mkdtemp(temp.data()) != nullptr,
            "cannot create temporary test directory");
    fs::current_path(temp);

    FakeEmbedder embedder;
    check_config_v5();
    check_immediate_and_reopen(embedder);
    check_deferred_and_small_corpus(embedder);
    check_shard_rollover_and_merge_guard(embedder);

    fs::current_path(previous);
    fs::remove_all(temp);
}
