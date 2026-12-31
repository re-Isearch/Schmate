// Out-of-place two-path shard merge/regression (standalone backend only).
// Fast path: reuse exact FP32 originals, retrain CRP2 on merged corpus,
// construct new graph WITHOUT calling embedding model.
// Rebuild path: reconstruct source documents and embed with a NEW model.
// Both publish a separate directory and leave source shards untouched.
#include "ShardedIndex.hpp"
#include "SentenceStore.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include <unistd.h>

using namespace hnswlib;

static void require(bool good, const char* message) {
    if (!good) throw std::runtime_error(message);
}

template <class Fn>
static void reject(Fn&& f, const char* message) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    require(threw, message);
}

struct MockEmbedder final : SBertGGML {
    size_t calls = 0;
    explicit MockEmbedder(size_t dim, std::string id)
        : SBertGGML(dim) {
        name = std::move(id);
        arch = "bert";
    }
    std::vector<float> make(const std::string& text) const {
        std::vector<float> x(n_embd);
        x[0] = text.find("right") != std::string::npos ? 0.96f : -0.96f;
        for (size_t d = 1; d < x.size(); ++d)
            x[d] = 0.015f * float(int((text.size() * 7 + d * 11) % 17) - 8);
        double norm2 = 0.0;
        for (float v : x) norm2 += double(v) * v;
        for (float& v : x) v /= float(std::sqrt(norm2));
        return x;
    }
    std::vector<float> encode_text(const std::string& s, bool = false) override {
        ++calls;
        return make(s);
    }
    std::vector<std::vector<float>> encode_batch(
        const std::vector<std::string>& texts, bool = false) override {
        calls += texts.size();
        std::vector<std::vector<float>> result;
        result.reserve(texts.size());
        for (const auto& text : texts) result.push_back(make(text));
        return result;
    }
};

static HnswConfig config(bool rescore) {
    HnswConfig cfg;
    cfg.set_metric(Metric::L2);
    cfg.set_mode(OptBinMode::RABITQ_CENTROID);
    cfg.set_enable_rescoring(rescore);
    cfg.max_elements = 2;  // 3 source documents produce two shards.
    cfg.M = 4;
    cfg.ef_construction = 40;
    cfg.ef_search = 32;
    cfg.lock_on_append = false;
    cfg.flush_threshold = 10000;
    cfg.max_tokens_per_chunk = 16;
    cfg.rabitq_centroid_k = 2;
    cfg.rabitq_training_sample = 8;
    require(cfg.validate(), "invalid merge regression config");
    return cfg;
}

static std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot open regression fixture");
    return {std::istreambuf_iterator<char>(in),
            std::istreambuf_iterator<char>()};
}

int main() {
    namespace fs = std::filesystem;
    const auto previous = fs::current_path();
    auto temp = (previous / "shard-merge-paths-XXXXXX").string();
    require(::mkdtemp(temp.data()) != nullptr,
            "cannot create shard merge test directory");
    fs::current_path(temp);

    MockEmbedder first(15, "merge-source-model");
    auto source_cfg = config(true);
    {
        ShardedIndex source(first, source_cfg, "original");
        source.append("left part one", 101);
        source.append("right part two", 102);
        source.append("left part three", 103);
        require(source.shard_count() == 2,
                "three documents should have produced two source shards");
        source.flush();
        require(fs::exists("original.hix") && fs::exists("original_s1.hix"),
                "source shards not persisted");
        const auto first_hix = read_file("original.hix");
        const auto second_hix = read_file("original_s1.hix");

        // Explicit and non-destructive: no text inference during fast merge.
        const size_t inference_before_fast = first.calls;
        const size_t merged_fast = source.export_merged(
            "merged-fast", ShardMergePath::FastReuseFp32,
            first, source_cfg);
        require(merged_fast == 3, "fast merge did not preserve all three vectors");
        require(first.calls == inference_before_fast,
                "fast merge unexpectedly ran embedding model");
        require(fs::is_regular_file("merged-fast/index.hix") &&
                fs::is_regular_file("merged-fast/index.obn") &&
                fs::is_regular_file("merged-fast/index.txt") &&
                fs::is_regular_file("merged-fast/index.hyp"),
                "fast merge output is missing index, source, offsets, or config");
        require(!fs::exists("merged-fast.merge-staging"),
                "fast merge left unpublished staging directory");
        {
            ShardedIndex merged(first, source_cfg,
                                "merged-fast/index", true);
            require(merged.shard_count() == 1,
                    "fast merge did not produce one compacted shard");
            require(merged.get_shard(0).size() == 3,
                    "fast merge did not survive complete reopening");
            require(!merged.knn("right search", 2).empty(),
                    "fast merged graph failed kNN");
            require(merged.get_shard(0).get_sentence_id(1) > 0,
                    "fast merge lost source sentence ID");
        }

        // Rebuild must genuinely call a DIFFERENT model and may change dim.
        MockEmbedder newer(21, "merge-target-model");
        auto target_cfg = config(false);
        const size_t rebuilt = source.export_merged(
            "merged-rebuilt", ShardMergePath::RebuildWithModel,
            newer, target_cfg);
        require(newer.calls > 0,
                "model rebuild did not run the target embedding model");
        HnswConfig restored_target;
        require(restored_target.load_from_file("merged-rebuilt/index.hyp"),
                "rebuilt index did not persist target configuration");
        require(restored_target.model_name == std::string(newer.model_name()),
                "rebuilt index config did not record target model identity");
        require(rebuilt >= 3, "model rebuild lost source documents");
        {
            ShardedIndex merged(newer, target_cfg,
                                "merged-rebuilt/index", true);
            require(merged.shard_count() >= 1,
                    "model rebuild did not persist any shard");
            require(!merged.knn("right search", 2).empty(),
                    "model rebuild output did not support search");
        }
        reject([&] {
            ShardedIndex wrong_model(first, source_cfg,
                                     "merged-rebuilt/index", true);
        }, "old model opened the rebuilt new-model index");

        reject([&] {
            source.export_merged("merged-fast",
                                 ShardMergePath::FastReuseFp32,
                                 first, source_cfg);
        }, "existing output directory was overwritten");
        reject([&] {
            source.export_merged("wrong-model-fast",
                                 ShardMergePath::FastReuseFp32,
                                 newer, target_cfg);
        }, "fast path accepted a different model");
        require(!fs::exists("wrong-model-fast"),
                "failed merge created a target directory");

        require(read_file("original.hix") == first_hix &&
                read_file("original_s1.hix") == second_hix,
                "out-of-place merge mutated original HIX shards");
    }

    // The true model-migration API must work from saved text and offset files
    // WITHOUT loading/instantiating the previous embedding model's index.
    {
        MockEmbedder successor(23, "retired-model-replacement");
        auto target_cfg = config(false);
        const size_t old_model_calls = first.calls;
        const size_t replaced = ShardedIndex::rebuild_stored(
            "original", "rebuilt-from-sources", successor, target_cfg);
        require(replaced >= 3, "source-only model rebuild lost source documents");
        require(successor.calls >= 3,
                "source-only rebuild did not infer with the replacement model");
        require(first.calls == old_model_calls,
                "source-only model rebuild called the retired embedding model");
        require(fs::is_regular_file("rebuilt-from-sources/index.hix") &&
                fs::is_regular_file("rebuilt-from-sources/index.hyp"),
                "source-only rebuild did not atomically publish HIX and config");
        ShardedIndex reopened(successor, target_cfg,
                              "rebuilt-from-sources/index", true);
        require(reopened.shard_count() >= 1,
                "source-only rebuilt shards failed model-specific reopen");
        require(!reopened.knn("right new-model query", 2).empty(),
                "source-only model replacement failed query");
    }

    // Without externally retained FP32 originals, independently fitted CRP2
    // shards cannot safely be combined by copying their 1-bit payloads.
    auto without_fp32 = config(false);
    {
        ShardedIndex source(first, without_fp32, "compressed-only");
        source.append("left compressed", 201);
        source.append("right compressed", 202);
        source.flush();
        reject([&] {
            source.export_merged("must-not-exist",
                                 ShardMergePath::FastReuseFp32,
                                 first, without_fp32);
        }, "fast merge accepted RaBitQ without FP32 originals");
        require(!fs::exists("must-not-exist"),
                "rejected fast merge created output directory");

        // A new embedding model can rebuild from old text and offsets even
        // when NO old FP32 vector originals were retained.
        MockEmbedder replacement(19, "replacement-without-old-vectors");
        const size_t rebuilt_without_vectors = ShardedIndex::rebuild_stored(
            "compressed-only", "rebuilt-without-fp32",
            replacement, config(false));
        require(rebuilt_without_vectors >= 2 && replacement.calls >= 2,
                "model replacement incorrectly required old FP32 vector storage");
    }

    {
        // Source documents with the same SID but independently restarted
        // token ranges must not be silently concatenated as one field.
        ShardedIndex ambiguous(first, without_fp32, "ambiguous");
        ambiguous.append("left field alpha", 400);
        ambiguous.append("right field beta", 400);
        ambiguous.flush();
        MockEmbedder destination(17, "ambiguous-target");
        reject([&] {
            ShardedIndex::rebuild_stored("ambiguous", "should-not-publish",
                                          destination, config(false));
        }, "model rebuild concatenated multiple independent fields under one SID");
        require(!fs::exists("should-not-publish"),
                "failed source reconstruction published a partial index");
    }

    // Production packed merge: two independent INT4 PASS shards compact into
    // a single graph without retained FP32 originals or model inference.
    {
        MockEmbedder packed_model(16, "packed-merge-model");
        HnswConfig packed_cfg = config(false);
        packed_cfg.set_storage_type(StorageType::INT4);
        packed_cfg.set_mode(OptBinMode::PASS);
        require(packed_cfg.validate(), "invalid packed merge fixture config");
        ShardedIndex source(packed_model, packed_cfg, "packed-original");
        source.append("left packed one", 501);
        source.append("right packed two", 502);
        source.append("left packed three", 503);
        require(source.shard_count() == 2, "packed fixture needs two shards");
        source.flush();
        const auto calls_before = packed_model.calls;
        const size_t merged_count = source.export_merged(
            "merged-packed", ShardMergePath::FastReusePacked,
            packed_model, packed_cfg);
        require(merged_count == 3, "packed export lost live vectors");
        require(packed_model.calls == calls_before,
                "packed export unexpectedly invoked embedding model");
        require(fs::exists("merged-packed/index.hix") &&
                fs::exists("merged-packed/index.obn") &&
                fs::exists("merged-packed/index.txt") &&
                fs::exists("merged-packed/index.hyp"),
                "packed export did not publish complete standalone index");
        require(!fs::exists("merged-packed.merge-staging"),
                "packed export left staging artifacts");
        {
            ShardedIndex reopened(packed_model, packed_cfg,
                                "merged-packed/index", true);
            require(reopened.shard_count() == 1 &&
                    reopened.get_shard(0).size() == 3,
                    "packed merge did not reopen as one graph");
            require(reopened.get_shard(0).get_sentence_id(0) == 501 &&
                    reopened.get_shard(0).get_sentence_id(1) == 502 &&
                    reopened.get_shard(0).get_sentence_id(2) == 503,
                    "packed export changed stable source identities");
            require(!reopened.knn("right packed search", 2).empty(),
                    "packed export failed search after reopening");
        }
        reject([&] {
            auto incompatible = packed_cfg;
            incompatible.set_storage_type(StorageType::INT8);
            source.export_merged("reject-packed-codec",
                                 ShardMergePath::FastReusePacked,
                                 packed_model, incompatible);
        }, "packed merge accepted incompatible storage type");
        reject([&] {
            auto incompatible = config(false);
            source.export_merged("reject-packed-rabitq",
                                 ShardMergePath::FastReusePacked,
                                 packed_model, incompatible);
        }, "packed merge accepted learned-centroid RaBitQ output");
        require(!fs::exists("reject-packed-codec") &&
                !fs::exists("reject-packed-rabitq"),
                "rejected packed merge published an output directory");
    }

    // Address deletion must collect the matching labels under the read
    // lock and release it before the graph mutation takes the write lock.
    {
        MockEmbedder model(16, "address-delete-model");
        auto cfg = config(false);
        cfg.max_elements = 8;
        cfg.set_storage_type(StorageType::INT4);
        cfg.set_mode(OptBinMode::PASS);
        require(cfg.validate(), "invalid address-delete fixture config");
        ShardedIndex source(model, cfg, "address-delete");
        source.append("left address entry", 601);
        source.append("right address entry", 602);
        source.flush();
        const auto first_entry=source.get_offset_entry(0,0);
        const auto other_entry=source.get_offset_entry(0,1);
        require(first_entry.is_valid() && other_entry.is_valid() &&
                first_entry.file_end<=other_entry.file_start,
                "address-delete offsets were not distinct");
        source.delete_byAddress(first_entry.file_start,0);
        require(!source.get_offset_entry(0,0).is_valid() &&
                source.get_offset_entry(0,1).sid==other_entry.sid,
                "address deletion missed target or changed neighboring slot");
    }

    fs::current_path(previous);
    fs::remove_all(temp);
}
