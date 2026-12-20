// Byte-exact graph reconstruction from independently written PASS shards.
// No embedding model or text store is needed for this codec-level regression.
#include "unified_hnsw.hpp"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hnswlib;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template <class Fn> static void reject(Fn&& f, const char* message) {
    bool rejected = false;
    try { f(); } catch (const std::exception&) { rejected = true; }
    require(rejected, message);
}

static UnifiedIndexMeta make_meta(QuantMode qmode = QuantMode::INT4,
                                  OptBinMode mode = OptBinMode::PASS,
                                  bool rescore = false) {
    UnifiedIndexMeta meta(16, 16, Metric::L2, qmode, mode,
                          qmode == QuantMode::INT4 ? StorageType::INT4 : StorageType::INT8,
                          rescore, 8, 80);
    meta.setIdentifer("packed-pass-test");
    return meta;
}

int main() {
    namespace fs = std::filesystem;
    const auto meta = make_meta();
    std::vector<std::vector<float>> values(6, std::vector<float>(16));
    // PASS maps these FP32-carried quantized values into compact INT4 records.
    for (size_t i = 0; i < values.size(); ++i)
        for (size_t d = 0; d < 16; ++d)
            values[i][d] = float(int((i * 3 + d * 5) % 13) - 6) / 7.0f;

    UnifiedIndex shard_a(meta), shard_b(meta);
    for (size_t i = 0; i < 3; ++i) shard_a.addPoint(values[i].data(), i);
    for (size_t i = 3; i < 6; ++i) shard_b.addPoint(values[i].data(), i - 3);

    UnifiedIndex merged(meta);
    for (size_t i = 0; i < values.size(); ++i) {
        const auto& source = i < 3 ? shard_a : shard_b;
        const size_t source_label = i < 3 ? i : i - 3;
        const auto before = source.copy_packed_record(source_label);
        merged.add_compatible_packed_record(source, source_label, i + 10);
        require(merged.copy_packed_record(i + 10) == before,
                "packed vector changed during HNSW transfer");
    }
    require(merged.getCurrentElementCount() == values.size(),
            "packed transfer lost vectors");
    merged.setEf(50);
    for (size_t i = 0; i < values.size(); ++i) {
        const auto hits = merged.searchKnnCloserFirst(values[i].data(), 1);
        require(!hits.empty() && hits.front().second == i + 10,
                "packed transferred graph failed self-neighbor search");
    }

    reject([&] {
        UnifiedIndex different(make_meta(QuantMode::INT8));
        different.add_compatible_packed_record(shard_a, 0, 100);
    }, "transfer accepted incompatible INT8 destination");
    reject([&] {
        UnifiedIndex calibrated(make_meta(QuantMode::INT4, OptBinMode::STANDARD));
        calibrated.add_compatible_packed_record(shard_a, 0, 100);
    }, "transfer accepted calibrated STANDARD mode");
    reject([&] {
        merged.add_compatible_packed_record(shard_a, 999, 100);
    }, "transfer accepted a missing source label");
    reject([&] {
        UnifiedIndex rescore(make_meta(QuantMode::INT4, OptBinMode::PASS, true));
        rescore.add_compatible_packed_record(shard_a, 0, 100);
    }, "transfer accepted destination that would lose FP32 rescoring vectors");

    const std::string path = "packed_transfer.hix";
    require(merged.saveIndex(path), "cannot save packed merged HIX");
    {
        UnifiedIndex reopened(meta);
        require(reopened.loadIndex(path, true), "cannot reopen packed merged HIX");
        require(reopened.getCurrentElementCount() == values.size(),
                "reopened packed graph has wrong population");
        for (size_t i = 0; i < values.size(); ++i) {
            const auto& source = i < 3 ? shard_a : shard_b;
            const size_t source_label = i < 3 ? i : i - 3;
            require(reopened.copy_packed_record(i + 10) ==
                    source.copy_packed_record(source_label),
                    "saved/reopened packed graph changed vector bytes");
        }
        reopened.setEf(50);
        for (size_t i = 0; i < values.size(); ++i) {
            const auto hits = reopened.searchKnnCloserFirst(values[i].data(), 1);
            require(!hits.empty() && hits.front().second == i + 10,
                    "reopened transferred graph failed self-neighbor search");
        }
    }
    fs::remove(path);
}
