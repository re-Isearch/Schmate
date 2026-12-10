#include "SentenceStore.hpp"

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

static void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "sentence store regression: " << message << '\n';
        std::exit(1);
    }
}

// Mimics the IB contract: source content is owned by the host and a
// (SID, span) identifies one complete field, not an individual chunk.
class ExternalStore final : public SentenceStore {
public:
    int retrievals = 0;
    std::string_view backend_id() const noexcept override { return "test-external"; }
    bool open(StoreOpenMode) override { return true; }
    void close() override {}
    int64_t append(std::string_view) override { return 0; }
    int64_t append_from(SentenceStore&) override { return 0; }
    std::string get(const OffsetEntry& e) override {
        require(e.sid == 700 && e.span == 20, "wrong external field coordinates");
        ++retrievals;
        return "complete IB field, not a chunk";
    }
    std::string get_source(int64_t sid,
                           const std::vector<OffsetEntry>& chunks) override {
        if (chunks.empty()) return "";
        require(sid == 700, "incorrect source SID");
        for (const auto& entry : chunks)
            require(entry.sid == sid && entry.span == chunks.front().span,
                    "external source must group by SID and span");
        return get(chunks.front());
    }
    size_t size() const override { return 0; }
    void flush() override {}
};

int main() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() /
        ("schmate-sentence-store-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const auto path = dir / "source.txt";

    require(!fs::exists(path), "fixture unexpectedly exists");
    try {
        auto wrong = SentenceStoreFactory::CreateFileStore(
            path.string(), StoreOpenMode::ExistingReadWrite);
        (void)wrong;
        require(false, "existing source opened without backing content");
    } catch (const std::runtime_error&) {
        require(!fs::exists(path), "existing open created a missing source");
    }

    OffsetEntry first{42, 0, 0, 0, 3, 0};
    OffsetEntry second{42, 0, 0, 2, 4, 0};
    {
        auto store = SentenceStoreFactory::CreateFileStore(
            path.string(), StoreOpenMode::Create);
        first.file_start = store->append("alpha beta gamma");
        first.file_end = first.file_start + 16;
        second.file_start = store->append("gamma delta");
        second.file_end = second.file_start + 11;
        store->flush();

        require(store->get_source(42, {second, first}) ==
                    "alpha beta gamma delta",
                "source reconstruction must order and de-overlap chunks");

        // This is an octet store, not a C-string store. A single binary blob
        // must survive append, retrieval, and get_source without interpretation.
        const std::string blob({char(0), char(1), char(0xff), 'x', '\n', char(0)});
        OffsetEntry binary{43, 0, 0, 0, 1, 0};
        binary.file_start = store->append(blob);
        binary.file_end = binary.file_start + static_cast<int64_t>(blob.size());
        require(store->get(binary) == blob, "binary get lost embedded NUL/octet values");
        require(store->get_source(43, {binary}) == blob,
                "single-chunk binary get_source was not byte-exact");

        // Exercise multiple readers and a writer against the SAME buffered
        // FILE* to catch shared seek-position races.
        std::atomic<bool> consistent{true};
        auto reader = [&] {
            for (int i = 0; i < 1500; ++i) {
                if (store->get(first) != "alpha beta gamma" ||
                    store->get(second) != "gamma delta" ||
                    store->get_source(42, {second, first}) !=
                        "alpha beta gamma delta" ||
                    store->get(binary) != blob)
                    consistent.store(false);
            }
        };
        auto writer = [&] {
            for (int i = 0; i < 400; ++i) {
                const auto offset = store->append(blob);
                if (offset < 0) { consistent.store(false); break; }
                OffsetEntry e{44, offset,
                              offset + static_cast<int64_t>(blob.size()),
                              0, 1, 0};
                if (store->get(e) != blob) consistent.store(false);
            }
        };
        std::thread a(reader), b(reader), c(writer);
        a.join(); b.join(); c.join();
        require(consistent.load(), "concurrent reads/appends corrupted octets");

        auto destination = SentenceStoreFactory::CreateFileStore(
            (dir / "merged.txt").string(), StoreOpenMode::Create);
        require(destination->append("prefix") == 0, "destination prefix append");
        const auto shift = destination->append_from(*store);
        require(shift == 6, "append_from returned the wrong initial offset");
        OffsetEntry shifted = binary;
        shifted.file_start += shift;
        shifted.file_end += shift;
        require(destination->get(shifted) == blob,
                "append_from did not copy binary content faithfully");
    }

    {
        auto store = SentenceStoreFactory::CreateFileStore(
            path.string(), StoreOpenMode::ReadOnly);
        require(store->append("forbidden") == -1, "read-only append succeeded");
        require(store->get_source(42, {first, second}) ==
                    "alpha beta gamma delta", "read-only source retrieval failed");
    }

    ExternalStore external;
    const OffsetEntry ib1{700, 0, 0, 0, 10, 20};
    const OffsetEntry ib2{700, 0, 0, 8, 18, 20};
    require(external.get_source(700, {ib1, ib2}) ==
                "complete IB field, not a chunk",
            "external source was not retrieved");
    require(external.retrievals == 1, "one logical source must produce one fetch");

    // Read-only offset inspection must not create, truncate, or rewrite
    // the offset sidecar, including during destruction.
    const auto offset_path = dir / "source.obn";
    {
        OffsetFile offsets(offset_path.string(), 4);
        require(!offsets.has_entries(),
                "newly allocated offsets must be recognized as virgin");
        offsets.set(1, first);
        require(offsets.has_entries(),
                "populated offsets must require an existing source backend");
    }
    const auto size_before = fs::file_size(offset_path);
    {
        OffsetFile offsets(offset_path.string(), 4, true);
        require(offsets.has_entries(),
                "read-only preflight did not find populated offsets");
        require(offsets.get(1).sid == 42, "read-only offsets not accessible");
        try {
            offsets.set(1, second);
            require(false, "write succeeded on read-only offsets");
        } catch (const std::logic_error&) {}
    }
    require(fs::file_size(offset_path) == size_before,
            "read-only offset inspection resized the file");
    try {
        OffsetFile missing((dir / "missing.obn").string(), 4, true);
        require(false, "read-only open created missing offsets");
    } catch (const std::runtime_error&) {
        require(!fs::exists(dir / "missing.obn"),
                "missing read-only offsets were created");
    }

    fs::remove_all(dir);
    std::cout << "Sentence-store regressions passed\n";
}
