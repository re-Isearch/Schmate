#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "FileStreamCache.hpp"
#include "OffsetFile.hpp"

// "Create" is allowed only for a new index. Opening an existing index must
// never silently manufacture an empty replacement for its source content.
enum class StoreOpenMode {
    ReadOnly,
    ExistingReadWrite,
    Create
};

class SentenceStore {
public:
    virtual ~SentenceStore() = default;

    // Storage identity is independent of the opaque backend context. In
    // particular, a path or a non-null void* is not a backend identifier.
    virtual std::string_view backend_id() const noexcept = 0;

    // The factory supplies the backend-specific location/context. Open modes
    // are common, but a source need not be a file.
    virtual bool open(StoreOpenMode mode) = 0;
    virtual void close() = 0;

    // A standalone store writes chunks; an externally owned store (such as
    // re-Isearch) may intentionally leave these writes to its owner.
    virtual int64_t append(std::string_view text) = 0;
    virtual int64_t append_from(SentenceStore& source) = 0;

    // Content associated with one indexed entry. For IB this may already be
    // the complete field, whereas a file store returns just one chunk.
    virtual std::string get(const OffsetEntry& e) = 0;

    // Retrieval output policy, independent of storage ownership. A
    // coordinate-based host such as IB resolves and presents its own
    // hits; it needs no passage bytes during numerical search. Other
    // backends retain the existing text-bearing result contract.
    virtual bool include_search_text() const noexcept { return true; }

    // True means the result may be emitted. In coordinate-only mode
    // deliberately empty text is valid, and get() is never called.
    // Text-bearing mode retains the existing empty-read omission rule.
    // Explicit get()/get_source() are unaffected by this policy.
    bool populate_search_text(const OffsetEntry& e,std::string& text) {
        if (!include_search_text()) {
            text.clear();
            return true;
        }
        text=get(e);
        return !text.empty();
    }

    // Retrieve the complete logical source ONCE, irrespective of how many
    // vector labels were created from it. The caller collects entries for the
    // same logical source (and, for IB, the same field coordinates).
    virtual std::string get_source(
        int64_t sid, const std::vector<OffsetEntry>& chunks) = 0;

    virtual size_t size() const = 0;
    virtual void flush() = 0;
};

class FileSentenceStore : public SentenceStore {
private:
    FILE* fd = nullptr;
    std::string path;
    bool read_only = false;
    // Serializes the shared FILE* position, buffered I/O, and lifecycle.
    mutable std::mutex io_mutex;

    void close_unlocked() noexcept {
        if (fd) {
            if (!read_only) std::fflush(fd);
            std::fclose(fd);
        }
        fd = nullptr;
    }

    std::string get_unlocked(off_t start, off_t end) {
        if (!fd || start < 0 || end <= start) return "";
        size_t len = static_cast<size_t>(end - start);
        std::string res(len, '\0');
        if (std::fseek(fd, start, SEEK_SET) != 0) return "";
        size_t read_bytes = std::fread(res.data(), 1, len, fd);
        res.resize(read_bytes);
        return res;
    }

public:
    FileSentenceStore() = default;

    explicit FileSentenceStore(
        const std::string& filepath,
        StoreOpenMode mode = StoreOpenMode::Create) : path(filepath) {
        if (!open(mode))
            throw std::runtime_error("Failed to open sentence store: " + path);
    }

    ~FileSentenceStore() override { close(); }

    std::string_view backend_id() const noexcept override { return "file"; }

    bool open(StoreOpenMode mode) override {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (path.empty()) return false;
        close_unlocked();
        // Crucially, only Create can create a missing source. Existing HIX
        // files without a local sentence store must be rejected.
        const char* fopen_mode =
            mode == StoreOpenMode::ReadOnly ? "rb" :
            mode == StoreOpenMode::ExistingReadWrite ? "r+b" : "a+b";
        fd = schmate_util::fopen_high(path.c_str(), fopen_mode);
        read_only = (mode == StoreOpenMode::ReadOnly);
        return fd != nullptr;
    }

    void close() override {
        std::lock_guard<std::mutex> lock(io_mutex);
        close_unlocked();
        // Never unlink an empty source on close. It may belong to a valid
        // standalone index with zero vectors.
    }

    int64_t append(std::string_view text) override {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!fd || read_only) return -1;
        std::fseek(fd, 0, SEEK_END);
        int64_t start_pos = std::ftell(fd);
        if (start_pos < 0 ||
            std::fwrite(text.data(), 1, text.size(), fd) != text.size())
            return -1;
        return start_pos;
    }

    // These are byte-exact reads; std::string is a length-bearing octet buffer.
    std::string get(off_t start, off_t end) {
        std::lock_guard<std::mutex> lock(io_mutex);
        return get_unlocked(start, end);
    }

    std::string get(const OffsetEntry& e) override {
        std::lock_guard<std::mutex> lock(io_mutex);
        return get_unlocked(e.file_start, e.file_end);
    }

    std::string get_source(
        int64_t sid, const std::vector<OffsetEntry>& chunks) override {
        if (chunks.empty()) return "";

        std::vector<OffsetEntry> sorted = chunks;
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const OffsetEntry& a, const OffsetEntry& b) {
                             return a.start_tok < b.start_tok;
                         });

        // Keep all chunk reads on one consistent FILE* stream snapshot.
        std::lock_guard<std::mutex> lock(io_mutex);
        std::string result;
        size_t last_end = 0;
        for (const auto& entry : sorted) {
            if (entry.sid != sid)
                throw std::invalid_argument("Mixed SIDs in FileSentenceStore::get_source");

            std::string chunk = get_unlocked(entry.file_start, entry.file_end);
            if (chunk.empty())
                throw std::runtime_error("Missing sentence chunk for SID " +
                                         std::to_string(sid));

            if (result.empty()) {
                result = std::move(chunk);
            } else {
                // This is a TEXT reconstruction policy for overlapping chunks,
                // not a general binary-blob join. A single stored chunk is
                // always returned byte-exact, including embedded NULs.
                // Token-position overlap is removed by scanning spaces.
                size_t overlap =
                    last_end > entry.start_tok ? last_end - entry.start_tok : 0;
                size_t skip_chars = 0;
                for (size_t i = 0; i < overlap && skip_chars < chunk.size(); ++i) {
                    auto pos = chunk.find(' ', skip_chars);
                    skip_chars = pos == std::string::npos ? chunk.size() : pos + 1;
                }
                if (skip_chars < chunk.size()) {
                    if (!result.empty()) result += " ";
                    result += chunk.substr(skip_chars);
                }
            }
            last_end = entry.end_tok;
        }
        return result;
    }

    int64_t append_from(SentenceStore& source) override {
        auto* src_ptr = dynamic_cast<FileSentenceStore*>(&source);
        if (!src_ptr || src_ptr == this)
            throw std::runtime_error("Invalid source store during merge");
        // Lock both stores without deadlock, even when two merges run opposite ways.
        std::scoped_lock lock(io_mutex, src_ptr->io_mutex);
        if (!src_ptr->fd || !fd || read_only)
            throw std::runtime_error("Incompatible or read-only sentence store during merge");
        if (!src_ptr->read_only && std::fflush(src_ptr->fd) != 0)
            throw std::runtime_error("Cannot flush source before merge");

        std::fseek(fd, 0, SEEK_END);
        int64_t start_offset = std::ftell(fd);
        if (start_offset < 0 || std::fseek(src_ptr->fd, 0, SEEK_SET) != 0)
            throw std::runtime_error("Cannot seek during sentence-store merge");

        std::vector<char> buffer(1024 * 1024);
        size_t bytes_read;
        while ((bytes_read = std::fread(buffer.data(), 1, buffer.size(), src_ptr->fd)) > 0) {
            if (std::fwrite(buffer.data(), 1, bytes_read, fd) != bytes_read)
                throw std::runtime_error("Critical write failure during shard merge");
        }
        if (std::ferror(src_ptr->fd))
            throw std::runtime_error("Critical read failure during shard merge");

        if (std::fflush(fd) != 0)
            throw std::runtime_error("Cannot flush merged destination");
        return start_offset;
    }

    size_t size() const override {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!fd || std::fseek(fd, 0, SEEK_END) != 0) return 0;
        const auto pos = std::ftell(fd);
        return pos < 0 ? 0 : static_cast<size_t>(pos);
    }

    void flush() override {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (fd && !read_only && std::fflush(fd) != 0)
            throw std::runtime_error("Cannot flush sentence store");
    }
};

// The factory owns backend selection; BertIndex must not infer storage from
// the existence of a ".txt" file. The opaque context remains backend-owned.
// A persisted backend identifier can be added separately for new HIX formats.
class SentenceStoreFactory {
public:
    static std::unique_ptr<SentenceStore> CreateFileStore(
        const std::string& path, StoreOpenMode mode = StoreOpenMode::Create) {
        return std::make_unique<FileSentenceStore>(path, mode);
    }

    static std::unique_ptr<SentenceStore> CreateBridgeStore(void* parent);

    static std::unique_ptr<SentenceStore> Create(
        const std::string& uri, void* parent = nullptr,
        StoreOpenMode mode = StoreOpenMode::Create) {
        if (!parent) return CreateFileStore(uri, mode);

        auto store = CreateBridgeStore(parent);
        if (!store || !store->open(mode))
            throw std::runtime_error("Cannot open external sentence-store backend");
        return store;
    }
};
