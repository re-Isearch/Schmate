#pragma once
// Experimental process-recoverable encoded disk staging.
#include "hare_manifest.h"
#include <functional>

namespace hnswlib::hare {

// One pending disk batch per index root. The permanent deferred lock
// excludes other durable queue owners (not ordinary readers/appends).
// A new_name creates a fresh, never-reused seg-dq-* batch; nullopt resumes
// the existing pending batch, discovered by its filename.
// Each append writes a complete encoded record, original label and OffsetEntry.
// sync() explicitly fsyncs the queue; flush syncs before publication.
// No per-row fsync, power-loss transaction or source-store durability.
class DurableAppend {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    enum class OpenMode { Explicit, ResumeOrCreate };
    DurableAppend(const std::filesystem::path& root,size_t max_staged_bytes,
                  size_t max_metadata_bytes,
                  std::optional<std::string> new_name=std::nullopt,
                  bool retain_owner_lock=false,
                  OpenMode mode=OpenMode::Explicit);
    ~DurableAppend();
    DurableAppend(const DurableAppend&)=delete;
    DurableAppend& operator=(const DurableAppend&)=delete;

    const std::string& name() const noexcept;
    IndexSpec spec() const noexcept;
    size_t size() const noexcept;
    size_t staged_bytes() const noexcept;
    size_t staged_metadata_bytes() const noexcept;
    bool can_append() const noexcept;
    size_t remaining_rows() const noexcept;
    size_t batch_capacity() const noexcept;
    // After a successful flush, a retained owner can create a new batch
    // without releasing its lock or rebuilding its encoder. Caller
    // serializes the operation with source-state capture.
    void begin_next();
    // Checked streaming visit of the pending label/offset pairs, without
    // building a corpus. No reentrant queue operations in the callback.
    void visit_pending(const std::function<void(size_t,const OffsetEntry&)>& visit);

    // Pin the current complete pending prefix by read-only descriptor,
    // validated header, and captured row count. The caller must hold
    // source SH while pinning and capturing the associated OBN state.
    // Once pinned, the complete records in this prefix are immutable:
    // cooperating writers append only beyond it, roll back only their
    // failed suffix write, and unlink rather than rewrite on flush.
    // visit() can therefore check the prefix after source SH is released,
    // even after publication, unlink and creation of a new queue.
    // No deferred owner lock, no mapping, no copy of the encoded corpus.
    // The caller must validate its manifest at the capture boundary.
    class PendingPrefix {
        struct Impl;
        std::unique_ptr<Impl> impl_;
        friend class DurableAppend;
        explicit PendingPrefix(std::unique_ptr<Impl> impl);
    public:
        ~PendingPrefix();
        PendingPrefix(const PendingPrefix&)=delete;
        PendingPrefix& operator=(const PendingPrefix&)=delete;
        const std::string& name() const noexcept;
        size_t size() const noexcept;
        // Full existing per-record validation; visitor effects remain
        // provisional until the entire visit succeeds. No external
        // in-place edits or truncation of the captured prefix supported.
        void visit(const std::function<void(size_t,const OffsetEntry&)>& visit) const;
    };
    static std::unique_ptr<const PendingPrefix> pin_pending_prefix(
        const std::filesystem::path& root,IndexSpec spec,
        size_t max_staged_bytes,size_t max_metadata_bytes);

    // Independent read-only inspection; no deferred owner lock, no queue
    // creation or mutation. Caller must hold the cooperating source-state
    // shared lock so records cannot be appended while inspected. Queue
    // publication/cleanup may still complete; caller checks the manifest
    // again before accepting a captured view. A disappearing queue can
    // produce a retryable open error. Visitor effects remain provisional.
    static std::optional<std::string> inspect_pending(
        const std::filesystem::path& root,IndexSpec spec,
        size_t max_staged_bytes,size_t max_metadata_bytes,
        const std::function<void(size_t,const OffsetEntry&)>& visit);
    void append(std::span<const float> row,size_t label,const OffsetEntry& offset);

    // One opaque, owned encoded row; no pending record, label allocation,
    // revision change or source write. The serialized queue owner may
    // prepare it before taking the source-state exclusive lock, then
    // append it under that lock with its actual label and coordinates.
    // Preparation uses the existing codec; only same-spec rows may be
    // appended. Extra scratch is one native code per prepared row.
    class PreparedRow {
        friend class DurableAppend;
        IndexSpec spec_;
        std::vector<uint8_t> code_;
        PreparedRow(IndexSpec spec,size_t width) : spec_(spec),code_(width) {}
    public:
        PreparedRow(const PreparedRow&)=delete;
        PreparedRow& operator=(const PreparedRow&)=delete;
        PreparedRow(PreparedRow&&) noexcept=default;
        PreparedRow& operator=(PreparedRow&&) noexcept=default;
    };
    PreparedRow prepare_row(std::span<const float> row);
    // Recheck queue state/capacity at commit. A prepared row may be
    // reused with another label, but cannot bypass normal write checks.
    void append_prepared(const PreparedRow& row,size_t label,const OffsetEntry& offset);
    void sync();

    // Caller flushes the existing source store first. Replay encoded
    // records (no FP32 re-encoding), publish or verify the fixed bundle,
    // then commit its descriptor idempotently. Keep pending file until
    // commit succeeds. A committed pending segment cannot be consolidated
    // away by cooperating ManifestStore writers. Ordinary failure permits
    // same-name retry; a conflicting/corrupt bundle fails closed.
    // Empty flush closes the empty queue and returns nullopt.
    // Successful flush finishes this object. Create a fresh batch next.
    // retain_owner_lock keeps the owner lock until destruction, allowing
    // an integrating writer to close its OBN/source handles before release.
    std::optional<SegmentManifest> flush(
        ValidationPolicy validation=ValidationPolicy::Structural);

    // Destruction closes descriptors only. No implicit flush or deletion.
    // Reopen validates every record; a torn or corrupt queue is rejected,
    // never silently shortened. Budgets cover logical code/metadata bytes,
    // not disk framing, allocator capacity or owning flush peak RSS.
};

} // namespace hnswlib::hare
