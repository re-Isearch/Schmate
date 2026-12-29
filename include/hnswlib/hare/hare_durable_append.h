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
