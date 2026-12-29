#pragma once
// Experimental POSIX active segment list. No source or visibility transaction.
#include "hare_bound_segment.h"
#include <optional>
#include <mutex>
#include <string>

namespace hnswlib::hare {

struct ManifestEntry {
    std::string name; // unique, immutable bundle directory basename
    size_t rows;
    uint64_t numerical_checksum;
    uint64_t metadata_checksum;
    bool operator==(const ManifestEntry&) const = default;
};

struct SegmentManifest {
    IndexSpec spec;
    uint64_t generation;
    std::vector<ManifestEntry> entries;
};

// A pin owns all mappings and copied metadata selected by ONE manifest.
// Physical segment positions refer to this pin only. Empty list is valid;
// callers handle an empty generation without invoking segmented search.
class PinnedGeneration {
    const std::filesystem::path root_;
    const SegmentManifest manifest_;
    const ResidencyPolicy residency_;
    const ValidationPolicy validation_;
    const std::vector<std::shared_ptr<const BoundSegment>> owners_;
    std::vector<const BoundSegment*> segments_;
    // Immutable latest-incarnation selection, independent of mutable
    // OBN state, pending suppression, and caller visibility predicates.
    // Computed at most once per admitted pin, on demand.
    mutable std::once_flag latest_label_once_;
    mutable std::vector<std::vector<uint64_t>> latest_label_words_;
    friend class ManifestStore;
    PinnedGeneration(std::filesystem::path root,SegmentManifest manifest,
                     ResidencyPolicy residency,ValidationPolicy validation,
                     std::vector<std::shared_ptr<const BoundSegment>> owners);
public:
    PinnedGeneration(const PinnedGeneration&) = delete;
    PinnedGeneration& operator=(const PinnedGeneration&) = delete;
    const std::filesystem::path& root() const noexcept { return root_; }
    const SegmentManifest& manifest() const noexcept { return manifest_; }
    std::span<const BoundSegment* const> segments() const noexcept { return segments_; }
    // Thread-safe lazy construction. The returned words are owned by
    // this pin and never changed. Copy before applying source visibility.
    const std::vector<std::vector<uint64_t>>& latest_label_masks() const;
};

// One trusted, stable directory per numerical index. All cooperating
// writers use the same permanent .hare-writer.lock inode; never unlink it.
// Bundle names must be globally unique within this root, never recycled or
// reintroduced after retirement. No garbage collection: keep retired
// bundles until no reader can still be opening their old manifest.
// The caller establishes common model, preprocessing and source provenance.
class ManifestStore {
    const std::filesystem::path root_;
    PinnedGeneration pin_impl(size_t max_payload_bytes,size_t max_metadata_bytes,
        ResidencyPolicy residency,ValidationPolicy validation,
        const PinnedGeneration* previous) const;
public:
    explicit ManifestStore(const std::filesystem::path& root);
    // Explicit creation of an empty generation (number 1). Existing or
    // malformed manifests are not treated as an empty index.
    SegmentManifest initialize(IndexSpec spec) const;
    // Lock-free read of a single immutable manifest inode.
    SegmentManifest read() const;

    // Traverse the given manifest's checked label/offset companions in
    // admission order, without mapping numerical files. As with pin,
    // the caller retains referenced immutable bundles during traversal.
    // All callback effects are provisional until this call returns.
    void visit_metadata(const SegmentManifest& manifest,
        const std::function<void(size_t,const OffsetEntry&)>& visit) const;

    // Admit the already published bundle outside the writer lock, then
    // reread the current manifest under flock and append its descriptor.
    // Budget limits admission of this new bundle, not the whole index.
    // No implicit retry of a logically repeated append after retirement.
    SegmentManifest append(const std::string& name,size_t max_payload_bytes,
                           size_t max_metadata_bytes) const;

    // Validate the fresh name/codec before writing the immutable bundle,
    // then append its descriptor. No existing segment is opened. Failure
    // before manifest commit may leave an inactive completed bundle;
    // callers retain staged data and retry using a NEW unique name.
    SegmentManifest publish_append(const std::string& name,const BoundSegment& segment,
        ValidationPolicy validation=ValidationPolicy::Structural) const;

    // Internal durable-queue commit, under the manifest lock. A regular
    // pending file for this reserved batch name must exist. If the exact
    // admitted bundle is already active, return the current generation
    // without duplicating it. Only the durable queue owner may call this
    // after proving the bundle matches the queue.
    SegmentManifest commit_pending(const std::string& name,size_t max_payload_bytes,
                                   size_t max_metadata_bytes) const;

    // Publish an unfiltered consolidation of the first prefix_count
    // entries of base, previously read from THIS store. Caller built and
    // published the replacement outside the lock. Its row count must
    // equal the consumed prefix's row count.
    // Under flock, replace exactly the unchanged prefix and preserve the
    // CURRENT suffix (including appends made during consolidation).
    // Return nullopt on a stale prefix or a consumed durable segment
    // whose pending queue is still present, with no manifest update.
    // Caller must ensure the replacement is the actual ordered merge.
    // Filtered consolidation requires additional visibility coordination.
    std::optional<SegmentManifest> replace_prefix(
        const SegmentManifest& base,size_t prefix_count,const std::string& name,
        size_t max_payload_bytes,size_t max_metadata_bytes) const;

    // Read one manifest then admit every bundle without a writer lock.
    // Verify row count, codec and both stored companion identities.
    // Budgets are aggregate encoded and serialized metadata payload bytes.
    // No directory removal/reuse while this operation can open old names.
    PinnedGeneration pin(size_t max_payload_bytes,size_t max_metadata_bytes,
                         ResidencyPolicy residency=ResidencyPolicy::LockCoarse,
                         ValidationPolicy validation=ValidationPolicy::Structural) const;

    // Read one manifest, reuse exact immutable bundle descriptors from a
    // previous pin of this same root, and admit only new descriptors.
    // Inherit the previous residency/validation policy; use a fresh pin
    // for a changed policy or an explicit full revalidation. Both pins
    // remain independently valid, and budgets still cover ALL live rows.
    // A changed identity under a reused name or generation rollback fails.
    // Trust the existing immutability contract; reused mappings are not
    // reopened or revalidated against their pathnames.
    PinnedGeneration refresh(const PinnedGeneration& previous,
        size_t max_payload_bytes,size_t max_metadata_bytes) const;
};

} // namespace hnswlib::hare
