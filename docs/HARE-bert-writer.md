# Experimental BertIndex HARE deferred batches

The explicit HARE reader gate passed 38/38 maintainer tests at a1d57eb; the append-only writer and IB comparator fix passed 39/39 at 54a4492. This opt-in route uses the existing append, model-specific batch embedding, chunking, original labels and SentenceStore paths, but stages encoded rows rather than a graph. Build with the existing SCHMATE_ENABLE_HARE_READER and SCHMATE_BUILD_ENERGY_TESTS options. No automatic backend selection or M=0 activation.

A dedicated logical base name owns an initialized ManifestStore at name+".hare" and its existing OBN/source files. All writers of that namespace must cooperate with the durable queue owner; no independent numerical appends or source edits. Normal HNSW construction refuses a dedicated HARE namespace, and its old unlink API cannot remove its source files. A HARE writer refuses a preexisting HIX or FP32 deferred queue.

```cpp
BertIndex writer(embedder, cfg, name,
    BertIndex::HareWriteBatch{code_budget, metadata_budget, "seg-dq-unique"});
writer.remove(existing_committed_label); // clear/recycle that OBN slot
writer.append(text, sid, span);
writer.flush();
// Destroy writer before starting a fresh batch. To resume an interrupted
// pending batch use std::nullopt instead of a new name.
```

HNSW max_elements is not a HARE corpus limit or OBN reservation. A fresh OBN contains only the existing 16-byte header. The retained policy grows exactly to required slots and never shrinks on close; deleted slots remain available for reuse. The mapping still has OS page granularity. Normal HNSW preallocation and destructor shrink behavior are unchanged. Exact per-slot growth may cost remap time; benchmark before optimizing bulk admission. Pending budgets limit the batch only.

## Recycling and recovery

The retained OBN length supplies the label high-water mark. On reopen, cleared slots rebuild the existing free-label queue; a checksum-checked traversal of the immutable metadata companions validates the latest row associated with each occupied slot. This does not open the numerical files. A temporary bitmap records latest matches; the pending-label set is bounded by the current queue. Historical rows preserve the automatic SID high water through unfiltered consolidation. No new persistent label index, identifier or disk format.

remove clears a published slot and makes it eligible for the existing free-label allocator. Repeated removal of a cleared slot is a no-op; an out-of-range label or one still pending publication is refused. Reuse writes source bytes, then a checked encoded queue record, then overwrites the OBN slot. A failure after the queue write but before the slot write poisons the writer; reopening a mismatched queue/OBN fails closed. Earlier admitted chunks survive an ordinary failure. Source bytes may be orphaned. Manifest physical row count can exceed live label count; writer size reports currently live published slots, excluding uncommitted replacements. The label_count is the slot high water. A deletion-only flush syncs source and OBN but need not publish a numerical generation.

The durable queue owner lock is acquired before opening mutable OBN and retained until source and offset handles close, even after flush. Flush checks source flush and OBN sync, verifies pending labels and source byte ranges, then invokes idempotent encoded queue publication. Successful flush finishes the batch. No implicit destructor flush or threshold-triggered rollover. No atomic power-loss transaction with the source store or automatic repair. Committed numerical integrity is checked on pin/diagnostic admission, not by the metadata-only writer scan.

## Capturing source visibility

Merely comparing OBN coordinates is insufficient when a recycled slot receives identical metadata (e.g. an external source). When capturing a new reader during a pending batch, use the batch owner's `capture_hare_view(current_pin, source_visible)` at a safe point, with no concurrent operations on that writer. It verifies the current manifest/root, captures OBN equality and latest-label masks, and suppresses every pending label not yet committed even if its coordinates match the old occupant. A queue already committed but not cleaned up is treated as committed. The source predicate is evaluated during capture; existing readers keep their independent pinned masks. Source provenance, lifetime and a consistent IB source view remain caller responsibilities. A process recovering a pending batch must resume it before using this owner-side capture. External callers constructing SourceView directly must establish equivalent consistency; OBN equality alone is insufficient during recycling. No cross-process automatic reader snapshot protocol yet.

The first writable slice supports clear-and-recycle through remove only. Undelete, bulk graph deletion updates, writable search, graph merges, source-context changes, automatic dispatch, actual IB visibility synchronization and manager/LRU integration remain outstanding. Native regression adds recycled and still-free slot restart, duplicate removal, identical-coordinate pending replacement suppression, deletion-only flush, already-committed recovery, live versus physical row count, historical automatic SID high water, and metadata checksum binding. Native execution pending.
