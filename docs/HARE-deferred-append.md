# Experimental encoded-on-arrival append

`EncodedBatchBuilder` reuses one existing seeded Hadamard dense codec to encode each incoming FP32 row at append. It stores native encoded coarse prefixes and residual suffixes, never the source FP32 corpus. Build packs the prefixes into the unchanged T16 representation and copies residuals into an owning MemoryIndex; no second quantization. Build preserves staging for failure/retry. Clear releases the staged arrays, retaining the codec and one-row scratch.

The staging budget counts logical encoded bytes, including the two 32-bit prefix markers per row (920 bytes at D1024/R6, versus 912 in the final snapshot). It does not bound vector capacity, transient allocation, codec scratch, peak RSS or the second owning representation during flush.

```cpp
// Existing initialized manifest, one pending writer object.
DeferredAppend batch(root, staged_code_budget, metadata_budget);
batch.append(embedding, label, offset_entry);
// Caller flushes its existing source store before publication.
batch.flush("seg-fresh-unique-name");
```

`DeferredAppend` keeps existing labels and OffsetEntry values with the corresponding encoded rows. An append adds all three (code, label, offset) or none. Separate metadata budget counts the serialized 44-byte label and offset fields, not the padded native in-memory representation. The caller preserves admission order for successive incarnations of the same label and decides when to flush (capacity, existing flush policy, eviction or explicit finalization); no automatic threshold, scheduling, source-store or deletion logic is introduced.

Flush constructs a bound immutable segment from the pending batch, stages/publishes it using the existing bundle helper, then appends the checked descriptor via the short manifest writer lock. No earlier numerical bundle needs to be opened or rewritten. Empty flush is a no-op. On success the pending arrays are released. On ordinary failure the pending rows remain available; an inactive completed bundle may remain if publication succeeded but manifest update failed. Retry with a fresh unique name. No implicit retry, deduplication, historical name registry or automatic orphan cleanup.

This is single-writer, **volatile** staging, not a replacement for BertIndex's existing on-disk deferred queue. The caller must successfully flush before eviction or destruction. No implicit destructor flush, process-crash replay, source-store transaction, directory fsync, filtered-merge publication or change to production configuration/HNSW/HIX/OBN/IB. Durability/recovery and LRU integration are later work.

The native gate adds 140 same-build canonical snapshot byte comparisons across dimensions, residual depths and T16 tails, ownership/clear/reuse and rejected input tests, multiple flushes, separate budgets, retry after existing-name and manifest commit failure, concurrent batch publication, and pinned-reader lifetime. Native execution pending.
