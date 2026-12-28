# Experimental append-only BertIndex HARE batch

The explicit HARE reader gate passed 38/38 maintainer tests at a1d57eb. The next opt-in slice uses the existing append, model-specific batch embedding, chunking, original labels and SentenceStore paths, but stages encoded rows rather than a graph. Build with the existing SCHMATE_ENABLE_HARE_READER and SCHMATE_BUILD_ENERGY_TESTS options. No automatic backend selection or M=0 activation.

A dedicated logical base name owns an initialized ManifestStore at name+".hare" and its existing OBN/source files. The first writer assumes an append-only namespace from creation: labels 0..N-1, common source/model provenance, no deletion, label recycling or independent append writers. Normal HNSW construction refuses a dedicated HARE namespace, and its old unlink API cannot remove its source files. A HARE writer refuses a preexisting HIX or FP32 deferred queue.

```cpp
// Explicit initialization of a fresh manifest root, not a migration.
BertIndex writer(embedder, cfg, name,
    BertIndex::HareWriteBatch{code_budget, metadata_budget, "seg-dq-unique"});
writer.append(text, sid, span);
writer.flush();
// Destroy writer before starting a fresh batch. To resume an interrupted
// pending batch use std::nullopt instead of a new name.
```

HNSW max_elements is **not** a HARE corpus limit or OBN reservation. A fresh OBN contains only the existing 16-byte header. In the retained policy, each growth extends to the required slot count; the file is never shrunk on close. Normal HNSW preallocation, over-allocation on growth and destructor shrink behavior are unchanged. The physical mapping still has the operating system's page granularity. Exact per-slot growth may cost remap time; benchmark before optimizing bulk admission. A failed append can leave an unused zero slot or orphan source bytes, intentionally not truncated. The code and metadata budgets bound the current pending batch only.

The durable queue owner lock is acquired before opening the writable OBN and retained until source and offset handles close, even after flush. Existing manifest row counts and contiguous populated OBN slots establish the append label high-water mark without opening the committed numerical corpus. Pending records are checked against the exact OBN entries on open and again before publication. Standalone pending source byte ranges must exist. Model and source provenance of the existing committed corpus is caller-established; this is not a migration or general recovery of arbitrary historical/recycled slots.

Flush checks the existing source flush and OBN mapping sync, then invokes encoded queue publication. Its fixed batch name preserves idempotent manifest recovery. Flush finishes the batch; no implicit destructor flush or threshold-triggered batch rollover. Source and OBN updates are not an atomic transaction with the disk queue: a process interruption between their writes can leave a mismatch that fails closed and needs repair/rebuild. No power-loss guarantee or automatic source repair. Ordinary failed queue append attempts to clear its new slot; already admitted chunks remain. The writer supports text and existing raw FP32 input parsing. It does not search, delete, recycle labels, clear, change source context, or participate in graph-specific merges. Use the existing explicit read-only route with a consistent source view for search. Actual IB integration, persistent source deletion/undelete, manager/LRU integration and automatic dispatch remain outstanding.

Native regression checks an exact-sized OBN at 500,000 configured HNSW capacity, appends beyond a deliberately tiny HNSW maximum, existing chunking and E5 prefixes, restart of encoded pending rows, batch limits, owner lifetime, old mmap readers, new batch continuation, public retrieval and fail-closed pending/OBN mismatch. Native execution pending.
