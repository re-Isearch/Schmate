# Experimental HARE encoded disk queue v2

The volatile DeferredAppend is a separate adapter and also preserves explicit original labels. DurableAppend is a separate POSIX, single-pending-batch adapter for encoded-on-arrival disk staging. It needs no existing numerical bundle to encode or stage a row. One permanent .hare-deferred.lock inode (nonblocking exclusive flock) protects the queue owner; readers and ordinary manifest appends do not take it. Never unlink the lock file. The stable root and all writers must cooperate. Process exit closes descriptors and releases the lock.

## Queue format and admission

The caller supplies a fresh, never-reused seg-dq-* batch name, or resumes the single existing pending file without a name. Reserved names use the existing manifest ASCII grammar. The queue is .hare-pending-<batch-name> in the same index directory. A new header is written and synced in a temporary sibling before rename. No automatic cleanup of process-death staging leftovers.

The 64-byte header is explicit LE: HAREQUE2 magic (0, 8 bytes), version 2 (8, u32), header length 64 (12, u32), D (16, u32), R (20, u32), seed (24, u32), reserved zero (28, u32), native RDH2/DBQ1 encoded row width (32, u64), complete record width (40, u64), FNV-1a-64 of batch name bytes (48, u64), FNV-1a-64 of header bytes 0..55 (56, u64). Native code records require LE IEEE binary32 hosts, the existing seeded Hadamard transform and fixed squared-L2 codec. Each row has the full native encoded code (including both markers), 44 explicit LE metadata bytes in HAREOFF2 field order (36 OffsetEntry bytes followed by original label u64), and an eight-byte FNV-1a-64 checksum over header checksum (LE u64), zero-based ordinal (LE u64), and the code and metadata bytes. No native struct dumps, row count updates or FP32 corpus. D1024/R6 uses 920+44+8=972 bytes per staged row, excluding the fixed header.

Opening verifies the header, file type and length, separate code/metadata budgets, and every record's checksum, markers and factors. A torn record or corrupt queue fails closed; no silent truncation on recovery. A process killed during a record write may leave such a torn record and require explicit repair/rebuild. Ordinary failed writes attempt rollback to the last complete row; rollback failure poisons the instance. Append success means complete OS writes, not per-row fsync. Call sync() for an explicit file fsync; flush also syncs. Pending disk payload is streamed using one record scratch, but flush builds an owning encoded representation under the supplied budgets.

## Publish and recover

```cpp
// Existing initialized manifest, one queue owner per root.
DurableAppend queue(root, code_budget, metadata_budget, "seg-dq-unique");
queue.append(embedding, label, offset_entry);
queue.sync();
// Caller flushes its existing source store before publishing.
queue.flush();
// After process exit with pending data: omit the new batch name.
DurableAppend resumed(root, code_budget, metadata_budget);
resumed.flush();
```

Flush reads encoded records without re-quantization, packs a bound immutable bundle under the fixed batch name, and admits it via the existing manifest writer lock. If the bundle already exists, full validation and exact numerical payload/all metadata field and original label comparison against the replayed queue are required. The batch is sealed while publication is attempted; a previously completed bundle seals a recovered queue. commit_pending is an internal cooperating-writer operation: it admits the bundle, confirms the regular pending file under the writer lock, and either publishes the descriptor or acknowledges the identical existing active descriptor. An unrelated same-name bundle fails closed.

A pending file is removed only after manifest commit. replace_prefix refuses to retire any consumed durable segment while its pending pathname exists. This retains commit evidence across death between manifest publication and queue cleanup; recovery does not append twice even if another ordinary append has occurred. After cleanup, normal unfiltered consolidation resumes. The reserved seg-dq-* namespace cannot be used by ordinary append or as a consolidation destination. Caller must never reuse retired names or independently delete active pending files. No persistent historical transaction registry or automatic orphan cleanup.

A successful flush finishes the object; create a fresh batch next. Destructor closes descriptors only. No implicit publication. Failed cleanup leaves a retryable pending batch, not a reason to append its rows again under a fresh name. The ordinary volatile adapter retains its separate fresh-name retry contract.

## Limits

Process-recovery protocol for cooperating POSIX processes; **not** a power-loss-safe source transaction. No directory fsync, atomic coordination with IB or standalone sentence files, automatic torn-record repair, historical deduplication, filtered-merge publication, or production BertIndex/LRU integration. Source authority, coordinate validity and model provenance remain with the caller. The manifest and numerical snapshot formats are unchanged. The bound metadata companion is v2. Earlier experimental queues and companions are rejected, not assigned guessed labels. Rebuild them with known labels. Writers must preserve publication order for successive admissions of any one recyclable label. Native gate covers restart, budgets, exact encoded bytes and offset association, both interrupted publication boundaries (reconstructed state fixtures), pending-segment retirement guard, corruption rejection and an actual child process exit with synced queued rows. Native execution pending.

## Read-only captured prefix

DurableAppend::pin_pending_prefix captures the checked header and complete record count on a retained read-only descriptor. Call under the cooperating source shared lock, capture the associated OBN state under the same lock, and validate the manifest before releasing it. Complete records are append-only under the existing queue contract; later appends, suffix rollback, commit/unlink and a subsequent batch cannot change the captured prefix. PendingPrefix::visit checks every record using the same checksum, native codec and metadata validation as inspect_pending. It reads only the captured count, not the later file length. Treat effects as provisional until full validation succeeds. No owner lock, no whole queue buffer, no skipping corruption checks. A captured descriptor may keep an unlinked file's storage alive until destruction. External rewrite/truncate remains unsupported. The original inspect_pending wrapper still provides a single checked visit. Regression covers old prefix after appends, publication/unlink, new batch, budget rejection and corrupt records after header admission. Native execution pending.

PendingPrefix::visit now reads complete record-aligned blocks, using at most 64 KiB of scratch (or one record if wider). The captured row count still bounds every read. A common per-record validator is shared with the existing writer/recovery single-record path; absolute row ordinal, record checksum, native codec and host label checks are unchanged. Callback effects remain provisional until the whole scan succeeds. Regression exercises multiple full blocks, a partial last block, later appends, unlink and corruption at both a later block boundary and the last record. No file-format, lock, budget or publication changes. Native execution pending.
