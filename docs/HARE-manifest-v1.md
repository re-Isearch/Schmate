# Experimental HARE active manifest v1

A trusted, stable index directory holds one `active.hman`, a permanent `.hare-writer.lock`, and uniquely named immutable [bound bundles](HARE-bound-bundle-v2.md) (`seg-*`). The manifest identifies a numerical generation, not a document ID or a source/visibility transaction. The numerical snapshot is unchanged; bound metadata v2 preserves original labels. Aggregate metadata payload budgets use 44 bytes/row. The manifest format itself is unchanged.

## Binary contract

All integers are little endian, no native struct dumps. The fixed 64-byte header has magic HAREMAN1 (0, 8 bytes), version 1 (8, u32), header length 64 (12, u32), dimension (16, u32), residual bits (20, u32), transform seed (24, u32), reserved zero (28, u32), generation (32, u64), entry count (40, u64), entry payload bytes (48, u64), reserved zero (56, u64). Generation starts at 1; wrap is rejected.

Each ordered entry has a 32-byte fixed prefix: name length (0, u32), reserved zero (4, u32), row count (8, u64), stored numerical FNV-1a-64 checksum (16, u64), verified metadata FNV-1a-64 checksum (24, u64). Exactly name-length ASCII bytes follow (no terminator). Names begin with seg- and have 5..128 characters from ASCII letters, digits, dot, underscore and hyphen. Entry count is bounded at 16384, names must be distinct, aggregate row count must fit size_t. The final eight-byte FNV-1a-64 trailer hashes header and all entries. No trailing bytes. These checks are accidental-corruption detection, not authentication.

## Writer and reader contract

```cpp
ManifestStore store(root);
store.initialize(spec); // explicit creation only, empty generation
// Publish a unique bound bundle outside the manifest writer lock.
segment.publish_bundle(root / "seg-a");
store.append("seg-a", vector_budget, metadata_budget);
auto pin = store.pin(total_vector_budget, total_metadata_budget);
```

Append admits a completed bundle outside the lock, then takes an exclusive kernel flock on an independently opened descriptor of the permanent regular lock file, rereads the current manifest, appends the checked descriptor, and publishes a new manifest with an incremented generation. A fresh owner-only sibling file is written, synced, closed and atomically renamed over active.hman. Only the small manifest update holds the lock. Never unlink the lock file; process exit releases the lock when all descriptor references are closed. No PID-based liveness decisions. All writers must cooperate; no protection against noncooperating edits. The trusted root must not be renamed or replaced while in use.

Readers open one immutable manifest inode without taking the writer lock, then pin its bundles, checking row counts, common codec and both companion checksums. Metadata is fully checked; numerical Structural admission compares the actual mapped trailer but does not verify its contents (Full is explicit). Aggregate vector and metadata payload budgets exclude headers, scratch and other resident memory. A pin owns its immutable segments. An empty manifest produces an empty pin; callers handle empty results without invoking segmented search.

## Consolidation interleaving

A caller pins a base list and builds an **unfiltered**, ordered prefix merge outside the writer lock. Publish the replacement as a fresh unique bundle, then call replace_prefix(base, prefix_count, new_name, budgets). Under the lock, compare the actual descriptors of the base prefix with the current prefix. On match, replace that prefix and retain the current suffix. For example, A+B merged while C arrives publishes AB+C. A stale prefix returns nullopt without changing the manifest. The replacement must match codec and consumed row count; the caller establishes that its contents are the actual ordered merge. No automatic replay, deduplication or filtered consolidation publication. Filtered compaction must coordinate visibility/source generations separately.

Bundle names must never be reused or reintroduced after retirement. Duplicate active names are rejected, but the manifest does not keep a historical name registry. Do not remove retired bundles while a reader could still be opening an older manifest; there is no automatic garbage collection or cross-process pin registry. Once opened, mapped numerical inodes and owned offset metadata survive unlink. Failed or stale operations can leave unused completed bundles; caller decides when they are safe to remove. A missing or corrupt manifest is not a virgin index.

No directory fsync, power-loss transaction, source/text coordination, persistent deletion state, model provenance binding, or production HNSW/HIX/OBN/IB changes. The caller establishes common model/preprocessing/source coordinates. No production configuration selection.

## Native gate

hare_manifest_test covers explicit creation, invalid and corrupt manifests, generation overflow, budget/codec checks, A+B consolidation with C appended before publication, stale replacement, old-reader pins, independent readers while a writer holds the lock, concurrent writers, identical numerical data with substituted valid metadata, and process-exit lock release. Native compile/run pending.

## Incremental reader refresh

`store.refresh(previous, total_vector_budget, total_metadata_budget)` reads exactly one current manifest and shares already admitted immutable BoundSegment objects with the previous pin when the entire descriptor matches. Only newly referenced bundle names are opened and admitted. This preserves existing mappings, coarse locks and copied offsets across appends, and surviving suffixes across consolidation. Both pins own their respective generations independently; destroying the previous pin does not release a bundle still referenced by the new pin. Refresh requires the same stable root pathname, compatible codec, a nondecreasing generation and unchanged descriptors for reused names. A different list at the same generation is rejected. Aggregate budgets still cover the complete new generation. The previous residency and validation policies are inherited; a fresh pin is required for a changed policy or explicit revalidation. Reuse depends on the existing immutable-bundle contract; it does not reread the retained files to detect out-of-contract mutation. It does not change the retirement rules or establish visibility synchronization.
