# Experimental HARE bound bundle v2

A published immutable segment directory contains `vectors.hare` (unchanged [HARESNAP-LE v2](HARE-snapshot-v2.md)) and `offsets.hoff` (explicit little-endian serialization of the existing Schmate OffsetEntry fields and original OBN labels, in the same row order). No new SID, text store, HIX or OBN format interpretation. OBN remains unchanged; its mutable native-struct representation is not the storage contract for this experimental bundle.

## Metadata companion

All lengths and integers are little endian. Signed 64-bit fields use two's-complement bit patterns. No native struct dumps, alignment padding, implicit IDs or skipped zero entries.

| Header field | Offset | Size |
|---|---:|---:|
| Magic HAREOFF2 | 0 | 8 |
| Version (2) | 8 | 4 |
| Header size (48) | 12 | 4 |
| Row count N | 16 | 8 |
| Numerical snapshot's stored FNV-1a-64 trailer | 24 | 8 |
| Entry size (44) | 32 | 4 |
| Reserved zero | 36 | 4 |
| Metadata payload bytes (44N) | 40 | 8 |

Each record has SID i64 at offset 0, file_start i64 at 8, file_end i64 at 16, start_tok u32 at 24, end_tok u32 at 28, span u32 at 32, and original Schmate label u64 at 36 (must fit host size_t). Records start at byte 48. An eight-byte FNV-1a-64 trailer hashes the entire metadata header and records, including the numerical binding value. File size is exactly 56+44N. The metadata checksum is always verified during read because the offset array is copied into memory anyway. The numerical binding is checked against the trailer in the actual opened mmap, not a second pathname lookup. Structural numerical admission still does NOT verify numerical checksum contents; Full does. This detects accidental same-sized vector/metadata swaps when numerical checksums differ; it is not authentication or proof of model/source provenance, nor can it distinguish identical numerical snapshots with different legitimate offsets.

## Publication and lifetime

```cpp
segment.publish_bundle(new_unique_directory);
auto reopened = BoundSegment::map_bundle(new_unique_directory,
    encoded_payload_budget, metadata_payload_budget);
```

The POSIX writer stages in a new owner-only sibling directory, publishes the numerical file using the existing snapshot helper, writes and syncs the metadata companion, verifies staged admission and renames the complete directory into a NEW name. Existing names are rejected. The parent must be trusted and stable; callers must allocate unique names and must not concurrently create unrelated directories at the destination. This is not an overwrite or active-generation selection protocol. Once exposed, a bundle name and its contents must stay immutable while readers open them. After opening, the mmap pins its inode and metadata is owned, so unlink of retired bundle files is safe for those already-pinned readers. Do not truncate files in place. No directory fsync, power-loss transaction, automatic stale-stage cleanup or coordination of source text, manifests, appends or tombstones. Normal pre-publication errors clean the staging directory on a best-effort basis.

Numeric payload budget and metadata payload budget are separate; neither bounds total RSS. At D1024/R6 the persisted per-row payload is 912+44=956 bytes, excluding headers, other source/index files and visibility. Metadata uses the existing in-memory OffsetEntry type (possibly padded) and a separate size_t label array. Publication temporarily reloads the metadata for staged verification. No changes to HIX, existing OBN, sentence-store or IB integration.

## Test gate

hare_bound_segment_test extends its owning/mapped binding audit with complete bundle round trips, wide signed coordinates and zero entries, exact length and binding checks, separate budgets, mismatched and corrupt companions, full versus structural numerical checks, failed publication cleanup, existing-name rejection, empty bundles and old-reader lifetime after retirement. Native execution pending.

## Existing OBN label association

Version 2 adds the existing Schmate label (OBN slot), not a new identity namespace. Every staged or bound row requires an explicit original label. Physical segment/row locators may change during merge, but the original label and OffsetEntry fields are copied unchanged. Recycled slots may occur multiple times. For a single logical index, all writers must publish incarnations of the same label in admission order, and unfiltered consolidation must preserve that order. The generation-local `BoundSegment::current_label_masks` helper scans in reverse order, claims each slot on its newest occurrence even when the source mask suppresses it, and returns row eligibility bitmaps. Retain the words and build VisibilityMask spans before passing them to search or complete-generation filtered merge. Cache this selection per pinned generation and immutable source-visibility view, not per query. Raw numerical/bound search still requires the caller to supply the masks. Source authority, deletion/undelete, and safe partial compaction remain integration responsibilities: a partial merge must never remove a latest suppressed occupant while leaving an older occurrence exposed. Distinct slots sharing SID/span are not deduplicated. No OBN or production allocator changes.

This experimental format rejects v1 companions rather than inventing missing labels; rebuild experimental data with known original labels. HARESNAP-LE v2 and HAREMAN1 bytes are unchanged. No migration of old experimental bundles or queues is supplied.
