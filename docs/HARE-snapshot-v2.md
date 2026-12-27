# Experimental HARESNAP-LE v2

The file is **little endian by definition**. HARESNAP is the eight-byte magic, not a machine-dependent format. This replaces the unfrozen v1 prototype to align the mapped FP32 arrays. v1 is rejected with a rebuild requirement; no migration. Existing Schmate HIX, HNSW, IB and config v5 are unchanged.

## Fixed byte contract

The [v1 header](HARE-snapshot-v1.md) is retained, except version (offset 8, u32) and layout ID (offset 36, u32) are both 2. Transform ID 1, squared-L2 metric ID 1, 64-byte header, 8-byte FNV-1a-64 trailer, and all other fields retain their meanings. D is power-of-two 8..32768, R is 2..6, N is row count. The payload is N*(D/8 + 16 + D*R/8). All integer fields and IEEE binary32 factors are LE. Current implementation requires a native LE IEEE binary32 host.

| Section | Offset | Length |
|---|---:|---:|
| Header | 0 | 64 |
| Squared norms | 64 | 4N |
| Original coarse alphas | 64+4N | 4N |
| T16 packed signs | 64+8N | ND/8 |
| Dense residual records | 64+N(8+D/8) | N(8+DR/8) |
| Checksum | 64+payload | 8 |

Full sign blocks are group-major, unpadded final partial block is vector-major. Residual records retain v1's step, adjusted alpha and little-endian bit stream. Adjusted alpha may be negative. The float arrays are aligned regardless of N and D; residual factors use memcpy. No additional padding or per-row markers. Total size at D1024/R6 is 72+912N bytes. Checksum is over header plus payload, not the trailer, and is for accidental corruption only.

## Operational policies

```cpp
auto index = hnswlib::hare::MemoryIndex::map_snapshot(path, payload_budget);
auto hits = index.search(query, {10, 200});
```

Normal opening uses POSIX read-only mmap, Structural validation and LockCoarse. The mapped inode must be immutable for the entire lifetime of all readers; never modify or truncate it in place. Rename a separately constructed generation to publish it. Old mappings remain valid after pathname replacement or unlink. No atomic publication helper, crash durability or generation binding is implemented here.

- Structural: validate fixed metadata, checked lengths, actual file length and budget, alignment and finite/nonnegative coarse factors. Do not walk the residual section or verify the checksum. Validate selected residual factors before refinement, then finite scores. Structural success cannot establish checksum integrity or model/corpus provenance.
- Full: additionally verify the whole-file checksum and every residual factor. Intended for explicit diagnosis. The stream-based owning reference loader always uses full verification.
- LockCoarse (default): lock the contiguous prefix through the signs, including the header for nonempty corpora; empty corpus locks nothing. LockAll locks the full file; Pageable deliberately requests no lock. Failure to lock throws, not a silent fallback. The OS rounds to pages, so the first residual page can also be resident. Locked-prefix byte reporting is the logical successful request, not measured physical memory.

Mapping does not allocate or copy the corpus or re-encode vectors. The POSIX/native binary32 implementation accesses aligned mapped factors directly through the same borrowed coarse view used by owning data. The transform cache and call-local query/selection scratch remain allocated normally. The file payload budget is not an RSS, address-space or OS lock quota guarantee. Kernel arithmetic and refinement are unchanged. mmap does not prevent external in-place writes or truncation (which can cause SIGBUS); trusted immutable file lifecycle is a requirement.

Snapshot creation computes and stores the checksum. Saving a mapped index to a new stream first verifies the source checksum and factors, so a structural-only open cannot silently bless corrupted data. Never save over a mapped inode. The explicit diagnostic executable is `hare_check path.hare`, using pageable full verification; it prints metadata and section byte counts and exits nonzero on failure. No journaling, block checksums or repair/migration machinery.

## Test gate

The existing owning snapshot audit is updated for v2. On POSIX, the same test additionally performs 560 exact mapped retrieval comparisons against original in-memory results, including odd row counts and dimensions, checks malformed headers/lengths and budget, contrasts structural admission with full verification, checks accessed residual factors, tests unlink and atomic pathname replacement, and exercises both lock policies. Host mlock refusal is reported explicitly; it is not evidence that pages were locked. Native compile/run and performance measurements are pending.
