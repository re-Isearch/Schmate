# Experimental HARESNAP v1 (historical)

**Superseded by [HARESNAP-LE v2](HARE-snapshot-v2.md).** The current reader rejects v1; rebuild from source embeddings. This document describes the earlier experiment only.

Phase II standalone immutable snapshot. This is a separate research format, not HIX or the configuration v5 format. The existing HARE codec and retrieval policies are unchanged. No production compatibility or migration promise is made for this experimental version.

## Byte contract

All integers are unsigned little-endian, and all factors are IEEE-754 binary32 little-endian. Only little-endian IEEE binary32 hosts are supported by this implementation. D is a power of two in [8,32768]; R is residual depth in [2,6]; N is row count. The metric is approximate squared L2 (no implicit normalization). Row ordinals are 0..N-1. Empty corpora are valid.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 8 | ASCII HARESNAP |
| 8 | 4 | version = 1 |
| 12 | 4 | header bytes = 64 |
| 16 | 4 | dimension D |
| 20 | 4 | residual depth R |
| 24 | 4 | transform seed |
| 28 | 4 | transform ID = 1 (current seeded Hadamard, RBH1 semantics: std::mt19937 low-bit sign diagonal then normalized FWHT) |
| 32 | 4 | metric ID = 1 (squared L2) |
| 36 | 4 | layout ID = 1 (T16 coarse signs, separate factors, dense residual v2) |
| 40 | 8 | row count N |
| 48 | 8 | payload length N*(D/8 + 16 + D*R/8) |
| 56 | 8 | reserved = 0 |

Immediately after the 64-byte header:

1. N*D/8 sign bytes. Each complete 16-row block is group-major (16 consecutive lanes per sign byte group). The final incomplete block is vector-major, without padding.
2. N binary32 squared norms, row order.
3. N binary32 original coarse alphas, row order.
4. N residual records, row order. Each is 8+D*R/8 bytes: binary32 step, binary32 adjusted alpha, then D signed R-bit two's-complement residual codes in the existing little-endian bit stream. The adjusted alpha may be negative; step and the original norm/alpha must be finite and nonnegative.
5. A trailing 8-byte little-endian FNV-1a-64 checksum over the entire header and payload (offset basis 14695981039346656037, prime 1099511628211, unsigned arithmetic modulo 2^64).

There are no stored query tables, codec markers per row, model weights, graph links, labels, padding or external IDs. D1024/R6 is 912 bytes per row plus 72 bytes of file overhead. The file size is exactly 64 + payload + 8. The checksum detects accidental corruption; it is not cryptographic authentication.

## API and admission

`MemoryIndex::save_snapshot(std::ostream&)` writes to a caller-supplied fresh binary stream. `MemoryIndex::load_snapshot(std::istream&, size_t max_payload_bytes)` requires a stable, seekable binary stream positioned at zero. It checks the fixed header, supported IDs and dimension/depth, checked size arithmetic, the declared payload, an explicit caller payload limit and the actual file length before allocation. It reads directly into owned packed arrays, verifies checksum and finite numerical factors, and constructs the existing codec from the stored spec. No corpus re-encoding or coarse repacking. It does not expose a partially loaded index. The caller must enforce appropriate source trust and keep the input unchanged during reading. This is structural and factor validation, not proof that residual codes were produced by the claimed model or encoder. The budget counts encoded payload, not total memory or query scratch.

Example (use a new temporary file, not the only copy of an existing index):

```cpp
{
    std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
    index.save_snapshot(out);
    out.close();
    if (!out) throw std::runtime_error("snapshot close failed");
}
std::ifstream in(temp_path, std::ios::binary);
auto reopened = hnswlib::hare::MemoryIndex::load_snapshot(in, payload_budget);
auto hits = reopened.search(query, {10, 200});
```

Stream I/O is deliberately separate from atomic file publication, locks, fsync, generation tracking, model/corpus identity, external document-ID mapping and deletion/rebuild semantics. None of those is supplied by v1. Do not treat a structurally valid snapshot as compatible with an arbitrary Schmate corpus. Retrieval retains existing finite-score checks and deterministic local-row tie order. Candidate budget and arithmetic policy are operational choices, not persisted codec parameters.

## Verification

The standalone test compares search results before and after reload, tests identical reserialization, inspects the fixed header and checksum independently, and exercises malformed lengths, unsupported metadata, payload limits, corruption and invalid factors (including with a recomputed checksum). It also exercises physical file reopen after the original index has been destroyed. This does not constitute a latency, quality acceptance or crash-durability test.
