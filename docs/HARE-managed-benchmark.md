# HARE managed retrieval benchmark

Maintainer checkpoint: 40/40 native tests passed at 8c18236, including
revision-cached managed source visibility. This benchmark measures the
actual retrieval integration, separately from the earlier scanner lab.
It is a development measurement, not an independent recall acceptance
study or a real-model/IB throughput benchmark.

Build with SCHMATE_BUILD_ENERGY_TESTS=ON and SCHMATE_ENABLE_HARE_READER=ON.
The small deterministic `hare_managed_bench_smoke` CTest checks the fixture,
all four search paths, and capture counts; it makes no latency assertion.

From the build directory (substitute the actual existing fvecs paths):

```sh
./hare_managed_bench 100000 100 10 200 3 /path/to/base.fvecs /path/to/query.fvecs
```

For a many-segment fixture and raw per-query timing records:

```sh
./hare_managed_bench 100000 1000 10 200 3 /path/to/base.fvecs /path/to/query.fvecs \
    --segment-rows 16384 --samples > hare-managed-100k.txt
```

The benchmark reads the requested prefix of each little-endian fvecs file
and normalizes each selected vector using the same double-accumulated
norm convention as hare_coarse_lab. It uses R6, seed 20261223, fixed
QU8/T16 precise scoring and the requested global k/C. No relaxed/fast-math
policy is substituted. Default is one segment and coarse-page locking;
`--pageable` explicitly requests pageable admission. Use the same
residency, inputs and segmentation for comparisons. It does not silently
fall back after a lock failure.

A unique scratch directory on the current working volume contains the
actual encoded bundles, retained exact-sized OBN, existing-format
creation config, revision lock and real FileSentenceStore. Each input
row has one synthetic 128-byte source chunk with distinct text and
original label/SID. Construction is streamed by segment, and all
construction/publication and query file loading occur outside measured
search times. This is a read fixture, not a writer throughput test.
The scratch directory is removed on ordinary exit. A killed process
may leave its uniquely named scratch directory; do not delete arbitrary
directories.

| Mode | Timed path |
|---|---|
| numeric | MemoryIndex::search_segments on the pinned numerical maps with captured masks, including query preparation and global selection/refinement |
| pinned_public | explicit BertIndex::knn, including mock embedding copy, metadata and real source-file reads |
| managed_cached | actual BertIndexManager::knn with stable manifest/revision and reused source masks |
| managed_uncached | same manager path with cache_source_visibility=false, forcing complete source recapture per query |

No real embedding inference, external IB source access, bridge
deduplication/deletion feedback, concurrent writers, or deleted rows.
Those are separate workload questions. The numeric stage is not a
pure kernel loop: it includes prepared-query and selection allocations.
The comparison is precise against precise, not the Phase I relaxed
NEON kernel headline. No exact FP32 ground truth/recall is computed.

Each repetition admits one mapping set per stage, times admission
separately, warms the first min(20,Q) queries, then measures all Q.
Stage order rotates between repetitions. Inputs and OS file cache are
not flushed; these are warmed, single-thread, sequential query latencies,
not guaranteed cold-cache or concurrent QPS. The mock embedder returns
the selected precomputed query vector. Validation is outside timed
intervals: every path must return exactly k identical ordered labels,
and each public result must match source coordinates, SID and text.
The cached manager must have one full capture per admission; uncached
must have 1+warmup+Q. Those counts include warmups but not fixture
creation. Any mismatch fails the run.

Report lines are self-describing: fixture identity and payload size,
per-stage admission milliseconds, full-capture counts, then pooled
mean, nearest-rank p50/p95/p99, max latency and reciprocal mean QPS.
`--samples` emits the raw per-query milliseconds after all timing runs,
so reporting does not interrupt an individual measured search.
The data files, command, native build flags, CPU, OS, compiler and
revision should be retained with any reported result. No native timing
result has been asserted by the author of the benchmark.

