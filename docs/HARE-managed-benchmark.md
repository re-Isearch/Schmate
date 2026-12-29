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


## Concurrent indexing and retrieval

Maintainer checkpoint at cae307c: 41/41 native tests passed. The original
100k Shakespeare / heldout development runs (D1024, R6, k10, C200,
Q100 x3, lock_coarse, same native build) gave these observed means:

| Segments | Numeric mean ms | Pinned public mean ms | Cached manager mean ms | Cached p95 ms | Uncached median ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.611604 | 1.625539 | 1.696823 | 1.820625 | 6.376667 |
| 7 | 1.607089 | 1.619942 | 1.677977 | 1.743084 | 6.456334 |
| 100 | 1.671391 | 1.743905 | 1.751398 | 1.825500 | 6.533542 |

All reported paths agreed on ordered labels and source association.
The 7- and 100-segment uncached runs contained individual maxima of
795.931666 and 413.324875 ms. Their causes are unknown. Retain the
outliers rather than silently dropping them from the reported means.
The static measurements do not justify a search-driven consolidation
threshold of seven or even 100 segments for this fixture.

The same tool now accepts a concurrent workload mode:

```sh
./hare_managed_bench 100000 100 10 200 3 \
    bench/shakespeare-100k/base.fvecs \
    bench/shakespeare-heldout/heldout.fvecs \
    --segment-rows 16384 --concurrent-batches 20 \
    --batch-rows 100 --recycle-rows 50 --pause-ms 25 --consolidate
```

With this command a separate forked writer process opens the same
scratch namespace through the real writable BertIndexManager. The
parent first admits and warms the managed reader and measures the
usual Q x repeats baseline. It then releases the writer and issues
queries sequentially until the writer exits. Each writer batch removes
50 occupied initial slots, adds 100 one-chunk sources (reusing the 50
free slots and creating 50 new slots), and explicitly flushes the
encoded deferred queue. The precomputed query vectors cycle through
the new source embeddings; no real inference and no independent
recall experiment. Initial and replacement sources each have 128
bytes. No mutation of the supplied fvecs or existing user indexes.
Pause is before each batch and is excluded from writer operation
times. Options allow zero recycled slots or zero pause; leave at
least k initial slots eligible after recycling. The default active
deadline is 300 seconds; parent error paths terminate and reap the
child. Normal completion removes only the unique scratch namespace.

If requested, after the last batch flush the writer consolidates the
entire active ordered prefix into one immutable bundle using the
existing unfiltered encoded merge and manifest replacement primitives.
It maps merge inputs pageable, retains the old bundles and preserves
physical row count (including obsolete incarnations). Retrieval
continues throughout. This exercises search concurrent with ingestion,
publication and consolidation; writer appends and consolidation are
distinct phases, not simultaneous appends during a merge. No GC,
filtered consolidation or automatic maintenance policy is implied.
The parent may temporarily hold old and replacement coarse mappings
during refresh; no silent pageable fallback on mlock failure.

One active logical query makes at most nine attempts, with a 1 ms
sleep between retryable failures. Only known busy-lock, stale/changed
manifest and pending-file disappearance during committed cleanup are
counted as retryable. If enumeration encounters a vanished pending
entry as an invalid type, the harness checks that no invalid pending
file remains in its private scratch namespace before retrying.
Other exceptions fail the benchmark rather than silently
be counted as contention. In particular this first harness does not
introduce a production retry policy or change the IB API. Baseline
and post-writer errors are not retried. A successful in-flight result
may legitimately refer to a consistent capture that precedes a later
write: its label, SID, token/byte range and exact source text must
match a planned incarnation, not an unsafe read of the latest mutable
OBN after query return. After child exit the benchmark separately
captures all current source metadata, checks the planned final
latest-slot association for every live slot, verifies all physical
rows survived and compares the warmed final managed query results
with that independent full capture. Repeats specifies the baseline
and final passes, not the number of writer runs.

Output:
- concurrent_summary rows for baseline, during_writer, post_writer,
  and overlapping writer_open, mutate, publish, consolidate and
  between_phases categories. Counts distinguish successful attempts
  from busy, manifest and pending-cleanup failures and count newly
  installed full source captures. Latencies cover successful attempts
  only (NA if none). A query can overlap multiple phases, so phase
  counts cannot be added to recover the overall total. Post-writer
  warmup may refresh the final generation before timed passes.
- requests: successful and exhausted logical requests, active wall
  time, successful requests per second, and latency of successful
  requests including actual retry delays and prior failed attempts.
- writer_event: each writer operation start, end and duration in
  milliseconds on the shared native monotonic clock.
- --samples: per-attempt timestamps, outcome and capture count, for
  investigation of outliers and contention. Output is deferred until
  the workload is over to avoid interfering with the timed loop.

This tests a single sequential reader and a single writer process on
a shared filesystem, not real-model, live IB, multi-reader or
production service throughput. The writer also pays the current
per-source queue and OBN costs. The new concurrent-smoke CTest uses a
small deterministic fixture and checks correctness/exit status, not
a contention count or latency threshold. Native execution and
concurrent measurements pending.

### Append-only control and source-lock experiment

At 804786f, native 42/42 and final concurrent source checks passed. The same 20 x 100-row publication workload with seven initial segments, 25 ms pauses and final consolidation gave:

| Workload | Busy attempts / total | Exhausted requests / total | Full captures | Successful attempt mean ms | Successful attempt p95 ms | Consolidate ms |
|---|---:|---:|---:|---:|---:|---:|
| Recycle 50 per batch | 228/672 | 11/435 | 57 | 2.442842 | 6.640209 | 344.297750 |
| Append only | 336/776 | 24/444 | 51 | 2.360923 | 6.596875 | 343.337875 |

Recycling is not necessary to reproduce contention. This is a single run of each workload (different net growth; scheduling variability), not proof of the relative cost of each internal operation. The next change moves dense OBN-based visibility construction out of the reader's shared source lock while preserving capture-point semantics and full pending validation. Compare both workloads again with identical arguments, especially busy/exhausted counts, attempt and request tails, and mutation duration. Do not compare successful-only latency without reporting failures. Native measurements pending.

At 4487856 the append-only control (same 20 x 100 configuration, 102k final physical/live rows) passed 42/42 and final independent capture. Busy attempts were 291/759, exhausted requests 20/482, captures 60, successful-attempt mean/p95/p99 2.255453/5.392083/8.129792 ms, retry-inclusive mean/p95/p99 2.599765/9.160917/15.265750 ms, success QPS 327.096175, consolidation 339.299875 ms. Compared with 804786f's append-only control, p95 and throughput improved, while successful-attempt p99 increased and contention remained significant. Single runs are not sufficient to establish stable effect sizes. Next optimization caches immutable newest-label masks in the pin and replaces dense claim hashing with a bounded bitmap; repeat the same workloads to measure the remaining revision miss and writer contention costs.

At eeb77b6, the identical append-only workload passed all 42 tests and final association checks. During writer activity: 883 attempts, 569 successes, 308 busy, 6 manifest changes, zero pending-cleanup failures and 71 full captures. Successful-attempt mean/p95/p99 were 1.925327/2.988292/3.251291 ms; successful logical request mean/p95/p99 including retries were 2.324234/6.825292/12.180792 ms. 16 of 585 logical requests exhausted retries; success throughput was 381.465226 requests/sec over 1491.616959 ms. Baseline mean 1.735925 ms, post-writer mean 1.700502 ms. Consolidation took 424.386375 ms with 241/241 overlapping attempts successful. This is a lower capture cost despite more full captures, not elimination of writer contention or proof of a statistically stable effect. The next scoped experiment moves native encoding out of the exclusive source-state lock; repeat the identical workload and compare retry rates, latency tails and writer mutation durations.

At 99fadf8 the same append-only workload passed all 42 tests and final association checks. 804 attempts, 549 successes, 246 busy, 9 manifest changes, zero pending-cleanup failures and 93 full captures. Successful-attempt mean/p95/p99 2.064628/3.419834/3.933792 ms; retry-inclusive successful-request mean/p95/p99 2.547452/7.692292/12.469500 ms. 7/556 logical requests exhausted retries, success QPS 372.706944 over 1473.007167 ms. Baseline mean 1.773412 ms; post-writer mean 1.664975 ms. Consolidation 386.613542 ms with all 217 overlapping attempts successful, p95 1.939542 ms. Availability improved but successful-only and retry-inclusive p95 regressed compared with eeb77b6; these single runs do not establish stable effect sizes. Next change moves checked pending-prefix record scanning out of managed dense source SH, retaining complete record validation and captured manifest/revision semantics. Repeat identical workload and compare exhaustion, mutation overlap, capture cost and tail latency.

At 5115400, the consolidation run had a 3.817 s consolidation outlier, so aggregate active latency was not comparable. In the subsequent no-consolidation controls (same N100k, Q100, k10, C200, 20 batches of 100, seven initial segments, pause 25 ms), both final source checks passed:

| Workload | Mean mutation ms | Busy attempts / total | Mutation busy / overlap | Exhausted requests / total | Success QPS | Request p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Append only | 23.088256 | 246/600 | 234/307 | 10/358 | 336.059782 | 7.949292 |
| Recycle all | 13.487110 | 49/417 | 40/130 | 0/366 | 431.107381 | 4.331834 |

Successful-attempt p95 was 3.035417 and 3.164458 ms respectively; full captures 86 and 104. This supports investigating exact OBN remapping, though scheduling and deletion work differ. The next scoped optimization writes retained OBN growth directly at exact slot offsets and admits the appended tail into the mapping at sync, not per slot. Repeat append-only without consolidation first, then recycle-all as a control. No capacity reservation or persistent format change. Native measurement pending.

### Native mixed-ingestion checkpoint at 329b441

The maintainer reported 42/42 tests passed. Exact-size positional OBN growth improved the 100-row append-only control to 7.053 ms mean mutation, 11.5% busy attempts, 4.347 ms retry-inclusive p95, 462.9 successful requests/sec and 0/335 exhausted requests. The recycle-all control remained correct (13.802 ms mean mutation, 12.7% busy attempts, 5.376 ms retry-inclusive p95, 419.5 successful requests/sec, 0/358 exhausted). These are individual runs, not stable effect estimates.

The 20 x 1,000-row mixed workload (500 recycled per batch, pause 25 ms, no consolidation) ended with 110,000 live and 120,000 physical rows, with all final associations verified. Its first run showed a transient middle-batch slowdown; the instrumented repeat did not reproduce it. In the repeat: 1,012 attempts, 712 successes, 297 busy, 3 manifest changes, zero pending-cleanup failures, 432 full captures, 0 exhausted requests. Writer-active wall 2498.447958 ms; successful QPS 284.976918. Successful-attempt mean/p95/p99 2.949419/4.810792/6.054917 ms; retry-inclusive successful-request mean/p95/p99 3.506639/7.322125/9.916167 ms. Mean mutation 88.190 ms (range 83.721–96.069 ms), mean publication 9.941 ms. Cached successful attempts (280) mean 1.797 ms, p95 1.933 ms; fresh captures (432) mean 3.696 ms, p95 5.048 ms. Grouping successful fresh-capture attempts by their start time within the writer's mutation duration gives quarter means 3.073, 3.202, 3.878 and 4.665 ms (99, 116, 98 and 78 samples). This is consistent with growing pending inspection cost, but does not isolate it from other capture costs or scheduling. The next experiment reads pending records in bounded blocks rather than one positional read per row, retaining all validation. Repeat identical mixed workload with --samples and compare capture-conditioned and phase-quarter latency. Native regression and performance rerun pending.

### Append-only source policy experiment

Native runs 15 and 16 of the mixed 20 x 1000 workload at bdf1ad7 were operator-reported as passing the final associations; all 42 regression tests passed. Rather than optimize mutable reconstruction further, separate the common IB append-and-logical-tombstone workload from physical slot reuse. The new `--append-only` opt-in requires `--concurrent-batches` and `--recycle-rows 0`. It marks the private fixture namespace before admission. Compare the same 20 x 1000 append-only workload with and without the flag, all other settings equal. The fixture uses standalone text and precomputed vectors, not real IB or logical tombstones. Both modes retain the independent checked final OBN capture and per-attempt source association checks. Append-only mode also asserts zero capture retries and at most one installed view per admitted committed generation; for compatibility the CSV column `full_captures` counts installed committed views in this mode, not OBN scans. The new `--append-only-smoke` exercises concurrent append and ordered unfiltered consolidation. No new measured speed claims; native regression and benchmark pending.

### Native matched source-policy results at f96b173

The maintainer reported 43/43 tests passed. Operator-supplied native logs 17 (mutable slots) and 18 (append-only) were parsed including all 1,626 attempt samples. Both runs used N100000, D1024/R6, Q100, k10/C200, repeats3, 16384-row segments, 20 x 1000 new rows, no recycling, 25 ms pause, no consolidation, lock_coarse residency. Both finished with 120,000 live/physical rows and independently verified final source associations and query results.

| Metric | Mutable slots (17) | Append-only (18) |
|---|---:|---:|
| Successful requests/sec | 305.786493 | 556.512756 |
| Writer-active attempts/successes | 800/622 | 826/826 |
| Busy / manifest-change / pending-cleanup failures | 177/1/0 | 0/0/0 |
| Exhausted requests | 0 | 0 |
| Installed views | 336 | 20 |
| Successful-attempt mean / p95 (ms) | 2.889125 / 4.399125 | 1.794927 / 1.944500 |
| Retry-inclusive p95 / p99 (ms) | 6.515875 / 8.871166 | 1.944584 / 2.554250 |
| Mean writer mutation (ms) | 65.156585 | 37.963698 |
| Mean publication (ms) | 9.685188 | 9.486004 |
| Writer-active wall (ms) | 2034.099000 | 1484.242709 |

Of attempts starting inside mutation intervals, mutable slots had 295 successful fresh captures and 152 busy attempts; append-only had 422 successes, no new views and no retries. Mean successful latency by mutation quarter: 3.397/3.576/3.978/4.304 ms versus 1.789/1.786/1.786/1.783 ms. Successful attempts without a new view averaged 1.807438 ms (286) versus 1.777330 ms (806); the 20 append-only view installs averaged 2.504087 ms including retrieval. The append-only CSV counter counts committed-view installations, not OBN scans. The 20 installs correspond to the 20 publications. Writer mutation is also faster, while publication timing is similar; removal of per-mutation revision writes and reader source-lock contention are plausible contributors but not individually measured.

These are two individual runs, not a statistically established effect size. Untimed fixture construction differed substantially (1783.422 vs 5467.189 ms), underscoring environmental variability; repeat the matched pair in reverse order if precise performance estimates are needed. The experiment demonstrates the committed-generation path under concurrent append, not real IB integration or tombstone-heavy retrieval. Next gate: exercise application-owned logical deletion feedback, including clustered old/new document versions, before selecting append-only on fresh IB namespaces. Preserve existing mutable-slot behavior and recovery checks. No change to numerical representation or source formats in this measurement checkpoint.

### Logical tombstone experiment (no production retrieval changes)

The question is not a universal deleted-record threshold but the distribution of dead data relative to the workload. Keep N normalized FP32 live base vectors and all held-out queries fixed. Opt in using `--tombstones Ndead` (including zero for a clean control), `--tombstone-pattern scattered|clustered`, optionally `--hot-queries H` (default max(1,Q/4)). The physical append-only fixture contains a dense prefix of Ndead synthetic old versions followed by all N original live vectors; each old vector is a live anchor plus random perturbation of L2 length 0.02 before renormalization. Scattered anchors are sampled uniformly over the live corpus; clustered anchors are sampled from the exact live top-k of the first H query rows. This latter case intentionally concentrates obsolete versions in evaluated query neighborhoods. It is a stress test, not a population model or an unbiased forecast. Report distinct anchor count, dead fraction and physical amplification alongside per-query observations. No physical deletion, OBN edits, concurrent ingestion or persistent suppression. All source text is synthetic and fixed-length; one vector per simulated source record. No actual IB MDT or IRSET costs are measured.

Exact live-only top-k reference: FP64 squared L2 on normalized FP32 input, ties by live row ordinal. Raw base vectors require N*D*4 bytes temporarily for construction/oracle, and are released before timed searches. Exact reference construction is outside timing. All three measured paths use the same numerical k/C and public result materialization:
- known_live: preconstruct a SourceView containing only live rows on the identical physical pin, then use explicit BertIndex feedback API with zero retries. The known deletion mask and admission are untimed; this reference does not include managed manifest checks and is not a proposed MDT pre-scan on every query.
- filter_only: actual managed append-only reader, simulate authoritative deletion check by SID on each returned top-k, no additional searches.
- lazy_retry: same managed reader and feedback, configured deletion_threshold_pc (default 0.2) with up to 8 extra searches, matching the IB feedback retry budget when GC_DEL_UPDATE is enabled. Suppression remains query-local.

The three modes rotate order over repetitions. Report all, target (first H queries), other; exact live recall@k uses k as denominator even for incomplete results, mean returned, complete-request count, first-batch dead hits, cumulative discovered dead hits (not internal C-shortlist occupancy), requests retried, total/max retries, and latency percentiles. --samples includes individual queries and repetitions. Assert correct source coordinates and no tombstoned final hits, stable committed views, bounded retry counts, unchanged first-batch deletion count between the two lazy paths, and complete known-live results. Validate the full physical fixture once via independent OBN capture outside query timings. Two CTest smoke cases cover scattered and clustered patterns. Native build and performance pending.

Example matched runs, with no change in live corpus or retrieval budget: append `--tombstones 0`, `--tombstones 20000 --tombstone-pattern scattered`, and `--tombstones 20000 --tombstone-pattern clustered` to the ordinary 100000 100 10 200 3 base/query command with --segment-rows 16384 --samples. Do not combine with concurrent flags. 20k old versions among 120k physical rows is a 16.7% dead-row fraction, chosen only to match the preceding 20k admission scale, not a maintenance threshold. Clustered and scattered runs have identical physical size and live oracle. A later iteration can vary version drift, distribution or feedback strategies based on observed per-query cost and quality.

### Native logical-tombstone results at e015586

Operator-supplied logs 19 (clean), 20 (scattered), 21 (query-conditioned clustered) all finished with verified logical tombstone source associations and unchanged committed views. Parsed all 2,700 timed samples, 100 distinct held-out queries x 3 repetitions x 3 strategies x 3 corpora. D1024/R6, QU8/T16 precise, k10/C200, segment rows 16384, lock_coarse, deletion threshold 0.2, up to 8 additional searches. All have the same 100,000 live rows. Both dirty fixtures add 20,000 obsolete near-duplicates (120,000 physical rows, 16.6667% dead); scattered has 18,065 distinct version anchors, clustered 249. The clean oracle/known-live recall is 98.5% and remains 98.5% for both dirty fixtures (97.6% target, 98.8% other). This is observed recall, not proof of identical ranked labels. Native CTest count was not separately supplied with these logs.

| Corpus | Strategy | Recall@10 | Mean returned | Complete / 300 | Mean ms | P95 ms | P99 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | known_live | .985 | 10 | 300 | 1.635285 | 1.701250 | 1.740000 |
| Clean | filter_only | .985 | 10 | 300 | 1.658480 | 1.715792 | 1.762333 |
| Clean | lazy_retry | .985 | 10 | 300 | 1.655750 | 1.719000 | 1.759792 |
| Scattered | known_live | .985 | 10 | 300 | 1.880792 | 1.987625 | 2.049667 |
| Scattered | filter_only | .844 | 8.47 | 57 | 1.946304 | 2.084500 | 2.198083 |
| Scattered | lazy_retry | .944 | 9.49 | 147 | 2.758904 | 3.939333 | 5.737375 |
| Clustered | known_live | .985 | 10 | 300 | 1.852906 | 1.929375 | 1.967291 |
| Clustered | filter_only | .698 | 7.09 | 201 | 1.904208 | 1.998667 | 2.048583 |
| Clustered | lazy_retry | .738 | 7.49 | 201 | 6.538955 | 16.876083 | 16.989166 |

Per-query behavior was identical across all three repetitions in each mode (first dead, returned count, batches and recall). The repetitions are timing samples, not 300 independent queries. In scattered data 81/100 queries encounter a first-batch tombstone (459/3000 first-batch slots dead); 42/100 retry (40 once, 2 twice). Of all 100, 39 encounter exactly one dead hit, below the two-hit retry threshold for k=10. Final lazy results contain exactly 9 hits for 51/100 and 10 for 49/100. In clustered data only 33/100 encounter first-batch tombstones, yet 873/3000 first-batch slots are dead. All 31/100 retried queries exhaust the 8 additional searches and none completes; their mean returned count is 61/31 = 1.967742, mean recall .196774, mean latency about 16.770 ms. The other 69 queries average 9.971 returned, .981159 recall and 1.942 ms; 67 complete. Clustered target subset (25 queries x 3): 744/750 initial slots dead, 0.08 live hits and .008 recall in filter_only; 1.16 live hits, .116 recall, 16.774343 ms mean in lazy_retry. All 25 target queries exhaust retries; six additional non-target queries also exhaust. Total retries 132 scattered vs 744 clustered, and all discovered dead hits 507 vs 7260 across 300 requests. These counts describe returned top-k batches, not internal coarse shortlist occupancy.

Known-live mean latency grows 15.0% scattered and 13.3% clustered relative to clean, with 20% more physical rows; masks are prepared outside timing and this explicit reader does not include managed manifest checks. This separates observed scan/selection cost from the potentially dominant cost of repeatedly discovering tombstones. No universal deletion percentage or encountered-dead rate predicts both recall and tail latency. The query-conditioned cluster is a deliberately extreme synthetic stress case, not an estimate of real IB behavior. All timing excludes real MDT/IRSET work; the current callback sees materialized public hits.

Next research direction: compare existing feedback with lazy source eligibility during global coarse candidate selection. MemoryIndex::search_segments already scores each segment once and maintains a global best-C heap, applying existing masks before heap insertion and residual access. For a stable query-local visibility predicate, test it only when a row could enter the live heap (including while filling it); reject dead candidates before consuming C slots, and refine the best C eligible rows. Do not consult source for all physical rows, do not persist a query's exclusions, and do not materialize dead text. This should match the prefiltered reference under a consistent eligibility snapshot; verify ranked labels, recall, result counts, and numerical/source association checks. Count prospective candidate eligibility calls, rejected candidates, distinct source-record checks and latency separately. Alternative bounded shortlist oversampling can be measured, but a fixed physical top-C cannot guarantee the best C live candidates under arbitrary clustering. No production changes in this results checkpoint.

### Retained refined shortlist (opt-in experiment)

Before adding a source predicate to the hot coarse selection loop, test the work the existing numerical engine has already performed. MemoryIndex refines every member of its global coarse top-C, but normally keeps only the best k. SourceView::search_filtered_results requests k=C from the unchanged numerical search, retains the refined order, checks caller-supplied source eligibility on copied label/OffsetEntry coordinates, and selects at most the original k eligible numerical hits. Only eligible hits are materialized from SentenceStore; empty text retains the existing omission policy. The callback is query-local, must be consistent during the call, and cannot reenter the reader. No mask rebuilding, additional scan, residual pass, persistent deletion or C expansion. The extra cost is ordering and binding up to C hits, plus eligibility checks (at most C). No numerical kernel, index format, ordinary search, IB bridge or policy-default changes. The explicit BertIndex::knn_with_source_filter and ShardedIndex::search_with_source_filter entrypoints are HARE-only. This is not a guarantee of matching known-live selection: obsolete rows can consume the whole physical C budget, particularly in query-conditioned clusters. Exhaustion deliberately returns a partial result rather than hiding a second scan or increasing the budget. The caller still guarantees pinned source lifetime and consistency of visibility; this is not a transactional snapshot of IB. For exhaustive search C may be the entire eligible population, with corresponding temporary ordering/binding cost.

The existing logical-tombstone workload now runs four modes, adding retained_shortlist to known_live, filter_only and lazy_retry. Same N/dead count, anchor/drift seed, k/C, source fixture and exact live oracle; rotate four stage orders. Report total/mean source eligibility checks, shortlist-exhausted requests (retained mode only), overlap@k with prefiltered HARE and exact ordered-label matches. CSV adds columns at the end; original columns retained. For retained_shortlist, batches=1 means one numerical pass (not a batch callback), first_hits/first_dead describe its first k inspected refined candidates, and all_dead_hits includes rejected candidates beyond k. For existing modes, source_checks counts public hits checked by the simulated MDT callback, including on retries; for known_live it excludes untimed mask construction. These are row-level checks, not distinct record lookups. Benchmark verifies clean ordered-label identity across all modes, matching first-k deletion counts, bounds on inspected shortlist entries, no dead final results, and unchanged committed views. Existing source-view and managed-reader tests now cover C exhaustion, skipped dead text, source coordinates, empty-text policy, recycled slots, no persistent suppression and one query inference. Native testing pending. Re-run the same three workloads (clean, scattered, clustered) at C=200. Then if clustered recall is limited by shortlist saturation, compare a competitive-candidate eligibility strategy or a bounded larger C; do not silently substitute a larger budget in the matched benchmark.

### Native retained-shortlist results at 458f617

Operator-supplied native logs 22/23/24 (clean/scattered/clustered) completed with verified source associations and unchanged committed views. Same 100,000 live rows, 0 or 20,000 dead rows, Q100/D1024/R6/k10/C200/3 repeats, 16384-row segments, lock_coarse, same dataset paths, version seed, anchor counts and drift as runs 19–21. All 3,600 individual timing samples parsed; per-query quality and eligibility counts identical across repetitions for each strategy. No separate CTest result supplied. Existing retrieval strategies reproduce the earlier quality and result-count measurements.

| Corpus | Strategy | Recall@10 | Mean returned | Complete / 300 | Mean ms | P95 ms | P99 ms | Mean source checks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | known_live | .985 | 10 | 300 | 1.624811 | 1.686375 | 1.727292 | 10 |
| Clean | filter_only | .985 | 10 | 300 | 1.650915 | 1.710417 | 1.783708 | 10 |
| Clean | lazy_retry | .985 | 10 | 300 | 1.655673 | 1.717292 | 1.752708 | 10 |
| Clean | retained_shortlist | .985 | 10 | 300 | 1.674551 | 1.750750 | 1.806708 | 10 |
| Scattered | known_live | .985 | 10 | 300 | 1.856818 | 1.917334 | 1.958791 | 10 |
| Scattered | filter_only | .844 | 8.47 | 57 | 1.902918 | 1.970708 | 2.019458 | 10 |
| Scattered | lazy_retry | .944 | 9.49 | 147 | 2.713683 | 3.817125 | 5.540125 | 14.40 |
| Scattered | retained_shortlist | .985 | 10 | 300 | 1.916517 | 1.979292 | 2.011084 | 11.79 |
| Clustered | known_live | .985 | 10 | 300 | 1.865221 | 1.949500 | 2.014958 | 10 |
| Clustered | filter_only | .698 | 7.09 | 201 | 1.914040 | 2.013958 | 2.050125 | 10 |
| Clustered | lazy_retry | .738 | 7.49 | 201 | 6.515980 | 16.832375 | 16.906958 | 34.80 |
| Clustered | retained_shortlist | .790 | 8.19 | 222 | 1.919838 | 2.014084 | 2.066333 | 64.29 |

Matched retained vs lazy: clean mean +0.018878 ms (+1.14%); scattered mean -29.38%, P95 -48.15%, serial reciprocal mean throughput 1.416x; clustered mean -70.54%, P95 -88.03%, throughput 3.394x. No rescans in retained mode. Dirty retained means differ by just 0.003321 ms. These are native observations of a simulated SID eligibility predicate and synthetic file source, not actual MDT/IRSET or model inference costs. Do not infer the precise clean overhead from one run per corpus. Known-live predicate construction excluded from timing; it uses an explicit reader instead of managed manifest checks.

Scattered retained search produces all ten results in every request, exactly matching all 300 prefiltered HARE ordered lists, with 10–16 source checks per distinct query and 537 dead hits across 3537 checks. Clustered retained search performs 19287 checks (16830 dead) across 300 requests: 74/100 distinct queries return ten, 26 exhaust C=200 (all 25 targeted queries plus query 43, zero-based). Exhausted queries average 3.03846 returned, .250 recall/overlap, and 196.96154 rejected candidates out of 200. No exhausted query returns zero (range 1–5). Target group mean returned 3.00, recall .244, latency 1.861303 ms (vs 1.16, .116, 16.750830 ms with lazy retry). The other 75 queries average 9.92, .972 recall, 1.939349 ms. Overall overlap with known_live .799 and exact ordered agreement 210/300. Of 74 complete distinct queries, 70 match the prefiltered list, while queries 30,45,58,74 have overlap .9,.7,.9,.9 respectively. Particularly instructive: query 58 has zero returned dead hits and ten results in all lazy modes, but recall .9 versus 1.0 known_live. Therefore testing for an incomplete result, or even for encountered tombstones, cannot guarantee recovery of the prefiltered shortlist. The dead coarse candidates can displace useful live rows before the first refined hit is inspected.

Next gate: explicitly compare a single-pass source-aware coarse heap (test a candidate's pinned source coordinates only if it can enter the current live top-C heap) against retained_shortlist and known_live, holding C=200. No persistent visibility state or text access for rejected candidates. With consistent visibility this should reproduce known_live's coarse selection and refined results, including tie order; assert ordered-label/score equivalence and one query embedding. Count attempted eligibility checks separately from heap admissions and final materialization. The old-versions-first fixture can increase early source checks: the heap threshold is initially unfilled/loose, especially if early rows are dead. Measure the count rather than assume this path is cheaper. Record/group caching and real MDT costs remain subsequent IB-level work; exact SID equality in the fixture does not model multiple chunks from one record. Keep retained_shortlist as a bounded inexpensive alternative until these tradeoffs are established. No automatic GC policy or IB integration in this documentation checkpoint.

### Source-aware coarse heap (opt-in experiment)

The retained refined shortlist established that a fixed physical C can exclude useful live rows even when the final top-k contains no dead hits. Add a separate competitive_heap strategy: retain the ordinary immutable SourceView masks, score every physical segment once using the existing prepared query, and ask a query-local source eligibility predicate only when an unmasked row could enter the live coarse top-C. If the heap is not full, every unmasked row is competitive; otherwise compare (distance,segment,row) against its worst member before calling the predicate. A rejection neither evicts a live row nor consumes a slot. The threshold cannot become worse once the live heap fills, so an uncompetitive row never needs later inspection. Each considered row is checked at most once. Refine the resulting min(C,live) rows and select min(k,live). With a stable predicate and unchanged masks/coordinates, the result must be identical to building a full intersected visibility mask first, including ties, segmentation and approximate scores. No persistent state, source text reads for rejected/evicted rows, extra numerical pass or new index format. The existing numerical search uses a separate compile-time non-filtered instantiation, not a per-row callback branch. The additional API is opt-in through MemoryIndex::search_segments_filtered, BoundSegment::search_segments_filtered, SourceView::search_competitive_results, BertIndex::knn_with_competitive_filter and ShardedIndex::search_with_competitive_filter. No IB or default-policy changes yet. Caller must hold a consistent query-local source view and preserve the source bytes for the pin lifetime; callback cannot reenter the reader. A failure propagates, not a partial success.

The same synthetic tombstone experiment now compares five strategies with stage rotation and identical fixed k/C, base rows, version placement and query-conditioned stress distribution. In competitive_heap, batches=1 denotes one numerical scan, first_hits/first_dead are the first k *competitive source checks in physical scan order*, NOT first-k refined hits; the first-k equality check applies only to the other lazy strategies. all_dead_hits/source_checks are all competitive rejected/inspected rows, not final results. accepted_source_checks includes candidates later evicted from the live heap. Count checks and report p95/max, not merely encountered-dead rate; counts are row-level, not distinct MDT records. Known-live checks exclude mask construction. Compare ordered labels and public scores exactly to known_live on every query in competitive_heap (including dirty fixtures), and compare all strategies on clean data. Exact FP64 live recall remains a separate metric. The heap may call the predicate for many more than C rows, up to every base-eligible row. In particular old versions occupy the physical prefix of this fixture, so the early heap may remain empty or loose for an extended interval. This is a deliberately difficult case for source-check cost, not a claim about a real update distribution. Measure before adopting the strategy. Current predicate is a cheap synthetic SID check and does not model actual MDT resolution, chunk grouping, source consistency or IRSET costs. Existing tests extended for equality to prefiltered masks across residual depths, dimensions, score policies, ties, sparse/all-dead masks and C covering the corpus; callback exceptions, mask intersection, no dead text reads, empty pin, recycled labels, and managed single inference. Native compilation and verification pending; no new CTest target. Re-run the same 22–24 workloads at C=200 as runs 25–27.

### Native competitive-heap results at ccf529d

Operator-supplied native logs 25/26/27 (clean/scattered/clustered) completed with verified source associations and unchanged committed views. Same 100,000 live rows, 0 or 20,000 dead rows, Q100/D1024/R6/k10/C200/3 repeats, 16384-row segments, lock_coarse, same dataset paths, version seed, anchor counts and drift as runs 19–24. All 4,500 individual timing samples parsed. Per-query quality, returned counts, source checks and score-match indicators are identical across repetitions for each strategy. No separate CTest summary supplied.

| Corpus | Strategy | Recall@10 | Complete / 300 | Mean ms | P95 ms | P99 ms | Mean source checks |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | known_live | .985 | 300 | 1.615794 | 1.677875 | 1.716916 | 10 |
| Clean | filter_only | .985 | 300 | 1.651808 | 1.716667 | 1.786708 | 10 |
| Clean | lazy_retry | .985 | 300 | 1.643266 | 1.699917 | 1.724416 | 10 |
| Clean | retained_shortlist | .985 | 300 | 1.659315 | 1.720000 | 1.760042 | 10 |
| Clean | competitive_heap | .985 | 300 | 1.680093 | 1.741709 | 1.770416 | 1436.73 |
| Scattered | known_live | .985 | 300 | 1.862538 | 1.932042 | 1.966542 | 10 |
| Scattered | filter_only | .844 | 57 | 1.911595 | 1.974333 | 2.019375 | 10 |
| Scattered | lazy_retry | .944 | 147 | 2.727666 | 3.843208 | 5.589917 | 14.40 |
| Scattered | retained_shortlist | .985 | 300 | 1.918607 | 1.984500 | 2.021334 | 11.79 |
| Scattered | competitive_heap | .985 | 300 | 2.012146 | 2.084250 | 2.123583 | 21436.73 |
| Clustered | known_live | .985 | 300 | 1.861355 | 1.929291 | 1.958791 | 10 |
| Clustered | filter_only | .698 | 201 | 1.919545 | 2.018833 | 2.060750 | 10 |
| Clustered | lazy_retry | .738 | 201 | 6.546683 | 17.064708 | 17.369459 | 34.80 |
| Clustered | retained_shortlist | .790 | 222 | 1.932857 | 2.031875 | 2.073458 | 64.29 |
| Clustered | competitive_heap | .985 | 300 | 2.032625 | 2.157250 | 2.250667 | 21436.73 |

All 900 competitive_heap requests returned ten hits with exact ordered-label and public-score agreement to known_live, and .985 recall vs independent exact FP64 live oracle (.976 target, .988 other). Targeted clustered queries return ten, mean 2.019461 ms, versus 3.0 at 1.875889 ms retained and 1.16 at 16.844727 ms lazy_retry. Clustered competitive vs lazy mean down 68.95%, P95 down 87.36%, reciprocal mean serial throughput 491.97 vs 152.75 requests/s. Clean competitive mean 1.680093 ms (595.21 reciprocal QPS), scattered 2.012146 ms (496.98 QPS). Existing strategies reproduce earlier quality results. No rescans or changes to committed source view. These are measurements of retrieval using precomputed embeddings and a trivial simulated SID predicate; no model inference, real MDT/IRSET work or concurrency. Do not equate synthetic predicate counts with real MDT calls or raw numerical score equivalence with a cross-store transactional snapshot.

The critical operational result is eligibility-check amplification. Clean competitive checks range 1314–1596 per query (mean 1436.73, P95 1518). Both dirty fixtures add exactly 20,000 to the clean check count for every corresponding individual sample; verified from all three CSV sample streams. Each dirty query checks all 20,000 old rows before filling the heap, then the identical live candidate sequence. Across each 300-request dirty run: 6,431,019 checks, of which 6,000,000 rejected and 431,019 accepted (includes later-evicted heap entries). P95 checks 21,518, max 21,596. Scattered/clustered equality of counts follows from old-versions-first placement, not distribution independence of competitive selection in general. The competitive first_hits/first_dead and requests_with_dead_hits fields describe physical-order checks, not the top-k ranking; do not compare those directly with other strategies.

The numerical improvement is validated, but the cheap simulated predicate hides the potential cost of real source resolution. Retained shortlist remains a useful low-check path (11.79 scattered, 64.29 clustered), with an explicit quality limitation even for complete results. Next integration priority: inspect and reuse IB's authoritative MDT GP-to-record resolution, query-local record-range reuse where valid, and existing final GP/span grouping and IRSET construction. The current EmbeddingIndexer process_results sorts by GP and resolves via LookupByGp/GetEntry/GetDeleted; it does not use hit.text. Investigate a coordinate-only HARE result path for IB to avoid redundant text retrieval, and retain final authoritative result checks. Distinguish absent or unreadable records from valid live records. Measure actual MDT calls, range-cache hits and end-to-end search costs, rather than promote competitive_heap to a default based on synthetic QPS. Keep both strategies available as explicit alternatives; do not introduce persistent deletion state, a GC threshold or source policy conversion. Source lifetime and consistency contracts still require attention in the IB bridge. Documentation-only checkpoint.

### Correctness: coordinate-only IB search output

The existing IB IRSET builder consumes SID/GP, span and score, not passage text. The adapter previously fetched text through SentenceStore::get (ReIsearchSentenceStore::get -> GetPeerContent) on both HARE and graph result paths, then suppressed empty reads even before authoritative MDT resolution. This violated the IB coordinate-only contract. Add explicit backend output policy include_search_text() (default true), with a shared populate_search_text helper; IB overrides false. All HARE strategies and graph kNN-family/epsilon result formatting now honor the same policy. Coordinate-only results retain empty text and all hit metadata, without invoking get; standalone and other text-bearing backends keep existing empty-read omission semantics. Explicit text lookup/reconstruction remain unchanged. No change to numerical codecs, candidate selection, MDT handling or persistent formats. Source-view regression extended for zero get calls across ordinary, retained and competitive search, exact result fields, and unchanged explicit source access. Full rebuild required because of SentenceStore virtual interface addition; native IB/standalone tests pending. Previously reported synthetic benchmark results remain text-bearing and unchanged.
