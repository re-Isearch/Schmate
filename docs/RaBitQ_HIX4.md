# One-bit RaBitQ experiment (HIX v4)

This branch adds an experimental zero-centroid variant of the one-bit RaBitQ
estimator described by Gao and Long, *RaBitQ: Quantizing High-Dimensional
Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search*
(SIGMOD 2024). It replaces the former `RaBitQ` label with two **distinct
modes**. It is not a claim to reproduce the full reference indexing system.

## Names and compatibility

| Option | Meaning | 384D payload |
| --- | --- | --- |
| `RABITQ` | One-bit sign code, per-vector alignment factor, asymmetric FP32 query | 60 B |
| `RESIDUAL_BIN` | Original experimental binary + top-16 residual heuristic | 112 B |
| `RESIDUAL_BIN_EXTENDED` | Original binary + top-64 heuristic | 304 B |
| `RABITQ_EXTENDED` | Experimental dimension-tagged, 16-bit sparse residual refinement of true RaBitQ | **324 B** |

Stored `RABITQ` payload: four-byte data marker; `ceil(dim/8)` sign bytes;
stored squared norm (FP32); alignment scale (FP32).

Transient query payload: four-byte query marker; squared query norm (FP32);
`dim` rotated FP32 coordinates. A 384D query is therefore 1544 bytes, **not**
a 60-byte data code. This is intentional and necessary to preserve query
amplitude information.

The header version is **HIX v4**. A v3 index cannot be opened, regardless of
which quantizer it used. Rebuild indexes from source vectors; renaming an
existing v3 HIX file does not convert it.

## Zero-centroid estimator

With common, seeded orthogonal transform `R`, data vector `x` and query
`q` (which need not have unit norm), store:

- `bits_i = sign((R*x)_i)`
- `n2 = ||x||²`
- `scale = n2 / sum_i abs((R*x)_i)`

Encode the query as `R*q` and retain `||q||²`. The asymmetric estimator is

```text
dot_est(x, q) = scale * sum_i bits_i * (R*q)_i
L2_est        = n2 + ||q||² - 2*dot_est
IP_est        = 1 - dot_est
```

The self-dot identity `dot_est(x,x)=||x||²` provides a deterministic
regression test. The estimator is the **zero-centroid specialization** of
one-bit RaBitQ, so it does not yet include center selection, the paper's
high-probability error-bound candidate pruning or query 4-bit compression.
Zero-centroid is a reasonable starting point on unit-normalized semantic
embeddings but may be suboptimal on clustered or non-centered datasets.

## Important HNSW qualification

Schmate's HNSW API currently uses a single distance callback for both index
construction and query traversal. In this experiment, that callback
distinguishes stored data from encoded queries via a small payload marker:

- data/data: symmetric random-hyperplane sign-correlation distance proxy
  (used during graph construction and graph maintenance);
- query/data: actual asymmetric, alignment-corrected RaBitQ estimator;
- data/query: same asymmetric estimator after swapping argument order.

**Graph construction is not faithful to the paper's FP32 graph-construction
route.** The data/data proxy is explicitly approximate, so HNSW recall may
be lower even when exhaustive RaBitQ estimator recall is good. A second
experiment should build graph edges from original FP32 values while storing
RaBitQ codes for search. That change will require separating the HNSW
construction distance from the query distance or using a temporary FP32
graph-build representation.

This experiment should therefore report both exhaustive quantized-estimator
recall versus FP32 and HNSW recall versus the estimator's own oracle.

## Running

Enable `SCHMATE_BUILD_ENERGY_TESTS` at CMake configure time and build:

```bash
cmake --build build --target rabitq_v1_test rotation_comparison
ctest --test-dir build -R '^rabitq_v1$' --output-on-failure
./build/rotation_comparison 5000 100 10 200 l2
./build/rotation_comparison 5000 100 10 200 ip
```

The comparison benchmark is deliberately **not** registered with CTest. It
runs multiple HNSW builds plus exhaustive FP32 and codec-native scans. Its
held-out, normalized 384D synthetic queries are not a substitute for real
semantic passages or production-query evaluation.

### Research code and old residual heuristic

`RESIDUAL_BIN` and `RESIDUAL_BIN_EXTENDED` were previously named
`RABITQ` and `RABITQ_EXTENDED`. They do not use the paper's correction
factor, and have known quality limitations:

- L2: residuals are selected by differing dimension IDs, but the original
  heuristic compares their positions without storing those IDs. Their
  reconstruction threshold also differs from the bit-encoding threshold.
- IP: the original reconstruction error is identically zero when the bit
  follows the sign of the mean-centered original value.

These legacy heuristics are retained separately for comparison. Their
behavior must not be used to validate the Gao/Long RaBitQ algorithm.

The HIX format bump alone does not fix those issues. Fixing and independently
benchmarking a dimension-aware sparse-residual alternative is a separate
engineering change.

## Interpretation

Be especially wary of high **HNSW/oracle** agreement: that demonstrates the
graph is finding neighbors according to the *codec's own metric*, not that
the metric is a good approximation to FP32 or that retrieved text is relevant.
Use exact FP32 ground truth, top-k candidate coverage, and representative
semantic retrieval quality before enabling the new mode by default.


## Recall and scaling acceptance benchmark

The 5K-vector `rotation_comparison` is an algorithm diagnostic, not sufficient
to establish performance on commodity hardware at real index sizes.
`rabitq_scale` is a **manual** benchmark (not CTest) that runs only one
space at a time: RaBitQ or FP32. It reports exact-FP32 truth,
quantized HNSW recall@k, recall@k after exact FP32 reranking of the top
candidate pool, build time, mean search/query-encode/rerank latency,
single-thread effective QPS and peak process RSS.

Build with:

```bash
cmake -S . -B build -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build build --target rabitq_scale
```

Staged experiments on held-out *synthetic* Gaussian-cluster vectors
(unit-normalized, 384D):

```bash
./build/rabitq_scale 5000    100 10 400 200 l2 rabitq
./build/rabitq_scale 100000   50 10 400 200 l2 rabitq
./build/rabitq_scale 1000000  20 10 400 200 l2 rabitq
```

Run `fp32` in place of `rabitq` for a separately allocated FP32-index
baseline at the same N/Q/ef; each invocation builds one index only.
The manual exact-FP32 oracle scans the full base per held-out query,
so keep Q modest at million-vector sizes. `efSearch` is effectively
at least `candidates`.

**Prefer real held-out semantic embeddings** before making any claim about
retrieval quality. Pass base and query `.fvecs` files as the final two
arguments (each record has a little-endian 32-bit dimension followed by
that many FP32 values):

```bash
./build/rabitq_scale 100000 50 10 400 200 l2 rabitq \
  /path/to/base.fvecs /path/to/queries.fvecs
```

The benchmark reads the **first N base vectors and first Q held-out query
vectors**, requires consistent dimensions, and unit-normalizes both before
indexing/truth evaluation. Query records must not duplicate items in the
base corpus. Candidate reranking uses exact FP32 distances against original
base vectors; its cost is included in query latency and QPS.

For clean comparisons, hold the model, normalization, query set, data
distribution, hardware, M=16, efConstruction=200, k, candidate pool and
efSearch constant while changing N or codec. Report the FP32 baseline,
direct RaBitQ recall@10, and rescored recall@10 separately. Synthetic
ten-cluster data is useful to isolate algorithms but cannot validate
semantic retrieval quality.

**Memory caveat:** the test retains the entire FP32 base in RAM for
ground truth and reranking. Peak RSS includes those original vectors,
HNSW allocations, shared rotation, and temporary memory. The printed
60 bytes/vector is *payload only*: it excludes links, IDs, rotation,
input vectors and all other index overhead. A standalone compressed-only
production memory benchmark is still required before making total-RAM
claims at 1M+ scale. This harness does not measure embedding generation,
concurrent QPS, production storage IO, or multi-shard search.


### Scaling results and next diagnostic

The first Mac run (old synthetic generator, fixed pool=200,
`efSearch=400`) produced:

| N | Q | RaBitQ direct recall@10 | FP32-reranked recall@10 | Query+rerank latency | Single-thread QPS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 100 | 0.194 | 0.771 | 1.706 ms | 586.2 |
| 100,000 | 50 | 0.072 | 0.214 | 4.274 ms | 234.0 |
| 1,000,000 | 20 | 0.015 | 0.040 | 7.061 ms | 141.6 |

These results are **not a controlled scaling curve**: the original synthetic
generator advanced one RNG through the full base before drawing queries, so
changing N changed the held-out query set. Q also changed between runs.
Despite that caveat, 4% reranked recall@10 at N=1M is unacceptable for
exact-neighbor retrieval and needs diagnosis before speed optimization.

The updated `rabitq_scale` uses an independent query RNG seed
(424242) so the first Q held-out query vectors are identical for every N.
Base corpus prefixes also remain fixed across N. Numbers from the old and
new synthetic generators should not be directly compared.

**Diagnostic mode** adds an exhaustive RaBitQ-code ranking and a candidate
pool sweep, comparing the retrieval from the same prebuilt HNSW graph at
pool sizes C, 5C and 25C (capped by N). Graph searches use
`efSearch=max(configured_ef,2*pool)`. All diagnostic scans and sweeps are
excluded from the initial single-thread QPS/latency measurement.
At `C=200`, this diagnoses 200, 1,000 and 5,000 candidates with no
additional index builds:

```bash
./build/rabitq_scale 100000 50 10 400 200 l2 rabitq --diagnose
./build/rabitq_scale 100000 50 10 400 200 l2 fp32
```

For the N=1M test, use the same held-out query prefix as at N=100K
and keep Q fixed before comparing results. Inspect these separate
quantities:

- `Exact RaBitQ codec top-k / FP32 top-k recall`: fidelity of the
  quantized one-bit distance without graph approximation.
- `scan/FP32`: true FP32 top-k coverage within the codec's exhaustive
  top C, 5C or 25C.
- `HNSW/FP32`: true FP32 top-k coverage within the graph's candidate
  set at the same depth, with the shown `efSearch`.
- `HNSW/codecTopK`: graph's top-k agreement with exhaustive one-bit
  ranking, which is **not** FP32 recall.

If `scan/FP32` stays low, improve the estimator/centroid strategy.
If scan coverage is good but HNSW coverage falls behind, investigate
graph construction, search breadth and data-data versus query-data metric
mismatch. Increasing candidate depth tests whether exact reranking can
recover the original FP32 neighbors.

**Diagnostic costs:** the full scan is O(Q * N * D), deliberately
untimed, and `--diagnose` retains one extra copy of the encoded
corpus (60 B/vector at 384D) in addition to the HNSW payload.
Do not compare diagnostic-process peak RSS to non-diagnostic-process RSS.
The diagnostic sweep timings are not concurrent QPS or production timings.
Do not paste bare shell comment lines (starting with `#`) into an
interactive zsh prompt unless `setopt interactivecomments` is enabled.


## Centroid-aware RaBitQ: estimator-only experiment

The 100K fixed-query diagnostic showed that ordinary zero-centroid RaBitQ
had exhaustive top-200 FP32-neighbor coverage of **0.548** and top-1000
coverage **0.814**. HNSW retrieval was lower still (0.224 / 0.640).
Before modifying graph construction or production storage, evaluate a
centroid-aware one-bit estimator **without HNSW**.

`rabitq_centroid_probe` compares the actual, unchanged `SpaceRaBitQ`
data and query encoding in two modes, using **the same deterministic
rotation** and the **same corpus/query and FP32 ground truth**:

- **Zero centroid**: encode `x` and `q` exactly as in the current codec.
- **Learned centroids**: fit deterministic K-means++ followed by six Lloyd
  iterations on at most 4,096 *corpus* samples, assign each corpus vector
  `x` to its nearest centroid `c`, encode residual `x-c`, and for
  candidate scoring encode query residual `q-c` against the same
  centroid. The squared L2 identity `||q-x||²=||(q-c)-(x-c)||²`
  ensures the nonquantized distances are unchanged by centering.
  For L2-normalized embeddings, IP and squared L2 give the same rankings.

The learned-centroid code currently costs **60 data bytes plus a
two-byte centroid ID per vector** at D=384, and a shared
`K * D * sizeof(float)` centroid table. These values exclude any graph
or original-vector storage. Query residuals are encoded independently per
centroid in this experiment; that is deliberately **not an optimized
query path**. The production RaBitQ codec and index format are unchanged.

```bash
git pull
cmake -S . -B build -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build build --target rabitq_centroid_probe

./build/rabitq_centroid_probe 5000 100 10 200 10 l2
./build/rabitq_centroid_probe 100000 50 10 5000 10 l2
./build/rabitq_centroid_probe 100000 50 10 5000 32 l2
```

Compare the two lines/columns of candidate coverage at top-10, top-50,
top-200, top-1000 and top-5000, using the same fixed held-out queries.
The **200 and 1000** candidate depths are the most important given
Schmate's candidate-rescoring budget. A large gain establishes that
centering helps the *estimator* before changing HNSW. If centering fails
to improve these exhaustive rankings, a new graph cannot rescue the
one-bit accuracy limit.

Use real held-out normalized semantic embeddings when available:

```bash
./build/rabitq_centroid_probe 100000 50 10 5000 10 l2 \
  /path/to/base.fvecs /path/to/queries.fvecs
```

The `.fvecs` layout and normalization are identical to the
`rabitq_scale` tool. Training is strictly on the base dataset;
held-out queries do not influence centroids. All measurements in this
probe are **exhaustive** and intentionally do not claim HNSW latency,
QPS, or correctness on real semantic data. This probe has not yet been
compiled on the user's Mac.


### Centroid estimator results and exact-FP32 graph control

The Mac centroid-probe runs confirmed large **exhaustive estimator** gains
on the synthetic ten-cluster corpus (same fixed held-out queries):

| N | K | Zero scan200 | Centered scan200 | Zero scan1000 | Centered scan1000 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 10 | 0.793 | **0.997** | — | — |
| 100,000 | 10 | 0.548 | **0.870** | 0.814 | **0.980** |
| 100,000 | 32 | 0.548 | **0.896** | 0.814 | **0.996** |

This establishes that centering improves the *one-bit estimator* but says
nothing yet about HNSW recall. Training on 4,096 sampled vectors and
six Lloyd updates reduced average residual norm² to 0.242 (K=10) or
0.166 (K=32) versus 1.0 at zero centroid.

K=10 is a sensible first graph control: K=32 gains an additional 2.6
percentage points at a 200-candidate pool but current per-centroid
dense query rotation costs ~3.36 ms versus ~1.05 ms for K=10.
A future implementation can rotate a query once and subtract rotated
centroids, avoiding O(K·D²) query rotation. Do not optimize the kernel
before validating graph retrieval on representative embeddings.

The same `rabitq_centroid_probe` now accepts an **optional**
`--graph` suffix. It builds ONE HNSW graph using **exact original FP32
L2 distances** between all stored points, with M=16 and
efConstruction=200. Each benchmark-only stored record carries the
original FP32 vector and **both** zero-centroid and learned-centroid
RaBitQ codes. The single graph is then searched using the two
different one-bit asymmetric estimators on identical held-out queries.
This isolates graph-topology compatibility from the zero/learned
estimator difference. Candidate depths are k, 50, 200, 1,000, 5,000
(up to `max_pool`); graph searches use `efSearch=max(400, 2*C)`,
capped at N.

```bash
git pull
cmake --build build --target rabitq_centroid_probe
./build/rabitq_centroid_probe 100000 50 10 1000 10 l2 --graph
```

The graph probe prints codec-exhaustive candidate coverage versus
FP32-graph HNSW candidate coverage for *each* quantizer, with graph
loss in percentage points and observed graph search time. If the
FP32-built graph recovers the centered estimator's good top-200/1000
candidates, the production path should investigate a more compatible
data-data graph metric. If it does not, HNSW's traversal/pruning
under this asymmetric approximate metric requires further study.

**Memory and relevance warning:** the graph probe's HNSW payload stores
FP32 originals **and both codec variants** for exact construction,
so it is deliberately not a production compressed index or QPS result.
The standalone estimator probe remains the quality baseline. Tests on
real semantic embeddings are still required. The graph probe source
is committed but **not yet compiled on the user's Mac**.


### Centroid HNSW graph control: Mac results and compact-node experiment

At N=100K, Q=50, D=384, M=16, efConstruction=200,
K=10 centroids, the **FP32-built** common graph control yielded:

| Candidate pool | zero-centroid exhaustive | zero-centroid FP32 graph | centered exhaustive | centered FP32 graph |
| ---: | ---: | ---: | ---: | ---: |
| 10 | .096 | .052 | .284 | .292 |
| 50 | .276 | .148 | .616 | .598 |
| 200 | .548 | .224 | **.870** | **.844** |
| 1000 | .814 | .734 | **.980** | **.982** |

The 200-candidate centered HNSW result is 84.4% of exact FP32
top-10 neighbors, only 2.6 points below the centered exhaustive-codec
candidate ceiling. At 1,000 candidates, HNSW finds 98.2%, with a
small favorable difference from exhaustive 98.0% due to different
candidate sets.

**Important inference:** merely building on FP32 does not cure the
zero-centroid retrieval problem: its HNSW/FP32 top-200 coverage remains
.224. Centering improves both the estimator's ranking and the
effectiveness of HNSW traversal under that ranking. A full-FP32
constructed graph can support the centered asymmetric estimator,
but is not a compressed production graph.

The next benchmark-only option is `--compact`, which constructs a
**centroid-aware compact HNSW graph**, with no FP32 originals in the
graph's node payload. At 384 dimensions each graph record is 66 bytes:
60-byte residual RaBitQ code + 2-byte centroid ID + 4-byte experimental
marker, excluding graph links and metadata. No HIX serialization,
production codec or compatibility format is changed.

For graph **construction**, stored data-data comparisons use the existing
RaBitQ symmetric *residual* sign-proxy and add the squared distance
between the stored vectors' centroids. This intentionally omits
residual/centroid cross terms and is only a provisional symmetric
graph metric, **not an accurate FP32 L2 estimator**. Query-data
comparisons use the same centered asymmetric RaBitQ estimator already
validated by exhaustive scans.

```bash
git pull
cmake --build build --target rabitq_centroid_probe
./build/rabitq_centroid_probe 100000 50 10 1000 10 l2 --compact
```

The compact control reports at k/50/200/1000 candidates (1) the
exhaustive centered-codec FP32-neighbor coverage, (2) compact-HNSW
candidate coverage after exact FP32 rescoring, (3) the corresponding
graph loss, and (4) diagnostic search/rerank latency and single-thread
effective QPS. Query preprocessing still rotates each centroid
residual separately; the QPS is not optimized.

**Decision gate:** if compact graph HNSW approaches .844 at 200
candidates and .982 at 1000, the cheaper graph construction proxy
is viable for follow-up production engineering and real semantic
embeddings. If it falls far short of the FP32-built graph, investigate
a better centroid-aware symmetric proxy or a temporary FP32 graph
build followed by safe compact graph repacking, without changing
the now validated query estimator. Neither alternative has yet been
implemented. The compact benchmark has **not** been run on the Mac.


### Compact HNSW benchmark result and external-FP32 build control

The Mac run of the experimental *proxy-built compact graph* on 100K
synthetic ten-cluster vectors (Q=50, D=384, K=10 centroids, M=16,
efConstruction=200) yielded:

| Candidate pool | Exact centered-codec scan | Compact proxy-built HNSW | Previous FP32-built HNSW | Search ms/query | Effective one-thread QPS incl encoding/rerank |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | .284 | .270 | .292 | 2.619 | 270.2 |
| 50 | .616 | .574 | .598 | 2.415 | 280.8 |
| 200 | .870 | **.800** | **.844** | 2.431 | **268.4** |
| 1000 | .980 | **.958** | **.982** | 4.987 | **152.3** |

The compact graph takes **29.191 s** to build and stores **66 B/node
payload**, excluding HNSW links/metadata and original FP32 values kept
externally for evaluation/rerank. The earlier FP32-graph *control*
used 1664 B/node and took 176.652 s to build. These controls have
different construction metrics and payload layouts; the earlier
FP32-built graph was not a compressed representation.

**Experimental follow-up:** `--compact-fp32` now builds a
centroid-aware compact-node graph using *external* original FP32
vectors to score **only stored-data/stored-data comparisons during
HNSW construction**. The original FP32 vectors are not copied into
the HNSW node payload. To access them during graph construction,
the test payload adds a four-byte point lookup ID; it therefore stores
**70 B/node** (60 B code + 2 B centroid ID + 4 B test marker + 4 B
build-time lookup ID), rather than the proxy graph's 66 B/node.
Searches compare centered RaBitQ query codes with compact stored
codes **without consulting external FP32 data**; exact reranking
still reads original FP32 externally. This distinguishes the
quality of the graph-construction metric from the cost of storing
FP32 in HNSW nodes. The extra lookup ID is a benchmark convenience,
not necessarily required by a future production integration.

```bash
git pull
cmake --build build --target rabitq_centroid_probe
./build/rabitq_centroid_probe 100000 50 10 1000 10 l2 --compact-fp32
```

**Decision:** if compact-FP32-build achieves near the previous FP32
graph's 84.4% (C=200) and 98.2% (C=1000), a two-phase
ingestion path is viable in principle: build graph topology with raw
FP32 data available, retain compact codes and links for retrieval,
then drop unneeded original-vector build-time data (subject to exact
reranking storage requirements). If compact-FP32-build does not
match, study what differs in graph construction and scoring. The
existing cheap proxy remains an attractive baseline even with its
4.4-point gap at C=200 because it builds much faster.

No production HIX changes were made. The new `--compact-fp32`
code has not yet been compiled or run on the target Mac. The synthetic
ten-cluster result must be verified with more held-out queries and
representative semantic embeddings before production conclusions.


### External-FP32 compact-build control: confirmed on Mac

The 100K-vector `--compact-fp32` test was compiled and run on Mac.
It uses the same fixed held-out 50-query, 384D synthetic ten-cluster
corpus as the previous `--compact` and full-FP32-graph controls.
All HNSW queries use centroid-aware asymmetric one-bit RaBitQ.
Original FP32 vectors are used for data-data HNSW construction **outside
the compact node payload** and for an explicit rerank afterward.

| Graph build / payload | Build time | Recall@10 from top-200, ef400 | Recall@10 from top-1000, ef2000 | Query QPS at top-200 incl query encoding + FP32 rerank |
| --- | ---: | ---: | ---: | ---: |
| symmetric residual-proxy build; 66 B/node | 29.191 s | .800 | .958 | 268.4 |
| **external-FP32 build; 70 B/node** | **192.989 s** | **.844** | **.982** | **304.7** |
| full-FP32 graph control; 1664 B/node | 176.652 s | .844 | .982 | not directly measured in same QPS harness |

The external-FP32-built compact nodes preserve the full-FP32-built
graph-control recall *exactly* on this workload, with query search
times of **2.126 ms** (C=200) and **4.201 ms** (C=1000),
plus 1.067 ms/query of currently untuned 10-centroid query
preprocessing, and 0.089 / 0.427 ms of exact reranking.
Thus total benchmark-equivalent query latency is ~3.282 ms
(304.7 single-thread QPS) at C=200 and ~5.695 ms
(175.6 QPS) at C=1000.

**Architectural conclusion supported by this test:** exact FP32
graph-construction comparisons can use original vectors externally
while HNSW stores only a compact residual code, centroid ID, test
marker and build-time lookup ID. Search traversal uses only
quantized codes and centroid/query data; original FP32 values are
still accessed for the optional exact rerank. A production
two-phase ingestion mechanism and portable serialization have
**not** been implemented. Peak process memory in this experiment
cannot establish compressed-index-alone RAM usage, because full
original FP32 corpus and additional benchmarking arrays remain live.

**Trade-off:** FP32-based construction was approximately 6.6×
slower than the cheap proxy construction, for a 4.4-point improvement
at a 200-candidate pool. This is worth testing at scale but is
not yet a production default: the data are synthetic, deliberately
ten-clustered, and the sample is only 50 held-out queries.

**Next validation gates, before production changes:**

1. Reproduce both compact graph variants on **real held-out semantic
   embeddings at 100K** with the same base/query split, normalization,
   K, ef, pool depths and FP32 ground truth, comparing also K=32.
   The probe accepts standard base/query `.fvecs` paths.
2. Scale the chosen approach to **1M vectors**, with direct/reranked
   recall, graph-construction time and total RAM accounting.
3. Validate build/reload and graph search without retaining the
   original-vector build lookup, retaining an external mechanism for
   FP32 reranking. Only then consider a new persistent HIX mode,
   centroid/rotation parameter serialization and compatibility tests.

No production HIX format, RaBitQ codec or serialization was changed
by this benchmark result.


### Exporting real embeddings with Schmate

The standalone `schmate_fvecs` executable, added to this branch,
uses the existing `SBertGGML`/`bert.cpp` embedding path to write
real, unit-normalized, dimension-prefixed `.fvecs` files from two
**separate newline-delimited UTF-8 text files**. It supports the
existing model-family passage/query prefixes and optional overrides.
It streams embeddings without building an HNSW index, and rejects
zero/nonfinite outputs.

See [Fvecs_Export.md](Fvecs_Export.md) for the build instructions,
command-line options, sample export and matching real-embedding RaBitQ
benchmark commands. The exporter currently targets bert.cpp-compatible
GGUF models. Text corpus and held-out search questions are supplied by
the caller; the utility does not synthesize semantic queries or relevance
labels. The exporter is not a modification to bert.cpp itself, and no
HIX serialization or quantizer behavior changed.


### BGE-large-en-v1.5 neural-embedding smoke test (120 passages)

The user built and ran `schmate_fvecs` on an Apple M1 Pro using
`bge-large-en-v1.5-q8_0.gguf` through the existing
`SBertGGML`/`bert.cpp` Metal backend. The exporter wrote two
unit-normalized, dimension-1024 files:
`bench/real-embeddings/base.fvecs` (120 passages) and
`bench/real-embeddings/queries.fvecs` (50 separate questions).
Passages used no prefix; queries used
`Represent this sentence for searching relevant passages: `.
The tiny passages/questions are an **authored sample corpus**, not an
independent large-scale semantic search dataset.

The user then successfully ran
`rabitq_centroid_probe 120 50 10 50 10 l2
bench/real-embeddings/base.fvecs
bench/real-embeddings/queries.fvecs --compact`.

| Measurement | Zero centroid | Learned K=10 centroids |
| --- | ---: | ---: |
| exhaustive RaBitQ estimator top-10 / exact FP32 top-10 overlap | .840 | **.872** |
| exhaustive candidate depth 50 / FP32 top-10 coverage | 1.000 | 1.000 |
| mean residual norm squared | 1.000 | 0.418 |
| data code alone | 140 B | 140 B |
| code + stored centroid ID | 140 B | 142 B |
| query residual encoding ms/query | .893 | **8.907** |

The compact proxy-built graph used a **146 B/node experimental
payload** at D=1024 (140 B code + 2 B centroid ID + 4 B test marker),
excluding HNSW links. At efSearch=120 it matched exhaustive centered
codec coverage **exactly**: .872 at top-10, 1.000 at depth 50.
The graph took .002 s to build. Graph search took .143 ms/query at
top-10, while ten-centroid query encoding took **8.921 ms/query**,
followed by .010 ms/query of exact FP32 rerank; this yielded **110.2
single-thread effective QPS** at top-10.

Interpretation: this confirms the exporter, variable-dimensional
one-bit codec, centroid training, graph creation and exact-rerank
pipeline work together on real model embeddings. It does **not**
establish scalable recall. The top-50 pool is 41.7% of N=120, and
`efSearch=120` is capped at the entire corpus size. At top-10,
the 3.2 percentage-point centered advantage amounts to only 16
additional exact-FP32-neighbor matches among 50×10 ground-truth
neighbors. Larger held-out corpora and queries are necessary.

**Low-risk future speedup:** for orthogonal projection R,
`R(q-c_i)=Rq-Rc_i`. Precompute `Rc_i` for centroids and rotate
`q` once per query; then form per-centroid rotated residuals
in O(KD) rather than performing K dense D×D rotations. Verify
the resulting query codec produces numerically consistent scores
and identical FP32 candidate coverage before using performance
measurements to make an optimization claim. Query encoding is
~98.3% of this tiny-corpus end-to-end search time.

The compact probe's diagnostic string formerly hardcoded "60 B code"
(the 384D payload size) even when running D=1024; this was purely
a misleading log label. It now prints the actual code size from
`SpaceRaBitQ::get_data_size()`. The true node size and quantizer
were already dimension-dependent and correct in the reported run.

Recommended next validation: export approximately 100K independent
real passages and 200+ held-out questions, then compare fixed
K, efSearch, and candidate pools for `--compact` versus
`--compact-fp32`. Hold off on production HIX changes until
that recall study succeeds; a 120-document smoke test cannot
support the earlier synthetic-data scaling conclusions.


### Shakespeare 5K BGE real-embedding benchmark: confirmed

On the target Mac M1 Pro, the user exported 5,000 Shakespeare verse-line
passages and 50 independently written Shakespeare-theme questions through
`schmate_fvecs` and `bge-large-en-v1.5-q8_0.gguf` (D=1024, L2
normalized). Corpus was the first 5,000 nonblank lines from the full
107,776-line extracted collection. Exact FP32 top-10 truth was computed
over the same exported passage vectors.

Command:
```bash
./rabitq_centroid_probe 5000 50 10 1000 10 l2 \
  bench/shakespeare-5k/base.fvecs \
  bench/shakespeare-5k/queries.fvecs --compact
```

| Candidate depth | Zero-centroid exhaustive | Learned K10 exhaustive | Compact proxy-built HNSW | efSearch |
| ---: | ---: | ---: | ---: | ---: |
| 10 | .580 | **.730** | **.730** | 400 |
| 50 | .954 | **.994** | **.994** | 400 |
| 200 | .996 | **1.000** | **1.000** | 400 |
| 1000 | 1.000 | **1.000** | **1.000** | 2000 |

The K10 centroids trained from a deterministic sample of 4096 corpus
vectors in .261 s. Residual squared norm declined from 1.000 to
.463. Base encoding took 4.539 s (zero) / 4.618 s (K10);
FP32 truth took .233 s. Compact proxy-built graph M16,
efConstruction200 took .837 s and stored 146 B/node experimental
data payload (140 B one-bit codec, 2 B centroid ID, 4 B test marker),
excluding HNSW links/metadata and external FP32 originals.

At top-50, 497 of the 500 exact FP32-neighbor positions were
recovered after exact FP32 rerank. *No additional measured HNSW
traversal loss* at any reported depth in this test, despite using the
cheap symmetric proxy for data-data graph construction. Note that
efSearch400 is 8% of N5000 and has not been stress-tested at lower
values. At C200, 200 of 5000 candidates is 4% of the corpus, and
all 500 exact neighbors are retrieved; this does not establish a
similar percentage at N100K.

At C50, query encoding consumed **9.038 ms/query**, graph traversal
**3.378 ms/query**, and FP32 rerank **.049 ms/query**, for
**80.225 effective single-thread QPS**. Query encoding accounts for
~72.5% of benchmark latency, versus ~27% for graph traversal.
This K-fold residual projection remains untuned.

**Interpretation:** excellent 5K ANN fidelity relative to FP32
BGE top-10 and a pronounced +15pp gain at pool10 from centering.
It is **not** a relevance evaluation: Shakespeare line fragments
often have little standalone context, the 50 generic literary questions
lack passage-level relevance labels, and one consecutive 5K slice
is not a random representative sample of all plays.

**Next experimental gate:** export 100,000 Shakespeare lines with
the identical GGUF model, prefix policy and held-out questions, then
run `--compact` at C10,50,200,1000 (ef400 / ef2000 as above).
Only if compact proxy traversal has meaningful loss against the
centered codec oracle is the slower `--compact-fp32` graph
construction comparison particularly valuable. If graph recall is
strong, test efSearch sensitivity and larger K before optimizing
query rotations with R(q-c)=Rq-Rc. No production HIX changes.


### Shakespeare 100K BGE real-embedding benchmark: confirmed

On the target Apple M1 Pro, the user exported 100,000 distinct input
rows from the 107,776-line Shakespeare verse-line corpus and the same
50 Shakespeare-themed questions as the N5K test. Both corpus and
queries use `bge-large-en-v1.5-q8_0.gguf`, D=1024, L2
normalization, the previously documented BGE prefix convention.
The sample is still one-line verse text and only 50 literary prompts;
this measures ANN recall relative to FP32 BGE top-10, not human
relevance.

Command:
```bash
./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-100k/base.fvecs \
  bench/shakespeare-100k/queries.fvecs --compact
```

| Candidate depth | Zero-centroid scan oracle | K10 scan oracle | Compact proxy-built HNSW | graph loss pp | efSearch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | .702 | .762 | **.754** | 0.8 | 400 |
| 50 | .972 | .994 | **.982** | 1.2 | 400 |
| 200 | 1.000 | 1.000 | **.984** | 1.6 | 400 |
| 1000 | 1.000 | 1.000 | **.998** | 0.2 | 2000 |

At C200 the exhaustive centered-codec candidate set contains
**500/500** exact FP32 top-10 neighbor occurrences across 50 queries,
but graph traversal finds **492/500**; at C1000 with efSearch2000,
graph traversal finds **499/500**. An 8-neighbor deficit at C200
remains even after exact FP32 rerank, which cannot recover
candidates omitted by approximate graph search. Whether those
omissions are due primarily to efSearch=400 or cheaper proxy
construction is not determined by this run.

K10 training (sample 4096) took .282 s and reduced mean squared
residual norm from 1.000 to .478. Zero-centroid base encoding
took 90.707 s; centered base encoding 92.246 s. Learned K10
query residual encoding took 9.028 ms/query in standalone codec
probe and 8.986 ms/query in graph mode. Compact proxy-built
HNSW M16/efConstruction200 built in **36.625 s**, with
**146 B/vector benchmark node data payload** (140 B code + 2 B
centroid ID + 4 B test marker) **excluding** HNSW links/metadata
and externally retained FP32 vectors. Exact FP32 truth took 4.457 s.

| Pool | efSearch | graph search ms/q | FP32 rerank ms/q | total effective QPS |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 400 | 6.871 | .022 | 62.975 |
| 50 | 400 | 6.863 | .086 | 62.753 |
| 200 | 400 | 6.856 | .302 | 61.941 |
| 1000 | 2000 | 25.934 | 1.356 | 27.566 |

At C200 total measured latency is ~16.144 ms/query including
8.986 ms query encoding; query encoding is ~55.7% of that total.
All QPS excludes model inference for the search question, exhaustive
FP32 truth, graph construction, and generation of the base embeddings.
Do not compare QPS across uncontrolled runs or extrapolate from
only 50 questions.

**Next, isolate graph breadth before expensive FP32 construction:**
A backward-compatible optional `--ef-floor N` suffix was added to
`rabitq_centroid_probe` with default 400. It changes the search
breadth to `min(N, max(ef_floor, 2 * candidate_depth))`
for common pool depths, without changing candidate count,
centroids, encoder, graph construction or full-precision reranking.
To compare at C50 and C200 after rebuilding the probe:

```bash
cmake --build . --target rabitq_centroid_probe
./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-100k/base.fvecs \
  bench/shakespeare-100k/queries.fvecs --compact --ef-floor 2000
```

If C200 improves toward the scan oracle, traversal breadth is
a significant contributor. If it does not, compare the
`--compact-fp32` build at identical candidate counts and ef,
accepting higher build cost, to quantify the graph-topology contribution.
Since the 5K and 100K real corpora use one play-ordered slice and
50 repeated queries, this is a controlled sensitivity study,
not a statistically validated production search workload.
No production codec or HIX format changes.


### Shakespeare 100K efSearch=2000 confirmation

The user reran the **same 100K × 1024D BGE Shakespeare passage
embeddings, 50 independently written literary queries, K10 learned
centroids, compact proxy-built graph M16 / efConstruction200, k10**
using the new `--ef-floor 2000` control. No graph topology,
codec, centroid count, candidate pool, input corpus or exact FP32
truth methodology changed. Runtimes below are from separate Mac runs:
the recall differences are controlled, while timing should still be
viewed as preliminary due to only 50 queries.

| Pool | Centered codec scan oracle | compact ef400 | compact ef2000 | ef2000 recovered of 500 | graph loss at ef2000 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | .762 | .754 | **.762** | 381 | 0.0 pp |
| 50 | .994 | .982 | **.992** | 496 | 0.2 pp |
| 200 | 1.000 | .984 | **.998** | 499 | 0.2 pp |
| 1000 | 1.000 | .998 (ef=2000 already) | **.998** | 499 | 0.2 pp |

At C200 the graph-related deficit shrank from **8 exact FP32
neighbor occurrences to 1**, recovering **7/8 misses** merely by
widening graph traversal. At C50, recall improved from
491/500 to 496/500, one short of the codec's exhaustive 497/500.
The baseline C1000 result already used efSearch2000, and showed
499/500; do not treat it as a new widening comparison.
These results identify **search breadth** as a substantial contributor
to the original deficit; they do not prove the remaining miss is
caused by construction topology. Duplicate or near-tied Shakespeare
line vectors can also make individual exact-top-k IDs unstable.

| C200 performance | ef=400 prior run | ef=2000 current run |
| --- | ---: | ---: |
| untuned query encoding | 8.986 ms/query | 9.005 ms/query |
| graph traversal | 6.856 ms/query | 26.368 ms/query |
| exact FP32 rerank | .302 ms/query | .282 ms/query |
| **total (estimated from components)** | 16.144 ms/query | 35.655 ms/query |
| **effective QPS** | 61.941 | 28.047 |

Graph build elapsed **37.919 s** in the ef2000 run versus
36.625 s in the earlier ef400 run; the slight difference is
run-to-run noise, not evidence that efSearch changes construction.
Corpus encoding took **91.634 s zero** and **92.259 s learned**;
training K10 took .266 s, FP32 truth 4.607 s. All FP32 originals
remain externally resident for reranking. 146 B benchmark node data
excludes links and metadata.

**Next gate: controlled efSearch sweep on a single graph build.**
The optional `--ef-sweep` suffix accepts comma-separated ef floors,
sorts/deduplicates them and reuses the same graph and query codes
for all tests. It skips settings with identical effective efSearch
at a given candidate depth. `--ef-floor` and `--ef-sweep` are
mutually exclusive; old default efSearch400 behavior is preserved.
The sweep targets the compact modes only.

From the `build/` directory, after fetching and rebuilding:

```bash
git pull
cmake --build . --target rabitq_centroid_probe
./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-100k/base.fvecs \
  bench/shakespeare-100k/queries.fvecs \
  --compact --ef-sweep 400,600,800,1000,1200,1600,2000
```

Compare C50 and C200 for **recall vs search ms/query** and identify
the smallest ef that approaches the 99.8% ceiling at C200; do not
assume ef2000 is the right production default. Search and rerank
times exclude Schmate/BGE query embedding time and model inference.
This sweep option was source-reviewed but has not been compiled
or executed against the user's environment yet.


### Shakespeare 100K single-build efSearch sweep: confirmed

On Mac M1 Pro, the user successfully compiled and ran the
`--ef-sweep 400,600,800,1000,1200,1600,2000` control against the
previously exported 100K×1024 BGE-large-en-v1.5-q8_0 Shakespeare
base vectors and the same 50 held-out Shakespeare-oriented questions,
k10, K10 learned centroids, M16, efConstruction200, squared L2.
**The graph was constructed once** and all candidate depths and efSearch
values reused the same graph and query codes. Exact FP32 top10 truth
was recomputed for the same queries and base vectors. No production
HIX serialization or quantizer was changed.

The centered codec's exhaustive oracle is .762 at C10, .994 at C50,
and 1.000 at C200 and C1000. This test reports exact FP32 neighbor
recovery after reranking, **not human-assessed Shakespeare relevance**.

| efSearch | C10 HNSW | C50 HNSW | C200 HNSW | C200 exact neighbors | C200 search ms/q | C200 rerank ms/q | C200 effective QPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | .754 | .982 | .984 | 492/500 | 7.107 | .360 | 60.293 |
| 600 | .756 | .986 | .988 | 494/500 | 9.975 | .232 | 51.746 |
| 800 | .758 | .986 | .990 | 495/500 | 12.759 | .228 | 45.238 |
| 1000 | .760 | .990 | .994 | 497/500 | 15.301 | .227 | 40.573 |
| 1200 | **.762** | **.992** | **.996** | **498/500** | 17.893 | .227 | **36.712** |
| 1600 | .762 | .992 | .996 | 498/500 | 22.426 | .229 | 31.472 |
| 2000 | .762 | .992 | **.998** | **499/500** | 26.709 | .229 | 27.734 |

At candidate depth C1000, the benchmark's automatic
`efSearch >= 2*C` setting gives efSearch2000, with .998
graph recall, 26.730 ms/q graph search, 1.505 ms/q rerank
and 26.771 effective QPS; no redundant lower ef measurements
were made for that depth.

Query-code encoding took **9.118 ms/query** in graph mode
(9.114 ms/q in the independent estimator loop).
Compact proxy-built HNSW construction took **40.871 sec** in
this run; the 146 B benchmark node data record excludes HNSW
links/metadata and external FP32 originals. K10 training
took .272s, zero-centroid code encode 93.170s, learned
code encode 92.635s. The complete pipeline still retains
the FP32 base corpus outside the graph for exact truth and
reranking, and QPS excludes BGE text encoding/inference.

**Interpretation / decision gate.** At C200, the single-build
curve confirms that increasing search breadth recovers 7 of the
8 neighbors lost at ef400, but the last neighbor at ef2000
requires ~8.816 ms/q more graph-search time than ef1200.
efSearch1200 is a **provisional** recall-first operating point
with 498/500 exact neighbors and 36.712 QPS, 32.4% more
throughput than ef2000's 499/500 at 27.734 QPS.
efSearch1000 may be preferable when throughput matters:
497/500 at 40.573 QPS. The plateau at 1200–1600 does not
prove no other query could benefit; only 50 queries were used.

We have now isolated traversal breadth as **most**, not
necessarily all, of the proxy-built graph's miss rate.
Before choosing a production graph construction policy,
run the existing `--compact-fp32` graph control using
the same corpus and `--ef-sweep` settings (building a
new graph once for that mode), and compare recall at the
same ef/pooled-candidate budget. That evaluates whether
external exact FP32 construction can buy the same recall
with fewer graph visits, against its higher one-time
build cost. Run no additional synthetic variants yet.
The corpus consists of consecutive Shakespeare verse lines
and only 50 independently written queries, so conclusions
must be checked with more diverse document-like passages
and a larger held-out query set.

```bash
./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-100k/base.fvecs \
  bench/shakespeare-100k/queries.fvecs \
  --compact-fp32 --ef-sweep 400,600,800,1000,1200,1600,2000
```


### Shakespeare 100K compact-FP32-built graph and encoder precision clarification

The user ran the same 100K × 1024D Shakespeare **BGE-large-en-v1.5 Q8_0
inference** dataset (Q50, k10, K10 learned centroids, M16,
efConstruction200) using `--compact-fp32 --ef-sweep
400,600,800,1000,1200,1600,2000`. The two graph variants consume
**the same** previously exported 1024D .fvecs files; they differ only
in **data-data HNSW construction distance**, not in model weights,
query embedding generation, or the centered asymmetric RaBitQ
search-time metric.

The `--compact-fp32` build uses original **FP32 exported embedding
vectors** externally for pairwise construction distances. The phrase
"FP32-built graph" **does not mean an unquantized encoder was used**:
the original embedding model was the `bge-large-en-v1.5-q8_0.gguf`
checkpoint. The exporter writes model output as unit-normalized FP32
coordinates, and "exact FP32 truth" means exhaustive search over
**those same outputs**, independent of how the encoder's weights
were stored. Therefore Q8 weights do **not** invalidate the
RaBitQ-versus-FP32 **ANN fidelity** measurements; the study has
**not** validated full-precision BGE embedding fidelity, model
quality, or robustness across different encoder checkpoints.

#### Compact proxy-built versus externally FP32-built topology

Each column below is **graph recall after exact FP32 rerank** on
the same input embeddings, evaluated against the common FP32 top10.
The centered exhaustive-codec oracle is 1.000 at candidate pool C200
and .994 at C50.

| efSearch | C200 proxy graph | C200 FP32-built graph | C200 proxy search ms/q | C200 FP32-built search ms/q |
| ---: | ---: | ---: | ---: | ---: |
| 400 | .984 | .984 | 7.107 | 6.430 |
| 600 | .988 | .986 | 9.975 | 9.135 |
| 800 | .990 | .986 | 12.759 | 11.585 |
| 1000 | .994 | .986 | 15.301 | 14.015 |
| 1200 | **.996** | **.986** | 17.893 | 16.149 |
| 1600 | .996 | .992 | 22.426 | 20.265 |
| 2000 | **.998** | **.994** | 26.709 | 24.076 |

| efSearch | C10 proxy | C10 FP32-built | C50 proxy | C50 FP32-built |
| ---: | ---: | ---: | ---: | ---: |
| 400 | .754 | .758 | .982 | .982 |
| 600 | .756 | .756 | .986 | .982 |
| 800 | .758 | .756 | .986 | .982 |
| 1000 | .760 | .756 | .990 | .980 |
| 1200 | .762 | .756 | .992 | .980 |
| 1600 | .762 | .760 | .992 | .986 |
| 2000 | .762 | .760 | .992 | .988 |

**FP32-built construction took 476.545 seconds**, vs
**40.871 seconds** for the proxy graph in the previous sweep,
about **11.66× slower** across two separate benchmark runs.
FP32-built benchmark data record was 150 B/vec (140 B code +
2 B centroid ID + 4 B test marker + 4 B build lookup ID).
Proxy graph record was 146 B/vec. Both exclude HNSW links/metadata
and externally retained FP32 originals; the extra 4-byte ID is
a benchmark build-time lookup mechanism, not a production format
requirement.

At C200 ef1200, the proxy graph recovered **498/500 (.996)**
exact neighbors, vs FP32-built **493/500 (.986)**, a 1.0 percentage
point advantage. At ef2000 the proxy graph recovered
**499/500 (.998)**, vs FP32-built **497/500 (.994)**, a 0.4pp
advantage. FP32-built graph did not achieve .996 at C200 in the
measured ef range; the proxy graph achieved .994 with ef1000,
compared with FP32-built needing ef2000 to reach .994.

**Interim decision:** Do not replace the proxy-built graph with
the much slower externally FP32-built graph as a default on these
measurements. The FP32-built graph may be less aligned to the
asymmetric quantized query-time metric, but that is a hypothesis,
not a demonstrated causal explanation. At C10/C50 some FP32-graph
recall values are nonmonotone as ef increases: increased breadth
optimizes approximate search ranking, which need not monotonically
improve its overlap with exact FP32 top10; this is not by itself
an encoder defect. Results are still Q50 and a highly correlated
verse-line corpus, so apparent 0.2–1.0pp deltas need broader tests.

#### Disentangling upstream encoder weight precision from ANN fidelity

The `Q8_0` suffix denotes the model's **weight** quantization
(8-bit blocks), not the file format used for exported vectors.
`schmate_fvecs` normalizes model outputs and writes each coordinate
as `float32` into `.fvecs`. The benchmark's exact neighbor
identities come from the **same Q8-derived floats**; this is a
correct, internally consistent approximate-nearest-neighbor
fidelity experiment.

The available `sentence-transformers_all-MiniLM-L12-v2-f32.gguf`
is a valuable independent **384D model** for robustness evaluation,
but switching BGE-large Q8 1024D -> MiniLM L12 F32 384D
simultaneously changes model family, training data/objective,
dimension, preprocessing/pooling, distribution of vector angles
and weight precision. It **cannot isolate weight quantization**
or permit head-to-head conclusions about the RaBitQ graph.
At D384 the codec is 60 B, the proxy node record 66 B
and the experimental FP32-built record 70 B: compare each
model to **its own** exact FP32 baseline and quote model/D.
The MiniLM model card expects mean pooling; verify the
loaded GGUF model profile shows an appropriate pooling
mode before generating a full 100K corpus. Auto-prefix is
none/none for unrecognized MiniLM model names.

For an actual **encoder weight-precision ablation**, export
the *same* BGE-large-en-v1.5 checkpoint in Q8_0 and
F16/F32 GGUF using the *same* passages, questions,
tokenizer, pooling mode and BGE prefix convention into
separate output directories, then measure query/top-k
neighborhood overlap between encoder outputs in addition
to each encoder's own RaBitQ ANN recall. Do not mix
the two .fvecs sets in one search index.

Next phase: keep this verified BGE Q8 ANN baseline;
optionally run MiniLM L12 F32 on a 5K subset then
100K as a distinct model experiment. Before treating
either model's 50-question result as a production search
claim, add more held-out queries and longer, less
duplicate-prone text passages and assess semantic
relevance separately.


### Shakespeare MiniLM-L12-v2 F32 384D: confirmed 5K compact graph

The user ran the already-exported
`bench/shakespeare-minilm-f32-5k/{base,queries}.fvecs` pair:
**N=5,000, Q=50, D=384, k=10, K=10 learned centroids, L2,
M=16, efConstruction=200**, with `--compact` on Mac.
The corpus is the same first 5,000 Shakespeare verse-line passages
and the 50 authored Shakespeare queries used for the previous BGE
5K experiment. The export directory indicates intended use of
`sentence-transformers_all-MiniLM-L12-v2-f32.gguf`; the benchmark
consumes only .fvecs and does not itself record or verify model
weights, pooling or prefixes. Verify the exporter model-load
log/profile before making reproducible model-precision claims.

```bash
./rabitq_centroid_probe 5000 50 10 1000 10 l2 \
  bench/shakespeare-minilm-f32-5k/base.fvecs \
  bench/shakespeare-minilm-f32-5k/queries.fvecs --compact
```

All recall is **exact-FP32-neighbor overlap after FP32 rerank**;
the FP32 truth refers to the same exported neural embeddings,
not to the language model's weight precision.

| C | MiniLM zero-centroid scan | MiniLM K10 scan oracle | MiniLM compact graph | efSearch |
| ---: | ---: | ---: | ---: | ---: |
| 10 | .508 | **.626** | **.626** | 400 |
| 50 | .888 | **.950** | **.950** | 400 |
| 200 | .988 | **.998** | **.998** | 400 |
| 1000 | 1.000 | **1.000** | **1.000** | 2000 |

At C10, centered quantization improves recall by **11.8pp**
(313/500 versus 254/500 exact-neighbor occurrences).
At C50, it improves by **6.2pp** (475/500 versus 444/500).
At C200, the centered oracle and graph both recover **499/500**,
versus 494/500 without centroids. **No measured graph-specific
recall loss** at any tested depth in this N5K test. efSearch400
is 8% of the corpus, so this is not yet a strong scalability claim.

K10 training (sample 4096) took .083s; centered residual
mean squared norm dropped from 1.000 to .597.
Zero-centroid encoding took .533s; learned encoding .548s.
FP32 exact truth took .078s. Node data payload was
**66 B/vec**, consisting of **60 B 1-bit codec**,
2 B centroid ID and 4 B experimental marker, excluding
HNSW links/metadata and retained external FP32 originals.
Shared FP32 centroids occupy 15,360 B.
Proxy-built HNSW graph took **.681s** to build.

| C | search ms/query | exact FP32 rerank ms/query | effective single-thread QPS |
| ---: | ---: | ---: | ---: |
| 10 | 1.151 | .009 | 450.693 |
| 50 | 1.145 | .022 | 449.323 |
| 200 | 1.153 | .070 | **438.242** |
| 1000 | 2.144 | .328 | 283.239 |

Graph query-code encoding was **1.059 ms/query**
(standalone K10 codec encoding 1.148 ms/query).
At C200, measured total time including encoding is
~**2.282 ms/query**. All reported QPS exclude
MiniLM text inference and base embedding generation.

The previous **BGE-large-en-v1.5 Q8_0 D1024**
test on the first 5K Shakespeare passages and
50 questions had compact graph recall .730 at C10,
.994 at C50, and 1.000 at C200. The MiniLM
counterparts are .626, .950 and .998. This does
**not** show Q8 weights are superior to F32 weights:
models differ in architecture, training objectives,
pooling, dimensionality and embedding geometry.
The 5K tests show centered RaBitQ works on
**two substantially different neural embedding spaces**.

**Next gate:** export N100K MiniLM-L12-v2 F32
passages and the same Q50 questions to a fresh directory
and run the proxy-built graph first with the established
single-build efSearch sweep. Compare the MiniLM graph
against **MiniLM's own** exact FP32-neighbor oracle.
Do not cross-compare exact-neighbor IDs or raw QPS
between model families as if they were the same codec input.
If 100K behavior remains good, expand the held-out
question set and use larger, less duplicate-prone passages.

```bash
# From build/; first verify the exporter prints the intended
# MiniLM model, D384, and a suitable pooling mode.
./schmate_fvecs \
  --model ../models/sentence-transformers_all-MiniLM-L12-v2-f32.gguf \
  --base shakespeare-passages.txt \
  --queries ../examples/shakespeare-questions.txt \
  --base-limit 100000 --query-limit 50 \
  --out-dir bench/shakespeare-minilm-f32-100k

./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-minilm-f32-100k/base.fvecs \
  bench/shakespeare-minilm-f32-100k/queries.fvecs \
  --compact --ef-sweep 400,600,800,1000,1200,1600,2000
```


### Shakespeare 100K MiniLM-L12-v2 F32: single-build compact proxy graph sweep

The user ran the already-exported
`bench/shakespeare-minilm-f32-100k/{base,queries}.fvecs`
on Mac with `rabitq_centroid_probe 100000 50 10 1000 10 l2
... --compact --ef-sweep 400,600,800,1000,1200,1600,2000`.
The benchmark independently verified **N=100000, Q=50, D=384,
k=10, unit normalization**, K10 trained centroids, M16,
efConstruction200 and the exact-FP32-neighbor truth computed
from these output vectors. The dataset path records intended
`sentence-transformers_all-MiniLM-L12-v2-f32.gguf` provenance;
the model name/weight precision/pooling are not embedded
in `.fvecs` and should also be retained from the export log.

Centering reduces mean squared residual norm from 1.000 to
**.611** (at 5K this was .597). K10 centroids trained on 4096
corpus vectors in .089 seconds. Zero-centroid base
encoding took 10.676 seconds, centered encoding **10.996 seconds**;
FP32 truth took 1.412 seconds. Compact proxy-built HNSW construction
took **24.481 seconds**, with the **66 B/node benchmark
payload** (60 B code + 2 B centroid ID + 4 B test marker),
excluding HNSW connectivity and the external FP32 corpus.
Shared K10 centers are 15,360 bytes (D384 × K10 × 4 bytes).

| C | Zero-centroid exhaustive | Learned K10 exhaustive | Gain |
| ---: | ---: | ---: | ---: |
| 10 | .662 | **.734** | +7.2 pp |
| 50 | .942 | **.976** | +3.4 pp |
| 200 | .994 | **1.000** | +0.6 pp |
| 1000 | 1.000 | **1.000** | 0.0 pp |

At C200 the exhaustive centered quantizer retains
**all 500/500 exact FP32 top10 occurrences**. The graph below
is therefore the source of the remaining ANN recall loss.

| efSearch | C10 graph | C50 graph | C200 graph | C200 exact neighbors | C200 graph-search ms/q | C200 rerank ms/q | C200 QPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | .712 | .924 | .942 | 471/500 | 2.607 | .093 | 264.951 |
| 600 | .726 | .950 | .970 | 485/500 | 3.914 | .102 | 196.459 |
| 800 | .726 | .954 | .974 | 487/500 | 5.070 | .103 | 160.070 |
| 1000 | .728 | .958 | .980 | 490/500 | 5.748 | .099 | 144.481 |
| 1200 | .732 | .966 | .988 | 494/500 | 6.656 | .097 | 127.746 |
| 1600 | .732 | .970 | **.992** | **496/500** | 7.991 | .094 | **109.178** |
| 2000 | **.734** | **.972** | **.994** | **497/500** | 9.040 | .088 | **98.017** |

C1000 uses effective efSearch=2000 and returns
**.994**, the same as C200/ef2000, indicating that
merely reranking more approximate candidates does not
help at that fixed traversal breadth on these 50 queries.
MiniLM query code encoding consumed **1.074 ms/query**
in graph mode; effective QPS includes this, graph traversal
and exact FP32 rerank, but excludes neural text inference
and generation of the original base embeddings.

At C200, raising ef from 400 to 2000 reduces graph misses
from **29 to 3 of 500**, recovering **26 of 29** misses via
search breadth alone. This is a material latency tradeoff:
search 2.607 -> 9.040 ms/query; total estimated query
latency ~3.774 -> ~10.202 ms/query; QPS 264.951 -> 98.017.

**Compared with the earlier same-corpus BGE-large
Q8_0 D1024 run**, the BGE compact graph at C200 returned
.984/.996/.998 at ef400/1200/2000, while MiniLM returned
.942/.988/.994. Both exhaustive centered codecs achieved
1.000 at C200. The graph construction algorithm
thus shows **embedding-distribution-dependent traversal
loss**, not simply a universal N-dependent behavior.
The two models also differ in D, weights, pooling and
embedding geometry: no Q8-vs-F32 conclusion is supported.
At N5K, MiniLM compact graph recall equaled its
exhaustive centered codec oracle at all tested C;
ef400 here is just 0.4% of N100K, compared with 8% of N5K.

**Provisional recall-first operating points, not defaults:**
C200/ef1600 yields 496/500 (99.2%) at 109.178 QPS;
C200/ef2000 yields 497/500 (99.4%) at 98.017 QPS.
The one-neighbor difference over 50 queries is fragile and
cannot justify a production ef choice. All graph payload
sizes exclude HNSW links/metadata and retained FP32 base.

**Next controlled topology experiment:** run the existing
external-FP32-built graph construction mode on the *same*
MiniLM 100K .fvecs and the *same* ef sweep. Keep search-time
RaBitQ estimator, K10, M16, efConstruction200,
candidate depths and exact FP32 ground truth unchanged.
This isolates the effect of data-data construction metric
on this embedding geometry. The BGE FP32-built graph was
**worse**, so do not presuppose it will improve MiniLM.
It is substantially more expensive to build, but
only one build is required per sweep.

```bash
./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-minilm-f32-100k/base.fvecs \
  bench/shakespeare-minilm-f32-100k/queries.fvecs \
  --compact-fp32 --ef-sweep 400,600,800,1000,1200,1600,2000
```

If topology changes still leave a significant gap,
consider an M/efConstruction sensitivity probe,
a finer efSearch tail sweep, and per-query failure diagnostics
(including tied/near-identical FP32 neighbor scores).
The Shakespeare data are one-line verse snippets and the
query set is only 50 literary prompts: these results validate
ANN fidelity but not search relevance or broad workloads.
Do not modify production HIX based on this study alone.


### Shakespeare 100K MiniLM FP32-built graph: confirmed topology comparison

The user ran `--compact-fp32 --ef-sweep
400,600,800,1000,1200,1600,2000` on **the identical
100K×384D .fvecs MiniLM-labeled dataset**, 50 queries,
k10, K10 learned centroids, M16, efConstruction200,
candidate depths C10,50,200,1000, and exact-FP32-neighbor
truth as in the proxy-graph experiment. This changes
only the **data-data HNSW graph-construction distance**
to original FP32 values (outside the graph). Search still
uses the asymmetric centered RaBitQ distance estimator
with 60 B residual codes; the uncompressed original FP32
vectors are still held for exact truth and reranking.

The FP32-built graph took **150.038 s** versus **24.481 s**
for the previously measured proxy graph (about 6.13×
longer, though these are separate benchmark runs).
FP32-built experimental node data is **70 B/vec**
(60 B residual code + 2 B centroid ID + 4 B test marker
+ 4 B construction lookup ID), versus 66 B for the proxy
graph. Neither includes graph links/metadata or retained
external FP32 base arrays. The additional lookup ID
is an experiment implementation detail, not a required
production field.

Both variants use the *same* exhaustive centered codec
oracle: .734 at C10, .976 at C50, **1.000 at C200/C1000**.

| efSearch | C200 proxy graph | C200 FP32-built graph | C200 proxy search ms/q | C200 FP32-built search ms/q | C200 proxy QPS | C200 FP32-built QPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | .942 | **.948** | 2.607 | **2.168** | 264.951 | **302.941** |
| 600 | **.970** | .968 | 3.914 | **3.054** | 196.459 | **238.813** |
| 800 | .974 | **.980** | 5.070 | **3.875** | 160.070 | **199.665** |
| 1000 | .980 | .980 | 5.748 | **4.661** | 144.481 | **172.571** |
| 1200 | **.988** | .982 | 6.656 | **5.416** | 127.746 | **152.645** |
| 1600 | **.992** | .982 | 7.991 | **6.800** | 109.178 | **126.014** |
| 2000 | **.994** | .986 | 9.040 | **8.087** | 98.017 | **108.423** |

At C200/ef2000: **proxy 497/500** exact neighbors versus
**FP32 graph 493/500**. At ef800, FP32 graph wins modestly
(.980 vs proxy .974); at ef400 FP32 also wins (.948 vs .942).
At ef1000 both return .980, but FP32-built search is faster
in these benchmark runs, offset by substantially higher
one-time construction expense. Thus neither topology
strictly dominates the other in the jointly measured
recall, search throughput and build time objectives.

For completeness, other pool depths:

| efSearch | C10 proxy | C10 FP32-built | C50 proxy | C50 FP32-built |
| ---: | ---: | ---: | ---: | ---: |
| 400 | .712 | .708 | .924 | .928 |
| 600 | .726 | .718 | .950 | .948 |
| 800 | .726 | .726 | .954 | .958 |
| 1000 | .728 | .724 | .958 | .958 |
| 1200 | .732 | .726 | .966 | .960 |
| 1600 | .732 | .726 | .970 | .960 |
| 2000 | **.734** | .726 | **.972** | .962 |

At C1000/ef2000 the FP32-built graph returned **.986**,
the same as its C200/ef2000 recall: more FP32 rerank
candidates do not solve the missed neighbor set at
this traversal budget. FP32-built graph query encoding
took **1.050 ms/query**; at C200 search/rerank
were 8.087/.086 ms/query at ef2000, effective **108.423 QPS**.
QPS excludes neural model inference and base embedding
generation. The proxy sweep used 1.074 ms/query query
encoding; throughput comparisons across separate runs
with only 50 queries are preliminary.

**Interpretation:** This is the second observed dataset
(BGE 1024D and MiniLM 384D) where exact FP32 data-data
construction did not improve the **high-recall** HNSW
operating point relative to the cheap proxy construction.
A possible explanation is that proxy construction
better aligns graph connectivity with the search-time
quantized estimator, whereas FP32-built construction
optimizes exact FP32 geometry. This is a hypothesis,
not a demonstrated causal mechanism. Different HNSW
graph topology may also change traversal cost. The
Q50 Shakespeare verse-line dataset cannot settle
which method is generally preferable.

**Next controlled sensitivity test: graph connectivity.**
Added *benchmark-only* optional
`--graph-m M` and `--ef-construction N` suffixes
for both compact graph modes, preserving **M16 /
efConstruction200** defaults and accepting the existing
`--ef-sweep`. Values are validated to avoid invalid
HNSW parameters. These options require recompilation
and have **not** been built or exercised by the user
at the time of this note. Start with **M32 / efConstruction200**
to isolate a denser graph, holding all other parameters
constant; compare the ef-search/recall curve to the
existing M16 / efConstruction200 control. Only then
consider M16 / efConstruction400 as a separate
construction-breadth experiment. Increased graph M
also increases **HNSW link storage**, which is not
captured by the reported 66 B experimental data record.
Record actual index RSS or serialized graph size
before claiming an end-to-end memory advantage.

```bash
git pull
cmake --build . --target rabitq_centroid_probe
./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-minilm-f32-100k/base.fvecs \
  bench/shakespeare-minilm-f32-100k/queries.fvecs \
  --compact --graph-m 32 --ef-construction 200 \
  --ef-sweep 400,600,800,1000,1200,1600,2000
```

All conclusions remain **ANN fidelity against the
output FP32 embeddings**, not independently rated
semantic relevance or Q8-vs-F32 encoder ablation.
No production codec or HIX format changes.


### Shakespeare 100K MiniLM proxy graph M32: confirmed connectivity sweep

The user reran the identical MiniLM-labeled **N100000, Q50, D384,
k10, K10 learned centroids, L2, M16-to-M32 connectivity** experiment
with `--compact --graph-m 32 --ef-construction 200 --ef-sweep
400,600,800,1000,1200,1600,2000`. The previous proxy graph used
**M16/efConstruction200** on the same .fvecs pair. Corpus, queries,
codec, centroid count, quantized search-time metric, proxy
data-data construction metric and candidate depths were unchanged.
This isolates the effect of doubling the maximum HNSW link
connectivity; it does not independently control the increased
graph memory or per-query graph visit costs.

The centered exhaustive-codec oracle is **.734 at C10, .976 at
C50 and 1.000 at C200/C1000**. At the candidate pool C200:

| efSearch | C200 M16 proxy graph | C200 M32 proxy graph | exact FP32 neighbors M32 | C200 M16 effective QPS | C200 M32 effective QPS | M32 search ms/query |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | .942 | **.982** | 491/500 | 264.951 | 194.710 | 3.931 |
| 600 | .970 | **.990** | 495/500 | 196.459 | 158.553 | 5.106 |
| 800 | .974 | **.998** | 499/500 | 160.070 | 127.530 | 6.639 |
| 1000 | .980 | **1.000** | **500/500** | 144.481 | **107.964** | 8.056 |
| 1200 | .988 | **1.000** | 500/500 | 127.746 | 95.281 | 9.283 |
| 1600 | .992 | **1.000** | 500/500 | 109.178 | 80.973 | 11.141 |
| 2000 | .994 | **1.000** | 500/500 | 98.017 | 69.865 | 13.107 |

At **C200 / M32 / ef1000**, the compact graph agrees with
the centered exhaustive oracle on **all 500 exact neighbor
occurrences** across the 50 fixed Shakespeare literary questions.
This is **100% measured recall on a small, reused query set**,
not proof of perfect recall for arbitrary queries or corpora.

Crucially, changing M can improve the recall-versus-throughput
frontier, not just recall at fixed ef: at similar effective QPS,
M32 ef800 gives **.998 at 127.530 QPS** versus M16 ef1200
**.988 at 127.746 QPS**. M32 ef1000 gives **1.000 at
107.964 QPS** versus M16 ef1600 **.992 at 109.178 QPS**.
M32 ef400 achieves .982 at 194.710 QPS, improving
both recall and throughput over M16 ef1000 (.980 at
144.481 QPS) on these separate benchmark runs. In
contrast, at equal ef the denser M32 graph usually has
lower QPS because more neighbors are examined.

Additional M32 results:

| efSearch | M32 C10 graph / centered codec oracle .734 | M32 C50 graph / centered codec oracle .976 | M32 C1000 graph / centered codec oracle 1.000 |
| ---: | ---: | ---: | ---: |
| 400 | .726 | .962 | — |
| 600 | .730 | .966 | — |
| 800 | .732 | .974 | — |
| 1000 | **.734** | **.976** | — |
| 1200 | .734 | .976 | — |
| 1600 | .734 | .976 | — |
| 2000 | .734 | .976 | **1.000** |

Because the existing `--ef-sweep` automatically requires
efSearch at least twice the requested candidate depth,
C1000 was evaluated only at efSearch2000, and achieved
100% FP32-neighbor recall (66.429 effective QPS).

**Cost:** M32 graph construction took **31.342 seconds**,
versus **24.481 seconds** for the previous M16 run
(+6.861 seconds / **+28.0%**). M32 data payload remains
**66 B/vector** (60B code, 2B centroid ID, 4B
experimental marker), *excluding the expanded
HNSW link arrays*. K10 training .089 seconds,
FP32 exact truth 1.410 seconds, learned base encoding
10.947 seconds, graph query encoding **1.109 ms/query**
in this run. At C200/ef1000 graph search took 8.056
ms/query and rerank .098 ms/query. Effective QPS
includes graph query-code encoding but excludes model
inference and FP32 base creation. Neither full resident
memory nor serialized HNSW link bytes were measured.

**Decision:** For this MiniLM N100K/Q50 *recall-first
benchmark*, M32 proxy construction is the better
tested graph topology and ef1000 is the lowest
tested efSearch reaching the centered codec oracle
for C10, C50 and C200 simultaneously. Keeping ef>1000
adds measured latency without more recovered FP32 neighbors
on these fixed queries. This should not yet be a
production default: comparisons across independently
constructed M16 and M32 graph runs use short timing samples,
and 50 queries represent only 500 ground-truth IDs.

**Next isolated gate:** try **M24, efConstruction200**
on the same MiniLM input to see whether a smaller
connectivity budget approaches the M32 recall/QPS
frontier; reuse existing benchmark flags, no codec
changes required. Check graph memory/RSS and HNSW
link bytes separately because the 66B one-bit
experimental record is not an end-to-end memory
measurement. Then expand held-out queries and use
non-verse, longer text documents before extrapolating
the ideal M and ef choices. An efConstruction400
experiment should be a separate follow-up, not
mixed into the M sensitivity test.

```bash
./rabitq_centroid_probe 100000 50 10 1000 10 l2 \
  bench/shakespeare-minilm-f32-100k/base.fvecs \
  bench/shakespeare-minilm-f32-100k/queries.fvecs \
  --compact --graph-m 24 --ef-construction 200 \
  --ef-sweep 400,600,800,1000,1200,1600,2000
```

All findings concern ANN recovery relative to the **same
MiniLM-derived FP32 output embeddings**, not independently
judged Shakespeare relevance, and do not distinguish encoder
weight precision. No production HIX changes were made.


### Shakespeare 100K MiniLM proxy graph M24: confirmed connectivity midpoint

The user ran the same **N=100000/Q=50/D=384/k=10** MiniLM-labelled
Shakespeare .fvecs pair, K10 learned centroids, L2, proxy-built
compact graph, and `efConstruction=200` with
`--graph-m 24 --ef-sweep 400,600,800,1000,1200,1600,2000`.
This completes the tested M16/M24/M32 connectivity sweep with
the **same corpus, queries, quantizer and construction metric**.
Each value of M entails a separate, deterministically constructed
HNSW topology; all efSearch settings within a single run reused
that graph. The centered-codec exhaustive oracle at C200 is
**1.000 (500/500 exact FP32 top10 occurrences)**.

| efSearch | C200 M16 proxy recall | C200 M24 proxy recall | C200 M32 proxy recall | M16 effective QPS | M24 effective QPS | M32 effective QPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400 | .942 | **.976** | **.982** | 264.951 | 235.626 | 194.710 |
| 600 | .970 | **.988** | **.990** | 196.459 | 182.261 | 158.553 |
| 800 | .974 | **.990** | **.998** | 160.070 | 148.132 | 127.530 |
| 1000 | .980 | **.994** | **1.000** | 144.481 | 113.110 | 107.964 |
| 1200 | .988 | **.998** | **1.000** | 127.746 | 103.520 | 95.281 |
| 1600 | .992 | .998 | 1.000 | 109.178 | 62.694 | 80.973 |
| 2000 | .994 | .998 | 1.000 | 98.017 | 70.713 | 69.865 |

At C200, M24's nearest tested approach to the exhaustive
oracle was **.998 / 499 of 500** at efSearch1200 or greater,
and it did not reach 1.000 on these 50 queries. The M32
graph reached **.998 / 499 of 500 at ef800** and
**1.000 / 500 of 500 at ef1000**.

Crucially, the M24 **recall/throughput frontier** is not
a better tested compromise than M32 for this Q50 workload:
- **At ~127.5 QPS**, M16/ef1200 returns .988, while
  **M32/ef800 returns .998**.
- **Around ~105 QPS**, M24/ef1200 returns .998
  at 103.520 QPS, while **M32/ef1000 returns 1.000
  at 107.964 QPS**.

Other M24 results:

| efSearch | C10 graph / .734 centered oracle | C50 graph / .976 centered oracle |
| ---: | ---: | ---: |
| 400 | .728 | .958 |
| 600 | .728 | .964 |
| 800 | .728 | .966 |
| 1000 | .732 | .970 |
| 1200 | **.734** | **.974** |
| 1600 | .734 | .974 |
| 2000 | .734 | .974 |

For C1000/ef2000, M24 returned .998, the same as
C200/ef2000, matching the observation that the limiting
factor on these queries is not merely number of exact-FP32
rerank candidates.

**Build, encode, and memory caveat:** M24 compact HNSW
construction took **28.357 seconds**, versus M16
**24.481 s** (+15.8%) and M32 **31.342 s** (+28.0%
relative to M16) from separate runs. Mean residual
squared norm remains .611; K10 training took .089 s,
learned base encoding 10.953 s, query encoding in graph
mode **1.054 ms/query**. All three proxy node data records
remain **66 bytes** (60B code, 2B center, 4B test marker),
**excluding HNSW link arrays and metadata**, which increase
with M, and excluding external FP32 corpus retained for
rerank/truth. We did not measure total graph allocated
bytes, serialized graph size, or process RSS.

**Timing quality:** M24 ef1600 search took 14.790
ms/query and ef2000 took 12.982 ms/query, despite
the wider efSearch; this inversion highlights that a
single 50-query timing sweep is noisy and the QPS
figures must not be used for small percentage claims.
Replicate timing runs / use more queries before claiming
a stable latency frontier.

**Provisional architectural decision:** keep
**proxy-built M32 / efConstruction200 / C200** as
the recall-first benchmark configuration, with
**ef800 = .998 at 127.530 QPS** or **ef1000 =
1.000 at 107.964 QPS**, evaluated solely on Q50.
The present evidence does *not* establish that M32
is memory-efficient or robust on unseen questions.
M24 may still offer better overall utility under a
strict memory budget, but memory is unmeasured.

**Highest-value next gate:** instead of more M/ef
tuning on the same 50 Shakespeare questions, measure
real index memory (including HNSW links, metadata and
external rerank vectors) and enlarge the held-out
query set substantially, ideally with more realistic
multi-sentence passages and independent semantic
relevance labels. Repeat M16/M24/M32 sweeps on the
expanded query set and report per-query recall, not
just 500 pooled top-k occurrences. Run a separate
efConstruction sensitivity experiment only after
the expanded evaluation reveals a remaining deficit.
No production HIX format/metric changes.


### New experimental gate: centroid K per model and corpus (hypothesis, not yet benchmarked)

The previous real-embedding comparisons fixed **K=10 learned centroids**
for both BGE-large Q8_0 (1024D) and MiniLM-L12-v2 F32 (384D),
at N5000 and N100000 Shakespeare verse-line passages. They
demonstrate centering is beneficial relative to a zero centroid,
but **do not establish that K=10 is optimal**, or that the
optimal K varies by model. The same embedding model applied
to a different document corpus can have very different
cluster occupancies, local anisotropy, residual distributions
and nearest-neighbor margins; K is therefore best thought of
as a **trained per-index hyperparameter**, keyed by
(model checkpoint / preprocessing, corpus distribution,
N and representative query workload), rather than a universal
codec constant or merely a per-model lookup table.

**Two coupled effects:** K changes the learned residual
distribution and estimator oracle, but also changes the
**stored-data graph-construction metric**. The proxy uses

```text
d_proxy(x, y) = ||c_x - c_y||^2 + d_sym(r_x, r_y)
```

and omits the cross term
`2(c_x-c_y)·(r_x-r_y)`; larger K can reduce mean
residual norm² while degrading the graph metric or
introducing sparse/empty clusters. Thus neither the
residual norm² nor exhaustive-codec recall alone
can select K; measure graph recall vs oracle recall.

**Existing evidence and headroom:** At K10, the
N100K centered exhaustive scan already covers
**500/500 exact FP32 top10 occurrences at C200**
for *both* BGE and MiniLM. The N100K BGE
oracle at C50 is **.994** while the MiniLM oracle
at C50 is **.976**. The most useful first test
of larger K is therefore the **C10/C50 oracle
quality, required candidate/search breadth and
overall query latency**, not C200 oracle recall
on the same 50 fixed queries (which cannot exceed
1.000). Use a larger held-out query set to avoid
overfitting these discrete 0.2pp increments.

**Implementation confounders to address before a large-K sweep:**
- The current benchmark calls
  `train_centroids(base, K, 4096)`, sampling only
  **4096 corpus vectors**, with K-means++ seeding and
  **six** Lloyd iterations. K64 averages just 64
  sample vectors per cluster before skew; training
  occupancy and stability need measurement.
  Make sample limit configurable and keep it fixed
  across compared K, with multiple training seeds
  if making robust claims.
- The current query path computes and encodes
  **one D-dimensional residual query per centroid**,
  repeating its orthogonal rotation K times.
  MiniLM/K10 graph query encoding cost ~1 ms/query,
  BGE/K10 ~9 ms/query; larger K may severely
  hurt QPS. For shared orthogonal rotation R,
  precompute `R*c_i`, rotate query once and use
  `R(q-c_i)=Rq-Rc_i` before quantizer-specific
  norm and scaling operations. Confirm numerical
  equivalence/recall before claiming speedup.
- Centroid metadata is K×D×4 bytes (FP32)
  plus **2 bytes centroid ID per data vector**
  in the learned-code codec, for K<=65535.
  But each query holds K transient query codes,
  and proxy graph construction has a cached K×K
  centroid separation matrix (float32).
  Track query scratch memory, peak RSS,
  build time, HNSW links/metadata and retained
  FP32 rerank originals, not solely the fixed
  66B (384D) experimental data record.
- Retraining centroids changes assignments and
  residual codes, so an index must persist its
  fitted centroids/K and normally re-encode
  data / rebuild graph when changing K.
  Production HIX design has not yet been changed.

**Proposed staged, model-and-corpus-specific ablation:**

1. Hold each corpus and model fixed, fix k10, use a
   larger query set. On **the same dataset**, test
   K=1,4,8,16,32 initially (possibly 64 after
   raising the training sample), compare mean
   residual norm², centroid occupancy and
   **exhaustive candidate-recall oracle at C10,
   C50 and C200**; no graph.
   K=1 is a **learned global center**, not the
   zero-centroid baseline (which is separately reported).
2. Retain the non-dominated K choices and test
   compact proxy HNSW with fixed **M32 /
   efConstruction200**, same efSearch sweep,
   reporting graph loss vs the K-specific oracle,
   end-to-end QPS including query encoding,
   total graph memory and construction time.
   Repeat on BGE and MiniLM **independently**;
   do not compare exact-neighbor IDs or raw
   QPS as a weight-precision ablation.
3. Only after selecting K candidates, revisit
   M/efSearch jointly to trace the recall–QPS–
   index-memory Pareto frontier. Validate on a
   disjoint held-out query set and at least one
   more realistic corpus, since the current
   Q50 Shakespeare questions are no longer
   a credible final-test holdout after repeated
   architecture selection.

Reproduction example for initial **oracle-only** K32
MiniLM100K check, from `build/`:

```bash
./rabitq_centroid_probe 100000 50 10 1000 32 l2 \
  bench/shakespeare-minilm-f32-100k/base.fvecs \
  bench/shakespeare-minilm-f32-100k/queries.fvecs
```

The fifth positional argument is centroid K, so no
code modification is needed to begin low-K comparisons.
The existing 4096-point training sample and Q50 query
limitations must be reported with every result.


### Autotune integration architecture: existing Schmate tuner audit

This section is a **design audit/proposal, not a production implementation**.
After the K-specific research proposal, we inspected the existing
Schmate autotune implementation on `feature/rabitq-paper-v1`:

- `include/EfSearchTuner.hpp`: online multiplicative efSearch update
  against a latency target (defaults: ef_min64, ef_max800,
  current_ef200, target20ms, factor1.25); binary save/load to
  the `.eft` sidecar. This tuner **does not measure recall**.
- `include/epsilonTuner.hpp`: adapts search-radius epsilon
  based on a smoothed count of returned results; save/load
  to `.eps`.
- `include/AdaptiveSearchController.hpp`: owns both runtime
  tuners, exposes `update_after_knn` / `update_after_epsilon`,
  `get_ef`, and save/load operations using
  `IndexFileExtensions::tuner` and `::eps`.
- `include/HnswConfig.hpp`: `auto_tune_ef` and
  `auto_tune_eps` flags; config fields already include M,
  ef_construction, ef_search, specification and model_name.
- `src/BertIndex.cpp`: sets controller flags, calls
  `index->setEf(search_ctrl.get_ef())` before a kNN
  traversal, feeds back **HNSW traversal elapsed time**
  through `update_after_knn`, and saves the adaptive state
  in its destructor.
- `src/ShardedIndex.cpp`: independently allocates one
  `EfSearchTuner` per shard, sets ef before each shard
  search, and updates it with time for the shard search
  function. This timing scope may include more work than
  the BertIndex traversal timer.

**Implication:** A new `RaBitQIndexTuner` should **not**
merely be a third `update_after_query` parameter inside
`AdaptiveSearchController`. Centroid K, centroid coordinates,
training sample size, quantization rotation/seed,
graph-construction metric, M and efConstruction are
**build-time parameters**. Changing them changes the
encoded records and/or HNSW topology, so they require
a training/rebuild pass. Query-time efSearch and candidate
reranking depth can still be controlled by the existing
online tuning layer after the index has been built.

**Recommended split and responsibilities:**

1. **Offline `RaBitQIndexTuner`** (fit before constructing
   a production index): using a corpus reservoir sample
   and representative *calibration* queries, select a Pareto
   set of K / centroid training budget / compact graph M /
   efConstruction / candidate pool / search ef. Evaluate
   exhaustive codec-oracle recall against exact FP32
   neighbor truth first, then build only promising graphs.
   Track end-to-end search latency, build cost, HNSW link
   bytes, quantized payload and any external FP32 rerank
   memory. Select configurations satisfying
   user-specified recall, latency and memory constraints,
   rather than minimizing residual norm or latency alone.
2. **Persist an immutable `RaBitQIndexProfile`** with the
   actual index (index version/codec, dimension, embedding
   checkpoint identity, preprocessing/pooling, K, center
   vectors, rotation seed/projection identity, graph M and
   efConstruction, search mode and validated calibration
   summary). Since centers/codes are necessary for
   decoding/scoring, avoid using an unverified independent
   sidecar without atomic identity checks against HIX.
   A per-shard index may have a separate fitted profile
   if its corpus distribution differs.
3. **Runtime `AdaptiveSearchController` + tuned efSearch**:
   reuse the existing EfSearchTuner *after* index selection,
   but bound it by a search-ef range established by
   offline recall calibration. A latency-only tuner cannot
   guarantee recall under a latency target, and its
   current default `ef_max=800` would not reach the
   MiniLM M32 ef1000 setting that recovered 500/500
   FP32 neighbor occurrences on the Q50 experiment.
   If a recall floor is infeasible under latency/memory
   limits, surface that conflict rather than silently
   lowering recall. In the future drift monitoring could
   request a controlled retraining/rebuild; do not mutate
   K for individual live queries.

**Existing tuner integration issues discovered during audit
(separate follow-up, not fixed here):**

- `EfSearchTuner::update_after_query` assigns
  `last_query_time_ms = elapsed_ms` **before** its
  `else if (num_elements && last_query_time_ms == 0.0)`
  initialization branch. For normal positive latency
  targets, that branch cannot be reached: if latency is
  zero, the preceding increase-ef condition wins.
- `BertIndex` has its own `search_ctrl`, while
  `ShardedIndex` independently owns `shard_tuners`.
  Under configurations enabling both, per-shard
  `setEf` can be overwritten by the BertIndex
  controller and the two can measure different latency
  scopes. Establish one owner of efSearch adaptation
  per active index/shard before extending runtime tuning.
- The repo defines `AdaptiveSearchController::load`,
  but current `BertIndex.cpp` uses `search_ctrl.save(name)`
  in its destructor and **no matching load call appears
  in that implementation**. Inspect and repair state
  restoration/path selection before using tuner
  persistence as an invariant.
- The current `.eft` and `.eps` serializers write
  native binary fields without a version/checksum and
  return success without testing individual writes
  or a fully read record. New RaBitQ learned state
  deserves versioned, validated persistence, not a
  direct copy of those serializers.

**Incremental implementation milestone:** add a small,
testable offline tuner API to the experimental benchmark,
taking `CalibrationData`, an independent `ValidationData`,
resource budgets and a fixed set of K candidates. It should
output a versioned *proposed* immutable profile and full
measurements, **without touching production HIX yet**.
Its first run should tune K for MiniLM and BGE separately
on representative corpora and many held-out queries.
Only after validated results should we add profile
serialization and production activation. This keeps
the existing online autotuners useful while preventing
build-time index decisions from silently changing at
query time.


### RaBitQ calibration-query sourcing: cold start and user-provided sets

**Design clarification after review of Schmate's existing autotune interface.**
The project's original tuning intent, as described by its author,
was to collect **X observed queries** when users lack a representative
training set, while still allowing an explicit externally supplied
query set. That is a reasonable cold-start policy, but observed
queries are not guaranteed to be representative of tomorrow's query
distribution. The *current branch source* `EfSearchTuner`,
`EpsilonTuner` and `AdaptiveSearchController` was reviewed:
these adapt from **per-query latency and result-count feedback**
and expose setters/update interfaces, but do **not** themselves
show a persistent X-query embedding collector or a recall-ground-truth
calibration API. Do not equate accumulated latency observations with
a labeled or FP32-oracle recall evaluation set. An older or external
query-input interface may exist, but is not established by this
audit.

**Separate three populations:**

1. `CorpusTrainingSample`: reservoir/stratified sample of base
   document embeddings, **never query-derived**. Used to fit K
   centroids, quantization and eventually proxy graph topology.
   This can be obtained from the index corpus without end-user
   query files.
2. `CalibrationQueries`: representative *embeddings of user
   queries*, either user-supplied (preferred if genuinely
   representative), observed online in a privacy-aware bounded
   reservoir, or provisionally generated from corpus text.
   Each query needs exhaustive **FP32 top-k over the corresponding
   full base** for true ANN recall calibration, unless the
   calibration is explicitly labeled an approximation. Human
   relevance labels are *not* needed for ANN fidelity.
3. `ValidationQueries`: disjoint subsequent queries or a
   separately provided holdout, **not reused for parameter
   optimization**. Check per-query recall distributions and
   confidence intervals, not only pooled neighbor occurrences
   treated as independent samples. Recalibrate on workload
   drift and if the confidence lower bound drops below the
   service's policy threshold.

**Mode selection, to preserve the existing user's design intent:**

- **Explicit mode:** allow users to supply calibration and
  validation query embeddings/texts (after validating model,
  preprocessing and dimension), without forcing traffic capture.
- **Observed mode:** if no explicit set is available, sample
  X live queries per index/shard with bounded, opt-in and
  privacy-conscious buffering, stratification where available,
  de-duplication, temporal holdout and minimum coverage checks.
  Do not auto-assert recall from a tiny or highly repetitive X.
- **Cold-start mode:** fit a basic codebook from corpus data and
  start from a conservative known-compatible graph/ef setting.
  Corpus-derived pseudoqueries (with self-matches excluded)
  can provide a useful *provisional* smoke test but are
  **biased toward corpus-neighbor geometry** and cannot
  validate a real end-user workload. Once enough real queries
  arrive, run oracle-based offline calibration and build a
  candidate upgraded profile; promote atomically only after
  independent validation, or report "uncalibrated" explicitly.

**Important feasibility constraint:** The test harness keeps all
original FP32 corpus embeddings resident for exact top-k and rerank.
Production one-bit HIX may not. To truthfully measure recall against
the full corpus one must have an exact reference source (e.g.
FP32 corpus available during construction, a temporary
disk-streaming exact scan, or a separately retained oracle).
Scanning only a subset gives sampled-subindex recall, not
full-index recall. If an exact baseline is unavailable, the
tuner can monitor latency and surrogate diagnostics, but
must **not claim a verified recall floor**.

**Runtime guardrail:** Leave `K`, centroid vectors, graph M and
efConstruction immutable for an active index. Existing latency
autotune may vary efSearch **within the validated range** of
its index profile. That range is empirical and workload-specific,
not a mathematical guarantee; if latency cannot be met without
falling below it, surface the recall/latency conflict. New K
or M requires rebuild and a profile/version-compatible switchover.

This clarification records the architecture decision only.
No new query collector, autotuner implementation, production
HIX serialization or query-data retention policy was added.


### Deferred roadmap: independent code sketch inspired by MS RAG-GraphZero ideas

**Author-confirmed sequencing (December 2026):** after the
RaBitQ implementation becomes production-ready, revisit
the previously discussed **independently generated code sketch
inspired by readings about Microsoft's RAG-GraphZero ideas**
as a separate, follow-on project. The sketch is **not Microsoft's
project source code**, nor is it represented as code that
Microsoft published, licensed, or open-sourced. We make **no
claim** about the availability of Microsoft's own implementation.

This work is intentionally **out of scope for draft PR #12
and the current RaBitQ benchmark/production-hardening work**.

**Gate before starting the follow-on:** the RaBitQ HIX path
must have validated codec and index-identity persistence,
compatible save/load/reopen and graph construction,
a reproducible recall-constrained calibration/tuning
story using representative queries where available,
runtime safety boundaries, correctness and crash/recovery
tests, and credible storage/latency/recall benchmarks
beyond the fixed 50 Shakespeare queries. The present
`rabitq_centroid_probe` remains experimental and cannot
be described as production-ready on these data alone.

**Sketch status:** the author reports that a generated sketch
already exists from their reading of those ideas. A search of
the accessible Schmate repository did not locate it under
`GraphZero`, `RAG-GraphZero` or `GraphRAG`; the sketch's
actual contents, dependencies and interfaces have **not
yet been inspected** in this work. When RaBitQ reaches the
readiness gate, retrieve that **specific user-generated
sketch** and review it against the then-stable Schmate
retrieval API. Do not invent a substitute or conflate it
with any external project's source implementation.

This is a **roadmap note only**, not a claim that the
follow-on feature has been implemented, tested or scheduled
in Schmate.


### Implementation milestone: separate fitted-centroid RaBitQ space (pre-HIX)

Added `include/hnswlib/space_rabitq_centroid.h` with
`hnswlib::SpaceCentroidRaBitQ` as a **new, explicitly experimental
L2-only SpaceInterface**, *not* a mutation of existing RBQ1
zero-centroid `SpaceRaBitQ`. It is exposed by
`hnswlib/hnswlib.h` for direct use in focused benchmarks/tests,
**but `UnifiedIndex::create_quantized_space()` still creates the
original RBQ1 space for `OptBinMode::RABITQ`**. Production HIX
serialization, metadata and specification mode have not changed.

The new experimental stored record comprises **4-byte CRD2
marker + 2-byte centroid ID + full RBQ1 residual data code**
(66 B at 384D, excluding HNSW link arrays); a query is a
**4-byte CRQ2 marker + K RBQ1 asymmetric residual query codes**.
For a stored centroid ID c, query/data scoring applies the
existing one-bit asymmetric estimator to
`x-c` and `q-c`; stored/stored HNSW construction scores
`||c_a-c_b||² + d_symmetric_proxy(r_a,r_b)`.
This is the same intentionally cross-term-omitting
construction proxy measured by the probe. For now the class
uses **squared L2 only**; directly using the residual
inner-product estimator would *not* preserve original IP
ranking. On normalized FP32 originals, squared L2 ranking
also serves cosine/IP comparisons, but explicit API support
must be handled during integration.

Its `fit(samples)` uses deterministic K-means++
initialization and six Lloyd updates over a caller-supplied
corpus sample; candidate K is fixed at construction, limited
to **1..1024** in this experimental implementation to bound
the K×K centroid proxy table and per-query code size.
The **query path currently re-rotates every residual for
each centroid**. Performance work to share Rq across
centroids is still required before broad K tuning.

The separate **CRP2 v1 parameter stream** contains
magic/version/dimension/K, full FP32 center coordinates,
followed by the existing validated RBQ1 rotation parameters.
Loading requires matching dimension and K, rejects
unknown/truncated/nonfinite parameters, and does not
reinterpret a legacy RBQ1 stream. A fitted instance
cannot be refitted: changing its centers invalidates
stored codes and graph topology. This is a standalone
codec parameter stream, **not an approved production
HIX format**; full-file checksums/atomic profile binding
remain for later.

Added `tests/rabitq_centroid_space.cpp` to the optional
`SCHMATE_BUILD_ENERGY_TESTS` CTest group. Checks:
unfitted guards, malformed/nonfinite training samples,
fit/refit behavior, byte widths, asymmetric distances,
symmetric data-data proxy, invalid markers/IDs, codebook
save/reload with byte-identical codes, mismatched K/dim,
corrupt params, legacy RBQ1 rejection and a small HNSW
graph query.

**Verification status:** the new wrapper/test compiled
and executed locally against a minimal interface stub;
a full build against Schmate's actual HNSWlib and existing
regression suite **has not been performed** in this
assistant environment (no GitHub network checkout).
No GitHub Actions run/status check was available for
the commit. Verify from the user's existing CMake
build tree before proceeding:

```bash
git pull
cmake -S .. -B . -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build . --target rabitq_centroid_space_test rabitq_v1_test
ctest -R '(rabitq_centroid_space|rabitq_v1)' --output-on-failure
```

**Next integration gate after tests pass:** introduce a
**distinct, versioned HIX mode/metadata contract** for
learned-centroid RaBitQ, so readers select the correct
Space (and know K) *before* graph allocation, and
validate model/dimension/codec/codebook identity.
Fit centroids from a bounded corpus sample before the
first insertion, bind the codebook to each index or
shard and its crash-safe save/reload checkpoint,
and preserve old RBQ1 indexes unchanged. At that
point add corpus/model-specific **offline recall-
constrained K/M/efConstruction selection** and let
the existing online efSearch tuner respect validated
ranges. Performance claims still require more
representative held-out queries and actual HNSW
link-memory accounting. No GraphZero work was done.


### HIX milestone: explicit learned-centroid RaBitQ mode (integration test pending)

Following the user's successful **Mac CTest results on December 19, 2026**:
`rabitq_v1` **PASS (0.58s)** and
`rabitq_centroid_space` **PASS (0.15s)**,
we added an opt-in **HIX-integrated learned-centroid
codec mode** to the draft branch. The results above
verify the standalone RBQ1 + learned-space classes,
**not the new HIX integration test**, which has not
yet been run on the user's actual build.

**New, distinct mode:** `OptBinMode::RABITQ_CENTROID = 8`
(append-only relative to existing v4 mode numeric IDs)
with specification `L2-Binary-RaBitQCentroid`.
`HnswConfig::set_mode`, text spec parse/print and
`UnifiedIndex::create_quantized_space()` recognize
the new variant. It is **L2/BIN1-only**, uses the
`SpaceCentroidRaBitQ` estimator and proxy, and
preserves the existing zero-centroid
`OptBinMode::RABITQ = 5` construction and RBQ1
on-disk representation.

**Explicit training required:** constructing a new
learned-centroid HIX must call
`UnifiedIndex::fit_centroid_rabitq(K,
corpus_training_embeddings)` before `addPoint`.
The generic `fit` cannot silently select K,
and attempt to insert without a fitted codebook
fails closed. Subsequent fit/refit attempts once
trained or indexed are rejected. This is a
**low-level opt-in HIX integration**, *not yet*
automatic sampling/training from the Schmate
`BertIndex` or `ShardedIndex` text ingestion
pipeline. Such a workflow requires choosing K
and fitting from a corpus sample before the
first graph insert or rebuilding from a staging
index. That remains future work.

**HIX serialization:** the on-disk HIX header
keeps its existing v4 fixed-width layout.
A new HIX uses the **distinct mode ID=8** and
writes the **CRP2 v1 parameter stream** (magic,
version, dimension, K, FP32 centers and embedded
RBQ1 rotation parameters) before the saved
HNSW graph. On reopen, the loader and
`require_compatible_index()` validate the new
mode/metric/fitted state; `SpaceCentroidRaBitQ::
read_centroid_count` peeks K from the CRP2
header, restores the stream position and permits
constructing the correct K-sized distance space
*before* consuming the codebook or allocating
the HNSW graph. Unknown/corrupt headers, mismatched
metric/mode/dimension and conflicting fitted K
are rejected rather than being misinterpreted
as zero-centroid RaBitQ. Codebook and graph
are checkpointed inside **one HIX file**, not
via a separately mutable sidecar.

**Focused new CTest:** `tests/rabitq_centroid_hix.cpp`
(`rabitq_centroid_hix_test`) exercises a
K2/D15 trained HIX save/reopen, both
cluster searches, metadata-only preflight,
K mismatch, wrong RBQ1 reader rejection
and corrupt CRP2 header rejection. This test
has **not yet been compiled/executed in a
full Schmate build**, so completion is gated
on the following commands, from `build/`:

```bash
git pull
cmake -S .. -B . -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build . --target rabitq_centroid_hix_test \
  rabitq_centroid_space_test rabitq_v1_test
ctest -R '(rabitq_centroid_hix|rabitq_centroid_space|rabitq_v1)' \
  --output-on-failure
```

**After the HIX test passes:** implement the
corpus-reservoir training / fitting lifecycle,
version-aware model/corpus-specific
recall-constrained tuner, secure validation
of fit-before-insert and codebook identity
through sharding/merge, and representative
recall/latency/actual-memory evaluation.
The new HIX mode is **not production-ready**,
and no Microsoft-inspired label propagation
or RAG-GraphZero work was performed.


### BertIndex first-flush centroid training: bounded corpus reservoir

The user subsequently verified the initial learned-centroid HIX milestone
against real Schmate on macOS: **3/3 CTests PASS** —
`rabitq_v1` 0.47s, `rabitq_centroid_space` 0.16s,
`rabitq_centroid_hix` 0.15s (0.77s total). These results
**precede** the new `BertIndex`/shard integration below.

**New, not yet Mac-tested:** an opt-in
`L2-Binary-RaBitQCentroid` index now collects its
*initial corpus embeddings* using the existing durable
`.hix.deferred` vector queue, even with
`InsertionPolicy::Immediate`. No new user-supplied
training dataset or collected query embeddings are
required to fit centroids. The first explicit `flush()`
(or finalization) closes that queue, streams a bounded
deterministic reservoir of its FP32 corpus embeddings,
calls `UnifiedIndex::fit_centroid_rabitq` **before the
first graph insertion**, then replays all staged vectors
into the newly trained graph and saves the CRP2
codebook and graph in the HIX checkpoint.
Subsequent immediate inserts use the already-trained
codebook; deferred/adaptive admission continues using
its existing on-disk queue and graph release behavior.
An existing HIX always loads its persisted K/centers
rather than fitting again.

**Provisional first-index config, not tuned:**
`HnswConfig::rabitq_centroid_k = 10` and
`rabitq_training_sample = 4096`. These are **only**
seed values for new opt-in indexes; neither is
validated as optimal for any particular model/corpus.
The effective K of the first graph is
`min(requested_K, actual_reservoir_size)` so a tiny
index still works; its exact trained K is persisted
inside CRP2 and never silently changed by a later
config update. **Training timing matters:** an early
flush, including finalization of a very small batch,
can permanently select a small effective K and an
unrepresentative corpus sample. The finalized HIX
will require a separate rebuild to change K, and
its recall is **not** guaranteed or calibrated.
Query sampling for a future recall-constrained tuner
remains a separate research/implementation milestone.

The streaming reservoir uses fixed RNG seed
`0x524142495451`, caller-configured sample limit,
and a separate **128 MiB cap** on resident FP32 sample
bytes. On failure (bad/truncated/nonfinite queued
embeddings, inability to fit), the method raises
rather than building an unfitted graph.
The existing durable queue is removed only after
the save succeeds, as in the previous deferred
path. This is not yet a full transactional replay
or concurrent-ingestion proof.

**.hyp config migration:** `HnswConfig` serialization
is now **v4**, appending exactly
`rabitq_centroid_k` and `rabitq_training_sample`
after the v3 field layout. The loader still accepts
v1/v2/**v3** and assigns defaults for the new fields.
Dynamic `set/get`, `get_all_keys`,
`merge_overrides` and validation expose the
new controls (K 1..1024; sample between K and
1,048,576, with additional runtime memory cap).
The HIX itself **retains the unchanged v4 header**:
there is no new fixed-header field and no change
to zero-centroid RBQ1.

**Lifecycle boundaries:** a `ShardedIndex` automatically
flushes any staged learned-centroid corpus before
rolling over its first uncommitted shard, ensuring
the old shard has a discoverable HIX checkpoint.
The existing `merge_last_two()` implementation
does not yet atomically rebuild and swap a fitted
CRP2 codebook, graph and offsets, so learned-centroid
shard merges **fail explicitly** before mutation.
The standalone `UnifiedIndex::clear` resets
learned-centroid K, fitted state and space so that
a new corpus cannot reuse the previous codebook;
regular modes retain their old clear behavior.

**New focused test:** `tests/rabitq_centroid_ingest.cpp`
/ `rabitq_centroid_ingest_test`, registered under
`SCHMATE_BUILD_ENERGY_TESTS`, covers first-flush
training with no explicit query/training set,
small-corpus effective K, further immediate inserts,
search and reopen, deferred graph release/reopen,
shard rollover and safe merge rejection,
and v4 .hyp round-trip plus v3 compatibility.
The HIX regression additionally now tests codebook
invalidation and refit after `UnifiedIndex::clear`.

**Verification is pending for these new changes.**
From an existing `build/` directory on the
user's real Schmate checkout:

```bash
git pull
cmake -S .. -B . -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build . --target rabitq_centroid_ingest_test \
  rabitq_centroid_hix_test rabitq_centroid_space_test rabitq_v1_test
ctest -R '(rabitq_centroid_ingest|rabitq_centroid_hix|rabitq_centroid_space|rabitq_v1)' \
  --output-on-failure
```

**After this passes:** improve startup-window sampling
and crash/recovery guarantees, implement a validated
codebook-aware atomic shard-merge workflow,
then develop a **recall-constrained per-model/corpus
RaBitQIndexTuner** (K, M, efConstruction and search
budget), with true full-corpus FP32 oracle calibration
and representative, held-out query coverage.
This first-flush default is *not* a substitute for
recall-constrained tuning or a production readiness
claim; no GraphZero code was added.


### New two-path shard merge export: FP32 reuse or model rebuild

**Author-directed architecture:** shard merge has two intentionally different
purposes: **fast compaction without embedding-model inference**, and
**full re-embedding/reindexing when the model (or its embedding dimension,
preprocessing, or index codec) is changed**. Do not mix these responsibilities
in one unqualified `merge()` operation.

**New, not yet validated in the user's full Schmate/Mac build:**
`ShardedIndex::export_merged(output_directory, path,
target_embedder, target_config)`, with two explicit modes defined
in `include/ShardedIndex.hpp`:

| Path | Input | Work performed | Preflight limitation |
| --- | --- | --- | --- |
| `ShardMergePath::FastReuseFp32` | Each live chunk's **exact retained FP32 embedding**, source text and offsets | No embedding-model calls; trains a new shared CRP2 codebook on merged corpus if using RaBitQCentroid, re-encodes and builds a new HNSW graph | Exact FP32 originals must be retained for **every** live source vector, all shards must be checkpointed, same embedder instance, matching embedding dimension and metric |
| `ShardMergePath::RebuildWithModel` | Reconstructed original text grouped by SID within each source shard | Calls the **target embedder**, permits new model identity/dimension/config and target-model re-chunking; builds one or more fresh HIX shards | Source must contain readable natural-language text, not solely serialized vector payloads; target model and config supplied explicitly |

Both modes require the **standalone file-backed SentenceStore**,
the source shards to have been flushed (no dirty or pending deferred
vectors), and the caller to quiesce writes throughout export.
External/backend-owned sentence stores and concurrent writer snapshots
require separate contracts and are **not implemented**.

**Why no raw-code splice for learned centroids:** two independent
RaBitQCentroid shards can have equal K but *different FP32
center vectors and therefore different stored sign-code semantics*.
Even their M/ef settings may differ. Copying compact residual
records into a newly unified HNSW while interpreting them using
one of the source codebooks is incorrect. This first fast path
therefore requires retained exact FP32 originals and trains a
single new merged codebook without model inference. This may
be more expensive than a future validated codebook-identical
raw-copy optimization, but it does not claim one-bit codes
are interchangeable across separate training runs.
If originals are unavailable, fast mode **throws**;
it does *not* silently run the model or approximate-decode
the 1-bit payload.

**Output and publication:** both strategies build in a
**new sibling directory** named
`<target-directory>.merge-staging`, containing
`index.hix`, `index.obn`, `index.txt`,
`index.hyp` (configuration v4, with target model name),
and any `index_sN.*` resulting shards.
After full save and a read-only reopen/count check, the
staging **directory is atomically renamed** to the
caller-specified **new output directory** on the
same filesystem. Existing target or staging paths are
rejected; failed exports remove only their own
staging directory. This avoids overwriting or deleting
source shard files and makes a separate validated
generation available for later activation.
It does **not** yet implement automatic activation or
transactional in-place swapping of the currently
live shard collection. A higher-level generation
pointer/manifest should be introduced before
replacing live shards in production.

**Metadata and semantics:** fast mode copies all live
chunks, per-chunk SID/span/token-range metadata and
the true source FP32 embeddings through a new internal
`BertIndex::append_preembedded` method. The method
does not tokenize or infer, yet still trains the new
target HNSW quantizer as needed. Model-rebuild mode
reconstructs each SID's source text once **per source
shard**, then lets the target model tokenize,
embed and insert fresh chunks; the resulting vector
count may change. Rebuilding source-only
serialized-FP32-vector text is refused because the
generic append API would otherwise bypass inference.
Multi-field reuse of one SID and backend-specific
document reconstruction need separate validation.

**Why existing merges remain unchanged:** the original
`merge_two_parallel` pushes to one vector from
multiple worker tasks without synchronization, and
both original `merge_two_parallel` and
`merge_two_serial` write a merged HIX path
without consistently promoting its sentence/offset
files and live references. The new
`export_merged` does **not** call either of those
paths. Previous `merge()` and `merge_last_two()`
still exist for legacy callers; learned-centroid
use remains explicitly blocked there. Do not
assume those existing in-place functions have
been hardened by this change.

**New focused optional CTest:** `shard_merge_paths_test`
in `tests/shard_merge_paths.cpp` uses fake FP32
model embeddings and a small source shard rollover
to check: no model inference in the fast path,
one new merged shard, HIX/OBN/TXT/HYP publication
and reopen, source SID retention, full source HIX
file-byte immutability, target-model/dimension
change with fresh inference and reopen, rejecting
existing destinations, rejecting fast model
mismatches and refusing fast merge when FP32
originals were not retained.

**Verification gate** from the user's Schmate
`build/` directory, with optional tests enabled:

```bash
git pull
cmake -S .. -B . -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build . --target shard_merge_paths_test \
  rabitq_centroid_ingest_test rabitq_centroid_hix_test \
  rabitq_centroid_space_test rabitq_v1_test
ctest -R '(shard_merge_paths|rabitq_centroid_ingest|rabitq_centroid_hix|rabitq_centroid_space|rabitq_v1)' \
  --output-on-failure
```

**Status:** only the prior three focused codec/HIX tests
are confirmed on the user's Mac; the first-flush
ingestion tests and **new shard merge test remain pending**.
The high-level two-path architecture is now expressed
in concrete, explicitly opt-in code but is **not
a production merge guarantee** until tested with
larger shards, deletes, concurrent activity,
recovery, external sentence stores, and the
recall-constrained RaBitQ tuning path.


### Source-only model migration: no old embedding weights required

**Important follow-up refinement** to the two-path merge implementation:
model replacement should work when the *previous embedding
checkpoint is unavailable or retired*, not merely when an
old `ShardedIndex` object is still live.

A new **static API**,
`ShardedIndex::rebuild_stored(source_shard_basename,
output_directory, target_embedder, target_config)`,
provides that route for **standalone file-backed**
source shards. It discovers `source.hix` plus
`source_s1.hix`, etc.; loads only the **HIX v4
metadata header** to validate source model identity and
obtain the old vector dimension, and opens old
`.obn` offsets and `.txt` sources in **read-only**
mode. It does **not** create/load the old HNSW graph,
decode old quantization, or instantiate/run the old
embedding model. It groups existing live source chunks
by SID **within each source shard**, reconstructs
the natural-language source with `FileSentenceStore`,
rejects vector-only serialized text (which would
bypass inference), and calls the new target model
for chunking/embedding. The output is checkpointed,
reopened for validation and atomically published
as a **new output directory** with its target model
identifier and new HIX/codebook.

The model-changing branch of the member
`export_merged(..., ShardMergePath::RebuildWithModel,...)`
now delegates to this static file-based API.
The existing source `ShardedIndex` must be flushed
before the member call; callers that no longer have
the old embedder can use the static API directly
on its saved files. A separate **`FastReuseFp32`**
member path still explicitly requires the current
model instance and the exact original FP32
embeddings retained for reranking; both paths
remain out-of-place and do not replace the source.

**Source-side caveats:** the static API requires
a quiescent, complete standalone `.hix/.obn/.txt`
snapshot, compatible HIX v4 header, contiguous
shard prefix numbering and one logical source per
SID in a given shard. It does **not** yet handle
a former model's external/re-Isearch-owned
sentence-store backend, older incompatible HIX
metadata versions, concurrent writers,
multi-field references sharing the same SID,
or dynamic source snapshots; those require a
backend-aware source iteration contract.
Header validation is *not* full old graph
verification (which is unnecessary when
re-embedding the retained text). For output
publication, sibling staging directory creation
must succeed exclusively and target directory
collisions are checked again before rename;
a race-free cross-process no-replace
publication/activation mechanism remains pending.

`tests/shard_merge_paths.cpp` now additionally
covers `rebuild_stored` after closing the old
source index, including different embedding
dimension, new model inference, successful
reopen and no calls to the retired source
embedding model. These additions, like the
rest of the shard export code, are
**unverified on the user's actual build** until
the full CTest gate above runs.


## RaBitQ-Extended prototype (mode 9; RXP1)

The experimental `OptBinMode::RABITQ_EXTENDED` is **not** the old codec
named `RABITQ_EXTENDED` before HIX v4. The old code remains
`RESIDUAL_BIN_EXTENDED = 7`. The new mode has ID **9**, its own RDX1
stored-record marker and RXP1 parameter wrapper. Its configuration/specification
token is `RaBitQEx`, e.g. `L2-Binary-RaBitQEx`; no existing codebook or
index is silently reinterpreted.

It starts with the correct zero-centroid, asymmetric RBQ1 estimator. For
each stored vector, it selects the largest 64 (or D if D < 64) absolute
errors `r_i = (Rx)_i - alpha sign((Rx)_i)`. The stored correction contains
**both the original rotated dimension ID (u16)** and a signed 16-bit
quantized residual, with a per-vector step. The estimator adds
`sum r_i (Rq)_i` to the RaBitQ dot-product estimate. Unlike the
legacy heuristic, it never confuses the rank of a residual with its
coordinate. The stored sign coefficient is recalibrated against the
quantized corrections so a vector's self-dot remains its original norm
up to floating-point rounding.

384D payload: base RBQ1 60 B + extended marker 4 B + step 4 B +
64 x (dimension:u16 + residual:i16) = **324 B**, below a raw 384-byte
8-bit vector payload, excluding graph and per-index overhead. A query
still uses the existing 1544-byte asymmetric RBQ1 query format. Dimensions
above 65535 are rejected. The residual count is fixed for this first
experiment and recorded in RXP1 parameters.

**Important limitations:** The data/data graph-building distance still
uses the original sign-correlation proxy, not an FP32 graph. Sparse
corrections are not proven to improve retrieval recall, and proximity
to Q8 accuracy is a hypothesis requiring real-embedding benchmarks
against exact FP32 truth. This is intentionally opt-in and not a
production default.

The dedicated regression test covers the stored widths, exact-small-D
distance approximation, self/antipodal/query-amplitude invariants,
coordinate IDs, incompatible parameter headers, saved/reloaded codes,
and a HIX reopen:

```bash
cmake -S . -B build -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build build --target rabitq_extended_test
ctest --test-dir build -R '^rabitq_extended$' --output-on-failure
```

### RaBitQ-Extended versus Q8: graph-free FP32 oracle

Before trying to improve HNSW, measure the codec's **exhaustive** neighbor
ranking using `rabitq_extended_probe`. This is a manual experiment, **not**
a regression test or a measured performance claim.

```bash
cmake -S . -B build -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build build --target rabitq_extended_probe

# Fast first check: normalized 384D synthetic clusters, held-out queries.
mkdir -p bench
./build/rabitq_extended_probe 5000 100 10 200 --csv bench/rabitq-experiment.csv

# Same test with real held-out query embeddings from schmate_fvecs:
./build/rabitq_extended_probe 100000 200 10 200 \
  bench/fvecs-real-100k/base.fvecs \
  bench/fvecs-real-100k/queries.fvecs \
  --csv bench/rabitq-real-100k.csv
```

The probe reads exactly the requested N base and Q query records from
standard little-endian `.fvecs`, and normalizes both. Synthetic data now
use **independent seeds (base=1337, queries=424242)**; the rotation still
uses seed 42. The two
`.fvecs` sets should be generated by the same embedding model, with the
same preprocessing/prefix policy. This is a numeric index fidelity test,
**not** BEIR or human relevance evaluation.

The three code paths share **identical FP32 source vectors and oracle**:

- **RaBitQ (60 B at 384D):** RBQ1, asymmetric rotated FP32 query.
- **RaBitQEx (324 B):** RDX1/RXP1, 64 dimension-tagged signed i16
  residuals and the same asymmetric rotated FP32 query.
- **SchmateQ8 (384 B):** the *native* `SpaceQuantized<float>`
  `INT8/STANDARD` codec, with per-dimension min/max calibration from
  a deterministic, up-to-4096-vector **corpus-only** reservoir. Its
  stored **and query** vectors are quantized, consistent with the
  actual code path; this is not an idealized data-only Q8 estimator.

Report both the exhaustive **Recall@k** versus exact FP32 top-k and
the **Coverage@pool** of the codec's larger candidate set; they serve
different retrieval/reranking use cases. Also report mean absolute
error and RMSE of distances against exact FP32, measured over *all*
Q x N pairs. Query encoding costs are separate from exhaustive
distance scan plus top-pool selection. The CSV append option is useful
for making comparisons repeatable.

**Synthetic RNG collision discovered after the first run.** The
original synthetic seed (42) matched `generate_random_rotation`'s own
`std::mt19937(42)`, with the same `std::normal_distribution<float>`.
The first ten unrotated cluster centers therefore coincided with the
unorthogonalized random vectors used for the rotation's first ten basis
rows. Almost all cluster-center energy lies in the span of those ten
rows after rotation: this is an *adversarially sparse* distribution for
a sign-only codec. It is not representative independent synthetic
data. The initial (N=5000, Q=100) result was RaBitQ recall@10=0.173,
RaBitQEx=0.209, native Q8=0.970, but must **not** be generalized or
used as a sound argument against RaBitQ.

The corrected probe defaults to corpus seed 1337 and prints the
fraction of synthetic cluster-center energy in the first ten rotated
coordinates (independent-isotropic expectation about 10/384 = 2.6%).
To reproduce and expose the seed collision explicitly, run:

```bash
./build/rabitq_extended_probe 5000 100 10 200 --base-seed 42
```

Other older Schmate synthetic RaBitQ probes reused the seed-42 corpus;
their synthetic results may be subject to the same confound. Their
real-`.fvecs` paths are unaffected. Prefer the fixed-seed-independent
probe and real embeddings for decisions.

**Do not interpret the probe's latency as HNSW throughput.** There is
no graph here. Nor does the payload comparison include HNSW links,
quantizer parameters, retained FP32 matrices, or process memory. Measure
graph recall at matched accuracy targets only after deciding whether
the extended estimator is worth its added storage.


### Independent-seed first result (Mac, 2026-12-22)

With `--base-seed 1337`, normalized synthetic 384D embeddings,
N=5000, Q=100, k=10, pool=200, the rotated cluster-center energy in
coordinates 0..9 was **0.03302**, close to the independent isotropic
expectation **0.02604**. This eliminates the earlier obvious RNG seed
collision (but cannot make synthetic data representative of semantic
embeddings).

| Estimator | Recall@10 | Coverage@100 | Coverage@200 | L2 MAE | L2 RMSE | Scan ms/q | Query encode us | B/vector |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RaBitQ | 0.136 | 0.631 | 0.843 | 0.05875 | 0.07448 | 1.577 | 105.72 | 60 |
| RaBitQEx (64) | 0.228 | 0.797 | 0.951 | 0.04161 | 0.05279 | 1.991 | 104.32 | 324 |
| Schmate Q8 | 0.976 | 1.000 | 1.000 | 0.00112 | 0.00156 | 1.532 | 0.086 | 384 |

The codec-only gap is very large: RXP1 with 64 **16-bit** sparse
residuals spends 324/384 bytes per vector (84.4% of Q8) for much lower
top-10 fidelity, despite improving top-200 candidate coverage. No HNSW
parameter choice can fix this codec-only difference. The 95.1%
Coverage@200 is an *upper bound* on FP32-reranked Recall@10 if only the
200 RXP1 candidates are retained and exact original FP32 values are
available. Exact rescoring carries a separate storage/latency cost.

The sparse residual format costs **4 bytes per retained dimension**
(2-byte coordinate ID and 2-byte signed residual) and 68 bytes of
common overhead at 384D. To learn whether the bottleneck is the number
of corrected coordinates, an optional **manual-only residual-count
sweep** adds 16, 32, 78, 128, 256 and 384-coordinate variants while
keeping the usual 64-coordinate codec:

```bash
cmake --build build --target rabitq_extended_probe rabitq_extended_test -j 4
ctest --test-dir build -R '^rabitq_extended$' --output-on-failure
./build/rabitq_extended_probe 5000 100 10 200 --sweep
```

At 384D, the sweep's theoretical stored payloads are **132, 196, 324,
380, 580, 1092 and 1604 B** for 16, 32, 64, 78, 128, 256 and
384 residuals, respectively. Anything beyond 78 residuals already
costs more than the native 384 B Q8 payload. Explicit nondefault
counts are supported for isolated space experiments only; the
production HIX v4 mode `RABITQ_EXTENDED = 9` **still creates exactly
64 residuals** by default. RXP1 serializes count and rejects a
mismatched decoder. The sweep has **not yet been run on the Mac**, and
this document makes no claim about its outcome.

**Research direction:** If sparse K=78 is still substantially weaker
than Q8, increasing signed-residual precision beyond 16 bits will not
help much. A *dense* low-bit correction, without 2-byte dimension IDs
per entry, might allocate the byte budget better; it requires its own
codec design and rigorous comparison, not an assumption of superiority.


### Residual-count sweep: measured sparse format ceiling

Maintainer's independent-seed Mac run (normalized synthetic 384D,
N=5000, Q=100, k=10, pool=200, 2026-12-22):

| Code | B/vec | Recall@10 | Coverage@200 | L2 MAE | Scan ms/q |
|---|---:|---:|---:|---:|---:|
| RaBitQ base | 60 | 0.136 | 0.843 | 0.05875 | 1.559 |
| Sparse-16 | 132 | 0.156 | 0.879 | 0.05103 | 1.714 |
| Sparse-32 | 196 | 0.184 | 0.909 | 0.04771 | 1.827 |
| Sparse-64 (HIX default) | 324 | 0.228 | 0.951 | 0.04161 | 1.958 |
| Sparse-78 | 380 | 0.251 | 0.957 | 0.03913 | 1.998 |
| Sparse-128 | 580 | 0.304 | 0.986 | 0.03060 | 2.167 |
| Sparse-256 | 1092 | 0.657 | 1.000 | 0.01152 | 2.959 |
| Sparse-384 | 1604 | 1.000 | 1.000 | ~0.00000 | 3.755 |
| Native Schmate Q8 | 384 | 0.976 | 1.000 | 0.00112 | 1.504 |

The 384-coordinate almost-exact reconstruction is a strong positive
control for dimension IDs, residual decoding and the L2 estimator.
But sparse-78 (380 B) still gets only 25.1% top-10 recall against
Q8's 97.6% (384 B). **At Q8-like byte budgets, this particular sparse
i16+u16-ID representation is not competitive on this corpus.**
This is an exhaustive codec comparison, not HNSW recall or semantic
relevance; the results do not prove all sparse residual strategies
are poor.

### Dense low-bit research codec: RBD1 original, now RBD2/RDH2 (not HIX)

The next independent experiment, `SpaceRaBitQDense` in
`include/hnswlib/space_rabitq_dense.h`, is deliberately *not* wired
into `UnifiedIndex`, `OptBinMode`, or any persisted HIX version.
It retains the existing rotated-sign RBQ1 data code and asymmetric
FP32 query, then adds a **dense** per-coordinate signed correction
`r_i \approx (Rx)_i - alpha sign((Rx)_i)`. The residuals are uniformly
quantized with a single per-vector float scale and packed in a
little-endian signed bit stream. The sign coefficient is recalibrated
against the decoded corrections to retain self-dot consistency.

This prototype uses the maximum absolute residual for scaling and
**does not claim optimal scale selection**. It supports bit widths
2 through 6 for stand-alone research; the manual probe adds 2, 4,
and 6-bit controls initially, now expanded to 2/3/4/5/6 bits. It has separate data (RBD1) and parameter (RDP1)
markers so that saved parameters for different bit counts are rejected.
Its data/data graph-construction distance is still the inherited
symmetric sign proxy. Unlike the new sparse HIX mode, this **does not**
currently have any production integration.

For D=384, the **original v1 RBD1 format**, used in the historical
Mac measurements before the 2026-12-23 two-stage experiment, had
the following stored sizes including its markers/headers (research
v2 adds 4 B/vector for the separate adjusted coefficient):

| Dense residual bits/dimension | Packed correction | Data payload |
|---:|---:|---:|
| 2 | 96 B | 164 B |
| 3 | 144 B | 212 B |
| 4 | 192 B | 260 B |
| 5 | 240 B | 308 B |
| 6 | 288 B | 356 B |

The only goal is to test **how much accuracy we can buy with the
same byte budget**. As with the sparse probe, retain the native Q8
baseline, held-out queries and exact FP32 oracle; don't compare
graph latencies to these exhaustive scan timings.

```bash
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake -S . -B build -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build build --target rabitq_dense_test rabitq_extended_probe -j 4
ctest --test-dir build -R '^rabitq_dense$' --output-on-failure

# Same independent synthetic vectors, dense 2/3/4/5/6-bit vs base, sparse-64 and Q8
./build/rabitq_extended_probe 5000 100 10 200 --dense

# Optional wider comparison, includes sparse-residual counts
./build/rabitq_extended_probe 5000 100 10 200 --sweep --dense
```

**Status:** Dense codec/test/probe changes have been committed to the
draft PR but have **not yet been built or run by the maintainer**. No
accuracy, recall or latency improvement is claimed for the dense
candidate. Do not select a production codec based on the design alone.


### Dense low-bit probe: first Mac results (2026-12-22)

Independent-seed synthetic 384D, N=5000, Q=100, k=10, pool=200,
rotation seed=42, corpus seed=1337, Q8 training sample=4096. These
are empirical **graph-free** exact-FP32-neighbor comparisons from the
maintainer's Mac, *before* the dense hot-loop optimization below.

| Codec | Data B/vec | Recall@10 | Coverage@100 | Coverage@200 | L2 MAE | L2 RMSE | Scan ms/q | Query encoding us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base RBQ1 | 60 | 0.136 | 0.631 | 0.843 | 0.05875 | 0.07448 | 1.568 | 104.52 |
| Sparse-64 | 324 | 0.228 | 0.797 | 0.951 | 0.04161 | 0.05279 | 1.975 | 104.21 |
| Dense-2 | 164 | 0.149 | 0.667 | 0.886 | 0.04687 | 0.05979 | 4.038 | 104.26 |
| Dense-4 | 260 | 0.782 | 1.000 | 1.000 | 0.00617 | 0.00789 | 4.041 | 104.08 |
| Dense-6 | 356 | 0.941 | 1.000 | 1.000 | 0.00139 | 0.00178 | 4.109 | 105.50 |
| Native Q8 | 384 | 0.976 | 1.000 | 1.000 | 0.00112 | 0.00156 | 1.508 | 0.093 |

Dense 4-bit uses **32.3% less per-vector payload than Q8** with
78.2% direct recall@10 and 100% *observed* coverage@100/200 for this
particular synthetic dataset. That latter figure is not a general
guarantee; it would only enable exact FP32 rerank to recover all
top-k neighbors if the source FP32 vectors are retained elsewhere,
with a separate storage and latency cost. Dense 6-bit uses **7.3%
less payload** and trails Q8 by 3.5 percentage points in direct
recall@10. Its L2 MAE is close to Q8's, but scan time is **about
2.7x slower**. The baseline ~104 us query rotation, versus Q8's
~0.093 us query encoding, is another serious expense. No conclusions
about HNSW recall/latency or real semantic relevance follow.

**Performance experiment after these results:** the RBD1 query/data
distance path now computes the RBQ1 sign and dense correction in a
**single loop**, specializing packed-bit decoding for each supported
bit width; previously it performed two full query passes. The
separate `rabitq_dense_test` also compares that fused result against
an independently decoded two-pass RBQ1 reference, for irregular
dimensions, 2/3/4/5/6 bits, and both L2/IP.

```bash
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build build --target rabitq_dense_test rabitq_extended_probe -j 4
ctest --test-dir build -R '^rabitq_dense$' --output-on-failure
./build/rabitq_extended_probe 5000 100 10 200 --dense
```

**Status:** this fused scorer has **not** been built or timed by the
maintainer yet. Do not attribute any speed improvement to it until
the tests and repeat measurements confirm it.


### Fused dense scorer: Mac measurements (2026-12-22)

Maintainer measured the fused, single-pass dense scorer on the same
independent-seed synthetic 384D corpus (N=5000, Q=100, k=10,
pool=200). All direct recalls, pool coverages and errors matched the
previous two-pass implementation. Scan times improved substantially:

| Codec | Bytes/vector | Recall@10 | Coverage@200 | L2 MAE | Scan ms/query |
|---|---:|---:|---:|---:|---:|
| Base RBQ1 | 60 | 0.136 | 0.843 | 0.05875 | 1.584 |
| Sparse-64 | 324 | 0.228 | 0.951 | 0.04161 | 1.995 |
| Dense-2 | 164 | 0.149 | 0.886 | 0.04687 | 2.395 |
| Dense-3 | 212 | 0.560 | 1.000 | 0.01450 | 2.424 |
| Dense-4 | 260 | 0.782 | 1.000 | 0.00617 | 2.421 |
| Dense-5 | 308 | 0.898 | 1.000 | 0.00287 | 2.448 |
| Dense-6 | 356 | 0.941 | 1.000 | 0.00139 | 2.431 |
| Schmate Q8 | 384 | 0.976 | 1.000 | 0.00112 | 1.544 |

Compared with the first two-pass dense scorer, dense-4 scan time fell
from **4.041 to 2.421 ms/query** (~1.67x faster), and dense-6
from **4.109 to 2.431 ms/query** (~1.69x). Nonetheless, native Q8
remains about **1.57x faster** than dense-4 at exhaustive scanning,
and its query encoding was ~0.092 us versus ~105-108 us for
the rotated RaBitQ query. No NEON-specific scorer has been introduced
yet. Timing is single-run and not a confidence interval.

The 5-bit dense mode offers 308 B/vector (**19.8% less than Q8**)
and 89.8% direct recall@10. Its 100% observed coverage@200 on only
100 synthetic queries is not a robust real-embedding or BEIR guarantee.
All claims refer to **code-only** exhaustive search, not an HNSW
graph, index resident memory, or application latency.

**Missing baseline identified:** the experiment originally omitted
native calibrated `SchmateQ4` (192 B at D=384). The `--dense`
probe now also includes that actual `SpaceQuantized` INT4/STANDARD
code path, using exactly the same corpus-only calibration vectors
as native Q8, with both data and query codes quantized. Before
claiming a dense RaBitQ advantage, compare it against this simpler
same-budget-family quantizer. This Q4 control is **committed but not
yet built/measured on the maintainer's Mac**.

### Native calibrated Q4 control: measured on M1 Pro (2026-12-22)

The maintainer ran the new SchmateQ4 control on the same independent-seed
synthetic 384D dataset (N=5000, Q=100, k=10, pool=200). Both Q4 and Q8
fit on the **same 4096 corpus vectors**, with no query leakage. The
calibrated `SpaceQuantized` implementations quantize **both** stored
and query vectors, unlike asymmetric RaBitQ's rotated FP32 query.
These are exhaustive *codec-only* results, not HNSW or BEIR.

| Codec | Data B/vec | Query B | Recall@10 | Coverage@100 | Coverage@200 | L2 MAE | Scan ms/q | Query encode us | Corpus encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RaBitQ | 60 | 1544 | 0.136 | 0.631 | 0.843 | 0.05875 | 1.559 | 104.82 | 0.52993 |
| Sparse-64 | 324 | 1544 | 0.228 | 0.797 | 0.951 | 0.04161 | 1.963 | 104.47 | 0.57159 |
| Dense-2 | 164 | 1544 | 0.149 | 0.667 | 0.886 | 0.04687 | 2.364 | 104.52 | 0.53780 |
| Dense-3 | 212 | 1544 | 0.560 | 0.991 | 1.000 | 0.01450 | 2.379 | 104.23 | 0.53847 |
| Dense-4 | 260 | 1544 | 0.782 | 1.000 | 1.000 | 0.00617 | 2.369 | 104.79 | 0.53766 |
| Dense-5 | 308 | 1544 | 0.898 | 1.000 | 1.000 | 0.00287 | 2.394 | 104.10 | 0.53882 |
| Dense-6 | 356 | 1544 | 0.941 | 1.000 | 1.000 | 0.00139 | 2.392 | 104.31 | 0.53742 |
| **Schmate Q4** | **192** | **192** | **0.582** | **0.996** | **1.000** | **0.03990** | **2.236** | **0.109** | **0.00049** |
| Schmate Q8 | 384 | 384 | 0.976 | 1.000 | 1.000 | 0.00112 | 1.503 | 0.088 | 0.00044 |

**Interpretation:** Native Q4 dominates dense-3 on the tested
direct-recall / payload / exhaustive-scan / query-encoding axes:
58.2% versus 56.0% recall, 192 B versus 212 B, and 2.236 ms versus
2.379 ms scanning. Dense-4 obtains higher direct recall (78.2%),
but uses **68 B (35.4%) more stored bytes than Q4**, and its scan
plus query encode takes roughly 2.474 ms versus Q4's 2.236 ms
(not counting original FP32 inputs, model inference or reranking).
For **top-200 FP32-reranked candidates**, Q4 and dense-4 both
achieved 100% observed coverage on these 100 held-out synthetic
queries. A production reranker must retain/load exact vectors,
which changes total storage and latency; top-200 coverage is
not an unconditional HNSW or generalization guarantee.

Dense-5 is 308 B (19.8% below Q8) for 89.8% direct recall,
versus Q8's 97.6%; Q8 is faster and almost eliminates query
encoding cost. At this point no tested dense RaBitQ mode unambiguously
dominates the available native scalar controls.

**Next evidence gate:** repeat on real held-out `.fvecs` embeddings
(e.g. via `schmate_fvecs`), then construct comparable graphs and
measure recall/latency at matched recall and memory budgets. Also
compare same-budget bit allocations before low-level NEON tuning.
No further production HIX change is warranted from synthetic data
alone. The new `rabitq_dense` CTest result was not included in
the maintainer's reported probe output.

### First real-embedding probe: Shakespeare, 1024D (Mac M1 Pro, 2026-12-22)

The maintainer ran `rabitq_extended_probe 5000 50 10 200` with
`build/bench/shakespeare-100k/base.fvecs` and
`build/bench/shakespeare-100k/queries.fvecs`, `--dense`.
The probe L2-normalizes records, uses the **first 5,000 records**
of the base file and the available 50 query vectors, and computes
exact FP32 top-10 neighbors from those same base vectors. Native Q4
and Q8 share a 4096-element corpus-only calibration sample. These are
real embedding vectors, but still **graph-free approximate-neighbor
fidelity**, not BEIR semantic relevance, representative sampling of
all 100k vectors, or measured end-to-end search.

| Codec | Data B/vec | Recall@10 | Coverage@100 | Coverage@200 | L2 MAE | RMSE | Scan ms/q | Query encoding us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RBQ1 | 140 | 0.580 | 0.988 | 0.996 | 0.03432 | 0.04294 | 4.860 | 892.98 |
| Sparse-64 | 404 | 0.630 | 0.994 | 1.000 | 0.02912 | 0.03647 | 5.324 | 894.01 |
| Dense-2 | 404 | 0.636 | 1.000 | 1.000 | 0.02983 | 0.03750 | 6.783 | 892.02 |
| Dense-3 | 532 | 0.886 | 1.000 | 1.000 | 0.00970 | 0.01227 | 6.838 | 887.77 |
| Dense-4 | 660 | 0.938 | 1.000 | 1.000 | 0.00414 | 0.00524 | 6.901 | 891.40 |
| **Dense-5** | **788** | **0.970** | **1.000** | **1.000** | **0.00193** | **0.00244** | **6.886** | **913.82** |
| Dense-6 | 916 | 0.984 | 1.000 | 1.000 | 0.00094 | 0.00119 | 6.830 | 949.41 |
| Schmate Q4 | 512 | 0.874 | 1.000 | 1.000 | 0.03162 | 0.03469 | 6.658 | 0.263 |
| Schmate Q8 | 1024 | 0.992 | 1.000 | 1.000 | 0.00331 | 0.00461 | 4.817 | 0.258 |

Dense-5 gives **97.0% direct recall vs Q8's 99.2%** with
**23.0% fewer vector payload bytes** (788 versus 1024). Dense-6
gets 98.4% with 10.5% fewer vector bytes; Dense-4 gets 93.8%
with 35.5% fewer bytes. Dense-3 (532 B) edges out native
Q4 (512 B) in recall by only 1.2 percentage points, but costs
more to scan and incurs expensive query rotation. At k=10,
all dense 2..6 and Q4/Q8 variants had 100% observed coverage@200
on this 50-query, 5k-base test. Coverage is *not* direct recall
or guaranteed HNSW candidate recovery.

**Latency and encode:** Dense-5 takes 6.886 ms/query to scan,
plus 0.914 ms/query to rotate/prepare query code, compared with
4.817 ms scanning and <0.001 ms query encoding for Q8.
Encoding 5k stored 1024D RaBitQ vectors took ~4.5 s per codec,
compared with ~0.0012 s for native Q8. Current rotation applies
an explicit dense matrix multiply, O(D²) per vector.

**Total memory caveat:** `SpaceRaBitQ` persists a distinct D×D
FP32 orthogonal rotation, occupying **1024²×4 = 4,194,304 bytes
(4 MiB)** per codec instance at 1024D. For the 5k corpus,
Dense-5 stores 3.76 MiB vector payload **plus 4 MiB rotation
(about 7.76 MiB total, before graph/metadata)**, whereas Q8
vector payload is 4.88 MiB plus small per-dimension calibration
metadata. The Dense-5 vector-only savings (236 B/vector) amortize
the 4 MiB matrix overhead only above roughly **18k vectors**,
not on this small sample. The threshold is approximate and
excludes other memory, serialization and index overhead.

**Engineering priority:** test a much cheaper orthogonal
transform (e.g. randomized Walsh–Hadamard, convenient for
D=1024, which is a power of two), retaining a separate
experiment and measuring recall, numeric errors, parameter
size, query encoding and corpus encoding. A structured transform
is not distributionally identical to the existing random
orthogonal matrix. Real-dataset benchmarks need representative
base sampling across the full corpus and more varied query sets,
then matched-recall/matched-memory HNSW evaluation. This does
**not** justify new production HIX routing yet; PR stays draft.


### Two-stage coarse-to-dense and fast seeded Hadamard: research-only (2026-12-23)

**Motivation:** The 1024D Shakespeare probe (first 5k / 50 held-out
queries) reported **99.6% coverage@200 for baseline RaBitQ sign scores**,
but it measured each dense residual score for **all** stored vectors.
It did **not** implement coarse shortlisting followed by selective
residual refinement. Moreover, every original RaBitQ instance stores
a full 1024x1024 FP32 transform (4.00 MiB) and performs O(D²)
transform work on each input/query.

The draft branch now includes **two separate, opt-in experiments**:

1. **Real two-stage codec pipeline** (`--two-stage`): scan all N
   compressed stored vectors with *only* their sign-based RBQ1
   estimator; select top C coarse candidates; compute the actual dense
   correction for **only those C records**, then select top k.
   It sweeps C = 50, 100, 200, 500, 1000 (plus any distinct
   command-line k/pool values) subject to k<=C<=N. It reports:
   - **CoarseCap**, the observed recall ceiling from the coarse
     shortlist (fraction of FP32 oracle top-k represented among top C).
   - **Recall@k**, the *achieved* top-k recall after full dense score
     reranking of the C coarse candidates.
   - Stage-1 scan, shortlist selection, stage-2 rerank, combined
     mean/p95 time and query preparation time independently.
   No FP32 oracle values enter either live scoring stage. A C=N
   control should reproduce the codec's full-scan top-k rankings.

2. **Seeded normalized Walsh-Hadamard transform**
   (`--hadamard`): instead of holding a dense random orthogonal
   matrix, use R(x) = H*(S*x)/sqrt(D), where H is the orthogonal
   Walsh-Hadamard sign matrix (normalized by sqrt(D)), and S is a
   diagonal of deterministic Rademacher signs generated from seed
   **20261223**. It uses an in-place butterfly transform with
   O(D log D) complexity, strictly for **power-of-two dimensions**.
   At D=1024, it requires **zero D×D matrix bytes** versus 4,194,304
   bytes for the matrix rotation, but holds a **1024-byte cached sign
   vector**, a small seed/parameter header and a D-float working
   buffer per encoding call. This is not zero total transform memory.
   It is a different distribution from Haar-like random rotations;
   fidelity must be measured, not assumed.

**Critical correctness change — v2 dense experimental records:**
In the original RBD1 codec, the coefficient inside the embedded
RBQ1 code was overwritten with an adjusted value to preserve
self-distance when residual corrections were included. Using that
value alone for stage 1 does **not** reproduce original sign-only
RaBitQ rankings; it can spoil shortlist fidelity. New **RBD2**
(matrix) and **RDH2** (Hadamard) research records retain RBQ1's
original sign-only coefficient for stage 1 **and store the separately
adjusted coefficient in the dense correction header** for stage 2.
The new 4-byte adjusted-alpha field changes code widths and makes
this data format intentionally incompatible with old RBD1 records.
Persisted research parameters use distinct RDP2/RHP2 markers;
Hadamard params additionally store and verify the transform seed,
and its base params use separate RBH1 instead of RBQ1.

At **1024D**, research-v2 stored sizes are:

| Residual depth | Matrix Dense (RBD2) | Hadamard Dense (RDH2) | Native Q8 |
|---|---:|---:|---:|
| 2-bit | 408 B | 408 B | 1024 B |
| 3-bit | 536 B | 536 B | 1024 B |
| 4-bit | 664 B | 664 B | 1024 B |
| 5-bit | 792 B | 792 B | 1024 B |
| 6-bit | 920 B | 920 B | 1024 B |

Previously reported dense-mode metrics (e.g. Dense5 97% direct recall,
788 B/vector and ~6.9 ms scanning on Shakespeare) refer to **RBD1**,
before this extra alpha field. The refined L2 formula is intended
to remain mathematically identical; the new record and Hadamard
versions have **not** yet been compiled, tested, or benchmarked on
the maintainer's Mac, so no equivalence or speedup is asserted.

**Suggested isolated runs from the existing `build/` directory:**

```bash
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake -S .. -B . -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build . --target rabitq_v1_test rabitq_extended_test rabitq_dense_test rabitq_extended_probe -j 4
ctest --test-dir . -R '^(rabitq_v1|rabitq_extended|rabitq_dense)$' --output-on-failure

# Same matrix codec, real two-stage performance; isolates shortcut effect
./rabitq_extended_probe 5000 50 10 200 \
    bench/shakespeare-100k/base.fvecs \
    bench/shakespeare-100k/queries.fvecs \
    --dense --two-stage --csv bench/shakespeare-two-stage.csv

# Same base/query vectors, compare matrix vs Hadamard; measure both shortcuts
./rabitq_extended_probe 5000 50 10 200 \
    bench/shakespeare-100k/base.fvecs \
    bench/shakespeare-100k/queries.fvecs \
    --dense --hadamard --two-stage --csv bench/shakespeare-hadamard.csv
```

A `--csv file.csv` run appends full-codec results to `file.csv` and
the true coarse/refine rows to `file.csv.two_stage.csv`.
`--hadamard` requires a power-of-two embedding dimension; it will
reject the 384D synthetic dataset, and is suitable for the 1024D
Shakespeare files. Query rotation time, corpus encoding and transform
parameter bytes should be compared **at fixed codec bit width**.
The reported combined two-stage latency excludes query encoding,
which must be added separately for real end-to-end comparisons.

**Scope:** The new Hadamard path is opt-in. The default `SpaceRaBitQ`
constructor, its persisted RBQ1 parameters, the production
`RABITQ_EXTENDED=9` HIX codec, and all UnifiedIndex routing remain
unchanged. No two-stage HNSW integration is claimed: this is still
an exhaustive graph-free codec experiment. The Hadamard symmetric
data/data sign proxy has not been validated as a graph construction
metric. Real HNSW/BEIR evaluation remains a separate gate.
