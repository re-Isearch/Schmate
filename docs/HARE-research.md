# HARE — Hadamard-Accelerated Residual Estimation

Research notebook | 22–27 December 2026 | draft PR [#15](https://github.com/re-Isearch/Schmate/pull/15)

**Status as of 27 December:** experimental, graph-free codec research; not a production HIX mode. HARE is the Hadamard family of our RaBitQ-inspired dense residual estimator. HARE-Tune (internal nickname Harebrain) has an experimental measured-configuration selector. Native NEON LUT4 is the leading development candidate (1.405 ms mean, 1.479 ms pooled p95, 98.8% numerical recall@10, 100k vectors, 1024 dimensions, 1000 development queries); independent acceptance remains pending.

**Preliminary paper:** [HARE: Hadamard-Accelerated Residual Estimation for Graph-Free Vector Retrieval](HARE-research-note.md), v0.2 (includes the same-corpus strict CPU-only Faiss comparison). The paper begins from the principle “Nothing I do is new”: credit established techniques, report the particular combination and measured behavior, preserve negative findings, and avoid unsupported priority or superiority claims. The chronological notebook below retains historical statuses, earlier implementation choices and measurements for traceability.

## 1. Motivation and method

We began by investigating sparse residual refinement (RDX1/RXP1) of RaBitQ. Sparse correction did not provide the desired synthetic-data quality relative to Q8, motivating dense low-bit residuals. The research implementation retains the original sign-only coefficient for coarse retrieval and a separately calibrated coefficient for refined retrieval. Dense matrix rotation remains a reference, while HARE uses a seeded normalized Walsh–Hadamard transform.

For dimension D (power of two for HARE), define R = H diag(s)/sqrt(D), where H is the unnormalized Walsh–Hadamard matrix and s is a deterministic Rademacher sign vector from seed 20261223. Apply the signs and butterfly in O(D log D), instead of storing and multiplying an O(D²) matrix. At D=1024, the matrix reference stores 4 MiB; HARE caches 1024 sign bytes (plus other object state and scratch). Queries retain FP32 rotated coordinates.

Let z=Rx, t=Rq, sigma=sign(z), n=||x||², and L=||z||₁. The original sign coefficient a=n/L (zero if L=0). Set e=z-a sigma. For b residual bits, m=2^(b-1)-1, step h=max(|e|)/m, and c=clip(round(e/h),-m,m), with c=0 when h=0. Store c in a little-endian packed two's-complement stream. Recalibrate a'= (n-h sum(c_i z_i))/L, or zero when L=0. This preserves the self-dot identity up to floating-point rounding; it is not a claim of general statistical unbiasedness for the refined estimator.

Coarse dot estimate: a sum(sigma_i t_i).
Refined dot estimate: a' sum(sigma_i t_i)+h sum(c_i t_i).
Squared L2 estimate: n+||q||²-2 estimated_dot; inner-product distance: 1-estimated_dot.

The dense decoder computes both dots in one pass, with compile-time residual bit depth dispatch. Data/data graph proxy still uses the original sign-only symmetric score. Graph quality has not been evaluated here.

## 2. Record layout and configuration

At D=1024, the coarse prefix is 144 bytes: two 32-bit markers, 128 sign bytes, FP32 squared norm and original alpha. The suffix contains FP32 step, adjusted alpha and ceil(D*b/8) packed bytes. General payload = 24+ceil(D/8)+ceil(D*b/8) bytes. Query width = 8+4D bytes. RBD2/RDH2 and RDP2/RHP2 distinguish the research transform families; the native arrays do not define a new persisted format.

| Residual bits (excluding sign) | B/vector at 1024D |
|---:|---:|
| 2 | 408 |
| 3 | 536 |
| 4 | 664 |
| 5 | 792 |
| 6 | 920 |

Two-stage search scans every coarse code, selects C candidates and decodes only those residuals, returning top k. CoarseCap is the fraction of oracle top-k contained in that shortlist; it bounds final recall. C=N is the exhaustive refined ranking control.

LUT4/LUT8 precompute signed query sums for 4/8 coordinates per lookup. For each group, all 2^g sign patterns are represented; table construction uses double arithmetic. FP32 optionally rounds table entries once, but both variants accumulate in FP64. At D=1024 the FP64 tables occupy 32/256 KiB. Table construction is timed. U4/U8 use independent accumulation chains across groups of one record; B4/B8/B16 traverse groups across multiple records. T4/T8/T16 physically transpose full coarse blocks into group-major sign bytes followed by lane-major norm/alpha pairs and markers. Incomplete blocks remain vector-major, without padding. Native refinement gathers a prefix into reusable scratch (144 B at D=1024), then reads the residual directly. No handwritten SIMD intrinsics or assembly.

The initial split experiment duplicated the prefix; native split allocates only the coarse array and residual array, encoding through one temporary record. At 100k vectors this removes 14.4 MB (13.73 MiB) of duplication. Native transposed storage has the same payload. See [hare_config.h](../include/hnswlib/hare_config.h), [hare_storage.h](../include/hnswlib/hare_storage.h), [space_rabitq_dense.h](../include/hnswlib/space_rabitq_dense.h), and [probe](../tests/rabitq_extended_probe.cpp).

Typed axes: HareResidual, HareLayout, HareKernel, HarePrecision, HareSearch. Enumerations are research configuration identifiers, not disk ABI. Transposed layout must match block kernel; FP32 table requires LUT; exhaustive research configuration uses scalar interleaved. The legacy CLI maps to this configuration (not yet a sole internal source of truth). The current Split layout enum does not by itself distinguish duplicate versus native allocation; the probe flag does.

## 3. Experimental history

The following historical figures are **conversation-reported**, not independently re-extracted from archived raw logs for this document. Treat them as a research trail, not publication-ready measurements. Archive the original logs and exact revisions before formal reporting. Times in this table are illustrative across different sessions; no confidence intervals or matched-recall comparisons.

| Experiment | Observation |
|---|---|
| Sparse residual | Insufficient synthetic quality versus Q8; moved to dense residuals. |
| Dense matrix, 5k Shakespeare, 50 queries | R5 recall 97%, Q8 99.2%, Q4 87.4%. |
| Seeded Hadamard, 5k | R5 97.6%, R6 98.6%; reported query encoding ~2.29 us vs matrix ~925 us. |
| Scalar two-stage, 100k | R5 97.4%, R6 98.6%; C=200 CoarseCap 100%; R5 ~93.47 ms. |
| LUT4 then LUT8 | R5 ~24.91 then ~15.43 ms, no reported recall loss. |
| Duplicate split prefix | ~9 ms total, substantially improved locality. |
| FP32 table | No demonstrated improvement on M1 Pro; retain FP64 reference. |
| U4/U8 | U4 ~4 ms coarse; U8 did not improve it. |
| Original B4/B8/B16 | Coarse 4.126/4.473/5.561 ms, U4 control 4.124 ms. Larger blocks negative. |
| Duplicate transposition | T4 modest improvement; T8/T16 not preferred. |
| Native split | Removed duplicate prefix, reported similar timings and aggregate accuracy. |
| Native transpose | Latest raw-log results below. |

Important implementation checkpoints: [dense test fix](https://github.com/re-Isearch/Schmate/commit/1b9f1cd3bca9ea84b27930d794808fa9b7d73f4b), [LUT](https://github.com/re-Isearch/Schmate/commit/6288eaef9462768ed8dea896f9435edb1061da75), [focused probe](https://github.com/re-Isearch/Schmate/commit/53c10a9f56efd2d3cd3e84db20d1a6f20a37937d), [duplicate split](https://github.com/re-Isearch/Schmate/commit/c6f9e3679de931f1cbc595c33aeacef8af68ffeb), [FP32 LUT](https://github.com/re-Isearch/Schmate/commit/e562e62cb3635c17f774cf5550886bf9a7361350), [unroll](https://github.com/re-Isearch/Schmate/commit/a8d0df20337db19462d3de236c39da9dcf6184af), [BlockScan](https://github.com/re-Isearch/Schmate/commit/2fda86c759f5567aedf3affc9a4c79ed3a5ea5b2), [transpose](https://github.com/re-Isearch/Schmate/commit/581570ccf918ce4d7225306243417520b43dedfb), [configuration](https://github.com/re-Isearch/Schmate/commit/613a9dcd743be5a37d848ea36b41a60a3bf67c7d), [native split](https://github.com/re-Isearch/Schmate/commit/63c30f3fca0e3f37638b08ef1d5237d5c1129d1e), [native transpose](https://github.com/re-Isearch/Schmate/commit/1036ffc6fd15d6bb5a9c3ee4fd685fecb1e123e7).

## 4. Latest directly inspected benchmark (24 December 2026)

Source: operator-uploaded terminal log 11(20261224-172017), four complete runs; raw text is not currently archived in this repository. Hardware reported by operator: Apple M1 Pro. N=100000, Q=50, D=1024, k=10, pool=200, unit-normalized Shakespeare fvecs, squared L2, exact FP32 oracle with double accumulation, graph-free. Q4/Q8 use the same 4096 corpus-only calibration sample and quantized queries; HARE uses asymmetric FP32 queries. Actual compiler version/build flags, clock/thermal state and dataset hashes not recorded in this log.

### C=200, native storage, FP64 LUT8

| Variant | B/vector | Recall@10 | Coarse ms | Select ms | Fine ms | Total ms | p95 ms | Query encode us | Corpus encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R5 U4 | 792 | .974 | 4.04649 | .22314 | .29010 | 4.55974 | 4.73496 | 2.73750 | 1.00757 |
| R5 T4 | 792 | .974 | 3.90596 | .22038 | .31042 | 4.43676 | 4.58912 | 2.73250 | 1.02435 |
| R6 U4 | 920 | .986 | 4.04307 | .21899 | .28725 | 4.54931 | 4.73325 | 3.14582 | 1.01205 |
| R6 T4 | 920 | .986 | 3.95910 | .22324 | .29696 | 4.47930 | 4.86792 | 2.55918 | 1.05407 |

All CoarseCap=1.0 at C=200. T4 reduces mean search by 2.70% (R5) and 1.54% (R6), but R6 p95 increases by 2.85%; fine scoring is slower for both. One run per configuration cannot establish a robust winner. Exhaustive R5 U4/T4 scans: 127.06213/132.46461 ms; R6 U4/T4: 127.98632/133.17417 ms. T4 gathering has a cost, particularly for C=N. R5 MAE/RMSE .00199/.00251; R6 .00096/.00122, unchanged across layouts at printed precision.

### Candidate sweep

| C | CoarseCap | R5 recall | R6 recall | R5 U4 ms | R5 T4 ms | R6 U4 ms | R6 T4 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | .690 | .690 | .690 | 4.38323 | 4.25851 | 4.35395 | 4.23481 |
| 50 | .978 | .956 | .970 | 4.29784 | 4.16524 | 4.29795 | 4.22024 |
| 100 | .994 | .970 | .982 | 4.38190 | 4.25038 | 4.37703 | 4.30444 |
| 200 | 1.000 | .974 | .986 | 4.55974 | 4.43676 | 4.54931 | 4.47930 |
| 500 | 1.000 | .974 | .986 | 5.07675 | 4.97905 | 5.06909 | 5.00923 |
| 1000 | 1.000 | .974 | .986 | 5.87347 | 5.78693 | 5.86457 | 5.85116 |
| 100000 | 1.000 | .974 | .986 | 151.12028 | 162.83881 | 152.35576 | 167.01105 |

Total includes LUT prep, coarse scan, selection and fine ranking, excludes query encoding, oracle and diagnostic work. C=200 avoids 99.8% of full residual evaluations but still scans all coarse codes. Selection at C=10 is unexpectedly slower than C=50 in these measurements; do not assume monotonically increasing latency.

### Controls and memory

Q4 recall .904, MAE .03225, RMSE .03556, scan 124.03–128.12 ms. Q8 recall .998, MAE .00278, RMSE .00370, scan 89.29–90.48 ms. These are native Schmate implementations as measured, not optimized external baselines. R5 T4 is ~20.1x faster than its own Q8 scan including query encoding on this workload, **at lower recall**. Q8 is much faster to encode: ~.028–.060 s per corpus versus ~1.01–1.05 s for HARE.

| Variant | Coarse bytes | Residual bytes | Total bytes | MiB |
|---|---:|---:|---:|---:|
| Native R5 | 14400000 | 64800000 | 79200000 | 75.53101 |
| Native R6 | 14400000 | 77600000 | 92000000 | 87.73804 |
| Q4 | — | — | 51200000 | 48.82812 |
| Q8 | — | — | 102400000 | 97.65625 |

R5/R6 save 22.66%/10.16% of Q8 vector payload. These are array lengths, not RSS. Original FP32 matrices and all selected encoded corpora coexist; allocator, graph, Q8 calibration table, query state, LUT and scratch are not included in payload totals.

## 5. Reproduction and correctness

From build/ on the experimental branch:

```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake -S .. -B .
cmake --build . --target rabitq_extended_probe rabitq_dense_test hare_config_test -j 4
ctest -R '^(hare_config|rabitq_v1|rabitq_extended|rabitq_dense)$' --output-on-failure

for b in 4 8 16; do
  ./rabitq_extended_probe 5003 10 10 200 \
    bench/shakespeare-100k/base.fvecs bench/shakespeare-100k/queries.fvecs \
    --hare-only --hare-bits 5 --coarse-lut 8 --native-split \
    --coarse-block "$b" --coarse-transpose --verify-coarse
done

for r in 5 6; do
  ./rabitq_extended_probe 100000 50 10 200 \
    bench/shakespeare-100k/base.fvecs bench/shakespeare-100k/queries.fvecs \
    --hare-only --hare-bits "$r" --coarse-lut 8 --native-split \
    --coarse-unroll 4 --csv "bench/hare${r}-native-u4-100k.csv"
  ./rabitq_extended_probe 100000 50 10 200 \
    bench/shakespeare-100k/base.fvecs bench/shakespeare-100k/queries.fvecs \
    --hare-only --hare-bits "$r" --coarse-lut 8 --native-split \
    --coarse-block 4 --coarse-transpose --csv "bench/hare${r}-native-t4-100k.csv"
done
```

The operator previously reported all four CTests passing (13.91 s) after configuration tests were added, and subsequently reported passing split-equivalence tests. The configuration matrix checks 800 combinations, with expected 185 valid and 615 invalid. Split equivalence checks 6120 vector/query pairs (12240 bitwise coarse/refined comparisons) across metrics, residual depths and rotations. Native transpose tests ([4f3fbd6](https://github.com/re-Isearch/Schmate/commit/4f3fbd6d3be1f4448de24f8947c90c23b21a29db)) check physical bytes and bitwise scores for block sizes 1/4/8/16 and all tails. The latest uploaded log confirms native T4 runs, but contains neither these CTest results nor the 5003-vector verification output; those remain to be explicitly recorded. LUT verification uses tolerance 1e-6*(1+abs(reference)), rather than bitwise equality, because summation order differs.

## 6. Compiler-first optimization policy

On the Apple M1 Pro, our portable C++ LUT kernels benefited substantially from exposing independent accumulation chains to the compiler. The U4 experiment roughly halved coarse scan latency relative to U1; increasing to U8 did not improve it. Inspection of generated machine code during the investigation and the observed timings gave us no compelling motivation to handcraft SIMD or assembly for this hot path. The current kernels deliberately use ordinary C++, compile-time specialization and straightforward data layouts.

In particular, LUT8 involves data-dependent indexed loads, not simply contiguous arithmetic that can be assumed to benefit from wider vector instructions. The useful optimization was exposing independent work and reducing memory-access costs. This does not establish that the compiler auto-vectorized the entire loop or that a carefully engineered SIMD implementation cannot outperform it.

**Guidance for contributors:** please do not treat the absence of NEON, AVX or other intrinsics as an outstanding optimization task in itself. Begin with profiling, optimized compiler output and a portable baseline on the target architecture. Prefer compiler-friendly transformations and measure end-to-end effects, including LUT construction, candidate selection, refinement, numerical accuracy and memory overhead. Consider architecture-specific intrinsics only when a repeatable, material bottleneck and a measured improvement justify their maintenance and dispatch costs. Preserve a portable fallback; handwritten assembly is a last resort.

This conclusion is specific to the measured workload and machine, not a prohibition on SIMD for future kernels or other architectures. No controlled handwritten-SIMD-versus-portable benchmark was performed, and the original disassembly and compiler metadata should be archived before making more specific instruction-level claims.

## 7. Open work and publication discipline

- Archive raw logs, revision, compiler/flags, dataset hashes, hardware and thread configuration. Repeat with randomized run order and report distributions, not just best runs.
- Tune residual depth, candidate count and native layout independently. HARE-Tune should select a measured Pareto point given recall, latency and memory constraints, and report infeasibility when no candidate qualifies. Use separate tuning and held-out evaluation queries.
- Benchmark optimized native Q4/Q8 and FAISS RaBitQ/multi-bit/FastScan where available; verify actual ARM kernels and bit-count conventions (HARE residual bits exclude the sign). Compare at matched recall and comparable memory, including build, query prep, RSS and serialized size.
- Scale beyond 100k, test other corpora/dimensions/seeds, metrics and concurrency. Measure non-power-of-two support separately if padding is introduced.
- Decide persistent layout identifiers, seed/version semantics, validation, graph proxy and HIX/HNSW integration only after evidence supports them. No production claims yet.

The results establish a promising portable graph-free estimator on one workload, not superiority over FAISS or production ANN systems. Preserve negative results and account for every material overhead.


## 8. HARE-Tune and configuration exchange (2026-12-24)

The standalone C++ selector `hare_tune` consumes native two-stage benchmark CSVs, validates workload identity, groups repeated operating points, applies hard constraints and computes a Pareto frontier over minimum observed recall, mean of run means (including query encoding), worst run search-only p95 and encoded corpus payload. These aggregates are descriptive, not confidence bounds. The user can minimize mean, p95 or payload, or maximize recall. No feasible point returns exit 2, without relaxing constraints.

Native configuration exchange is flat key/value text (`--config selected.conf`); optional JSON reporting (`--json report.json`) is retained for external consumers. The existing editor imports KV transactionally, validates the staged configuration and persists HARE preferences in HnswConfig v5. No JSON parsing dependency in the editor or codec. The operator confirmed all seven fields round-trip, successful KV import and rejection/rollback of an incompatible scalar kernel with transpose4 (including rollback of a preceding valid depth change). These preferences do not activate a production HIX codec.

The standard-library Python driver `tools/hare_run.py` runs the existing C++ probe sequentially in seeded shuffled order. It retains separate CSVs/logs, records file/executable SHA-256 fingerprints, and invokes the C++ selector only after all jobs complete. It currently explores FP64 native U4/T4, residual depths 2..6.

### Repeated selection on the established tuning workload

Operator-supplied selection log and manifest summary: M1 Pro, Shakespeare, N=100000, Q=50, D=1024, k=10, normalized L2, 2 residual depths (5/6), 2 layouts (U4/T4), 3 repetitions, 12/12 completed, 28 distinct operating points, selector exit 0. Minimum recall requirement .98, minimize mean.

| Variant | C | Runs | Minimum recall | Mean incl. query encode (ms) | Worst run search p95 (ms) | Payload MiB |
|---|---:|---:|---:|---:|---:|---:|
| R6 T4 | 100 | 3 | .982 | 4.32104 | 4.65283 | 87.73804 |
| R6 U4 | 100 | 3 | .982 | 4.40157 | 4.60704 | 87.73804 |
| R6 T4 | 200 | 3 | .986 | 4.51901 | 4.84087 | 87.73804 |
| R6 U4 | 200 | 3 | .986 | 4.57114 | 4.79288 | 87.73804 |

Selected R6 T4 C100; earlier single-run mean including encoding 4.30700 ms (difference +0.33%). T4 has lower mean but higher worst run p95 at both candidate counts. This reproduces the observed trade-off on the same queries, not generalization. Raw individual runs and full manifest were not independently inspected for this notebook entry.

### Frozen held-out evaluation

`tools/hare_eval.py` ([eb3314c](https://github.com/re-Isearch/Schmate/commit/eb3314c5bdf0d58c76d24d66d025077460ef63b9)) checks the completed tuning study, original base/query/probe fingerprints and agreement between KV and optional report. It freezes the selected parameters, uses the next unused records of the original query file or a separate query source, rejects exact normalized duplicates against the tuning prefix and within evaluation, and measures only the selected C for acceptance. The probe still emits diagnostic sweep rows; do not use them to reselect on held-out data. Exact normalized duplicate checks use double precision, not a semantic/near-duplicate detector. The unused records must genuinely have been unseen in prior tuning; the program cannot establish that historical fact. The first additional-query evaluation is recorded below.

From build/:

```sh
python3 ../tools/hare_eval.py --study bench/hare-auto-100k \
  --out bench/hare-heldout-100k --queries 50 --repeats 3
```

If the query source has fewer than 100 records, supply a separate genuinely unseen fvecs file with `--query`. Exit 0 means measured constraints passed; exit 2 means measured constraints failed; exit 1 indicates an execution/input error. Do not silently relax the threshold or tune again on the evaluation set.


### Additional-query evaluation: frozen R6 T4 C100 (2026-12-24)

The original source `shakespeare-passages.txt` has 107776 lines. Original corpus and tuning fvecs contain exactly 100000 and 50 records respectively (1024 dimensions). The operator identified the original model as `bge-large-en-v1.5-q8_0.gguf` (358235712 bytes) and the exporter as likely `schmate_fvecs`. Historical command, partitioning and prefix settings could not be recovered. The new export used the last 2000 nonblank lines, the same identified model, default automatic role prefixes and L2 normalization in the native exporter. A byte-identical record filter against the original base, tuning and candidate records retained 1995 candidates and rejected 5; the first 500 eligible records were selected before evaluation. The evaluation driver additionally checked exact normalized query overlap with tuning.

Operator-supplied console result, same base/probe fingerprints checked by the driver, three repetitions, original minimum recall .98:

| Metric | Tuning (50 queries) | Additional evaluation (500 queries) |
|---|---:|---:|
| Minimum recall@10 | .982 | .9764 |
| Mean including query encoding (ms) | 4.32104 | 4.2692481473 |
| Worst run search-only p95 (ms) | 4.65283 | 4.472917 |
| Payload MiB | 87.73804 | 87.738037109375 |
| Constraint outcome | selected | failed_constraints |

The frozen point missed the recall requirement by .0036 (0.36 percentage points), equivalent to 18 of 5000 reference neighbor positions in the minimum-recall run. Mean and p95 were lower, not evidence of a controlled speed improvement. Repetitions reuse the same queries and are not independent recall samples. No threshold relaxation or reselection was performed. Raw evaluation CSVs and full report were not independently inspected.

Because historical text partitioning and role prefixes are unknown, exact vector filtering does not guarantee text-level or semantic independence from the corpus or earlier queries. Describe this as additional-query evaluation with duplicate filtering, not fully provenance-verified held-out validation. The result nevertheless demonstrates that the tuning-set observed recall did not transfer to this larger query sample at the required threshold. Keep the failed result; any further tuning using these queries makes them development data and requires a fresh evaluation set for subsequent acceptance.


### Recall safety margin (2026-12-25)

The failed additional-query acceptance experiment motivates a separate, optional tuning margin. `hare_tune --min-recall 0.98 --recall-margin 0.005` requires observed minimum tuning recall of 0.985 while preserving 0.98 as the frozen evaluation threshold. Default margin zero preserves the prior selection policy. Invalid sums above one are rejected. The JSON report records the acceptance constraints separately from the tuning policy; KV comments record both thresholds without adding persistent configuration fields. The Python experiment driver forwards the optional margin. The evaluator continues to use the original acceptance constraints.

The margin is a heuristic engineering policy, not a confidence interval or a guarantee of out-of-sample recall. On the earlier 50-query measurements, C100 (.982) would be excluded and C200 (.986) would qualify; this is a retrospective illustration, not a new independent validation. The 500 additional queries are now observed development evidence and must not serve as a fresh acceptance sample for a policy chosen in response to their outcome. A new, provenance-controlled query set is needed. No new runtime measurements are claimed.


### Continuous utility policy (2026-12-25)

Inspired by Schmate Display Evidence's configurable bonus and convex overage policy, HARE-Tune now offers an opt-in `--objective utility`. The independent research header `include/hnswlib/hare_utility.h` defines a deterministic decision policy, not persistent codec parameters. Hard constraints (including an optional fixed tuning margin) are applied before Pareto filtering. Utility ranks the remaining points by recall reward minus mean latency, payload and search-only p95 overage penalties. Recall reward is bonus * (1 - exp(-max(0, recall - acceptance_target)/saturation)). Each resource penalty is weight * max(0, measured/preferred - 1)^exponent; zero preferred budget disables that term, and at least one positive preferred budget is required. Defaults: bonus .05, saturation .005 (recall fraction), each weight .25 and exponent 2. These are illustrative policy defaults, not calibrated constants. Exponents >=1, finite nonnegative weights/budgets, positive saturation. No benefit for reducing a resource below its preferred budget in the utility itself; existing deterministic mean/p95/bytes/recall/name/C tie-break applies. Scores are independent of candidate population. The optional fixed margin remains available, default zero. No acceptance threshold is relaxed.

The selector prints component scores for all feasible Pareto points and exports the selected score and policy in optional JSON; the seven KV settings remain unchanged. The Python runner forwards policy options. The evaluator still uses the original hard constraints, not utility scores. Replay existing CSVs without generating new embeddings or timing runs:

```sh
./hare_tune --min-recall 0.98 --objective utility \
  --preferred-mean-ms 4 --preferred-payload-mib 80 \
  --config bench/hare-utility.conf --json bench/hare-utility.json \
  bench/hare-auto-100k/*.two_stage.csv
```

These budgets are examples, not requirements. On the four previously reported repeated Pareto points the illustrative policy favors R6 T4 C200 over C100, based on the recorded rounded measurements, not a fresh run or independent acceptance. The policy may be varied to study decision robustness; no new performance evidence or validation is implied. The additional 500 queries previously examined remain development evidence. New provenance-controlled evaluation queries are required for acceptance. No optimizer library, SIMD changes, persistent format changes or production HIX activation.


### Policy replay and sensitivity (2026-12-25)

The operator successfully replayed the 28 measured points with utility, min recall .98, preferred mean 4 ms and payload 80 MiB. Console results (rounded):

| Point | C | Recall reward | Mean penalty | Payload penalty | p95 penalty | Total |
|---|---:|---:|---:|---:|---:|---:|
| R6 T4 | 200 | .03494 | .00421 | .00234 | 0 | .02839 |
| R6 U4 | 200 | .03494 | .00510 | .00234 | 0 | .02750 |
| R6 T4 | 100 | .01648 | .00161 | .00234 | 0 | .01253 |
| R6 U4 | 100 | .01648 | .00252 | .00234 | 0 | .01163 |

R6 T4 C200 selected. This verifies selector execution on existing evidence, not independent recall acceptance.

The standard-library replay driver `tools/hare_policy_sweep.py` invokes the native selector for every policy cell, rather than duplicating utility mathematics in Python. Its default illustrative grid spans preferred mean {3,3.5,4,4.5,5} ms, latency weights {.25,.5,1,2}, recall bonuses {.025,.05,.1}; fixed acceptance .98, margin zero, saturation .005, preferred payload 80 MiB, p95 preference disabled. It saves each report/log, a flat sweep CSV, and a manifest with selector/CSV SHA-256 fingerprints, axes, constraints, completion and selection counts. It refuses existing output directories and checks fingerprints again at completion. No benchmark execution or held-out claim. Grid frequencies are descriptive of chosen samples, not probabilities or evidence of hardware portability.

```sh
python3 ../tools/hare_policy_sweep.py --out bench/hare-policy-sweep \
  bench/hare-auto-100k/*.two_stage.csv
```

Future direction: versioned named administrative KV profiles, separate from codec configuration and hard constraints; community evidence with hardware, workload, compiler, policy and validation provenance. M1 Pro is an intentional accessible development baseline rather than a hardware availability constraint. Cross-platform measurements remain future work.


#### Completed policy sensitivity grid: operator results (2026-12-25)

The operator reported manifest status `complete`, 60 policy combinations and 60 completed cells for the default grid above. Selection counts:

| Residual depth | Layout | Kernel | LUT precision | Candidates | Selected cells | Grid share |
|---|---|---|---|---:|---:|---:|
| R6 | transpose4 | LUT8-B4 | FP64 | 100 | 18/60 | 30% |
| R6 | transpose4 | LUT8-B4 | FP64 | 200 | 42/60 | 70% |

All 60 cells selected an admissible measured point. R6, transpose4 and LUT8-B4 were invariant across this sampled policy grid; the candidate count changed. No U4 point was selected. This is a useful distinction between representation/layout choices and operational search effort. On this fixed representation, C can be changed without re-encoding the stored corpus in the research implementation. A future production interface could expose operational profiles without forcing an index rebuild, subject to independently validated bounds and concurrency/lifetime semantics. A kernel change need not itself imply a storage change if the physical layout is compatible.

The underlying repeated measurements for the two selected points remain:

| C | Minimum tuning recall | Mean incl. query encoding (ms) | Worst run search p95 (ms) | Payload MiB |
|---:|---:|---:|---:|---:|
| 100 | .982 | 4.32104 | 4.65283 | 87.73804 |
| 200 | .986 | 4.51901 | 4.84087 | 87.73804 |

C200 buys 0.40 percentage points of measured tuning recall for approximately 4.58% additional mean latency and unchanged payload. The earlier C100 additional-query acceptance failure (.9764 against .98) remains recorded; C200 has not passed independent acceptance.

Interpretation and scope:

- The 18/42 counts describe the deliberately chosen finite policy grid, not probabilities, confidence levels or a population of actual administrators.
- The grid varies mean latency preference, latency penalty weight and recall bonus only. Payload preference is fixed at 80 MiB and the search p95 penalty is disabled. The .98 acceptance floor and zero fixed tuning margin remain unchanged.
- The study reuses the same 28 measured operating points, N=100000, Q=50, D=1024, k=10, normalized L2, M1 Pro. It is not 60 new benchmark runs. R5/R6 and U4/T4 were measured; FP64 was fixed, so its invariance cannot establish a precision preference. No conclusion about other workloads, hardware, kernels or depths follows from these counts.
- Results are based on the operator's pasted manifest summary, not independently inspected raw sweep CSVs, logs or hashes. Exact cell-by-cell transition boundaries remain to be inspected.
- Policy sensitivity characterizes decision robustness within the measured evidence and selected preference range, not out-of-sample algorithm robustness.

#### Administrative policy profiles and community evidence (design direction)

Introduce versioned named KV policy profiles (e.g. balanced, latency-sensitive, memory-constrained, quality-oriented, tail-sensitive), with explicit parameters and reproducible provenance. Keep three independent domains: codec configuration (how), hard constraints (what is admissible), and utility policy (what is worthwhile). Existing CLI control suffices for external programs today; profile-file support and its validation remain future implementation work. Profiles should be illustrative until justified by empirical evidence, not universal hardware recommendations.

Community contributions should preserve hardware and power/clock configuration, compiler/flags, software revision, workload and dataset provenance, raw measurements, policy/version, selected point and independent evaluation, including negative outcomes. Policies can be transferred and replayed; measurements are contextual and selections should be locally determined. The M1 Pro reference is intentionally accessible commodity hardware, not the limit of available hardware. Other platforms and energy measurements remain research directions, not established results.

Guiding principle: constraints define what is acceptable; utility defines what is worthwhile; evidence determines what is achievable. Local-first operation and portable, efficient implementations are broader Schmate design motivations.


### Administrative KV profiles (2026-12-25)

Implemented `hare_tune --objective utility --policy path` in commit c4af27f. A complete schema-1 profile requires `policy_schema=1`, `profile_name`, `profile_revision` and all eleven utility parameters. Blank lines, surrounding whitespace, CRLF and full-line hash comments are supported. Unknown, duplicate, missing and invalid fields are rejected, including attempts to set hard constraints in a profile. Explicit CLI utility overrides are applied after loading the profile regardless of argument order; duplicate utility overrides are rejected. Optional JSON records profile name, revision, source, overrides and effective numerical policy. No changes to the seven codec KV fields or binary configuration. Example profiles under `tools/hare_profiles/`: balanced, latency-sensitive, quality-oriented, memory-constrained and tail-sensitive, all illustrative revision 1 for the 100k M1 Pro study, not calibrated or production defaults. Revise profile identifiers when changing shared policies.

The Python runner snapshots the policy bytes in its new study directory, fingerprints the snapshot and uses that copy for selection. It checks the snapshot before invoking the selector. Direct selector replay does not hash the profile file but records its effective numerical parameters and metadata. No new benchmarks or independent validation are implied. The new parser self-tests and integration have not yet been executed by the operator.

```sh
./hare_tune --min-recall 0.98 --objective utility \
  --policy ../tools/hare_profiles/balanced.conf \
  --json bench/hare-balanced-report.json \
  bench/hare-auto-100k/*.two_stage.csv
```

The balanced example is intended to reproduce the earlier utility selection exactly on unchanged CSV inputs. The other profiles allow preference comparisons on those same measurements. In particular, the memory-constrained profile cannot distinguish the two previously selected R6 points by payload because their payloads are identical; a stricter hard memory ceiling may make the study infeasible rather than justify relaxing recall.


#### Administrative profile replay results (2026-12-25)

Operator console output confirms successful balanced@1 replay, reproducing the earlier explicit-CLI utility ranking and rounded component scores (selected R6 T4 C200, total .02839). All five revision-1 profile files were then successfully replayed with zero CLI overrides on the same 28 measured operating points and .98 hard recall floor:

| Profile | Layout/kernel | C | Minimum tuning recall | Mean incl. encoding ms | Worst run search p95 ms | Payload MiB |
|---|---|---:|---:|---:|---:|---:|
| balanced | T4/LUT8-B4 | 200 | .986 | 4.51901 | 4.84087 | 87.73804 |
| latency-sensitive | T4/LUT8-B4 | 100 | .982 | 4.32104 | 4.65283 | 87.73804 |
| memory-constrained | T4/LUT8-B4 | 200 | .986 | 4.51901 | 4.84087 | 87.73804 |
| quality-oriented | T4/LUT8-B4 | 200 | .986 | 4.51901 | 4.84087 | 87.73804 |
| tail-sensitive | split/LUT8-U4 | 200 | .986 | 4.57114 | 4.79288 | 87.73804 |

All selected R6 and FP64. Metrics are the existing repeated measurements, not new benchmark executions. Tail-sensitive is the first named profile in this study to select U4 rather than T4: its mean is approximately 1.15% higher and worst-run search p95 approximately 0.99% lower than T4 at C200. The observed differences are small and not established as statistically robust. Unlike the earlier grid (p95 preference disabled), this replay demonstrates a structural layout/kernel change in response to a tail preference. A physical layout change would require reorganization, unlike a change of candidate count. Memory-constrained cannot reduce payload among these admissible points, since all have identical R6 payload; a hard 80 MiB limit would exclude all previously observed feasible points at .98 recall. Soft preferences never relax hard constraints.

The successful console runs verify profile loading and selection for the supplied profiles. Parser negative tests, CLI override precedence, runner snapshot integration, and raw JSON reports have not been independently verified in this entry. Independent recall acceptance of C200 remains outstanding. The earlier C100 failure is preserved. These profiles remain illustrative, workload-specific preferences rather than production recommendations.


### Query-level statistical instrumentation and first replay (2026-12-25)

Commit 34bf31c adds opt-in `--query-stats path` to the graph-free probe; commit 3b27af8 adds standard-library `tools/hare_query_stats.py`. The diagnostic CSV records one row per query and operating point, integer match counts, coarse matches where applicable, search stage timings and study/configuration identity. It buffers outcomes outside timed sections, checks aggregate counts and C=N per-query match equivalence, and leaves existing aggregate CSV schemas unchanged. Query encoding remains separately timed in aggregate. Diagnostic bookkeeping may incidentally affect cache behavior.

Operator successfully compiled and ran the instrumented native R6 T4/LUT8-B4 FP64 probe on the original Shakespeare 100k base and 50 tuning queries, D=1024, k=10, normalized L2, pool=200. Analysis used 10000 query-level percentile bootstrap draws, seed 20261225, paired C100/C200. Reported console values:

| Operating point | Recall@10 | Bootstrap 95% interval | Perfect queries / 50 | Mean search ms | Search p95 ms |
|---|---:|---|---:|---:|---:|
| R6 exhaustive | .986 | [.976,.994] | 43 | 134.35354 | 134.87100 |
| R6 C10 | .690 | [.658,.722] | 0 | 4.16261 | 4.29225 |
| R6 C50 | .970 | [.954,.984] | 37 | 4.22608 | 4.34700 |
| R6 C100 | .982 | [.970,.992] | 41 | 4.30975 | 4.44037 |
| R6 C200 | .986 | [.976,.994] | 43 | 4.48691 | 4.59229 |
| R6 C500 | .986 | [.976,.994] | 43 | 5.00474 | 5.14679 |
| R6 C1000 | .986 | [.976,.994] | 43 | 5.85142 | 5.97254 |
| R6 C=N | .986 | [.976,.994] | 43 | 169.33056 | 169.85650 |
| Schmate Q4 exhaustive | .904 | [.884,.924] | 14 | 126.47846 | 126.68033 |
| Schmate Q8 exhaustive | .998 | [.994,1.000] | 49 | 90.55036 | 90.96683 |

R6 native payload 920 B/vector (92,000,000 bytes, 87.73804 MiB), coarse 14,400,000 bytes, residual 77,600,000 bytes. R6 query encode 2.51584 us/query; Q4/Q8 .24832/.23168 us. R6 corpus encode 1.02108 s. C200 mean coarse/select/fine 3.94528/.25102/.29061 ms. C100 mean coarse/select/fine 3.94528/.21791/.14656 ms. Search times exclude query encoding; single-run p95 is not the previous maximum across three repetitions.

C100 has 491/500 hits, 41 perfect queries and nine queries with exactly nine matches. C200 has 493/500 hits, 43 perfect queries and seven queries with exactly nine matches. These integer histograms follow from the reported totals and perfect-query counts. No query had fewer than nine matches at either point on this sample. C100 coarse capture .994 implies three coarse misses and six additional rerank misses; C200 capture 1 implies zero coarse misses and seven rerank misses. Increasing C can introduce competing approximate distances; aggregate coarse and refinement miss counts alone do not identify individual neighbor transitions. Paired C100->C200: recall delta .004, percentile bootstrap 95% interval [0,.01], improved/unchanged/worsened queries 2/48/0. C200 and exhaustive match counts agree in aggregate; only C=N is explicitly checked per query by the probe. Do not infer identity of retrieved neighbors from match counts.

The lower bootstrap bounds for both C100 and C200 lie below .98. This reinforces the uncertainty associated with the small tuning sample, not a proof of failure or success on fresh queries. Bootstrap resamples whole queries (not 500 independent neighbor slots); validity depends on representative exchangeable queries. These are descriptive pointwise percentile intervals on reused tuning data, not selection-adjusted or guaranteed acceptance bounds. Paired interval includes zero; no statistically decisive improvement claim. Repeated query sets do not add independent recall observations. The prior 500-query C100 failure remains recorded; new provenance-controlled queries are needed for C200 acceptance. Raw CSV and JSON were not independently inspected; results are from operator console output.

Reproduce from build directory:

```sh
./rabitq_extended_probe 100000 50 10 200 \
  bench/shakespeare-100k/base.fvecs bench/shakespeare-100k/queries.fvecs \
  --hare-only --hare-bits 6 --coarse-lut 8 --native-split \
  --coarse-block 4 --coarse-transpose \
  --csv bench/hare6-statistical.csv --query-stats bench/hare6-per-query.csv
python3 ../tools/hare_query_stats.py bench/hare6-per-query.csv \
  --out bench/hare6-statistical-report.json --draws 10000 --compare-c 100 200
```

Future: expand representative query sets, preserve per-query pairing and dataset provenance, investigate statistical acceptance policies separately from existing deterministic utility. Avoid treating the bootstrap lower bound as a calibrated universal guarantee, particularly near perfect recall or after selection.


### MS MARCO comparative dataset preparation (2026-12-25)

The operator downloaded the BEIR MS MARCO archive from the TU Darmstadt distribution and reported MD5 `444067daf65d982533ea17ebd59501e4`, matching the expected archive checksum. Extracted corpus.jsonl is 3,568,655,380 bytes; queries.jsonl is 40,420,611 bytes. Operator inspection confirmed BEIR JSONL identifiers (`_id`), corpus title/text and query text, plus TSV qrels headers `query-id\tcorpus-id\tscore`. Development/test/train files have 7438/9261/532752 lines including headers. These are judgment-row counts, not unique query counts. Test includes score 0, so positive relevance is explicitly score > 0. No claim about the full dataset's actual distinct query counts until the preparation program runs.

Commit 59c5fc7 adds the standard-library `tools/prepare_msmarco.py`. It selects 1000 tuning and 1000 acceptance queries by default from development qrels, with seeded hash ordering and deduplication by normalized casefolded query text. Official test IDs and identical normalized test texts are reserved; training qrels are not used. All positively judged passages for eligible development queries (not only the chosen 2000) form the mandatory corpus prefix, then seeded hash-ordered distractors complete the chosen size. Test relevance scores do not influence passage selection. This is a deliberately development-relevance-enriched subset, not an unbiased random sample or official full-corpus BEIR score. Acceptance queries are disjoint by ID and normalized text, not guaranteed semantically independent. Their development relevance labels contribute to corpus construction, so acceptance is conditional on this frozen enriched corpus. Do not select or adjust policy using acceptance retrieval results. Official test queries remain reserved for subsequent work, and their positive coverage in this subset is not guaranteed.

The bounded heap stores passage offsets rather than full text; preparation scans the source corpus and seeks to selected offsets. On identical source files, seed and eligible development set, 100k is a prefix of 500k and 1M outputs. Original passage IDs are preserved even when texts duplicate; title and text are joined and whitespace collapsed to one nonblank line for the native exporter. Output includes base.txt, base.ids.tsv, queries.txt (tuning prefix followed by acceptance), queries.ids.tsv, per-partition subset qrels (including retained score-zero entries), reserved-test.ids.tsv and manifest.json with source/output SHA-256, counts, coverage and preparation status. A synthetic self-test checks nesting, partition stability, reservation and positive coverage. Embedding generation is a separate step, with model and exporter fingerprints and explicit role prefixes to be recorded before benchmarking. No MS MARCO embeddings or performance results yet.

```sh
python3 ../tools/prepare_msmarco.py --self-test
python3 ../tools/prepare_msmarco.py --source ../data/msmarco \
  --out bench/msmarco-100k-text --n 100000 --tuning 1000 --acceptance 1000
```

Source path is relative to the build directory and should be adjusted if the extracted dataset is elsewhere. Preparation and self-test not yet executed by the operator. Existing Shakespeare results remain a regression reference; MS MARCO is planned as the shared HARE/Schmate/FAISS comparative workload. Numerical oracle recall and judged relevance metrics remain separate evaluation targets.


#### Completed MS MARCO text preparation and native embedding export protocol

The operator reported the synthetic preparation self-test passed. The subsequently uploaded preparation manifest was inspected directly and reports status complete, seed 20261225, N=100000, 8,841,823 source passages, zero blank passages, 6,980 eligible development queries, 43 reserved test queries, 7,433 mandatory positive-development passages and 92,567 sampled distractors. Both 1,000-query partitions retain all positive judgments (tuning 1,061/1,061; acceptance 1,069/1,069). Source corpus SHA-256: `bb51d9f60a8c7e3fd2749040a217f316d5c0a9e2a72bc0b939234d628da67795`. Prepared base text SHA-256: `cb90c4aa6f3281597c3767045bd731bbc4fbe49494ef8e6f2dd2044f13fe6abe`. Prepared combined query text SHA-256: `3aeb996873e705975f33e3260930e3e762b8a689622b2b2788e65030227d450c`. These hashes were read from the manifest, not independently recomputed against the full source/text files.

Commit 424809e adds `tools/embed_msmarco.py`, a standard-library wrapper around the existing `schmate_fvecs` executable. It verifies prepared artifact hashes, nonblank text counts and sequential ID mappings, snapshots the preparation manifest and copies ID maps/qrels, records the model and exporter fingerprints and explicit role prefixes, captures exporter diagnostics, checks fvecs sizes and each record's dimension, and rechecks input hashes after export. Vector normalization is delegated to the native exporter. It refuses to overwrite an existing output directory. Output manifest status is complete only after validation. Defaults correspond to BGE-large-en-v1.5 (empty passage prefix; query prefix `Represent this sentence for searching relevant passages: `, including trailing space). The wrapper is committed but not yet executed; no new embeddings or recall evidence are claimed.

From the build directory (adjust model path if necessary):

```sh
python3 ../tools/embed_msmarco.py --prepared bench/msmarco-100k-text \
  --model ../models/bge-large-en-v1.5-q8_0.gguf \
  --out bench/msmarco-100k
```

The same query fvecs file contains tuning rows 0..999 and acceptance rows 1000..1999. Subsequent tuning must read only its first 1000 records. The separate frozen evaluation driver will extract the next 1000, checking overlap and fingerprints. MS MARCO subset relevance metrics still require a dedicated rank/ID evaluation step; the existing HARE probe's oracle recall does not measure judged relevance. No official full-corpus MS MARCO score or independent acceptance result is implied.


#### Native MS MARCO export completed and first 1000-query tuning experiment (2026-12-25)

Operator console output confirms successful `embed_msmarco.py` export to `../data/bench/msmarco-100k` (relative to build), using BGE-large-en-v1.5 Q8_0 GGUF, bert architecture, D=1024, explicit empty document prefix and query prefix `Represent this sentence for searching relevant passages: `. Exported 100000 base and 2000 query records, L2 normalized, zero blank lines skipped, embedding-manifest.json produced. This verifies reported wrapper execution, including its validation path, not independent recomputation of the full vector/model hashes. Tuning uses only the first 1000 query records; the remaining 1000 are reserved.

First single-run instrumented native R6 T4/LUT8-B4 FP64 graph-free experiment: N=100000, Q=1000, D=1024, k=10, pool=200, normalized L2, same M1 Pro reference. Operator ran the query-statistics analyzer with 10000 query-level bootstrap draws and default seed 20261225. Console measurements:

| Operating point | Coarse capture | Recall@10 | Bootstrap 95% interval | Perfect queries / 1000 | Mean search ms | Search p95 ms |
|---|---:|---:|---|---:|---:|---:|
| R6 exhaustive | — | .98860 | [.98660,.99050] | 886 | 135.16432 | 139.32063 |
| R6 C10 | .71930 | .71930 | [.71070,.72770] | 25 | 4.63206 | 4.78787 |
| R6 C50 | .98160 | .97280 | [.96950,.97600] | 766 | 4.69870 | 4.84679 |
| R6 C100 | .99590 | .98520 | [.98290,.98740] | 854 | 4.78380 | 4.93679 |
| R6 C200 | .99930 | .98800 | [.98590,.99000] | 880 | 4.96218 | 5.11829 |
| R6 C500 | 1 | .98860 | [.98660,.99050] | 886 | 5.49089 | 5.66317 |
| R6 C1000 | 1 | .98860 | [.98660,.99050] | 886 | 6.34164 | 6.55188 |
| R6 C=N | 1 | .98860 | [.98660,.99050] | 886 | 169.28096 | 175.93967 |
| Q4 exhaustive | — | .91240 | [.90780,.91700] | 326 | 126.46401 | 130.54021 |
| Q8 exhaustive | — | .99200 | [.99030,.99360] | 921 | 90.93204 | 93.94712 |

R6 native payload 920 B/vector (87.73804 MiB), coarse 14,400,000 bytes, residual 77,600,000 bytes, zero rotation matrix bytes, 1024 cached sign bytes; Q4/Q8 512/1024 B/vector. R6/Q4/Q8 query encode 2.93596/.24338/.25979 us; corpus encode 1.02864/.02817/.02893 s. R6 exhaustive MAE/RMSE .00098/.00124, Q4 .03457/.03804, Q8 .00177/.00261. FP32 oracle 89.61440 s for all 1000 queries. C100 coarse/select/fine 4.41389/.22283/.14708 ms; C200 4.41389/.25528/.29301 ms; C500 4.41389/.34222/.73477 ms. Search times exclude query encoding. C200 observed mean ratio vs exhaustive Q8 approximately 18.32x, 10.15625% lower encoded payload, but not matched recall or production ANN; memory is payload, not RSS. Single-run p95, not worst across repeated runs.

Paired C100->C200 delta .00280, bootstrap interval [.00170,.00400], 27 improved, 972 unchanged, 1 worsened by match count. Unlike the prior 50-query result, the paired pointwise percentile interval excludes zero on this tuning sample. The increase costs .17838 ms/query (approximately 3.73%) and gains 28 net neighbor positions out of 10000. Candidate expansion is not monotone per query. C100 misses 148 positions (41 coarse, 107 refinement); C200 misses 120 (7 coarse, 113 refinement); C500 misses 114 (0 coarse, 114 refinement). C200 has 880 perfect queries and 120 queries with exactly nine matches; exhaustive has 886 perfect and 114 queries with exactly nine matches, inferred from totals. C100 has 146 imperfect queries and 148 missing positions; exact histogram requires raw stats. C500 matches exhaustive aggregate recall, not necessarily retrieved IDs. The last six net positions gained from C200 to C500 cost .52871 ms/query (~10.65%).

Both C100 and C200 pointwise bootstrap lower bounds exceed the .98 target on this tuning sample. Compared with Shakespeare (50 queries), C200 interval width fell from 1.80 to .41 percentage points, and the Q8-to-C200 recall gap from 1.20 to .40 points; different datasets prevent attributing the width change solely to sample size. R6 does not show perfect coarse capture at C200 on MS MARCO. This is stronger tuning evidence, not an independent acceptance pass or a calibrated guarantee. Query-level intervals assume representative exchangeable queries; selection-adjustment and semantic clustering remain unresolved. Relevance against qrels has not yet been measured. No official full-corpus MS MARCO/BEIR score, matched-recall FAISS comparison or general superiority claim.

Reproduce from build:

```sh
./rabitq_extended_probe 100000 1000 10 200 \
  ../data/bench/msmarco-100k/base.fvecs ../data/bench/msmarco-100k/queries.fvecs \
  --hare-only --hare-bits 6 --coarse-lut 8 --native-split \
  --coarse-block 4 --coarse-transpose \
  --csv bench/hare6-msmarco.csv --query-stats bench/hare6-msmarco-per-query.csv
python3 ../tools/hare_query_stats.py bench/hare6-msmarco-per-query.csv \
  --out bench/hare6-msmarco-statistics.json --draws 10000 --compare-c 100 200
```

All new measurements are operator-provided console output. Raw per-query CSV, JSON report, and embedding manifest have not been independently inspected in this entry. No acceptance-query retrieval results observed. Next: repeated R5/R6 and U4/T4 tuning with a predeclared selection policy, then frozen evaluation on the reserved 1000 queries; relevance-rank export and matched-recall FAISS comparisons on identical vectors remain outstanding.


#### Repeated MS MARCO tuning and frozen held-out acceptance (2026-12-26)

Operator reports successful completion of the planned 12-run R5/R6 × U4/T4 × three repetitions tuning experiment and frozen three-repetition acceptance test. Same prepared 100k MS MARCO subset and BGE-large-en-v1.5 Q8_0 embedding export; 1000 tuning queries followed by 1000 reserved acceptance queries in the same fvecs file. Runner randomized run order with its default seed. Selection policy specified before the repeated matrix: balanced@1, no CLI utility overrides, acceptance floor .98, tuning safety margin .005 (required tuning recall .985), preferred mean 4 ms and payload 80 MiB (soft preferences), p95 penalty disabled. The selector reports 28 measured operating points. Reported feasible Pareto frontier consists exclusively of R6 native split LUT8-U4 FP64:

| C | Repetitions | Min recall | Mean incl query encode (ms) | Max run search p95 (ms) | Payload MiB | Utility |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 3 | .98520 | 4.73107 | 4.86492 | 87.73804 | .02164 |
| 200 | 3 | .98800 | 4.90243 | 5.03925 | 87.73804 | .02484 |
| 500 | 3 | .98860 | 5.40782 | 5.55300 | 87.73804 | .00774 |

Utility reward / mean penalty / payload penalty / p95 penalty respectively: C100 .03233/.00835/.00234/.00000; C200 .03991/.01272/.00234/.00000; C500 .04105/.03097/.00234/.00000 (displayed values rounded). C200 selected by utility, not merely fastest mean. C100 would be preferred by a mean-only objective within the displayed frontier. C200 gains .28 percentage points over C100 at .17136 ms additional mean, ~3.62%; C500 gains only .06 points over C200 at .50539 ms additional mean, ~10.31%. U4 displaced T4 on the displayed frontier, unlike the earlier Shakespeare balanced selection. This supports measuring hardware/workload-specific operating points, not declaring one universally superior layout; the reported frontier does not expose all per-layout/per-depth measurements or their variance. No R5 point appears on the displayed feasible frontier; do not infer every R5 point was infeasible without the full CSVs.

Frozen recommendation: R6, native split, LUT8_U4, FP64, C200, two-stage. Probe flags `--hare-only --hare-bits 6 --native-split --coarse-lut 8 --coarse-unroll 4`. Operator ran hare_eval.py on the reserved 1000 queries for three repetitions; all held-out constraints passed. Reported min recall .9894, mean including query encode 4.7993764180000005 ms, worst run search p95 5.075792 ms, payload 87.738037109375 MiB. Acceptance exceeds .98 floor by .94 percentage points (106 misses per 10000 reference positions in worst run; 94 fewer than allowed). Tuning .98800 versus acceptance .98940, difference +.14 points; acceptance mean approximately 2.10% lower, worst search p95 approximately .73% higher. Same 920 B/vector payload, 10.15625% below Q8 encoded payload. Three repetitions reuse the same queries and are timing repetitions, not 3000 independent query observations. No held-out query-bootstrap interval or judged relevance score is reported. The acceptance partition is query-held-out conditional on the development-relevance-enriched corpus; no official test/full-corpus result or independent semantic generalization guarantee. Earlier Shakespeare acceptance failure remains recorded. Do not compare this acceptance recall directly to Q8 tuning recall as a matched-query comparison. No graph, process RSS, concurrent throughput, embedding latency or matched-recall FAISS results are established.

Reproduction from build:

```sh
python3 ../tools/hare_run.py \
  --base ../data/bench/msmarco-100k/base.fvecs \
  --query ../data/bench/msmarco-100k/queries.fvecs \
  --out bench/hare-auto-msmarco-100k --n 100000 --queries 1000 \
  --bits 5 6 --layouts u4 t4 --repeats 3 \
  --min-recall 0.98 --recall-margin 0.005 --objective utility \
  --policy ../tools/hare_profiles/balanced.conf
python3 ../tools/hare_eval.py --study bench/hare-auto-msmarco-100k \
  --out bench/hare-acceptance-msmarco-100k --queries 1000 --repeats 3
```

Evidence here is operator console output; raw tuning CSVs, selection report, run manifest and evaluation.json not independently inspected. Preserve the frozen result as the graph-free reference. Next research: export ranked IDs and calculate judged relevance separately from numerical recall, then matched-query/matched-recall graph-free comparisons and HNSW navigation experiments. Future graph-specific parameter selection needs a newly reserved acceptance partition rather than recycling this acceptance result for independent validation.


#### Ranked-ID export and judged relevance protocol (2026-12-26)

Commits fd70c37, af56745 and 6173828 add a diagnostic rank export to the graph-free probe and `tools/hare_relevance.py`. The rank CSV retains zero-based original vector row indices, one-based ranks, study identity and configuration metadata for the exact double-accumulated FP32 oracle, exhaustive codec controls, and the two-stage operating point C=pool (not the whole candidate sweep). Oracle k remains 10; rank depth defaults to min(pool,max(k,100)) and is explicitly set to 100 for MS MARCO. The sorted top-k is retained; additional tail sorting for exact and two-stage ranks is outside timed intervals. Exhaustive code ranking already sorts the pool. Rank mode excludes timing CSV and query-statistics export; it is a separate quality experiment, not evidence for top-100 retrieval latency or a repeat of the frozen latency benchmark. If C=pool=N, full rank IDs are checked against exhaustive ranking. Retained IDs are buffered and written after scanning.

The evaluator verifies completed embedding/preparation manifests, hashes of vectors/mappings/qrels, and complete, unique ranked IDs with consistent metadata. It requires the complete chosen query partition, k=10 and depth>=100. Tuning may use the original combined query file (first 1000 records) or its byte-identical tuning slice; acceptance must use a byte-identical slice beginning after the tuning prefix. Existing `bench/hare-acceptance-msmarco-100k/heldout.fvecs` is suitable. The evaluator maps row indices to original corpus/query IDs and computes macro-averaged MRR@10 (first score>0), nDCG@10 (linear graded gains, discounted by log2(rank+1), ideal from subset qrels), relevance Recall@100 (fraction of positive judgments), and numerical Recall@10 and @100 (FP32 set overlap). Unjudged passages count as nonrelevant for the relevance metrics. It reports paired mean differences in relevance against FP32, not confidence intervals. FP32 is a numerical oracle, not a relevance oracle. The synthetic self-test exercises metric arithmetic, query partition mapping, duplicate ranking rejection, incorrect slice rejection and modified qrels rejection. These changes have not yet been built/run by the operator.

Rebuild the diagnostic probe; do not rerun or overwrite the earlier accepted tuning/evaluation study with this new binary (the earlier evaluator deliberately verifies the original probe's fingerprint). Measure the already frozen R6 U4 C200 on the tuning partition, then optionally repeat on the reserved acceptance partition without altering configuration:

```sh
cmake --build . --target rabitq_extended_probe -j 4
python3 ../tools/hare_relevance.py --self-test
./rabitq_extended_probe 100000 1000 10 200 \
  ../data/bench/msmarco-100k/base.fvecs ../data/bench/msmarco-100k/queries.fvecs \
  --hare-only --hare-bits 6 --native-split --coarse-lut 8 --coarse-unroll 4 \
  --rank-output bench/hare-msmarco-tuning-ranks.csv --rank-depth 100
python3 ../tools/hare_relevance.py --embeddings ../data/bench/msmarco-100k \
  --ranks bench/hare-msmarco-tuning-ranks.csv --partition tuning \
  --out bench/hare-msmarco-tuning-relevance.json
./rabitq_extended_probe 100000 1000 10 200 \
  ../data/bench/msmarco-100k/base.fvecs bench/hare-acceptance-msmarco-100k/heldout.fvecs \
  --hare-only --hare-bits 6 --native-split --coarse-lut 8 --coarse-unroll 4 \
  --rank-output bench/hare-msmarco-acceptance-ranks.csv --rank-depth 100
python3 ../tools/hare_relevance.py --embeddings ../data/bench/msmarco-100k \
  --ranks bench/hare-msmarco-acceptance-ranks.csv --partition acceptance \
  --out bench/hare-msmarco-acceptance-relevance.json
```

Evaluate from the same directory as the probe or supply --rank-cwd. The evaluator checks the current input fingerprints and rank-file identity; the CSV itself does not attest which executable generated it or prove input immutability during rank generation. No new recall or relevance measurement claimed yet. This remains a development-relevance-enriched subset, not an official BEIR full-corpus run. The acceptance partition is not to be used to adjust the frozen configuration; future graph tuning requires fresh held-out queries.


#### First judged relevance results: MS MARCO tuning partition (2026-12-26)

Operator reports successful rank-only probe and relevance evaluator execution on the 1000 tuning queries of the existing 100k development-relevance-enriched corpus. Frozen R6 U4 C200, normalized L2, D=1024, oracle k=10, rank depth=100. Evaluator accepted the embedding artifacts, original ID mappings, qrels and tuning query partition checks. Reported aggregate numerical top-10 recall is unchanged from the prior tuning runs. Results from console:

| Method | MRR@10 | nDCG@10 | Relevance Recall@100 | Numerical Recall@10 | Numerical Recall@100 |
|---|---:|---:|---:|---:|---:|
| FP32 exact | .85396 | .87952 | .99800 | 1 | 1 |
| R6 exhaustive | .85340 | .87910 | .99800 | .98860 | .99010 |
| Q4 exhaustive | .85623 | .88096 | .99700 | .91240 | .91286 |
| Q8 exhaustive | .85354 | .87922 | .99800 | .99200 | .99211 |
| R6 U4 C200 | .85340 | .87910 | .99700 | .98800 | .89267 |

Against FP32, R6 C200 loses .00056 MRR and .00042 nDCG (absolute score differences, equivalent to .056 and .042 percentage points respectively), and .001 relevance recall@100. Against Q8, the corresponding differences are -.00014, -.00012 and -.001. Exhaustive R6 and two-stage R6 have identical reported MRR/nDCG to five decimals despite 99.8% fewer full residual evaluations in the two-stage operating point; this does not establish identical query-level scores or rank lists. The substantial numerical Recall@100 reduction from .99010 exhaustive to .89267 two-stage (9.743 percentage points) is an important limitation if an application needs faithful deep nearest-neighbor retrieval. C200 was selected for top-10 numerical fidelity, not top-100 fidelity. Relevance Recall@100 remains .99700 on this enriched subset despite that deeper numerical loss; sparse judgments and enriched corpus limit interpretation. Q4 has the highest observed MRR and nDCG despite lower numerical recall; this is evidence that numerical overlap and judged relevance differ, not evidence that Q4 is statistically superior. Paired per-query relevance uncertainty not yet quantified.

The diagnostic run reported C200 recall .98800, coarse capture .99930, search mean 4.79045 ms and p95 4.97183 ms (query encoding 3.37279 us). These are rank-export diagnostics, not comparable performance measurements; use the prior frozen latency experiment as the latency reference. No new latency claim for returning top 100. The actual held-out relevance experiment remains outstanding, and the earlier acceptance result pertains only to top-10 numerical recall. No acceptance tuning or new policy selection.

The raw rank CSV, relevance report JSON and explicit self-test output have not been independently inspected; all results above are operator console reports. The dataset remains a relevance-enriched subset, not an official full-corpus MS MARCO/BEIR score. Next: repeat rank export on the already frozen acceptance query slice, retain the same configuration, then examine paired query-level relevance uncertainty and proceed toward comparable FAISS measurements.


#### Paired relevance uncertainty protocol (2026-12-26)

Operator reports successful completion of the rank-only diagnostic on the frozen acceptance partition (R6 U4 C200). The reported numerical top-10 recall is .98940, reproducing the earlier frozen acceptance result; exhaustive R6 .98980, Q4 .91540, Q8 .99390, C200 coarse capture .99960. Four of 10000 exact-neighbor positions are absent from the coarse shortlist; 102 further positions are lost in refinement. Operator confirms the laptop entered sleep during this diagnostic, consistent with the very large exhaustive mean/p95 discrepancy. Do not use any of its timings for comparative performance claims. The rank-only run completed and its numerical recall agrees with the prior acceptance result. The judged relevance evaluation of these acceptance ranks has not yet been reported. Future macOS performance runs should prevent idle system sleep (e.g. `caffeinate -i` with lid open) and preserve timing provenance.

Commit 1a8cf1f adds optional `--bootstrap-draws` and `--bootstrap-seed` to `tools/hare_relevance.py`. No changes to native kernels, rank generation, frozen selection or the default evaluation path. With 10000 draws and seed 20261226, compute paired candidate-minus-reference mean differences for MRR@10, nDCG@10 and judged Recall@100, using shared query-level bootstrap resampling and pointwise 95% percentile intervals. Compare each method against FP32 and each two-stage method against Q8 and the corresponding exhaustive codec when present. Report improved/unchanged/worsened query counts per metric. The implementation uses sparse nonzero differences and the existing nearest-rank quantile convention. Synthetic self-tests cover deterministic draws, ties, known paired mean differences and zero-difference intervals. The change is committed but not yet executed by the operator.

From build, reuse the existing rank CSVs, writing new reports:

```sh
python3 ../tools/hare_relevance.py --self-test
python3 ../tools/hare_relevance.py \
  --embeddings ../data/bench/msmarco-100k \
  --ranks bench/hare-msmarco-tuning-ranks.csv --partition tuning \
  --bootstrap-draws 10000 --bootstrap-seed 20261226 \
  --out bench/hare-msmarco-tuning-relevance-bootstrap.json
python3 ../tools/hare_relevance.py \
  --embeddings ../data/bench/msmarco-100k \
  --ranks bench/hare-msmarco-acceptance-ranks.csv --partition acceptance \
  --bootstrap-draws 10000 --bootstrap-seed 20261226 \
  --out bench/hare-msmarco-acceptance-relevance-bootstrap.json
```

These are descriptive pointwise uncertainty intervals conditional on the enriched corpus, sampled queries and observed sparse relevance judgments, assuming exchangeable queries; no correction for multiple comparisons, clustering or prior selection. Intervals containing zero do not establish equivalence or noninferiority. A zero-width interval for identical observed scores likewise does not prove equivalence in the population. No noninferiority margin or formal acceptance criterion for judged relevance is set. Do not adjust the frozen configuration using these acceptance results. Before a FAISS comparison, preserve the resulting reports and separate performance measurements from rank diagnostics; use equivalent datasets, normalization, query partitions and search-quality targets.


#### Paired relevance results on tuning and held-out acceptance (2026-12-26)

Operator reports successful completion of both relevance-bootstrap analyses (10000 paired query draws, seed 20261226). Frozen R6 native split LUT8-U4 FP64 C200, same 100k enriched MS MARCO corpus, disjoint 1000-query tuning and 1000-query acceptance partitions. No changes to selection. Results on the acceptance partition:

| Method | MRR@10 | nDCG@10 | Judged Recall@100 | Numerical Recall@10 | Numerical Recall@100 |
|---|---:|---:|---:|---:|---:|
| FP32 exact | .87100 | .89612 | .99500 | 1 | 1 |
| R6 exhaustive | .86998 | .89534 | .99500 | .98980 | .99020 |
| Q4 exhaustive | .86957 | .89568 | .99450 | .91540 | .91031 |
| Q8 exhaustive | .87144 | .89643 | .99450 | .99390 | .99216 |
| R6 U4 C200 | .86998 | .89534 | .99517 | .98940 | .89234 |

Paired differences (candidate minus reference, absolute score units), with pointwise percentile 95% intervals and counts improved/unchanged/worsened:

| Partition | Contrast | Metric | Mean delta | CI95 | Improved/unchanged/worsened |
|---|---|---|---:|---|---|
| Tuning | C200 vs FP32 | MRR@10 | -.0005655 | [-.0018810,+.0002857] | 1/994/5 |
| Tuning | C200 vs FP32 | nDCG@10 | -.0004139 | [-.0013960,+.0002349] | 2/993/5 |
| Tuning | C200 vs FP32 | Judged R@100 | -.0010000 | [-.0030000,0] | 0/999/1 |
| Tuning | C200 vs Q8 | MRR@10 | -.0001393 | [-.0006810,+.0004095] | 2/992/6 |
| Tuning | C200 vs Q8 | nDCG@10 | -.0001115 | [-.0005508,+.0003338] | 3/991/6 |
| Tuning | C200 vs Q8 | Judged R@100 | -.0010000 | [-.0030000,0] | 0/999/1 |
| Acceptance | C200 vs FP32 | MRR@10 | -.0010250 | [-.0031111,+.0009028] | 2/991/7 |
| Acceptance | C200 vs FP32 | nDCG@10 | -.0007785 | [-.0023263,+.0006348] | 2/990/8 |
| Acceptance | C200 vs FP32 | Judged R@100 | +.0001667 | [-.0018333,+.0026667] | 1/997/2 |
| Acceptance | C200 vs Q8 | MRR@10 | -.0014639 | [-.0034583,+.0000222] | 1/994/5 |
| Acceptance | C200 vs Q8 | nDCG@10 | -.0010918 | [-.0025592,+.0000072] | 1/993/6 |
| Acceptance | C200 vs Q8 | Judged R@100 | +.0006667 | [-.0010000,+.0030000] | 1/998/1 |

Crucially, C200 versus exhaustive R6 had exactly zero per-query MRR@10 and nDCG@10 differences (0/1000/0, delta=0, CI [0,0]) on each partition, not just equal rounded averages. Across both partitions, every one of 2000 observed queries retained these two relevance scores despite evaluating only 200 rather than 100000 full residual distances in the two-stage operating point. This does not imply identical rankings, population equivalence, or that the rank-export run itself skipped exhaustive controls. At depth 100, judged recall differences versus exhaustive R6 equal those versus FP32 (exhaustive R6 and FP32 have identical observed per-query judged R@100 on both partitions). Numerical Recall@100 remains substantially reduced for C200: .89267 tuning and .89234 acceptance, versus exhaustive R6 .99010 and .99020. Do not extrapolate top-10 latency or top-10 fidelity to deep retrieval.

Q4's apparent tuning MRR advantage over FP32 (+.0022623, interval [-.0017988,+.0064413]) reverses on acceptance (-.0014341, interval [-.0050385,+.0020258]), reinforcing that numerical similarity and judged relevance differ, and that small point differences are not evidence of superior relevance. On acceptance, Q8 has slightly higher point MRR/nDCG than HARE; paired intervals against Q8 narrowly include zero and are mostly negative. The observed loss is small, not proven zero. No formal equivalence/noninferiority claim or judged-relevance acceptance threshold was predeclared. Intervals are pointwise, conditional on enriched corpus and sparse judgments, not multiplicity- or cluster-adjusted. Unjudged passages count as nonrelevant. Official full-corpus MS MARCO results and cross-dataset generalization remain unestablished.

Keep prior frozen top-10 timing reference (4.799376418 ms mean including query encoding, 5.075792 ms worst run search p95, 98.94% numerical recall, 87.738037 MiB encoded payload). Do not combine the sleep-affected diagnostic timings with comparative latency claims or describe this as measured top-100 latency. All new statistics are from operator console output, not independently inspected raw CSV/JSON; no new native builds or self-test results asserted here. Preserve the frozen configuration and rank reports. Next: fair FAISS comparison on identical corpus and query partitions, numerical and judged quality, matched operating points, separately measured search latency/payload/RSS. Use fresh acceptance queries for any newly tuned graph or comparison policies.


#### External graph-free FAISS comparison protocol (2026-12-26)

Commits 00e6a35 and 2e7243a add the optional `tools/hare_faiss.py` benchmark. It is not a Schmate build/runtime dependency. Pin faiss-cpu 1.16.1 in a separate Python environment (release dated 2026-12-04; upstream PyPI lists a macOS 15+ ARM64 wheel for CPython 3.10+). Actual M1 Pro package compatibility and optimized kernel availability have not yet been tested. Upstream documentation and current factory parser support multi-bit RaBitQ, RaBitQ FastScan and Hadamard preprocessing; the installed build is checked by a small train/add/search/serialization smoke test rather than assuming support. References: https://pypi.org/project/faiss-cpu/1.16.1/ ; https://github.com/facebookresearch/faiss/wiki/The-index-factory ; https://github.com/facebookresearch/faiss/blob/main/faiss/index_factory.cpp . Current factory parser uses HR with optional seed; use bare HR (native default seed, recorded when exposed) rather than interpreting HR1024 as an output dimension. FAISS seven total bits is a useful near-width comparison to HARE's six residual bits plus one sign bit, not identical quantization.

Initial fixed configuration list: Flat, SQ4, SQ8, HR,RaBitQ7, HR,RaBitQfs6, HR,RaBitQfs7, HR,RaBitQfs8. No graph, no IVF, no GPU; not an exhaustive comparison of all FAISS methods or best achievable FAISS operating points. Product quantization/refinement, additional search parameters, native C++ API and ANN comparisons are subsequent work. FAISS defaults are retained; record exposed codec/query-bit/rotation settings and compile options. Training uses a deterministic corpus-only sample of min(N,32768) rows, seed 20261226; it is not the identical 4096-row Schmate calibration sample. The comparison reuses the existing FP32 oracle from the corresponding HARE rank CSV and verifies the embedding and relevance artifact hashes and partition mapping via hare_relevance. Normalization repeats the probe's dimension-order double sum and FP32 cast using NumPy; normalized-array hashes are recorded, but cross-language bit equality has not yet been independently verified. FAISS Flat overlap with the oracle is a useful numerical control (ties/accumulation may differ).

Three repetitions of individual k=10 Python FAISS calls, with explicit single-thread OpenMP setting, common BLAS thread environment limits, seeded randomized index and query order, 32 warmup queries per run. Timed region includes Python binding and FAISS internal query preprocessing, excludes vector loading, training, add, serialization, warmup and diagnostics. FAISS native kernels are allowed; no forced scalar mode. This is a practical API-level comparison; small latency differences may require a native C++ harness to remove Python call overhead and verify kernel/thread behavior. Top-100 ranks are obtained via a separate untimed k=100 search, and the number of matching top-10 prefixes is reported (k-dependent results possible). No claim of top-100 latency. All index search repetitions require identical ranked IDs. Per-query latency CSV, top10/top100 rank NPZ, train/add seconds, actual serialized index bytes, nominal code size when exposed, index fingerprints and manifest with environment/quality are retained. Actual serialized size is not directly interchangeable with HARE's encoded payload; RSS and matched persistent total memory remain outstanding. Run with caffeinate -i, lid open, no concurrent benchmarks. Compare recall/latency/space Pareto tradeoffs rather than declare a winner from unmatched recall.

Both tuning and acceptance search persisted and reloaded FAISS indices. Tuning saves each index. Acceptance requires a completed tuning manifest, same corpus fingerprint, matching recorded FAISS/NumPy version/build options and architecture, and explicitly chosen factories from tuning; saved indices are hash checked before and after search, never retrained. No automatic parameter selection. The acceptance partition has already been used for frozen HARE evaluation; do not adapt HARE or FAISS policies to acceptance results. For future graph/other tuned policies reserve new queries.

From build (use compatible native ARM64 Python 3.10+ and macOS 15+ for the pinned wheel):

```sh
python3 -m venv .faiss-venv
.faiss-venv/bin/python -m pip install 'faiss-cpu==1.16.1'
.faiss-venv/bin/python ../tools/hare_faiss.py --inspect
caffeinate -i .faiss-venv/bin/python ../tools/hare_faiss.py \
  --embeddings ../data/bench/msmarco-100k \
  --reference-ranks bench/hare-msmarco-tuning-ranks.csv \
  --partition tuning --repeats 3 --out bench/faiss-msmarco-tuning
```

If capability inspection fails, record exact failure and use explicit supported factory list (do not silently substitute a different implementation). Do not run acceptance until the comparison operating points are frozen from tuning. Subsequent acceptance uses `--study bench/faiss-msmarco-tuning --partition acceptance --reference-ranks bench/hare-msmarco-acceptance-ranks.csv --factory <frozen choices>` and a new output directory. External harness committed but not executed; local FAISS installation absent in assistant environment. No comparative results, speed claims or statistical equivalence established.


#### FAISS graph-free tuning results: FastScan leads HARE (2026-12-26)

Operator reports successful capability inspection and completion of all seven external configurations on the same M1 Pro. Native arm64 macOS 15.6.1, Python 3.15.2 (Clang 17), FAISS 1.16.1, NumPy 2.5.5, compile options `OPTIMIZE DD ARM_NEON MAC_METAL`, OpenMP maximum threads 1 and all six thread environment settings 1. All seven synthetic train/add/search/serialization checks passed. RaBitQ7 reports code size 916 B and qb=4; FastScan6/7/8 report 788/916/1044 B, qb=8, bbs=32, implem=0. All four use HadamardRotation D=1024, seed=12345. Build advertises ARM_NEON and MAC_METAL; the harness constructs CPU index classes without requesting GPU conversion. Compile flags alone do not prove which runtime kernels executed or explain performance differences.

Same 100k enriched MS MARCO corpus, 1000 tuning queries, normalized L2, exact FP32 oracle reused, three repetitions per index. Operator console aggregates:

| Factory | Min numerical R@10 | Mean ms | Worst run p95 ms | Serialized MiB | MRR@10 | nDCG@10 | Judged R@100 | Numerical R@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat | 1 | 7.97441 | 8.18446 | 390.62504 | .85396 | .87952 | .99800 | 1 |
| SQ4 | .93600 | 40.30632 | 40.92892 | 48.83601 | .85420 | .87965 | .99800 | .94029 |
| SQ8 | .99490 | 9.25640 | 9.45288 | 97.66414 | .85343 | .87912 | .99800 | .99558 |
| HR,RaBitQ7 | .99270 | 5.25424 | 5.48121 | 87.36061 | .85350 | .87918 | .99700 | .99409 |
| HR,RaBitQfs6 | .98850 | 2.70094 | 3.06117 | 75.15360 | .85343 | .87933 | .99800 | .98942 |
| HR,RaBitQfs7 | .99290 | 2.59431 | 2.66346 | 87.36063 | .85350 | .87918 | .99700 | .99365 |
| HR,RaBitQfs8 | .99500 | 2.54369 | 3.18042 | 99.56767 | .85388 | .87945 | .99800 | .99634 |

All reported repeated numerical recalls are consistent. Flat agrees perfectly with the exact top-10 and top-100 oracle on this sample, confirming reference compatibility at the observed ranking level. Compare to the already frozen HARE R6 U4 C200 tuning reference: .98800 numerical R@10, 4.90243 ms mean including query encoding, 5.03925 ms worst search p95, 920 B/vector or 87.73804 MiB encoded payload, MRR .85340, nDCG .87910, judged R@100 .99700, numerical R@100 .89267. FastScan6, 7 and 8 have observed mean latency ratios (HARE / FAISS) approximately 1.82x, 1.89x, 1.93x, all with slightly higher numerical R@10. FastScan6 is the closest observed quality match (+.05 percentage points numerical R@10), nominal code size 14.35% smaller than HARE, and substantially higher numerical R@100 (+9.675 points). FastScan7 is a particularly useful near-width comparison (916 versus 920 B/vector), +.49 points numerical R@10 and 1.89x speed ratio. FastScan8 is fastest by mean but has higher serialized size, and FastScan7 has the best reported worst-run p95. These are strong measured tuning advantages for FastScan, not an exact matched-recall interpolation, not a fully identical timing protocol or general superiority claim. FAISS timings include Python bindings, internal preprocessing, warmup and randomized query order as specified by harness (warmup excluded from timed intervals); HARE native probe uses different diagnostic/control interleaving and query order. HARE's p95 excludes query encoding, unlike FAISS. FAISS serialized size is not HARE payload/RSS. Separate top-100 FAISS searches and HARE's extended top-10 shortlist ranks differ in output protocol; no top-100 latency comparison.

Optimized FAISS Flat is also a much stronger exact baseline than the probe's double-accumulated diagnostic oracle; do not compare HARE speed against that oracle as though it were a competitive FP32 implementation. FAISS RaBitQ7 without FastScan is close to HARE in mean latency and has higher numerical fidelity, but does not represent the strongest FAISS competitor. Do not attribute FastScan speed to NEON alone: packing, scoring, query quantization (qb=8 versus ordinary RaBitQ qb=4), selection, implementation and timing protocol all differ. Treat FastScan as the new research target, retain negative findings, and profile rather than reflexively add intrinsics. No changes to the previously accepted HARE configuration.

Recommend freezing all three FastScan depths plus ordinary RaBitQ7, Flat, SQ4 and SQ8 as already declared comparison controls, before running acceptance with their saved indexes. No further tuning on acceptance queries. The initial benchmark is from operator-provided console, without independent inspection of the manifest or per-query rank and timing artifacts. Next: frozen FAISS acceptance, fair standalone/native kernel timing (including scope and thread verification), matched-quality comparisons, actual memory measurement, then separate HARE bottleneck profiling on development data. No claim that HARE beats state-of-the-art FAISS.


#### Strict CPU-only external comparison (2026-12-26)

The operator requires an unambiguous CPU-versus-CPU study. The initial FAISS wheel advertises MAC_METAL, which means the Metal backend is present, not proof that any search ran on GPU. Inspection of the exact v1.16.1 source shows IndexRaBitQFastScan::search invoking the CPU SIMD search dispatcher, and the Metal backend exposing separate Metal index classes and explicit CPU-to-Metal conversion functions. The external harness used CPU factory classes and never requested conversion. Thus GPU use has not been demonstrated, and the initial FastScan advantage may be entirely genuine CPU performance. Nevertheless, preserve the wheel run as preliminary, Metal-enabled-build evidence and exclude it from the strict GPU-free comparison until reproduced.

Source references (v1.16.1): https://github.com/facebookresearch/faiss/blob/v1.16.1/CMakeLists.txt ; https://github.com/facebookresearch/faiss/blob/v1.16.1/pyproject.toml ; https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/IndexRaBitQFastScan.cpp ; https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/gpu_metal/MetalCloner.h ; https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/impl/fast_scan/impl-neon.cpp .

Commit fe1e342 requires a GPU-free FAISS build before any inspection or benchmark, rejects known GPU/Metal/CUDA/ROCm/cuVS build markers and exposed GPU index/resource classes, records the strict CPU build admission check in the manifest, and requires the same check in the frozen tuning study for acceptance. This is a conservative admission gate, not a runtime hardware profiler. CPU NEON and CPU BLAS remain allowed. Do not disable NEON for the principal CPU comparison. A scalar-only control would answer a separate question.

From build, use a separate virtual environment and the same v1.16.1 source release. The upstream pyproject uses scikit-build-core, DD, Release, macOS LTO and Homebrew libomp; override GPU and Metal explicitly (the Apple Silicon Metal default is ON). Install Homebrew cmake/libomp if missing. Preserve existing wheel environment, raw index/rank/timing files and manifest.

```sh
python3 -m venv .faiss-cpu-venv
.faiss-cpu-venv/bin/python -m pip install 'numpy==2.5.5' packaging
git clone --depth 1 --branch v1.16.1 \
  https://github.com/facebookresearch/faiss.git bench/faiss-src-1.16.1
CMAKE_BUILD_PARALLEL_LEVEL=4 MACOSX_DEPLOYMENT_TARGET=15.0 \
  caffeinate -i .faiss-cpu-venv/bin/python -m pip install --no-deps --no-cache-dir \
  -C cmake.define.FAISS_ENABLE_GPU=OFF \
  -C cmake.define.FAISS_ENABLE_METAL=OFF \
  ./bench/faiss-src-1.16.1
.faiss-cpu-venv/bin/python ../tools/hare_faiss.py --inspect
caffeinate -i .faiss-cpu-venv/bin/python ../tools/hare_faiss.py \
  --embeddings ../data/bench/msmarco-100k \
  --reference-ranks bench/hare-msmarco-tuning-ranks.csv \
  --partition tuning --repeats 3 --out bench/faiss-cpu-msmarco-tuning
```

The proposed build and admission gate have not been executed on the operator's Mac. Verify the actual compile options and capability test; expect no MAC_METAL/GPU markers, retain ARM_NEON if available. Use a new CPU tuning output directory and do not reuse indexes from the preliminary wheel study for strict acceptance. The source-built library may differ from the wheel in toolchain/linker/BLAS packaging, so a change in timing would not by itself establish previous GPU execution. No new CPU-only speed claims until measured.


#### Strict CPU-only FAISS tuning results (2026-12-26)

Operator reports successful completion of the source-built GPU-free FAISS tuning run, using the separate .faiss-cpu-venv and bench/faiss-cpu-msmarco-tuning output directory. The updated harness rejects known accelerator-enabled builds before execution. Exact CPU build compile options and manifest have not been independently inspected; successful completion under the updated harness indicates that its admission check passed. All seven configurations reproduce the previous Metal-enabled-wheel numerical and relevance metrics at the reported precision, and serialized sizes agree at the reported precision. This is not a comparison of raw rank IDs or serialized index hashes across builds.

| Factory | Min numerical R@10 | Mean ms | Worst run p95 ms | Serialized MiB | MRR@10 | nDCG@10 | Judged R@100 | Numerical R@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat | 1 | 8.45875 | 9.80562 | 390.62504 | .85396 | .87952 | .99800 | 1 |
| SQ4 | .93600 | 46.09344 | 49.35596 | 48.83601 | .85420 | .87965 | .99800 | .94029 |
| SQ8 | .99490 | 9.69983 | 10.50962 | 97.66414 | .85343 | .87912 | .99800 | .99558 |
| HR,RaBitQ7 | .99270 | 5.64687 | 6.05125 | 87.36061 | .85350 | .87918 | .99700 | .99409 |
| HR,RaBitQfs6 | .98850 | 2.88076 | 3.37188 | 75.15360 | .85343 | .87933 | .99800 | .98942 |
| HR,RaBitQfs7 | .99290 | 2.69838 | 3.29021 | 87.36063 | .85350 | .87918 | .99700 | .99365 |
| HR,RaBitQfs8 | .99500 | 2.65802 | 3.56075 | 99.56767 | .85388 | .87945 | .99800 | .99634 |

Relative to the frozen HARE tuning reference of 4.90243 ms, .98800 numerical R@10, FastScan6/7/8 are about 1.70x/1.82x/1.84x faster, respectively. FastScan6 provides the closest quality comparison (+.05 percentage points numerical R@10), with approximately 41.24% lower mean latency and 14.35% smaller nominal per-vector code width (788 vs 920 bytes). FastScan7 provides the near-width comparison, 916 vs 920 bytes. All three are modestly slower (6.7%, 4.0%, 4.5% respectively) than the previous wheel results. The advantage survives removal of Metal support; this does not establish that the earlier wheel used GPU execution or that all timing differences arise from removing Metal. Build, run order, thermal and system conditions can differ. The strict GPU-free study is the external reference going forward. Earlier HARE timings use a different harness and were not interleaved with these runs; retain the timing/space qualifications in the preceding sections.

Architecture review of FAISS v1.16.1: IndexRaBitQFastScan is a graph-free flat compressed scan, not IndexIVFRaBitQFastScan; the current HR,RaBitQfs factories contain no inverted lists. FastScan uses packed blocks (default 32), groups of four sign bits, quantized uint8 lookup tables and SIMD integer accumulation, with a heap handler that refines when a coarse estimate adjusted by its error allowance can beat the current heap threshold. The present HARE instead uses FP64 LUT8 (256 KiB query table at D=1024), fixed C200 selection and separate reranking. Its earlier tuning diagnostic reported coarse scan 4.29133 ms of 4.79045 ms total, making coarse scoring the main optimization target; rank-export timing is diagnostic only. FastScan's uint8 LUT4 payload is 4 KiB at D=1024 (excluding other query data); the table size ratio alone does not quantify the speedup. FAISS also computes a training centroid while HARE uses zero centroid, and uses different rotation seeds/estimators. The individual speed/accuracy contributions are not isolated. Source references: https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/IndexRaBitQFastScan.h ; https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/IndexFastScan.cpp ; https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/IndexRaBitQFastScan.cpp . FAISS also has a distinct IndexHNSWRaBitQ with staged graph search (https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/IndexHNSW.h#L251-L275). It is an appropriate future graph competitor, not part of this benchmark.

Freeze all seven CPU-only tuning indexes before acceptance. No acceptance tuning. Research candidates for subsequent development-only experiments: integer LUT4 and packed coarse blocks, fused selection, learned centroid, adaptive refinement with explicitly validated error margins and refinement counts. Keep portable compiler-first implementations as controls, do not claim the FAISS error bound transfers unchanged to HARE's estimator. No production HIX changes. Longer-term consider graph-free scan alongside HNSW, and measure nested corpus scaling through 1M rather than assume a size crossover from extrapolation. These are future experiments, not completed measurements.


#### Frozen CPU-only FAISS acceptance results (2026-12-26)

Operator reports successful completion of the seven-configuration frozen GPU-free FAISS acceptance study, output bench/faiss-cpu-msmarco-acceptance/manifest.json, using the previously saved tuning indexes. Same 100k enriched MS MARCO corpus, disjoint 1000-query acceptance partition, normalized L2, exact FP32 oracle, single-query top-10 search and three repetitions. All repeated reported recall values agree.

| Factory | Min numerical R@10 | Mean ms | Worst run p95 ms | Serialized MiB | MRR@10 | nDCG@10 | Judged R@100 | Numerical R@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat | 1 | 8.43168 | 8.80787 | 390.62504 | .87100 | .89612 | .99500 | 1 |
| SQ4 | .94030 | 44.93511 | 45.17096 | 48.83601 | .86838 | .89426 | .99500 | .93928 |
| SQ8 | .99720 | 9.31500 | 9.51617 | 97.66414 | .87144 | .89643 | .99500 | .99542 |
| HR,RaBitQ7 | .99510 | 5.52393 | 5.78875 | 87.36061 | .87093 | .89604 | .99500 | .99426 |
| HR,RaBitQfs6 | .98910 | 2.48799 | 2.61571 | 75.15360 | .87107 | .89617 | .99500 | .98874 |
| HR,RaBitQfs7 | .99500 | 2.58113 | 2.68438 | 87.36063 | .87093 | .89604 | .99500 | .99383 |
| HR,RaBitQfs8 | .99660 | 2.60971 | 3.15413 | 99.56767 | .87051 | .89576 | .99500 | .99651 |

Frozen HARE R6 U4 C200 acceptance reference: min numerical R@10 .98940, mean including query encoding 4.799376418 ms, worst search p95 5.075792 ms, encoded payload 87.738037 MiB (920 B/vector), MRR .86998, nDCG .89534, judged R@100 .99517, numerical R@100 .89234. FastScan6 is the closest observed quality match: .98910 versus .98940 (three fewer net exact top-10 neighbor positions out of 10000), 1.929x HARE/FAISS mean latency ratio (48.16% lower latency), and 14.35% smaller nominal per-vector code width (788 vs 920 bytes). FastScan6 numerical R@100 is 9.640 percentage points higher; MRR and nDCG point scores are .00109 and .00083 higher than HARE using displayed values. Judged R@100 is .00017 lower. No paired FAISS-vs-HARE uncertainty calculation yet; do not claim a statistically significant relevance difference or formal equivalence. FS7 and FS8 have 1.859x and 1.839x observed mean speed ratios over HARE, and higher numerical R@10 (.99500/.99660). FS6 is fastest by mean and lowest worst-run p95 among these acceptance configurations; FS8 was fastest by mean on tuning, so do not generalize a universal monotonic width-speed relation. FastScan6's acceptance mean is about 13.6% lower than its tuning mean; query characteristics and separate run conditions are confounded. FastScan retains a substantial CPU-only advantage on the acceptance partition. Flat reproduces the exact oracle at both depths.

The frozen external comparison is complete at the reported aggregate level. It is not a native-to-native interleaved timing study, and storage measures remain nonidentical (FAISS serialized index versus HARE encoded payload, not RSS). FAISS rank100 is a separate untimed search, whereas HARE exports rank100 from the top10 operating point's C200 shortlist. Both characterize deep retrieval quality under their specified protocols; no top100 latency claims. Source-built GPU-free environment was subject to the harness admission checks; actual manifests, raw ranking files, individual timing files and cross-build fingerprints have not been independently inspected. Results are operator console reports. Preserve all original frozen artifacts. These acceptance queries are now observed and must not serve as independent validation of any subsequent tuning, including LUT or graph variants.

Next research target: the graph-free coarse kernel, not production HIX. Independently test a portable quantized LUT4 with shared per-query scaling and per-group offsets (rather than independently scaling groups and summing incomparable integer units); at D=1024, 256 groups of four sign bits and 16 uint8 entries/group give a 4096-byte table, and the maximum unscaled sum is 256*255=65280, within uint16. Use a sufficiently wide accumulator in the general-dimensional implementation, record actual approximation error and candidate coverage, keep original FP64 U4 as a control, then isolate layout and selection changes. Do not equate an integer-LUT prototype to FAISS's optimized register lookup implementation or assume a speedup. Test on tuning/development only, reserve fresh independently held-out queries for new configurations. Subsequent comparison should include native C++ search, RSS and graph-specific benchmarks (FAISS IndexHNSWRaBitQ and Schmate controls) when ready.


#### Portable LUT4-QU8 prototype (development only)

Commits 3df3d70 and 780829f introduce a standalone research header tests/hare_lut4_u8.h and opt-in --coarse-lut-u8 in rabitq_extended_probe. Require --coarse-lut 4 and --native-split (therefore --hare-only), default unroll/block size 1, no transpose or FP32 table option. No production HIX, persistent HareConfig, residual encoding or rerank changes. The new two-stage CSV suffix .lut4.qu8.split.native.two_stage.csv is deliberately not recognized by the current Harebrain selector; rank/query-stat exports label precision U8. Existing FP64 and FP32 defaults and the previously frozen operating point remain unchanged.

For each query, use four sign dimensions per group, row contribution s_g(m)=sum_j sign(m,j)*q[g*4+j], offset a_g=-sum_j abs(q[g*4+j]), and a shared scale delta=max_g(2*sum_j abs(q[g*4+j]))/255. Store t_g(m)=round((s_g(m)-a_g)/delta) clamped to [0,255]; all-zero query uses zero codes. Sum integer table entries, reconstruct sign dot as sum_g a_g + delta*sum_g t_g(m), and apply the existing norm/alpha L2 estimator. Independent scales per group would not permit this simple integer sum. The implementation uses two uint32 accumulators for low/high nibbles of each sign byte, handles partial groups, and includes table construction in timed coarse scan. At D=1024, 256 groups * 16 bytes=4096 table bytes, versus 32768 for FP64 LUT4 and 262144 for FP64 LUT8 (query-local tables only). Max unsigned sum 65280 fits uint16 for D=1024, but uint32 is safe over the probe's wider supported dimension range. No intrinsics, no claims of register lookup/vectorization. The new paired-nibble loop changes instruction scheduling as well as precision; original LUT4-F64 is a useful control, not a fully identical loop with only table element type changed.

Quantization introduces approximation to the original coarse sign score only. Compute a conservative dot-error allowance as the sum of the maximum entry reconstruction error in each group, and convert to distance allowance with 2*abs(alpha); verification also includes the previous float rounding tolerance 1e-6*(1+abs(reference)). --verify-coarse checks every score against the original codec's scalar coarse estimator, reports coarse MAE/RMSE/max_abs/max_allowed, and marks timing diagnostic. This is a lookup quantization error allowance relative to the coarse estimator, not a bound on exact-vector or full-residual distance, and not an adaptive refinement proof. Coarse errors can change candidate ranking and capture even when every score is within the allowance.

Standalone header checked on x86-64 Linux, GCC 14.2, C++17 -O3 -Wall -Wextra -pedantic: 5400 synthetic scores passed (dimensions 2,3,4,5,8,16,1024,65535; zero query, random values, unequal group ranges, all byte patterns on small dimensions, large-dimension partial groups). The tested header's git blob hash 989a09192e6b2ea7e0c44d3435d070db861ab531 matches the committed header. Full Schmate probe integration and Apple Silicon timing not yet built/run in this environment.

From build, rebuild only the diagnostic probe (do not rerun original frozen fingerprint-checked HARE study with the changed binary). Run self-test, then real-vector verification on ten development queries:

```sh
cmake --build . --target rabitq_extended_probe -j 4
./rabitq_extended_probe --self-test-coarse-u8
caffeinate -i ./rabitq_extended_probe 100000 10 10 200 \
  ../data/bench/msmarco-100k/base.fvecs ../data/bench/msmarco-100k/queries.fvecs \
  --hare-only --hare-bits 6 --native-split --coarse-lut 4 --coarse-lut-u8 --verify-coarse
```

After verification passes, run the three controls on the full 1000-query tuning prefix, without --verify-coarse or --rank-output (new output directory per study, keep stdout/CSV evidence):

```sh
mkdir bench/hare-lut4-qu8-dev
for kernel in u4 f64 qu8; do
  case "$kernel" in
    u4) set -- --coarse-lut 8 --coarse-unroll 4 ;;
    f64) set -- --coarse-lut 4 ;;
    qu8) set -- --coarse-lut 4 --coarse-lut-u8 ;;
  esac
  caffeinate -i ./rabitq_extended_probe 100000 1000 10 200 \
    ../data/bench/msmarco-100k/base.fvecs ../data/bench/msmarco-100k/queries.fvecs \
    --hare-only --hare-bits 6 --native-split "$@" \
    --csv "bench/hare-lut4-qu8-dev/$kernel.csv" || break
done
```

These initial measurements are exploratory single runs, not a repeated randomized acceptance study. Compare coarse scan, C100/C200/C500 capture and final recall, total/p95, unchanged exhaustive R6 control, query encoding and payload. The earlier FP64 U4 frozen results remain the archival control. If promising, add a matched paired-nibble FP64 loop control, repeat randomized runs, investigate block layout, and test fresh held-out queries after selection. Do not feed prototype results into the old selector by renaming files; no retuning or acceptance claims on the previously observed acceptance queries. No speed or recall claim for QU8 before measurements.


#### LUT4-QU8 development results: accuracy retained, scalar scan slower

Operator reports successful real-vector verification on ten development queries (N=100000, D=1024, R6 native split), with 1000000 coarse score comparisons against the original scalar sign estimator and no error allowance violations. Coarse MAE 4.86417740e-4, RMSE 6.10557907e-4, max absolute error 2.98678875e-3, maximum allowed error 1.80759955e-2. The maximum allowance and maximum observed error need not occur on the same pair. C100/C200 capture and recall both 1 on this small prefix (100 oracle positions); not a population accuracy estimate. Verification timing is diagnostic and excluded from performance comparisons.

Full 1000-query development prefix, new single runs, same frozen corpus, codec, rotation, native split, pool=200 and k=10. Reported C200 stages and controls:

| Kernel | Table bytes | CoarseCap | R@10 | Total ms | Coarse ms | Select ms | Fine ms | p95 ms | Query encode us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LUT8-F64-U4 | 262144 | .99930 | .98800 | 4.86055 | 4.34518 | .23562 | .27976 | 5.09458 | 2.75358 |
| LUT4-QU8-U1 | 4096 | .99920 | .98800 | 6.51574 | 5.98518 | .24950 | .28106 | 6.73721 | 2.54738 |

| C | U4 cap | U4 R@10 | U4 total ms | QU8 cap | QU8 R@10 | QU8 total ms |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | .71930 | .71930 | 4.58196 | .71990 | .71990 | 6.21330 |
| 50 | .98160 | .97280 | 4.60517 | .98160 | .97280 | 6.26151 |
| 100 | .99590 | .98520 | 4.69064 | .99590 | .98520 | 6.34436 |
| 200 | .99930 | .98800 | 4.86055 | .99920 | .98800 | 6.51574 |
| 500 | 1 | .98860 | 5.36610 | 1 | .98860 | 7.02734 |
| 1000 | 1 | .98860 | 6.17872 | 1 | .98860 | 7.84303 |
| 100000 | 1 | .98860 | 154.28176 | 1 | .98860 | 157.01052 |

Exhaustive R6 recall .98860, Q4 .91240, Q8 .99200 in both runs; R6 MAE/RMSE .00098/.00124, Q4 .03457/.03804, Q8 .00177/.00261 at displayed precision. Both R6 payloads 920 B/vector = 87.73804 MiB, native coarse 14.4 MB, residual 77.6 MB. QU8 preserves reported aggregate final recall at C50 and above, but this does not establish per-query or ranked-ID equality. At C200, 8 vs 7 of 10000 exact positions missed by coarse filtering and 120 final misses in either case. C10 QU8 recovers six additional net positions. QU8 coarse scan 37.74% slower and total C200 latency 34.05% slower than rerun U4; coarse difference 1.64000 ms accounts for most of the total difference 1.65519 ms. Negative performance result despite 64x smaller table payload. No change to frozen HARE. One run per kernel; no repeated or interleaved timing evidence.

The planned LUT4-F64 intermediate control has not yet been supplied in the operator console. Retrieve its existing .lut4.split.native.two_stage.csv before attributing the slowdown specifically to quantization. LUT4 doubles the number of indexed lookups relative to LUT8 (256 vs 128 per 1024D vector); the prototype also changes accumulator scheduling. Table footprint alone does not establish the bottleneck. A matched FP64 paired-nibble loop and block-oriented coarse evaluation are potential next experiments, on development data, with identical score/error checks and unchanged residuals. Use a fast isolated coarse-kernel microbenchmark to reduce repeated full-oracle/exhaustive diagnostic cost before validating selected points in the existing end-to-end probe. No assumption of compiler vectorization or SIMD speedup. Current evidence is operator console output, not independently inspected CSVs or rank artifacts. No fresh acceptance evaluation of QU8.


#### Missing LUT4-F64 control recovered

Operator supplied the original f64.csv.lut4.split.native.two_stage.csv, directly inspected all seven rows. Identity: fvecs, ../data/bench/msmarco-100k/base.fvecs, ../data/bench/msmarco-100k/queries.fvecs, N=100000 Q=1000 D=1024, normalized L2, k=10, RaBitQHd6, 920 B/vector, 4104 B/query, no rotation matrix, 1024 B rotation sign cache. This is the intermediate FP64 LUT4 native split control from the preceding three-run experiment, not a rerun.

| C | CoarseCap | R@10 | Total ms | Coarse ms | Select ms | Fine ms | p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | .71930 | .71930 | 22.99520 | 22.76888 | .21061 | .01571 | 23.78821 |
| 50 | .98160 | .97280 | 23.04531 | 22.76888 | .20132 | .07511 | 23.86129 |
| 100 | .99590 | .98520 | 23.12843 | 22.76888 | .21684 | .14271 | 23.93354 |
| 200 | .99930 | .98800 | 23.30244 | 22.76888 | .25147 | .28209 | 24.10883 |
| 500 | 1 | .98860 | 23.81398 | 22.76888 | .33857 | .70653 | 24.66929 |
| 1000 | 1 | .98860 | 24.63543 | 22.76888 | .48659 | 1.37996 | 25.50017 |
| 100000 | 1 | .98860 | 174.62696 | 22.76888 | 8.91210 | 142.94598 | 180.25038 |

Query encode 2.826084 us. The old LUT4-F64 is substantially slower than LUT8-F64-U4 (5.24x coarse scan time). QU8 improves coarse time 3.80x and C200 total time 3.58x relative to old LUT4-F64, but remains 1.38x slower in coarse time and 1.34x slower in C200 total time than LUT8-F64-U4. Both FP64 controls agree in aggregate coarse capture and final recall at every reported C, and QU8 has virtually identical aggregate results. No rank-ID equality or statistical equivalence established. All three are single development runs. Original LUT4-F64 loops over groups, extracts one nibble per iteration with a shift, and uses a single double accumulator; QU8 processes both nibbles per byte with independent low/high uint32 accumulators, so precision and scheduling differ. Do not assign the 3.80x speedup to quantization alone. Next isolate paired-nibble FP64 vs QU8, plus unrolled variants, and group-major/block-oriented scanning in a dedicated coarse kernel benchmark that reuses identical encoded vectors and query inputs, measures table preparation and scoring separately and together, prevents dead-code elimination, checks approximation and score/rank consistency outside timed intervals, and uses randomized repeated runs. Validate only selected candidates in the full probe. Keep the existing FP64-U4 configuration frozen. No fresh acceptance results or claim of matching FAISS. Raw FP64 control CSV inspected; other rows remain operator console reports.


#### Coarse-kernel laboratory: arithmetic and hot-loop simplification (2026-12-27)

Commits ff7d2ae, d836f3d, 487e0fb, e6beeca add the research-only hare_coarse_lab target under SCHMATE_BUILD_ENERGY_TESTS on GNU/Clang, with a read-only view of the existing QU8 lookup table. No persistent format, production HIX, frozen HARE-Tune, graph, residual estimator, or existing probe default changes. The sidecar architecture remains a research possibility, not a production implementation.

Use the actual SpaceRaBitQDense R6 codec, seeded Hadamard 20261223, normalized L2, vector-major native split. Stream the same fvecs rows through the existing encoder once, retain coarse/residual arrays and encoded queries, not a full FP32 corpus. The normalization algorithm and seed match the prior probe; the precise driver explicitly disables contraction, so do not claim encoded-byte identity with the archived default-build probe without checking. All experimental kernels in this executable share exactly the same encoded bytes and prepared tables.

Separate object files compile the same scoring source with common -O3 -fno-fast-math -fno-lto, internal-linkage template kernels, IPO disabled:
- precise: -ffp-contract=off.
- fma: -ffp-contract=fast.
- relaxed: fma plus -fno-signed-zeros -fno-trapping-math -fassociative-math.
No blanket -ffast-math / finite-only assumptions. Encoder, table builders, residual reranker and validation driver compiled precise; no cross-policy LTO. Actual M1 flags should be verified from verbose build. Compiler version and intended policy printed on execution.

17 cases include precise checked/unchecked FP64 LUT8-U4, precise/FMA/relaxed FP64 and FP32 LUT8-U4 (FP32 table AND FP32 accumulation), precise/relaxed FP32 LUT8-U4 rank proxy, original FP64 LUT4 single accumulator and matched paired-nibble FP64, FP32 and QU8 loops (precise/relaxed). One dispatch per complete scan, no per-record runtime policy dispatch. Rank proxy -alpha*dot uses normalized-vector ordering; encoded norm must be within 1e-5 of one, and actual maximum norm deviation is reported. It is not a general L2 distance and is not substituted into HNSW or full residual scoring. For score error diagnostics map proxy to 2+2*score; differences include actual norm deviations as well as arithmetic errors. QU8 preserves original common-scale table builder and checks its coarse estimator error allowance. All kernels preserve native vector-major prefix and existing residual reranker.

For each query, prepare the five relevant tables in the precise driver, measure their individual construction times (including allocation), reuse them across cases and repetitions. Compute checked precise U4 reference over N; sample up to 64 evenly spaced records against original scalar codec sign estimator. Randomized case order independently shuffled for every query/repetition with seed 20261227; one untimed warmup per case. Scoring writes N float results, deliberately not the old Entry array. Timings are scan-only; separate prep mean, pooled scan p95 (not worst per-run p95). No encoding/selection/rerank in timed interval. After every scan precise driver checks all scores finite, consumes/hashes output and checks repeated-query score hash consistency. On first repetition measure MAE/RMSE/max vs reference (FP64 tolerance and QU8 quantization allowance checked), shortlist set overlap@C vs checked precise U4, and top-k set overlap after the original residual reranker vs reference rerank. These are consistency/overlap measures, NOT exact FP32 oracle recall or judged relevance. No exhaustive oracle or full residual scan; use full graph-free probe to validate finalists on development and fresh independent held-out queries. Aggregate CSV only, not a formal paired uncertainty report or native-to-native end-to-end FAISS timing study.

Isolated committed scan-source prefix (4595 bytes, FNV-1a32 74c023b0 at e6beeca) was copied to Linux test harness, compiled with the three target policies under GCC 14.2 and Clang 17. Both passed 3360 synthetic comparisons each across 4 dimensions (8,32,1024,32768), 8 kernels, 3 arithmetic policies, 35 records, including independent dot-product reference and quantization tolerances, plus 4 deliberate nonfinite checked-path tests each. This tests exact hot-loop source and compiler switches on x86-64, not full linked Schmate driver, actual M1 hardware or timing. Full driver smoke test is registered (D8/32/1024, 35 base, 3 queries, 2 repeats), but has not been executed here. No new performance claims until operator measures.

From existing build directory:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-coarse-lab-20261227.csv
cat bench/hare-coarse-lab-20261227.csv
```
The 100-query prefix is development only. No overwrite of existing CSV; use a new path for reruns. If target absent, reconfigure with -DSCHMATE_BUILD_ENERGY_TESTS=ON using existing build options. If need to inspect actual flags, use cmake --build . --target hare_coarse_lab --verbose (a clean rebuild of this target's objects if already up to date). Select only promising arithmetic kernels for repeated longer runs and integration into end-to-end probe. Block-oriented execution, normalized-metric-specific storage changes, graph navigation and production persistence remain separate later experiments. Research objective remains to push performance envelope while retaining application-level retrieval quality, rather than preserve unnecessary intermediate arithmetic precision.


#### Arithmetic laboratory first M1 Pro results and full fast-math extension

Operator reports successful completion of the 17-case laboratory on Apple LLVM 17.0.0 (clang-1700.6.4.2), N=100000, Q=100 development prefix, D=1024, C200, k10, three randomized repetitions. 6400 sampled original scalar checks passed; maximum encoded norm deviation 1.19209e-7. Encode time 1363.22 ms, coarse bytes 14400000, residual bytes 77600000. Console results (mean scan and pooled p95 exclude table preparation, selection, rerank and encoding):

| Kernel | Policy | Prep ms | Scan ms | P95 ms | Shortlist overlap | Refined overlap | Coarse MAE | Coarse max abs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LUT8-F64-U4-checked | precise | .11435082 | 4.118191953 | 4.195667 | 1 | 1 | 0 | 0 |
| LUT8-F64-U4 | precise | .11435082 | 3.992844583 | 4.069375 | 1 | 1 | 0 | 0 |
| LUT8-F64-U4 | fma | .11435082 | 3.988119587 | 4.074666 | 1 | 1 | 0 | 0 |
| LUT8-F64-U4 | relaxed | .11435082 | 3.99294055 | 4.088875 | 1 | 1 | 0 | 0 |
| LUT8-F32-U4 | precise | .11299954 | 3.206246647 | 3.3115 | 1 | 1 | 4.345335364e-8 | 3.576278687e-7 |
| LUT8-F32-U4 | fma | .11299954 | 3.201034447 | 3.287 | 1 | 1 | 4.345335364e-8 | 3.576278687e-7 |
| LUT8-F32-U4 | relaxed | .11299954 | 3.178411807 | 3.254125 | 1 | 1 | 3.39659214e-8 | 2.980232239e-7 |
| LUT8-F32-U4-rank | precise | .11299954 | 3.174231507 | 3.275958 | 1 | 1 | 4.447437078e-8 | 3.576278687e-7 |
| LUT8-F32-U4-rank | relaxed | .11299954 | 3.19752278 | 3.562208 | 1 | 1 | 4.418612123e-8 | 2.980232239e-7 |
| LUT4-F64-single | precise | .00149587 | 22.28521691 | 22.504333 | 1 | 1 | 0 | 0 |
| LUT4-F64-single | relaxed | .00149587 | 9.673924043 | 9.838042 | 1 | 1 | 0 | 0 |
| LUT4-F64-pair | precise | .00149587 | 9.623760287 | 9.756791 | 1 | 1 | 0 | 0 |
| LUT4-F64-pair | relaxed | .00149587 | 5.961055147 | 6.100458 | 1 | 1 | 0 | 0 |
| LUT4-F32-pair | precise | .01072084 | 9.554070403 | 9.709083 | 1 | 1 | 7.335440516e-8 | 6.556510925e-7 |
| LUT4-F32-pair | relaxed | .01072084 | 5.93183625 | 6.037542 | 1 | 1 | 4.117452502e-8 | 3.576278687e-7 |
| LUT4-QU8-pair | precise | .01192041 | 5.91092372 | 6.039167 | .99435 | 1 | .0005010303092 | .003602385521 |
| LUT4-QU8-pair | relaxed | .01192041 | 5.758149727 | 5.858083 | .99435 | 1 | .0005010303092 | .003602385521 |

Reported FP64 checksums identical across all FP64 cases. Removing per-score finite checks saves .12535 ms (3.04% of checked mean); checks still occur in the precise driver outside timed scans. FP32 U4 precise saves 19.70% versus unchecked precise FP64 U4; reduced table footprint and accumulator precision change together, so do not attribute gains uniquely to arithmetic or cache. Fastest observed mean FP32 rank precise 3.17423 ms (plus .113 ms table preparation), fastest pooled p95 FP32 U4 relaxed 3.254125 ms. Rank shortcut improvement versus precise FP32 L2 only .03202 ms; relaxed rank slower than precise rank; no strong conclusion from small differences. FP64 U4 shows no meaningful gain from FMA/reassociation; FP64 LUT4 single relaxed is 2.30x faster than precise single, paired precise 2.32x faster than single precise, paired relaxed 3.74x faster than single precise. Scheduling and reassociation are important for LUT4; relaxed FP64 pair approaches integer pair performance without changing coarse scores in this run. QU8 shortlist overlap .99435 corresponds to 113 missing reference C200 positions across 20000, but all 17 cases have complete set overlap after residual rerank on the observed 100 queries (1000 top-k positions), not necessarily identical ranking order. No new FP32-oracle recall, acceptance claim, or direct comparison of these scan-only timings to FAISS end-to-end search. Measurements are operator console data, raw CSV and actual compiler invocation not independently inspected.

Operator correctly noted that the three original policies start with -fno-fast-math. Commits 2e87996 and be3569e add the fourth full fast-math policy, 7 new cases (24 total), using a separately compiled -O3 -ffast-math -fno-lto scoring object. Other policies and precise driver remain unchanged. No fast-math at executable link (avoid introducing a fast-math startup object through this experiment); checked kernel entry is rejected in the fast object, and __FAST_MATH__ is required there. All output finite checks, error allowances, repeat hash checks, reference overlaps and residual reranking remain in the precise driver. Full fast-math can assume finite operands and discard signed-zero distinctions and relax evaluation rules; therefore it is only an opt-in experimental scoring policy over validated normalized data, not a production setting. The new build has not yet been compiled or executed on the M1 Pro or elsewhere. Keep original CSV, rerun with a distinct output path:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-coarse-lab-fast-20261227.csv
```
Inspect verbose build for exact flags if needed. No new benchmark claims until measured. Preserve the FP64 controls, select finalists by speed and consistency for full development-oracle validation, and hold storage/block experiments separate.


#### Full fast-math result (2026-12-27)

Operator supplied the seven fast-policy rows from bench/hare-coarse-lab-fast-20261227.csv (same N100000/Q100/D1024/C200/k10/repeats3). This confirms execution of the expanded lab on the M1 Pro. The remaining 17 rows of that run were not supplied; comparisons below use the preceding 17-case run, not contemporaneous within-run controls.

| Kernel (fast policy) | Prep ms | Scan mean ms | Pooled p95 ms | Shortlist overlap | Refined overlap | MAE | RMSE | Max abs | Score checksum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LUT8-F64-U4 | .12056508 | 4.010563067 | 4.147542 | 1 | 1 | 0 | 0 | 0 | 4536837250515131757 |
| LUT8-F32-U4 | .11412175 | 3.1994532 | 3.333083 | 1 | 1 | 3.39659214e-8 | 6.366685414e-8 | 2.980232239e-7 | 327557122116340085 |
| LUT8-F32-U4-rank | .11412175 | 3.18806627 | 3.331583 | 1 | 1 | 4.418612123e-8 | 6.01909002e-8 | 2.980232239e-7 | 14887025618644997212 |
| LUT4-F64-single | .00171376 | 9.196010723 | 9.426834 | 1 | 1 | 0 | 0 | 0 | 4536837250515131757 |
| LUT4-F64-pair | .00171376 | 5.972171937 | 6.14225 | 1 | 1 | 0 | 0 | 0 | 4536837250515131757 |
| LUT4-F32-pair | .01112284 | 5.960897907 | 6.136041 | 1 | 1 | 4.117452502e-8 | 7.077653899e-8 | 3.576278687e-7 | 2083056219551932971 |
| LUT4-QU8-pair | .01215747 | 5.77189597 | 5.9365 | .99435 | 1 | .0005010303092 | .0006299510207 | .003602385521 | 2456972346148908963 |

All seven reported score checksums, errors and overlap metrics match their relaxed-policy counterparts from the preceding run. Matching checksums are evidence of consistent score output, not proof of bitwise identity across every score; 1.0 refined overlap is set agreement versus precise U4 reranking, not exact oracle recall or ordered rank identity. The paired/single FP64 LUT4 arithmetic gains were largely already obtained by reassociation. Relative to the earlier relaxed means the full-fast LUT8 and paired LUT4 cases differ by less than 1%, while single-accumulator LUT4 is 4.9% faster but remains far from competitive. No compelling new gain on the leading U4 kernels; no claim of statistical equivalence or definitive within-run comparison without the other rows. Raw CSV and actual compiler invocation not independently checked.

Decision: retain full fast-math as a research control, not a production requirement. Advance FP32 LUT8-U4 (precise and relaxed) as the current promising portable kernel family; retain FP64 U4 as reference. Normalized rank proxy remains an experimental variant (small and inconsistent timing advantage so far). Further compiler flag tuning is lower priority than specializing fixed dimension and unroll factors and reorganizing execution/data access. A possible next isolated experiment is compile-time byte count (D1024 -> 128 sign bytes), U2/U4/U8/U16, generic fallback, then a group-major multi-vector loop suited to compiler vectorization. No new kernel implementation or production changes in this documentation commit. Full development-oracle validation and new independent holdout are required before promotion. Scan-only ~3.2 ms plus ~.114 ms preparation is not comparable to the prior ~2.49 ms CPU FAISS end-to-end search; beating that result would require a materially faster scan and/or cheaper selection/refinement, not just another compiler flag.


#### Portable FP32 fixed-dimension and multi-vector laboratory, plus complete search timing (2026-12-27)

Commits 7a35421 and c297a82 implement the next experiment in the existing research-only hare_coarse_lab, not the production index or original rabitq_extended_probe. Existing default 24-case arithmetic run and its CSV format remain unchanged. Two opt-in modes use the same normalized R6 native-split encoder (Hadamard seed 20261223), exact same byte representation (144 B coarse + 776 B residual at D1024), same FP32 LUT8 tables, and unchanged residual reranker. No extra transposed codes, handwritten SIMD, assembly, production configuration or format changes.

- --specialize: 19 cases: checked and unchecked precise FP64 U4; runtime-dimension FP32 U4 precise/relaxed; precise FP32 rank proxy; fixed D1024 FP32 U2/U4/U8/U16 and vector-major B2/B4/B8 each precise/relaxed. U is independent accumulators per vector; B is adjacent vectors in the inner loop, reusing a LUT row. Static 128 sign bytes and stride 144 for D1024; one per-scan dimension dispatch, generic fallback for other supported dimensions. Incomplete final B block uses FP32 U4. No transposition; B experiments change execution order only. Same separate scan-only and table-prep measurements, FP64 tolerance, scalar reference samples, shortlist and reranked overlap; extra broad FP32 sanity tolerance of 1e-4*(1+abs(reference)) in specialization mode. Full fast-math remains in the original matrix but is not advanced to this one because prior results showed no compelling advantage.
- --e2e: same 19 cases, complete two-stage search on normalized FP32 query input, including actual query encoding, allocation/build of the chosen LUT, all N coarse scores, construction and partial sort of candidate entries, unchanged R6 residual refinement and top-k, destruction of query-local LUT storage. Reusable query/output/candidate scratch is preallocated outside timing. Stage means plus total wall-clock mean and pooled p95; total includes small bookkeeping/destruction costs not assigned to a stage. No arithmetic extrapolation or sum of independent old measurements. Does NOT include model inference, input normalization, corpus encoding, persistence/loading, FP32 oracle or post-timing verification. It is an independent lab pipeline, not the old probe's Entry-array path or a production API benchmark.
- E2E retains normalized FP32 base/query copies only for independent exact L2 oracle (double accumulation and deterministic score/ID tie order). One exact oracle per query outside timing; no exhaustive residual scan. Before timing each query, every case undergoes untimed preflight, including exact encoded-query byte equality to the initial query encoding and full finite score validation before candidate sorting. Warm preflight followed by repeated randomized case order (seed 20261227). Every timed result is verified afterward against preflight score checksum and ordered candidate/final IDs. Report oracle_ceiling and oracle_recall_at_k as exact numerical top-k set coverage and final recall, plus coarse and refined set overlap versus checked precise FP64 U4. The corpus reference FP32 payload (~391 MiB at 100k x 1024) and all scratch are diagnostic memory, not sidecar payload. Timing is warm development search; no independence or significance claim and no direct comparison to differently timed FAISS runs.
- Self-test expanded to exercise the old matrix, specialization and E2E modes on D8, D32, D1024, N35 (non-divisible block tails). The new exact kernel implementation block (3511 bytes, FNV-1a32 6474076f, matches c297a82) was separately compiled and tested on x86-64 Linux, GCC 14.2.0 and Clang 17.0.0, four original arithmetic policies, 7 kernels, D8/16/32/64/1024/32768 and N0/1/3/7/8/35. Each compiler passed 9072 independent scalar sign-estimator score comparisons, max observed absolute error 2.183e-7; output guard slots untouched. The harness initially had a test-only name conflict with C math fma, corrected without modifying repository kernel code. Full repository clone unavailable in this environment (DNS failure), so these are isolated kernel tests, not an integrated CMake build or M1 measurements. Full lab and oracle integration need the operator's smoke test.
- Research protocol: first run the specialization scan laboratory on 100 development queries, then the E2E matrix on the identical prefix, using fresh CSV paths. Validate the winning candidate on the full development partition and fresh independent holdout before promoting. The historical HARE acceptance partition has already been observed and is no longer untouched for new choices.

From the existing build directory:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab --specialize 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-specialized-20261227.csv
caffeinate -i ./hare_coarse_lab --e2e 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-e2e-20261227.csv
(head -n 1 bench/hare-e2e-20261227.csv; tail -n +2 bench/hare-e2e-20261227.csv | sort -t, -k14,14n)
```
Column 14 is total_ms_mean; column 15 pooled p95; columns 16/17 oracle ceiling and oracle recall. This is the first actual complete-search timing opportunity for the new fully FP32 variants. The earlier approximately 3.806 ms estimate mixed measured components from different paths and is not an end-to-end result. No new latency or recall claims until measured.


#### Sub-four millisecond measured complete search (2026-12-27)

Operator supplied all 19 sorted rows of bench/hare-e2e-20261227.csv on the M1 Pro, N100000/Q100/D1024/k10/C200/repeats3. This establishes that the integrated E2E executable completed successfully. These are warm development-prefix search measurements under the E2E protocol above, including query encoding and table preparation, not model inference or corpus encoding. Raw CSV and compiler invocations were not independently inspected. The separate specialization scan-only CSV and smoke test output were not supplied.

| Kernel | Policy | Encode ms | Prep ms | Scan ms | Select ms | Rerank ms | Total mean ms | Pooled p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LUT8-F32-D1024-U4 | precise | .002478336667 | .1108197233 | 3.044362923 | .14916567 | .2435940533 | 3.550575717 | 3.682541 |
| LUT8-F32-D1024-U4 | relaxed | .002632236667 | .1107570867 | 3.04792652 | .1480468333 | .2426900867 | 3.552201127 | 3.637917 |
| LUT8-F32-D1024-U8 | relaxed | .002490313333 | .1110508233 | 3.07295224 | .1483808167 | .2429347267 | 3.57796547 | 3.688958 |
| LUT8-F32-D1024-U2 | relaxed | .00247665 | .1114311367 | 3.074065127 | .1495164833 | .24271851 | 3.580361963 | 3.743917 |
| LUT8-F32-D1024-U16 | relaxed | .00263165 | .1117213633 | 3.08212781 | .1486613833 | .24175112 | 3.587048313 | 3.692667 |
| LUT8-F32-D1024-U8 | precise | .00248365 | .11076873 | 3.081901513 | .1497149767 | .24359183 | 3.58861196 | 3.669333 |
| LUT8-F32-D1024-B2 | relaxed | .002473326667 | .1117288967 | 3.113565133 | .1483799767 | .2422511033 | 3.618520787 | 3.707291 |
| LUT8-F32-D1024-B4 | relaxed | .002477176667 | .1117059933 | 3.130868077 | .1483097233 | .2424527867 | 3.635970013 | 3.709542 |
| LUT8-F32-D1024-B4 | precise | .002584426667 | .1116787433 | 3.137240153 | .1491779167 | .24328457 | 3.64412639 | 3.741458 |
| LUT8-F32-D1024-B8 | precise | .002478856667 | .11077809 | 3.15513275 | .1487273767 | .2427349767 | 3.660007787 | 3.72725 |
| LUT8-F32-D1024-B8 | relaxed | .002568896667 | .1118809967 | 3.153771097 | .1497794233 | .2442830733 | 3.662441547 | 3.7425 |
| LUT8-F32-U4-rank | precise | .00266337 | .1117958033 | 3.159014047 | .14845471 | .2429219367 | 3.66500013 | 3.7495 |
| LUT8-F32-U4 | precise | .002714183333 | .11138263 | 3.185525833 | .1484008367 | .2426962867 | 3.690870857 | 3.799 |
| LUT8-F32-U4 | relaxed | .00257261 | .11039527 | 3.196472503 | .1491230967 | .2426927633 | 3.701409283 | 4.109125 |
| LUT8-F32-D1024-U16 | precise | .00247469 | .11042862 | 3.21097483 | .14897834 | .24322099 | 3.71623068 | 3.81875 |
| LUT8-F64-U4 | precise | .002487073333 | .11192026 | 3.96565045 | .1478456867 | .2420495733 | 4.470179583 | 4.594416 |
| LUT8-F32-D1024-U2 | precise | .002518046667 | .1108915133 | 4.053539853 | .1492454433 | .24261265 | 4.558964427 | 4.666833 |
| LUT8-F64-U4-checked | precise | .002480543333 | .1113752667 | 4.092649293 | .1488171033 | .24335945 | 4.598896103 | 4.701167 |
| LUT8-F32-D1024-B2 | precise | .00259059 | .1113538767 | 4.195461657 | .1494490133 | .2436760167 | 4.7026993 | 4.812125 |

All 19 variants report oracle_ceiling .998, oracle_recall_at_k .986, shortlist_overlap 1, refined_overlap 1. Thus on 100 development queries, all reference candidate sets and refined top-10 sets agree, 998/1000 exact top-10 positions are captured and 986/1000 ultimately returned. Two exact neighbors absent from C200 and 12 further missed after refinement/ranking; repeated timing runs do not triple the number of independent queries. No ordered-rank equality across variants, fresh holdout or relevance claim. The .986 result belongs to this 100-query prefix; do not compare it as a precision-induced loss against historical 1000-query acceptance .98940. The independent E2E driver does not run exhaustive residual retrieval, so the 12 additional misses cannot all be attributed uniquely to residual quantization.

15/19 mean below 4 ms and 14/19 pooled p95 below 4 ms. Best mean D1024 FP32 U4 precise 3.550575717 ms, p95 3.682541; relaxed nearly identical mean 3.552201127 and best observed p95 3.637917. Relative to contemporaneous checked FP64 control 4.598896103 ms, precise fixed FP32 U4 reduces mean by 22.79%; relative to unchecked FP64 4.470179583 by 20.57%, and runtime FP32 precise 3.690870857 by 3.80%. Multiple changes in the fixed-size implementation preclude attribution purely to dimension specialization. Precise U2/B2 slow, relaxed versions much faster, illustrating dependency scheduling effects. U8/U16 and vector-major B2/B4/B8 do not beat fixed U4 mean. No statistical claim from small precise/relaxed differences.

Winning scan 3.044362923 ms is about 85.74% of total. Other stages plus timing overhead sum to .506212794 ms. To approach the historical CPU-only FAISS fs6 acceptance mean 2.48799 ms, assuming unchanged other costs, scan budget would be about 1.982 ms (34.9% reduction from current scan). This is only a target budget; prior FAISS measurement and current 100-query E2E measurement are not matched protocols/partitions, not a head-to-head speed claim. Candidate: precise fixed D1024 U4 FP32 as development control, retain relaxed variant and FP64 reference. Keep original codec, payload and frozen studies. Next possible arithmetic-independent research: reduce LUT footprint through sign-complement symmetry or narrower table representations, or reorganize blocks for packed/register lookup, with portable C++ first. No additional code changes in this result-recording commit. Full development and fresh independent validation still needed before promoting a new operating point.


#### Compact LUT8: sign-complement symmetry and signed integer query tables (2026-12-27)

Commits 159242b, cca94a4 and 8e3c15f add tests/hare_lut8_compact.h and two opt-in modes in hare_coarse_lab, --compact (scan lab) and --compact-e2e (complete search with exact FP32 oracle). Existing default arithmetic and specialization matrices, CSV layouts, codec, R6 native vector-major split, Hadamard seed, residual reranker, production code and persisted format are unchanged. Retain the measured 3.550575717 ms precise fixed D1024 FP32 U4 as the leading development control (compare against the contemporaneous control in the new run). No new latency claims.

At D1024, full FP32 LUT8 is 128 KiB. L(b)=-L(b xor 255) permits storing only patterns 0..127 (64 KiB), reconstructing complemented patterns using branchless index folding and either conditional negation or binary32 sign-bit XOR. Same mathematical coarse dot product; ordinary FP32 table rounding and accumulation errors remain. Portable C++20 std::bit_cast, no handwritten SIMD. Two U4 half-table kernels test the lookup overhead against the smaller working set. Signed integer tables instead retain all 256 entries per group: S16 64 KiB, S8 32 KiB. One common query-wide symmetric scale is max over groups of sum(abs(q_j)) divided by 32767 or 127; independently round each exact FP64 half-row contribution, fill the other half with its integer negative, use independent int32 accumulators (4096*32767 fits int32 at maximum supported D32768), reconstruct the floating coarse distance after summing. No change to stored vector bytes. Unlike LUT4-QU8, all variants perform 128 indexed lookups per vector at D1024. The integer variants introduce additional query-table quantization error: sum per-group worst reconstruction errors, multiply by 2*abs(alpha) to bound deviation from the scalar sign-only L2 estimator, plus the existing FP64 rounding allowance. No guarantee of exact FP32 vector ranking or recall. All table builders and finite validation are confined to the precise driver; the scanner is separately instantiated in the arithmetic-policy objects, fixed 128-byte sign count and generic fallback, no LTO changes.

The new 15-case matrix includes checked precise FP64 U4, fixed D1024 FP32 U4 precise/relaxed controls, folded FP32 conditional-sign and XOR U4, signed S16 U4/U8 and S8 U4/U8, each precise/relaxed. Full fast-math is not advanced beyond the previous control matrix. --compact uses the scan lab's same outputs and checks, adding error allowance checks for every scored integer-table record; FP32 uses the previously established broad sanity tolerance 1e-4*(1+abs(reference)). Table preparation includes allocations and bound construction. --compact-e2e uses the established full-search timing and oracle protocol, including query encoding, table construction and destruction, coarse scan, selection and unchanged R6 reranking. All new cases undergo the same finite-score and repeat determinism checks; exact oracle recall and overlap remain separate. Expanded smoke test exercises both modes on D8/32/1024, N35. At larger dimensions the smaller query table may still not fit cache; do not assume speedup from footprint alone.

Standalone validation: exact committed header at 8e3c15f (6476 bytes, FNV-1a32 ca1012e8) copied into an independent C++20 harness, precise table builders and separately compiled scanner objects, GCC 14.2 and Clang 17 x86-64 Linux. Each compiler passed 152544 score comparisons across all four arithmetic policies, six kernels, D8/16/24/32/64/1024/32768, zero/random/skew/all-positive normalized-coordinate profiles, including all 256 row patterns, complementary integer codes, extreme sign patterns, generic tails and output guards. Observed maximum absolute score errors across these synthetic cases: folded FP32 2.58e-5, S16 3.05176e-5, S8 0.00787401. Initial standalone FP32 absolute threshold 1e-5 was too strict for an extreme D32768 accumulation; changed the harness to the preexisting laboratory scaled FP32 sanity tolerance, not the repository kernel or existing tolerance. All signed-table scores passed the separate quantization allowance. Standalone tests do not establish end-to-end M1 performance or application recall. Full integrated executable not compiled here. No new measured speed claims.

From existing build directory:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab --compact 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-compact-20261227.csv
caffeinate -i ./hare_coarse_lab --compact-e2e 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-compact-e2e-20261227.csv
(head -n 1 bench/hare-compact-e2e-20261227.csv; tail -n +2 bench/hare-compact-e2e-20261227.csv | sort -t, -k14,14n)
```

All timings and accuracy are development results only. Compare signed-table accuracy against checked precise FP64 and the new contemporaneous FP32 U4 control. The prior 100-query prefix is not a new independent holdout. Promote only after full development and fresh independent quality validation.


#### Compact LUT8 measured results: signed byte tables lead; symmetry folding loses (2026-12-27)

Operator supplied all 15 sorted rows of bench/hare-compact-e2e-20261227.csv on M1 Pro, N100000/Q100/D1024/k10/C200/repeats3. Integrated compact E2E run completed. The separate scan-lab CSV and smoke-test output were not supplied; raw CSV and actual compiler invocations not independently inspected. These are warm complete-search timings on the already observed development prefix, not independent validation.

| Kernel | Policy | Encode ms | Prep ms | Scan ms | Select ms | Rerank ms | Total mean ms | Pooled p95 ms | Shortlist overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LUT8-S8-U8 | relaxed | .002603883333 | .07311403333 | 2.847164853 | .15639402 | .2421501233 | 3.32146445 | 3.387417 | .9943 |
| LUT8-S8-U4 | relaxed | .002665313333 | .07338304 | 2.846453583 | .1554829267 | .2435738767 | 3.321595707 | 3.406416 | .9943 |
| LUT8-S16-U4 | relaxed | .002620006667 | .07435153 | 2.913224563 | .1527048533 | .2418016933 | 3.384895967 | 3.48775 | .9999 |
| LUT8-S8-U8 | precise | .002574026667 | .07333318667 | 2.967847087 | .1557584733 | .2432012533 | 3.44275126 | 3.540334 | .9943 |
| LUT8-S8-U4 | precise | .002656096667 | .07357500333 | 3.018903657 | .15629427 | .2436490233 | 3.495115437 | 3.716542 | .9943 |
| LUT8-F32-D1024-U4 | relaxed | .00257986 | .1112958367 | 3.048158893 | .1496044367 | .2432141567 | 3.555087073 | 3.641625 | 1 |
| LUT8-S16-U4 | precise | .00255623 | .07358321333 | 3.08363761 | .1519469433 | .2437798967 | 3.55570292 | 3.665375 | .9999 |
| LUT8-F32-D1024-U4 | precise | .002686356667 | .1116097567 | 3.06397998 | .1504833333 | .2435704433 | 3.572569007 | 3.712459 | 1 |
| LUT8-S16-U8 | relaxed | .002652766667 | .07387599 | 3.43544556 | .1519695567 | .2423931933 | 3.906526093 | 4.0265 | .9999 |
| LUT8-S16-U8 | precise | .002598743333 | .07387680667 | 3.577247093 | .1515527733 | .2426051733 | 4.048067207 | 4.135375 | .9999 |
| LUT8-F64-U4-checked | precise | .002562626667 | .1124794367 | 4.10165294 | .14939985 | .2426620767 | 4.608995127 | 4.710417 | 1 |
| LUT8-F32-HALF-select-U4 | precise | .00256597 | .05130529333 | 6.3986772 | .1494873467 | .24251306 | 6.844741537 | 7.1295 | 1 |
| LUT8-F32-HALF-select-U4 | relaxed | .00266362 | .05132223333 | 6.434412623 | .1493591767 | .2428619567 | 6.88080098 | 7.201625 | 1 |
| LUT8-F32-HALF-xor-U4 | relaxed | .00257984 | .05135001333 | 6.43905416 | .1517390633 | .2425631733 | 6.887479593 | 7.261833 | 1 |
| LUT8-F32-HALF-xor-U4 | precise | .00264932 | .05150197333 | 6.533968733 | .1512296933 | .2428841767 | 6.982424873 | 7.361208 | 1 |

All 15 rows: oracle_ceiling .998, oracle_recall_at_k .986, refined_overlap 1.0. On 20000 C200 positions, S8 differs from the reference set at 114 positions (99.43% overlap), S16 at two positions (99.99% overlap); no change in observed final top-10 sets or oracle recall on these 100 queries. These are not independent acceptance results or ordered-rank equivalence. Prior 100-query E2E FP32 recall .986 unchanged; no new precision-induced recall loss observed. The compact scan-lab error/bound metrics are not reported by E2E; do not infer them from overlap.

S8-U8 relaxed best observed mean 3.32146445 ms, p95 3.387417; S8-U4 relaxed mean differs by only .000131257 ms and scan mean is marginally lower. Do not rank statistically on this tiny difference. Compared with contemporaneous precise FP32 fixed U4 (3.572569007 ms), S8-U8 relaxed reduces total mean 7.03%, scan mean 7.08%, and table prep mean 34.49%. Compared with contemporaneous relaxed FP32 U4, total reduction 6.57%. Compared with earlier 3.550575717 ms run, reduction 6.45%, cross-run. Compared with checked FP64 in same experiment, total reduction 27.93%. S16-U4 relaxed is only .063431517 ms slower than S8-U8 relaxed with substantially higher shortlist overlap, so retain as a quality hedge. Both S16 U8 variants slower than S16 U4. Half-table FP32 conditional and XOR paths roughly double scan time relative to direct FP32; reject this execution method on observed M1 workload. Extra per-lookup index/sign manipulation dominates the reduced footprint, consistent with results but not isolated by hardware counters. The symmetry identity remains useful in query-table construction. Signed tables preserve direct indexing and 128 lookups/vector; success is not attributable exclusively to cache size.

Development leader S8 LUT8 relaxed U4/U8; S16-U4 relaxed quality alternative; precise FP32 D1024 U4 and checked FP64 controls retained. Table-only quantization, no encoded payload change (R6 920 B/vector). Remaining measured non-scan costs for S8-U8 relaxed .474299597 ms, scan 2.847164853 ms (85.72% of total). To reach 3 ms with unchanged other costs requires scan <=2.5257 ms, about 11.3% lower; to approach prior CPU-only FAISS fs6 acceptance mean 2.48799 ms requires scan ~2.0137 ms, about 29.3% lower. Planning budgets only, not matched FAISS comparisons. Next research should target execution/layout rather than more expensive table folding: evaluate signed-table multi-vector blocks, contiguous sign-byte layouts and portable compiler vectorization; separate code/data layout changes from arithmetic controls. Also consider faster signed-table construction (bound/validation diagnostics outside timed search where appropriate) and selection optimization, but scan dominates. Do not promote until longer development study and new independent holdout. This commit documents results only.


#### Signed LUT8 multi-vector and packed-view laboratory (2026-12-27)

Commits 3d45f9b and 3817b51 add tests/hare_lut8_blocks.h and opt-in --blocks / --blocks-e2e modes. Continue the portable CPU investigation before a future cross-hardware AGX Orin comparison. Keep the 3.32146445 ms S8-U8 relaxed (and essentially tied S8-U4 relaxed) development result as the speed reference, S16-U4 relaxed as quality alternative, fixed precise FP32 and checked FP64 as controls. Compare within the new randomized run, not across runs alone. No new latency measurements yet.

- B4/B8/B16: reuse a signed-byte LUT8 row across 4/8/16 original vector-major records, independent int32 sums, no repacking. T4/T8/T16/T32: same lookup and sums but contiguous sign bytes across vectors within each full group-major block, and separate contiguous norm and alpha float arrays in original ID order. T8-I16/T16-I16/T32-I16: same transposed layouts with int16 accumulators when sign-byte count <=256 (at D1024, 128*127=16256; at D2048, 256*127=32512), int32 for larger D. No new quantization, saturation or overflow; exact integer sums, same double distance reconstruction as existing signed table kernels. Also S16-B8/T8 with int32 sums. No handwritten SIMD, ISA-specific assumptions or alignment assumptions; fixed 128-byte specialization and generic fallback. Last partial block is unpadded vector-major in the packed view and uses scalar int32 tail; original-record B tails use existing U4. No ID permutation. Signed LUT8 query-table builders, bounds and R6 residual estimator unchanged.
- 29 cases: five controls (checked precise FP64, precise D1024 FP32 U4, relaxed S8 U4/U8, relaxed S16 U4), plus 12 new layout/accumulator combinations under precise and relaxed policies. The scan lab validates every first-repeat signed score against both the existing coarse FP64 reference with the signed-table bound and the matching precise signed U4 reference with scaled FP64 rounding allowance. Same scalar codec samples, deterministic repeat checksums and shortlist/refined overlap. E2E uses the same normalized FP32 exact oracle, query-local table build/destruction, coarse scan, selection and unchanged residual rerank, finite preflight and repeated score/result validation. CSV column layouts and previous experiment modes unchanged.
- Four temporary packed views are constructed once, outside query timing. Per view at D1024: 128 sign bytes + 8 factor bytes =136 B/vector; the validated view omits the original 8-byte record marker. N100k: 13.6 MB per view, 54.4 MB diagnostic additional payload across four views, original coarse and residual arrays retained. Packing time and view sizes printed separately. These are transient lab views, NOT a new persisted format or an assertion of lower production memory use. Packed scanner does not need the original coarse array even for its tail; driver retains original records for reference scoring and unchanged reranking. Do not mix the view payload with RSS or current 920 B/vector R6 codec payload. Packing and oracle reference vectors excluded from warm search latency.
- Standalone validation on Linux x86-64: exact committed new header 5584 bytes, FNV-1a32 52a3c5f6 (verified after fetch), using prior compact header. GCC 14.2 and Clang 17, separate precise, FMA, relaxed and full-fast-math scoring objects, precise harness. Per compiler: 343728 score comparisons with independent scalar int64 accumulation and double reconstruction, max observed absolute error zero; 38016 output guard checks and 13376748 packed sign-byte checks; also validated factor values and payload sizes. All 12 new combinations, byte counts 1/2/3/4/8/127/128/255/256/257/4096, N0/1/3/4/7/8/15/16/31/32/33/67, randomized signed tables and all-positive/all-negative extreme integer entries. Packed scans given null original-record pointer for nonempty packed cases. Includes narrow accumulator boundary and large-D fallback, multiple full blocks and incomplete tails. This tests the exact new header, not the integrated repository executable or Apple code generation. Integrated self-test expanded with both new modes on real codec D8/32/1024, N35. Full Mac build and workload performance remain operator tasks.
- Research only. No changes to HNSW, persisted codec, existing frozen study, or production configuration. The 100-query prefix is development; further full development and new independent holdout needed before promotion.

From existing build directory:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab --blocks 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-blocks-20261227.csv
caffeinate -i ./hare_coarse_lab --blocks-e2e 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-blocks-e2e-20261227.csv
(head -n 1 bench/hare-blocks-e2e-20261227.csv; tail -n +2 bench/hare-blocks-e2e-20261227.csv | sort -t, -k14,14n)
```

Compare B versus T at the same width and signed LUT precision; T versus T-I16 at the same width and policy; and all against the current row-major U4/U8 controls. A smaller layout or narrower accumulator does not guarantee speedup; compiler-generated gather and register pressure may still dominate. Target sub-3 ms complete retrieval, not a claim.


#### Multi-vector block results: incumbent S8-U8 remains fastest (2026-12-27)

Operator supplied all 29 sorted rows of bench/hare-blocks-e2e-20261227.csv on M1 Pro, N100000/Q100/D1024/k10/C200/repeats3. Integrated E2E run completed. Separate scan-lab CSV, smoke-test output, packing time and raw files/compiler invocations not independently inspected. Warm development-prefix measurements, not independent validation.

| Kernel | Policy | Encode ms | Prep ms | Scan ms | Select ms | Rerank ms | Total mean ms | Pooled p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LUT8-S8-U8 | relaxed | .00252222 | .07341291333 | 2.850147463 | .1521026667 | .2426395667 | 3.320864833 | 3.392125 |
| LUT8-S8-U4 | relaxed | .002597633333 | .07328986667 | 2.87110417 | .1517574533 | .2422786267 | 3.341063467 | 3.57325 |
| LUT8-S8-T16 | relaxed | .00251819 | .07404194 | 2.8850543 | .1527686433 | .2437209433 | 3.358140543 | 3.427042 |
| LUT8-S8-T8 | relaxed | .00265558 | .07344444667 | 2.886980533 | .15133656 | .2438318033 | 3.358284437 | 3.423167 |
| LUT8-S8-T16-I16 | relaxed | .002589986667 | .07400102667 | 2.88519443 | .1520995667 | .2445898833 | 3.358510023 | 3.467417 |
| LUT8-S8-T8-I16 | relaxed | .002686536667 | .07392481 | 2.888658907 | .1516172467 | .2450305233 | 3.361955103 | 3.452375 |
| LUT8-S8-T16 | precise | .002518356667 | .07373847667 | 2.89415434 | .1520102367 | .2436244667 | 3.366083213 | 3.452417 |
| LUT8-S8-T16-I16 | precise | .002511393333 | .0735793 | 2.89922846 | .1515054067 | .2436925367 | 3.37055404 | 3.461041 |
| LUT8-S8-T8 | precise | .002512236667 | .07336637 | 2.89988792 | .15171376 | .2436772233 | 3.37119682 | 3.434291 |
| LUT8-S8-T4 | precise | .002518876667 | .07354016333 | 2.90216081 | .1515377867 | .2431195933 | 3.372910697 | 3.440584 |
| LUT8-S8-T8-I16 | precise | .002714436667 | .07415891333 | 2.902741257 | .1522482833 | .2435224167 | 3.375423747 | 3.475167 |
| LUT8-S8-T4 | relaxed | .00256697 | .07368446333 | 2.903641213 | .15307114 | .2446277633 | 3.377627507 | 3.481167 |
| LUT8-S8-B16 | relaxed | .00251249 | .07407235333 | 2.912979007 | .15125573 | .2420021933 | 3.382858747 | 3.469958 |
| LUT8-S16-U4 | relaxed | .002620726667 | .07395592333 | 2.91851627 | .1621141567 | .2422576733 | 3.399676403 | 3.500959 |
| LUT8-S8-B16 | precise | .00261945 | .0737254 | 2.933298063 | .15249306 | .2427764 | 3.404948353 | 3.505166 |
| LUT8-S8-B8 | relaxed | .00259208 | .07334638333 | 2.942540423 | .1520297267 | .24259777 | 3.413142787 | 3.480042 |
| LUT8-S8-B8 | precise | .002514003333 | .07383514333 | 2.954066657 | .15206279 | .2420827867 | 3.424596937 | 3.509584 |
| LUT8-S8-B4 | relaxed | .002513193333 | .07404637667 | 2.967296103 | .15174154 | .24277503 | 3.438410237 | 3.508708 |
| LUT8-S8-B4 | precise | .002621933333 | .07379333333 | 2.97334556 | .1510987567 | .2425923433 | 3.443488073 | 3.52525 |
| LUT8-S16-T8 | relaxed | .002605413333 | .0746343 | 2.99193669 | .1628469433 | .24418873 | 3.476477067 | 3.546334 |
| LUT8-S16-B8 | relaxed | .00252126 | .07394263333 | 3.00188878 | .1616391533 | .2429803933 | 3.483202507 | 3.548042 |
| LUT8-S16-T8 | precise | .002609563333 | .07494887333 | 3.00128238 | .16222334 | .2438779033 | 3.485203447 | 3.551458 |
| LUT8-S16-B8 | precise | .00252038 | .07401392 | 3.020305407 | .1627455467 | .24335196 | 3.50316289 | 3.601416 |
| LUT8-F32-D1024-U4 | precise | .002690563333 | .1122529267 | 3.059419123 | .16316655 | .24266082 | 3.58042464 | 3.704167 |
| LUT8-S8-T32 | relaxed | .0027269 | .07390697333 | 3.469840273 | .1527852933 | .2445769367 | 3.943875107 | 4.04625 |
| LUT8-S8-T32 | precise | .00261792 | .07373694 | 3.480202653 | .15137988 | .24480872 | 3.952780433 | 4.017959 |
| LUT8-S8-T32-I16 | relaxed | .002696693333 | .07357511667 | 3.584094307 | .15284529 | .2434801233 | 4.056726523 | 4.170208 |
| LUT8-S8-T32-I16 | precise | .00251041 | .07445696 | 3.592403653 | .1523423167 | .2442851433 | 4.06603696 | 4.188917 |
| LUT8-F64-U4-checked | precise | .002526363333 | .11354084 | 4.126946403 | .16329208 | .2427897067 | 4.64936247 | 4.800209 |

All 29 rows have oracle_ceiling .998, oracle_recall_at_k .986 and refined_overlap 1.0. All S8 rows have shortlist_overlap .9943, S16 rows .9999, FP32 and FP64 controls 1.0. These aggregates match prior experiment; equal set overlap against the same reference does not by itself prove equal signed shortlists or score arrays between variants. Separate scan-lab checks and checksums needed to confirm corpus-wide score equivalence; the prior standalone kernel tests verified exact synthetic agreement. No independent quality validation.

The incumbent S8-U8 relaxed repeats at 3.320864833 ms (previous 3.32146445), scan 2.850147463 ms (previous 2.847164853). Encouraging agreement of two warm experiments, not statistical proof of general reproducibility. Best transposed T16 relaxed is 1.12% slower end-to-end than incumbent; T8 almost identical; narrow I16 does not improve either. T16 vs B16 relaxed improves total ~0.73%, T8 vs B8 ~1.61%. T32 relaxed is ~18.76% slower than incumbent and T32-I16 relaxed ~22.16% slower. Larger live accumulator sets/register pressure are a hypothesis, not verified by assembly or profiling. On this measured workload reject the new block layouts as speed improvements, retain experiments for cross-platform comparison. No reason to mandate repacking or reduce accumulator width. Keep S8-U8 relaxed speed leader, S16-U4 relaxed quality alternative, FP32 precise and FP64 reference.

The leading scan makes 100000*128=12.8M indexed table accesses/query, about 4.49 billion lookups/s, with 14.4 MB original coarse payload, ~5.05 GB/s nominal coarse-record bytes/scan second (not measured DRAM bandwidth; excludes table loads and other traffic). The remaining ~.47072 ms per query means the sub-3 ms target requires scan <=2.52928 ms, ~11.26% faster. Similar packed results and nominal throughput motivate inspecting emitted Apple arm64 code (dependent sign-byte/table loads, spills, register SIMD, loop scheduling) before more source-level unrolling. An ISA-supported register lookup for a 16-entry nibble table, with a matching scalar portable fallback and accuracy validation, is a different computational strategy from the prior scalar LUT4-QU8 experiment. Consider only after inspecting compiler output; measure rather than assume speedup. No explicit ISA path or production changes in this result-recording commit. Full development and fresh independent quality validation remain pending.


#### Apple ARM64 disassembly: scalar lookup bottleneck and register pressure (2026-12-27)

Operator supplied bench/hare-relaxed-arm64.txt (Mach-O arm64 disassembly of CMakeFiles/hare_coarse_relaxed.dir/tests/hare_coarse_lab.cpp.o, 637869 bytes, SHA256 c0eb7d3f6a88b4ed51dbe9c36fc829400e90f88a4500b26f5b60038af3fcc94a). Parsed the complete file: 13880 instruction addresses, zero TBL/TBX mnemonics. The large inlined dispatch is labeled ltmp0, so identify fixed-D1024 loop bodies by the signed-byte table pointer, 0x80 byte dimension guard, stride/factor addressing, accumulator count, block stride, and following reconstruction rather than relying on missing individual function symbols. Source TableView and dispatch confirmed against tests/hare_coarse_lab.cpp blob 51a133166c51540ec220e87ea1c98e4541738800.

| Fixed-D1024 loop | Address range inclusive | Instructions/loop | Sign loads | Signed LUT loads | Stack memory instructions/loop | Derived inner-loop instructions/vector |
|---|---|---:|---:|---:|---:|---:|
| S8 U8 | 1e44-1ed0 | 36 | 8 | 8 | 0 | 576 |
| S8 T8 | 11c8-1254 | 36 | 8 | 8 | 0 | 576 |
| S8 T8 I16 | 3a44-3ad0 | 36 | 8 | 8 | 0 | 576 |
| S8 T16 | 4260-436c | 68 | 16 | 16 | 0 | 544 |
| S8 T16 I16 | 3d00-3e0c | 68 | 16 | 16 | 0 | 544 |
| S8 T32 | 0600-090c | 196 | 32 | 32 | 18 | 784 |
| S8 T32 I16 | 2b88-2e98 | 197 | 32 | 32 | 20 | 788 |

U8 uses scalar LD(R)B sign loads, address ADD, LDRSB signed table entry loads and integer ADD into eight independent W registers. Its 36 instructions contain 8 sign loads, 8 signed table loads, 9 address arithmetic instructions, 8 accumulation instructions and 3 loop-control instructions (one pointer increment, CMP, conditional branch; post-index sign pointer advancement included in load). 16 iterations/vector at D1024, 57.6M dynamic inner-loop instructions implied by N100k, excluding outer loop, reconstruction, other stages. T8/T16 use analogous scalar loads with group-major sign strides. T32 bodies include 46/45 MOV register moves respectively and repeated stack loads/stores within the actual group loop; e.g. 0610 LDR W8,[SP,#0x78], 0618 STP W12,W8,[SP,#0x74], 0634/063c LDR/STR W8,[SP,#0x7c]. This is direct evidence of spill traffic/register pressure, not a measured attribution of every additional nanosecond. Narrow T8/T16 still accumulate using general-purpose W-register ADD; SXTH after the loop (3ae8, 3e24) before SCVTF. T32 I16 stores halfwords after the loop (2ea0 onward). Narrower C++ accumulator type did not induce packed 16-bit addition in the lookup loop. SIMD exists in parts of reconstruction (e.g. 2bc-30c LDR Q, FCVTL, FADD.2D, SSHLL, SCVTF.2D, FMLA.2D, FCVTN); not in the inner indexed lookup loops. No claim about hardware cycles, stalls, IPC, cache miss rates or true DRAM bandwidth; need counters for those. Static counts alone do not predict latency.

Negative symmetry-folded FP32 experiment also has an instruction-level explanation: 0xa3c-0xae0 folded XOR body has 42 instructions/4 sign groups (LSR, NEG, EOR, AND, indexed load, sign EOR, FMOV, FADD), compared with 18 instructions/4 groups for the direct FP32 U4 body 0x10e8-0x112c. This is consistent with the previously measured large slowdown; not a counter-based decomposition.

Next narrowly scoped experiment: explicit AArch64 Advanced SIMD register lookup, not handwritten assembly. Reuse the existing CoarseLut4U8 builder (shared query scale and offset, 16 entries per nibble, 32 per sign byte, existing quantization bound) and existing T16 packed sign/factor view. One 16-byte sign load feeds 16 candidate vectors, split low/high nibbles, load two 16-entry table rows, two vqtbl1q_u8 lookups, widen-add into two uint16x8 accumulators (exact through D1024: 256*255=65280<=65535; use periodic widening or uint32/scalar fallback above D1024), reconstruct original QU8 coarse scores, retain scalar tail, verify exact integer sums against portable scalar packed LUT4 and original row-major LUT4 reference and error bound vs FP64. Compare identical QU8 representation across scalar and NEON implementations, with current S8 U8 relaxed, S16 U4 relaxed and precise FP32/checked FP64 controls. At D1024 this reduces 256 indexed scalar lookup loads/vector to 256 register table lookup instructions per *16-vector* full block plus contiguous loads, masks/shifts, widening adds, control and reconstruction; not a claim of 16x speedup. QU8 LUT4 previously had different quantization from S8 LUT8, so check exact oracle recall and overlap separately. Compile-guard ISA path; portable fallback remains first-class. Validate emitted TBL instructions and measured complete search on M1 before considering adoption or portability to AGX Orin. No code change, no fresh performance or quality claim in this documentation commit.


#### OpenMP SIMD directive: matched explicit-loop experiment (2026-12-27)

Commits 300e2c8, 8d387d7, bddd861 and dc0fb0a add tests/hare_omp_simd.h, --omp / --omp-e2e and explicit CMake opt-in SCHMATE_HARE_OMP_SIMD=ON (default OFF, under existing SCHMATE_BUILD_ENERGY_TESTS). This isolates single-thread SIMD from OpenMP threading. Existing optional OpenMP::OpenMP_CXX linkage in Schmate is unchanged; the new isolated scoring object itself uses SIMD-only compiler flags, no parallel regions, omp runtime calls, additional runtime linkage or LTO. CMake compiles a directive with unknown/ignored pragma diagnostics, direct -fopenmp-simd first and Clang frontend -Xclang -fopenmp-simd fallback; explicit opt-in fails configuration if neither is supported. GCC uses -Werror=pragmas rather than Clang-specific -Werror=ignored-pragmas. Clang loop-vectorizer remarks enabled on the new object. All other arithmetic flags match relaxed. Existing modes, codec and residual reranking unchanged.

13 cases: checked FP64, precise D1024 FP32 U4, relaxed S8 U8, S16 U4, S8 T16, S8 T16 I16, original row-major LUT4-QU8 pair, and three matched explicit T16 loops (signed LUT8 int32, signed LUT8 int16, unsigned LUT4 uint16 at D1024), each relaxed and omp-simd. The paired source differs only by the conditional directive. Existing T16 view, exact integer accumulation, same query-table builders, scalar partial-block tail, int32 fallback for dimensions above narrow accumulation limits. QU8 preserves original common offset/step and bound, 128 nibble pairs*510<=65535 at D1024. The scan lab checks every signed and QU8 first-repeat score against the matched precise representation plus its bound against checked FP64. E2E now also builds the original QU8 table where required and includes its destruction in total timing. Same warm exact-oracle protocol, no changed CSV columns. Reuse four diagnostic packed views, built outside timing. No independent quality validation.

Standalone validation: exact new header 3062 bytes, FNV-1a32 75931a13, GCC14.2 and Clang17 Linux x86-64, plain/omp-simd objects separately compiled with relaxed arithmetic, linked without OpenMP runtime. Each compiler passed 35154 score comparisons vs independent scalar int64 accumulation and double reconstruction; zero maximum observed absolute error, output guards intact. Tested bytes1/4/127/128/129/255/256/257/4096, N0/1/7/15/16/17/31/32/33/65, random tables and signed/unsigned extrema. No undefined symbols from the SIMD wrapper object. Isolated CMake direct flag tests passed both compilers after fixing GCC's unsupported ignored-pragmas warning; upstream Clang frontend fallback compile also passed. Full integrated Mac build not verified.

Cross-compilation finding: upstream Clang17 -target arm64-apple-macos11 -mcpu=apple-m1, -O3, same relaxed flags, exact new header and small C-linkage wrapper selecting three loops. Used minimal freestanding standard type/conditional aliases because no macOS SDK in Linux container. Generated assembly has identical instructions/directives after stripping comments and normalizing wrapper symbol names (3484 nonempty normalized lines each); zero TBL/TBX in both, 154 LDRB, 88 LDURB, 74 LDRSB static mnemonic occurrences in each full wrapper. Loop vectorizer remarks show scalar group loops rejected by cost model and vectorization of some tail/reconstruction work. No claim that this is the actual Apple Clang build, or that identical cross-compiled instructions establish runtime performance. On M1 verify paired cases and actual disassembly. If no measurable gain, explicit NEON LUT4 register lookup remains justified.

From existing build directory:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake -S .. -B . -DSCHMATE_HARE_OMP_SIMD=ON
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab --omp 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-omp-20261227.csv
caffeinate -i ./hare_coarse_lab --omp-e2e 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-omp-e2e-20261227.csv
(head -n 1 bench/hare-omp-e2e-20261227.csv; tail -n +2 bench/hare-omp-e2e-20261227.csv | sort -t, -k14,14n)
obj=$(find CMakeFiles/hare_coarse_omp.dir -name 'hare_coarse_lab.cpp.o' -print | head -n 1)
xcrun llvm-objdump --disassemble --demangle "$obj" > bench/hare-omp-arm64.txt
```
No explicit NEON code, multithreading, or measured M1 latency improvement in this commit.


#### OpenMP SIMD measurements: no material benefit in matched loops (2026-12-27)

Operator supplied all 13 sorted rows of bench/hare-omp-e2e-20261227.csv on M1 Pro, N100000/Q100/D1024/k10/C200/repeats3. Integrated E2E run completed with omp-simd rows. Actual compile command, Apple Clang remarks, AST and SIMD-object disassembly not supplied; separate scan CSV and smoke-test output not inspected. A successful build with pragma-warning checks is evidence against an accidental unknown pragma, but timings alone cannot distinguish ignored directives from recognized directives with unchanged code generation.

| Kernel | Policy | Prep ms | Scan ms | Select ms | Rerank ms | Total mean ms | Pooled p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| LUT8-S8-U8 | relaxed | .07260154667 | 2.81632675 | .1490585033 | .2395203967 | 3.28006724 | 3.389583 |
| LUT8-S8-T16-loop | omp-simd | .07275846667 | 2.84192624 | .1486675 | .24040915 | 3.30627265 | 3.356875 |
| LUT8-S8-T16-I16 | relaxed | .07259598667 | 2.841965927 | .1491412867 | .24053764 | 3.306810713 | 3.390375 |
| LUT8-S8-T16 | relaxed | .07285194 | 2.844521397 | .1493213867 | .2409432 | 3.310206917 | 3.39925 |
| LUT8-S8-T16-I16-loop | relaxed | .07291707333 | 2.845693483 | .1491780467 | .24042042 | 3.310971273 | 3.41375 |
| LUT8-S8-T16-loop | relaxed | .07294305667 | 2.84609695 | .1492506933 | .2404602667 | 3.311279557 | 3.41075 |
| LUT8-S8-T16-I16-loop | omp-simd | .07275335333 | 2.847282353 | .1492656833 | .2404251667 | 3.312248027 | 3.387875 |
| LUT8-S16-U4 | relaxed | .07317064 | 2.870945563 | .1590344267 | .2393698733 | 3.345231797 | 3.487166 |
| LUT8-F32-D1024-U4 | precise | .1106143333 | 3.004503007 | .1574863067 | .2389510867 | 3.514292603 | 3.561667 |
| LUT8-F64-U4-checked | precise | .1105056633 | 4.06188893 | .1574121767 | .2393350333 | 4.57187142 | 4.696416 |
| LUT4-QU8-pair | relaxed | .01163474667 | 5.65814648 | .1562501867 | .23940486 | 6.068056397 | 6.227875 |
| LUT4-QU8-T16-loop | relaxed | .01167400667 | 5.77705058 | .1562294367 | .2414030633 | 6.189028013 | 6.353916 |
| LUT4-QU8-T16-loop | omp-simd | .01170321 | 5.78594306 | .1566043333 | .2412212067 | 6.198145133 | 6.32075 |

All rows: oracle_ceiling .998, oracle_recall_at_k .986, refined_overlap 1.0; S8 shortlist overlap .9943, S16 .9999, FP64/FP32 1.0, QU8 .99435. Equal final top-10 sets vs common FP64 control, not new independent acceptance or ordered-rank equivalence. Mean total latency changes from matched plain loops to omp-simd: S8 INT32 -0.1512%, S8 INT16 +0.0386%, QU8 +0.1473%. These differences do not establish material speed gain. S8-U8 relaxed incumbent remains fastest in this run at 3.28006724 ms (2.81632675 ms scan), compared with 3.320864833 ms in prior block matrix; cross-run change not attributable to OpenMP because the incumbent is the non-OMP object. S8-T16-loop omp-simd has slightly lower pooled p95 than incumbent, but 100 development queries and three repeats are insufficient for a tail-latency superiority claim.

Verify the actual Apple Clang compilation before concluding whether the pragma is recognized: inspect compile_commands.json entry containing HARE_LAB_SCAN=scan_omp_simd for HARE_LAB_OMP=1 and accepted SIMD-only flags; use that exact command with -c and -o output removed, -fsyntax-only -Xclang -ast-dump -Xclang -ast-dump-filter -Xclang hare_omp::scan_impl. OMPSimdDirective confirms frontend recognition, not successful vectorization. Inspect the emitted scoring object for TBL/TBX and vector widening/add instructions in the indexed lookup loops, and compare the matched plain loops. A recognized SIMD directive cannot manufacture a general memory-gather instruction; previous upstream cross-compiler experiment did not discover register lookup. No new code changes, no claim of verified Apple pragma recognition or assembly in this measurement update.


#### Apple OpenMP flags verified; explicit NEON LUT4 experiment (2026-12-27)

Operator supplied generated flags.make for hare_coarse_omp: /usr/bin/c++, -std=gnu++20 -arch arm64 -O3 -fno-lto, relaxed arithmetic flags, -DHARE_LAB_OMP=1 -DHARE_LAB_SCAN=scan_omp_simd, -fopenmp-simd, -Werror=unknown-pragmas -Werror=ignored-pragmas and loop-vectorization diagnostics. Operator disassembled that scoring object and grep -E '[[:space:]](tbl|tbx|uaddw|saddw)' returned no lines. Correct configured flags and successful build argue against silently omitted directive, but no AST dump was supplied and grep is not a full inventory of SIMD instructions. Together with the matched E2E timings (differences below 0.16%), this is adequate evidence to move on. No claim that every directive was vectorized or that all SIMD was absent. OpenMP threading remains a separate future experiment.

Commits 5ba36d0 and 218e63a implement tests/hare_neon_lut4.h and --neon / --neon-e2e. First explicit Advanced SIMD experiment, no handwritten assembly. Native path guarded by AArch64 and __ARM_NEON. No new build flag or library dependency; lab modes opt-in, old modes and production codec unchanged. Reuse existing CoarseLut4U8 builder (shared query scale and offset, 4096-byte LUT at D1024), same T16 transient group-major sign view and separate factors, same double distance reconstruction and unchanged R6 reranking. For each sign-byte group in a full T16 block: load 16 candidate codes, mask/shift low/high nibbles, load two 16-entry table rows, two vqtbl1q_u8, four widening additions into two uint16x8 accumulators. Each lane represents one vector; 128 groups * 2 * 255 = 65280, exact uint16 through D1024. No change in QU8 approximation. Incomplete block uses existing portable scalar tail; D>1024 and non-NEON use portable fallback with wider sums as appropriate. Benchmark CLI rejects non-NEON or D>1024 so it cannot mislabel the fallback as native performance. Fixed 128-byte and generic smaller-D paths.

Ten cases: checked FP64, precise D1024 FP32 U4, relaxed S8 U8 (incumbent), relaxed S16 U4, and precise/relaxed versions of QU8 row-major pair, QU8 T16 plain loop, QU8 T16 NEON. Compare at same policy and same table/layout to isolate register lookup. Scan mode validates every signed/QU8 score against matching precise representation and bound vs checked FP64; new E2E mode additionally validates all QU8 preflight scores vs the original precise row-major QU8 reference before the timed repeats. Same deterministic checks, independent FP32 oracle, warm randomized timings, no changes to CSV schemas. Self-test adds both modes on AArch64 for D8/32/1024, N35. Four existing diagnostic packed views are built outside timing; no production layout or payload changes. Independent acceptance remains pending.

Actual isolated verification: exact new header 2533 bytes, FNV-1a32 1e829098, verified after fetching committed file. Upstream Clang17 cross-compilation with -target arm64-apple-macos11 -mcpu=apple-m1 -O3 and relaxed arithmetic, freestanding minimal C++ type shims because no macOS SDK, emitted actual TBL and UADDW/UADDW2 instructions. Fixed-D1024 loop contains 14 instructions per group of 16 vectors: LDR Q signs, AND, LDP Q table pair, TBL, USHR, TBL, UADDW, UADDW2, UADDW, UADDW2, two pointer ADDs, CMP, conditional branch. No scalar indexed sign/LUT loads in this loop. This corresponds to 14*128/16=112 dynamic inner-loop instructions per vector, versus 576 for the prior M1 S8-U8 scalar loop; excludes setup, reconstruction, tail, selection, and other work, and compares different table quantization schemes. Not a 5x speedup claim; instruction throughput, memory traffic, latency and table reuse differ. Four static TBL and eight widening-add instructions across fixed and generic paths. Not actual Apple Clang code generation.

GCC14.2 and Clang17 on Linux x86-64 each passed 37920 standalone score comparisons, max observed absolute error zero, output guards intact. Each test included 8640 full-block scores from a scalar model of the exact NEON intrinsics (lane indexing, mask/shift, unsigned widening-add, store) and portable fallback/tail comparisons, against independent scalar int64 accumulation and double reconstruction. Tested byte counts 1/2/4/127/128/129/255/256/257/4096; N0/1/7/15/16/17/31/32/33/65/257; random tables, all 255, all zero and systematic code/table patterns including all 256 sign bytes. The scalar model is NOT execution of ARM instructions, and the portable fallback test is not a native NEON test. Native ARM execution and full integrated Mac build are not verified here. No new M1 latency or recall claims.

From existing build directory (OpenMP option can stay enabled; NEON mode does not require it):
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab --neon 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-neon-20261227.csv
caffeinate -i ./hare_coarse_lab --neon-e2e 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-neon-e2e-20261227.csv
(head -n 1 bench/hare-neon-e2e-20261227.csv; tail -n +2 bench/hare-neon-e2e-20261227.csv | sort -t, -k14,14n)
obj=$(find CMakeFiles/hare_coarse_relaxed.dir -name 'hare_coarse_lab.cpp.o' -print | head -n 1)
xcrun llvm-objdump --disassemble --demangle "$obj" > bench/hare-neon-arm64.txt
grep -E '[[:space:]](tbl|uaddw)' bench/hare-neon-arm64.txt | head -n 30
```

Check score error bounds and matching QU8 checksums from scan mode, oracle recall and final overlap in E2E. Keep all negative results; promote nothing until full development and new independent holdout. Target sub-3 ms complete retrieval, not a claim.


#### Native NEON LUT4: sub-millisecond scan, sub-1.4 ms complete retrieval (2026-12-27)

Operator supplied all ten sorted rows of bench/hare-neon-e2e-20261227.csv on M1 Pro, N100000/Q100/D1024/k10/C200/repeats3. Native integrated NEON E2E mode completed. Its guarded CLI excludes non-AArch64/Advanced SIMD and D>1024 fallback runs; at N100000 all T16 blocks are full. The supplied result is from the warm development-prefix experiment, not independent acceptance. Separate native scan CSV, self-test log, native disassembly and compiler invocation were not supplied in this turn; no independent inspection of raw CSV or new instruction-count measurement. The integrated E2E preflight in commit 218e63a checks each QU8 score against precise row-major QU8 before the timed repeats, and repeats check deterministic score hashes and ordered results.

| Kernel | Policy | Encode ms | Prep ms | Scan ms | Select ms | Rerank ms | Total mean ms | Pooled p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LUT4-QU8-T16-NEON | relaxed | .002569173333 | .01157039 | .9825579333 | .15240847 | .2406233233 | 1.389862793 | 1.430667 |
| LUT4-QU8-T16-NEON | precise | .002592083333 | .01159015333 | 1.068130413 | .1525062433 | .2405697267 | 1.47551306 | 1.520667 |
| LUT8-S8-U8 | relaxed | .002558783333 | .07310343333 | 2.82321862 | .1663568 | .2405391267 | 3.30581888 | 3.421166 |
| LUT8-S16-U4 | relaxed | .002543756667 | .07376721667 | 2.873235437 | .1616611233 | .2399469167 | 3.351388467 | 3.478958 |
| LUT8-F32-D1024-U4 | precise | .002575156667 | .1107148733 | 3.02264208 | .16126748 | .24009598 | 3.53752476 | 3.69075 |
| LUT8-F64-U4-checked | precise | .00259821 | .1144061 | 4.07442627 | .1610571933 | .2403462667 | 4.593067943 | 4.744709 |
| LUT4-QU8-pair | relaxed | .00255558 | .01160390333 | 5.667837037 | .1532242033 | .2406387467 | 6.07602931 | 6.243875 |
| LUT4-QU8-T16-loop | relaxed | .002614023333 | .01162527667 | 5.765880293 | .15295002 | .24083584 | 6.174064727 | 6.312916 |
| LUT4-QU8-T16-loop | precise | .00256443 | .01173082667 | 5.777527897 | .15298181 | .2411662933 | 6.18610345 | 6.348041 |
| LUT4-QU8-pair | precise | .002549833333 | .01157681 | 5.796203637 | .153039 | .24049182 | 6.204016227 | 6.356958 |

All ten rows: oracle_ceiling .998, oracle_recall_at_k .986, refined_overlap 1.0. All six QU8 rows: shortlist_overlap .99435 (113 missing common-reference positions out of 20000); S8 .9943, S16 .9999, FP32/FP64 1.0. Same refined top-10 sets vs common FP64 control on this query prefix; aggregate equality does not by itself establish equality of ordered ranks or individual coarse score bits across kernels, and repeated queries do not constitute independent quality validation. The QU8 representation is unchanged from the earlier scalar LUT4 experiment, including 4096-byte query table at D1024, common quantization offset and scale. No new quantization or residual change; 920 B/vector original R6 codec payload unchanged. Diagnostic packed views still built outside timing; one T16 view uses 136 B/vector and is not included in that original codec payload. Packing/maintenance costs and actual RSS not measured here.

- Matched same-run relaxed QU8-T16 scalar vs NEON: 5.868x faster scan (5.765880293 -> .9825579333 ms), 4.442x complete retrieval (6.174064727 -> 1.389862793 ms). This is the primary causal comparison: same table precision, layout, arithmetic policy and unchanged residual rerank. The prior OpenMP SIMD experiment had no material speed effect on the matched loop.
- Relative to same-run relaxed S8-U8 incumbent: 2.379x complete retrieval speedup, 57.96% lower mean latency; checked FP64 reference 3.305x slower. Precise NEON is also below 1.5 ms mean, preserve as the arithmetic-policy control. Relaxed saves .085650267 ms vs precise NEON in this run.
- Mean scan rate 101.775 million coarse scores/s, reciprocal complete mean 719.495 serial queries/s; neither is measured concurrent QPS. Pooled p95 1.430667 ms, repeats3 over the same 100 queries. Scan now 70.69% of total, remainder .4073048597 ms; selection .15240847 ms and residual reranking .2406233233 ms become material fractions. With 13.6 MB per packed view, nominal packed payload/scan time ~13.84 GB/s, not a measured DRAM bandwidth counter.
- Historical context only: prior strict CPU FAISS HR,RaBitQfs6 acceptance mean 2.48799 ms; the new HARE development-prefix mean is 44.14% lower numerically, not a matched cross-system performance claim. Different query partitions, timing interfaces, code widths and refinement policies; no fresh FAISS run or independent HARE acceptance. Likewise do not conflate this top-10 experiment with general top-100 retrieval.

The sub-3 ms development target is achieved by a wide margin. Keep the relaxed and precise NEON paths as research candidates, the portable scalar fallback and reference implementations. Next validate the native scan error bounds/checksums and emitted code, expand the development run to Q1000 with a frozen matrix before tuning C or further optimizing, then evaluate a fresh independent holdout with quality and latency gates, keeping prior frozen studies intact. No production promotion, no new kernel changes in this result-recording commit.


#### Adversarial validation after the NEON breakthrough (2026-12-27)

Commits 5b091be and c9ab01c harden validation only. The 1.389862793 ms result is promising, not yet accepted. Keep tests/hare_neon_lut4.h, table representation, T16 layout, arithmetic policies, R6 reranking and production code unchanged.

- New --audit-neon mode (also included in --self-test), precise driver only. Synthetic row-major records with independent uint64 scalar LUT4 sums, binary-exact factors/scale/offset and exact expected float scores. Test N=0..33,63,64,65,257 (all T16 tail lengths, multiple blocks, all byte codes), sign-byte counts 1/4/127/128/129/255/256/257/4096, all-zero/all-255/random/systematic tables, both precise and relaxed dispatches. Native on AArch64 Advanced SIMD through D1024, portable fallback above that and on other targets. The synthetic byte counts need not be real codec dimensions. Check every packed sign byte and both factors against original row-major records; initialize every output to quiet NaN and put distinct guards on both sides; pass null original-record pointer to packed scan. Require every score finite and exactly equal to independent result, and both guards unchanged. Expected aggregate counts per full audit: 2736 calls, 72720 score comparisons, 21222120 packed sign-byte checks, 72720 factor checks, 5472 guard checks. These are aggregate native-plus-fallback counts on ARM, not all native instructions.
- Poison all score buffers before E2E preflight, outside the measured interval; verify complete finite scores before selection and all timed score hashes and ordered results against the verified preflight. In --neon scan-only mode each query/case now also has an untimed poisoned preflight, and every timed repeat must match its hash. No new poison writes immediately before timed scans; measured interval boundaries and search computations unchanged. Added validation work can affect warm cache state, especially scan-only, so compare hardened cases within the same run. Reference arrays and ordinary scan-mode warmups are also poisoned before dispatched reference/warmup scans.
- In both NEON modes compute the independent real-data QU8 score for every original row-major record using CoarseLut4U8::distance, not another call to the lab dispatch. Compare against all QU8 variants with existing scaled rounding tolerance. Scan mode additionally retains the signed/unsigned quantization error bounds vs checked FP64 and sampled original codec checks. The independent scalar method intentionally uses the same query table so the comparison isolates execution, not a different quantizer. Neither a score tolerance nor a hash constitutes a proof of all possible inputs.
- Isolated Linux x86-64 verification: committed audit header 4800 bytes FNV-1a32 fcf3b8e5 verified after fetch; exact extracted pack implementation 1720 bytes FNV-1a32 a6ab2aab with standalone memcpy factor-load helper. GCC14.2 and Clang17 each passed all 72720 exact comparisons under both arithmetic profiles for portable fallback, and separately all 72720 with the scalar model of NEON intrinsics (and large-D fallback), 290880 comparisons aggregate. All byte/factor/guard checks passed. Three deliberate validator faults also rejected by each compiler's harness: reset a written last score to NaN (simulate missing output), clobber the trailing guard, flip a packed sign byte. A local harness-only pair type deduction error was corrected before the successful runs. The scalar intrinsics model is not native ARM execution. Full integrated Mac build, native audit, real-data scan logs, native disassembly and larger study have not yet been verified.
- Keep original 100-query CSVs and frozen acceptance files intact. First run the native audit and self-test, then hardened scan-only with 100 dev queries, inspect actual Apple arm64 disassembly for TBL and widening adds. Use 10003/49999/99997-vector prefixes with the same 100 development queries and C200 to challenge real-data tail coverage and scaling (prefixes change the exact oracle; compare quality only within each N). Expand to the full 1000-query tuning prefix at N100000 without changing the matrix or C; the 100-query prefix is included, not independent. Only after these checks should we freeze a candidate and define a fresh independent acceptance partition and matched baseline protocol. Do not reuse the previously opened acceptance set as independent evidence. No new measured speedup or quality claim.

From existing build directory:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
cmake --build . --target hare_coarse_lab -j 4
./hare_coarse_lab --audit-neon
./hare_coarse_lab --self-test
caffeinate -i ./hare_coarse_lab --neon 100000 100 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-neon-audit-scan-20261227.csv
obj=$(find CMakeFiles/hare_coarse_relaxed.dir -name 'hare_coarse_lab.cpp.o' -print | head -n 1)
xcrun llvm-objdump --disassemble --demangle "$obj" > bench/hare-neon-audit-arm64.txt
grep -E '[[:space:]](tbl|uaddw)' bench/hare-neon-audit-arm64.txt | head -n 30
for n in 10003 49999 99997; do
  caffeinate -i ./hare_coarse_lab --neon-e2e "$n" 100 10 200 3 \
    ../data/bench/msmarco-100k/base.fvecs \
    ../data/bench/msmarco-100k/queries.fvecs \
    "bench/hare-neon-audit-n${n}-20261227.csv" || break
done
caffeinate -i ./hare_coarse_lab --neon-e2e 100000 1000 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-neon-audit-dev1000-20261227.csv
(head -n 1 bench/hare-neon-audit-dev1000-20261227.csv; tail -n +2 bench/hare-neon-audit-dev1000-20261227.csv | sort -t, -k14,14n)
```

Record compiler/flags, source revision, data hashes, binary hash, raw CSVs and console logs alongside the hardened study before accepting its results.


#### Native audit and full development preflight passed (2026-12-27)

Operator reported the following successful native audit:
```text
HARE QU8 audit passed; path=native NEON + large-D fallback; scans=2736; exact scores=72720; packed sign bytes=21222120; packed factors=72720; guards=5472
```
All aggregate counts match the adversarial protocol. This confirms the native-plus-fallback audit, not 72720 exclusively native NEON scores. Operator also supplied actual Apple arm64 disassembly excerpts from hare_coarse_relaxed.dir/hare_coarse_lab.cpp.o: TBL at 0x30c/0x314 and 0x563c/0x5644; UADDW/UADDW2 at 0x318-0x324 and 0x5648-0x5654, matching the expected two lookup/four widening-add sequence. Full native disassembly not independently inspected; do not infer entire loop instruction count from grep alone.

Operator reported completion of all 1000 development queries with C200, CSV bench/hare-neon-audit-dev1000-20261227.csv and explicit "NEON E2E: all score buffers validated from poisoned preflight; QU8 checked against independent scalar scores." Under the hardened driver this confirms preflight coverage/finite scores, scalar QU8 comparison within specified tolerance and deterministic repeated score hashes and ordered results, for the completed matrix. Untimed exact FP32 oracle total 89252.5 ms; reference input payload 413696000 bytes, consistent with (100000+1000)*1024*4. Oracle time and diagnostic reference payload are excluded from measured search time and production codec payload respectively.

Sorted CSV data rows (including development recall, mean and pooled p95), separate scan-mode quantization-bound/checksum logs, full self-test output, awkward real-data N runs and reproducibility manifest have not yet been supplied. No claim of full-development latency, recall or independent acceptance yet. No code change. Keep the 100-query 1.389862793 ms result provisional until the full CSV is reviewed.


#### Hardened 1000-query development result: 1.405 ms mean, 98.8% recall@10 (2026-12-27)

Operator supplied all ten sorted data rows of bench/hare-neon-audit-dev1000-20261227.csv after the successful native audit, Apple register-lookup instruction excerpts and completed poisoned-preflight run recorded above. N100000, Q1000 (full tuning prefix, includes the prior Q100), D1024, k10, C200, repeats3, warm single-thread research laboratory. No independent holdout claim.

| Kernel | Policy | Encode ms | Prep ms | Scan ms | Select ms | Rerank ms | Total mean ms | Pooled p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LUT4-QU8-T16-NEON | relaxed | .002556413667 | .011869039 | .9937279307 | .151907769 | .244856543 | 1.405024557 | 1.479208 |
| LUT4-QU8-T16-NEON | precise | .002569818333 | .01189760467 | 1.079169184 | .1514525167 | .2444329423 | 1.4896265 | 1.574458 |
| LUT8-S8-U8 | relaxed | .002551357667 | .07387034367 | 2.854296094 | .165918295 | .2428810127 | 3.339562251 | 3.51025 |
| LUT8-S16-U4 | relaxed | .002550783667 | .074523733 | 2.908089003 | .1604485103 | .2437907623 | 3.389712928 | 3.572958 |
| LUT8-F32-D1024-U4 | precise | .002555826 | .1138376927 | 3.0542629 | .1589593503 | .2433909153 | 3.573321762 | 3.7615 |
| LUT8-F64-U4-checked | precise | .002547697 | .115246727 | 4.119823884 | .158961474 | .2436130403 | 4.640529731 | 4.868042 |
| LUT4-QU8-pair | relaxed | .002570309667 | .01169444 | 5.752953164 | .152355738 | .244151261 | 6.163875023 | 6.435667 |
| LUT4-QU8-T16-loop | relaxed | .002577457 | .01178464367 | 5.849446857 | .1521311643 | .2456643367 | 6.261729127 | 6.565542 |
| LUT4-QU8-T16-loop | precise | .00257063 | .011808363 | 5.864869921 | .1522164203 | .245970836 | 6.27755893 | 6.580542 |
| LUT4-QU8-pair | precise | .002589320333 | .01173590633 | 5.888530923 | .15243549 | .244230373 | 6.299663456 | 6.615416 |

| Kernel family | Oracle ceiling | Oracle recall@10 | Shortlist overlap | Refined overlap |
|---|---:|---:|---:|---:|
| All six QU8 cases | .9992 | .988 | .995 | .9999 |
| S8-U8 | .9993 | .988 | .99388 | 1 |
| S16-U4 | .9993 | .988 | .999975 | 1 |
| FP32 D1024 U4 | .9993 | .988 | .999995 | 1 |
| Checked FP64 U4 | .9993 | .988 | 1 | 1 |

All ten cases recover 9880 of 10000 exact top-10 positions. QU8 includes 9992 of these positions in its C200 shortlists, versus 9993 for LUT8 controls. QU8 shortlist overlap with checked FP64 is .995 (1000 missing common-reference positions out of 200000); final refined overlap .9999 (one missing common-reference top-10 position out of 10000). Thus aggregate exact recall is unchanged, but QU8 final result sets are not strictly identical to the FP64 control on the complete development set. The identical QU8 aggregate metrics across six scalar/NEON cases do not establish cross-kernel ordered-rank or bitwise-score identity. Hardened preflight checks scalar QU8 score tolerance and within-kernel repeat determinism. The QU8 quality results are also consistent with the earlier full development-prefix scalar QU8 study (.9992 ceiling, .988 recall). FP32 shortlist overlap is now .999995, not exactly 1; S16 .999975; S8 .99388.

Same-run relaxed QU8-T16 scalar to NEON: 5.886x scan speedup (5.849446857 -> .9937279307 ms), 4.457x retrieval speedup (6.261729127 -> 1.405024557 ms), with same query table, T16 layout, arithmetic policy and unchanged residual rerank. Against the portable S8-U8 incumbent: 2.377x complete retrieval speedup, 57.93% lower mean latency; checked FP64 control 3.303x slower. Precise NEON also stays below 1.5 ms mean, relaxed saves .084601943 ms (5.68%). Full-development relaxed NEON mean is only 1.09% higher than the original 100-query result; the larger set contains those original queries and the validation protocol was hardened, so this is not an independent replication or confidence interval. Pooled p95 1.479208 ms over 3000 timing samples of 1000 distinct queries. Reciprocal mean 711.73 serial searches/s, mean coarse rate 100.63M vector scores/s, not measured concurrent QPS. Scan 70.73% of total, remaining .4112966263 ms. Original 920 B/vector R6 codec unchanged; packed T16 view remains diagnostic and built outside timings, not a measured production RSS result.

Conclusion: retain relaxed NEON as leading development candidate and precise NEON as control; stop performance changes pending validation. Full-development result strongly supports the original breakthrough. Separate native scan-mode error-bound/checksum CSV, awkward real-data N scaling, full reproducibility manifest and new independent acceptance remain outstanding. Prior acceptance partitions have already been inspected and must not be relabeled fresh. Historical FAISS acceptance 2.48799 ms is not a matched comparison. No production promotion, no new kernel changes in this documentation commit.


#### Preliminary research note (2026-12-27)

[HARE-research-note.md](HARE-research-note.md) (commit [fd40577](https://github.com/re-Isearch/Schmate/commit/fd40577e8e0eedeb0f7009115bc212415ad2a971)) consolidates the nested sign/residual representation, the common-scale LUT4 quantization bound, the unsuccessful scalar and OpenMP SIMD experiments, the native NEON implementation and adversarial audit, and the ten-case 1000-query development matrix. It explicitly situates this work alongside prior RaBitQ, multi-bit RaBitQ, PQ Fast Scan, Quicker ADC, Faiss RaBitQ FastScan, and randomized Hadamard work. Its emphasis is empirical systems research, not algorithmic priority. All external comparisons remain qualified; authorship/affiliation, complete raw measurement and provenance archive, and fresh holdout evidence remain to be confirmed before a public research release. The manuscript is Markdown with LaTeX math, suitable for Pandoc PDF generation. No kernel changes, new benchmark measurements or publication action accompany this draft.

#### Authorship confirmed (2026-12-27)

The preliminary HARE research note identifies Edward C. Zimmermann, NONMONOTONIC Networks, as its author and affiliation, with contact edz@nonmonotonic.net. The manuscript attribution is updated in [212f892](https://github.com/re-Isearch/Schmate/commit/212f89280706d4d565087d61a5abc96518d67a21). The scientific content and v0.1 status remain unchanged; reproducibility archive and independent acceptance are still outstanding. No submission or public release action has been taken.

#### Preliminary research note v0.2: comparative context (2026-12-27)

[Manuscript revision 1308a44](https://github.com/re-Isearch/Schmate/commit/1308a44e353bec67ab7f5ec184daf182890b872d) adds the complete seven-configuration strict CPU-only Faiss v1.16.1 development table and the current HARE R6 NEON result, plus a short comparison of the earlier frozen acceptance measurements. Same M1 Pro, 100k enriched MS MARCO vectors, D1024, 1000 development queries and exact-neighbor reference; separate runs, different timing interfaces and refinement strategies. The closest observed recall comparison is FastScan6: .98850 recall, 2.88076 ms versus HARE NEON .98800, 1.405024557 ms (51.23% lower observed mean latency, 2.050x ratio, five fewer net oracle top-10 positions out of 10000). FastScan6 retains a smaller nominal code width; FastScan7 is near-width and has higher recall. The paper explicitly distinguishes Faiss serialized index sizes from HARE codec payload and notes the extra diagnostic T16 view. Old acceptance results are labeled as predating NEON, not repurposed as independent evidence. Faiss is a strong contemporary baseline, not a universal SOTA claim. No new measurements or kernel changes; matched native-to-native timing, memory accounting, fresh holdout and full provenance archive remain outstanding. Author, affiliation and opening principle are unchanged.


#### Phase I integration checkpoint (2026-12-27)

Maintainer approves the intentional binary HnswConfig v5 compatibility break: v1–v4 configurations are rejected, not silently migrated. Existing binary .hyp files need to be recreated from their intended settings (retain originals and export settings with a compatible old build if needed). This is a configuration-format decision, not a claim that all existing HIX files are compatible or incompatible. Distinguish the sparse RaBitQEx mode (explicit mode 9, RDX1/RXP1, wired into UnifiedIndex) from the dense Hadamard HARE research codec, which is not an active production HIX mode. The latter remains experimental, including the NEON kernel and empirical selector.

At the pre-integration evidence snapshot a890514a548b88bcb49dfa25ff55a0742a10bc5f, the branch was 190 commits ahead of main, zero behind, with 43 changed files; PR #15 was open, draft and reported mergeable. No combined status checks or pull-request Actions runs were returned for that snapshot. These facts are not a regression pass. Retain the full history (merge commit, not squash) and original experiment branch. Research note v0.2 and chronological evidence remain preliminary; independent acceptance, scale studies, native-to-native external comparison and production HARE integration belong to a separate subsequent phase.

Pre-merge gate on the established Mac build environment: check the checked-out revision and working tree, build the full configured project with energy tests and model-independent Q8/PASS tests enabled, run every registered CTest serially and save the complete log. Keep the optional SIMD experiment enabled on the existing supported Mac compiler. Pay particular attention to production persistence/reopen and spec/configuration tests, as well as research audits. The HARE enum-matrix test alone does not establish binary HnswConfig compatibility; verify a v5 save/load round trip and deliberate rejection of older .hyp versions using test fixtures or copies, never the only copy of user data. Preserve any pre-existing frozen experiment binaries and raw measurements; do not rerun fingerprint-locked acceptance studies with rebuilt executables.

From the existing build directory:
```sh
git pull --ff-only origin experiment/rabitq-extended-20261222
git status --short
git rev-parse HEAD
cmake -S .. -B . -DSCHMATE_BUILD_ENERGY_TESTS=ON \
  -DSCHMATE_BUILD_Q8_TESTS=ON -DSCHMATE_HARE_OMP_SIMD=ON
cmake --build . -j 4
mkdir -p bench
ctest --test-dir . -N
ctest --test-dir . --output-on-failure --output-log bench/hare-phase1-ctest.log
```

Proceed only after a successful build, complete regression results, and explicit review of any unresolved failures. Archive raw CSVs, logs, flags, binary/data hashes and the exact study revision separately from source history (no large model or embedding payloads in Git). If the gate passes, update PR #15, retain its historical record, merge into main preserving commit ancestry, and tag the milestone (proposed name hare-research-v0.1). Start experiment/hare-phase2 from the merged main. Do not equate this research checkpoint with acceptance of the new NEON kernel on unseen queries, production enablement, or public paper submission. No new code changes, regression results or merge performed in this documentation update.
