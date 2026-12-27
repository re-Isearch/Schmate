---
title: "HARE: Hadamard-Accelerated Residual Estimation for Graph-Free Vector Retrieval"
author: |-
  Edward C. Zimmermann  
  NONMONOTONIC Networks  
  <edz@nonmonotonic.net>
date: "27 December 2026 | Preliminary research note, v0.2"
geometry: "a4paper,margin=20mm"
fontsize: 10pt
lang: en
---

## Abstract

We investigate HARE (Hadamard-Accelerated Residual Estimation), a graph-independent, progressively refined representation for dense vector retrieval. A seeded Walsh-Hadamard transform produces a one-bit sign sketch; a separately stored low-bit dense residual provides a higher-precision estimator for shortlisted candidates. We examine how the organization and execution of the coarse scan affect latency without changing the stored embedding representation. On an Apple M1 Pro, a 100,000-vector, 1,024-dimensional, relevance-enriched BEIR MS MARCO development subset with 1,000 queries yields a mean single-threaded search latency of **1.405 ms** (pooled p95 1.479 ms), including query encoding, table construction, full coarse scan, selection of 200 candidates and residual reranking to top 10. Exact numerical recall@10 is 98.8%. An explicit AArch64 NEON register-lookup kernel accelerates the coarse scan by 5.89 times relative to the matched scalar kernel, with identical aggregate recall. A native correctness audit and independent scalar score comparisons support the result. On the same hardware, corpus and development queries, an earlier CPU-only Faiss RaBitQ FastScan study reported 2.658–2.881 ms mean latency at 98.85–99.50% numerical recall@10. These are preliminary, separate-run comparisons, not a matched-recall or independent acceptance claim.

## 1. Motivation and related work

*“Nothing I do is new.”* This is the methodological starting point of HARE: combine established ideas, test their interaction, and report both what works and what fails.

Embedding retrieval need not bind the compressed representation to a particular search structure. HARE explores a compact sidecar that can be scanned directly and could subsequently be combined with optional search accelerators. This paper evaluates only a graph-free scan. The working hypothesis is that progressive precision can concentrate expensive distance estimation on a small shortlist while retaining a simple storage model.

RaBitQ introduced a randomized one-bit estimator and efficient bitwise and SIMD scoring [1]; its multi-bit extension provides a formal space-error trade-off [2]. Register-resident lookup and quantized lookup tables are established techniques in PQ Fast Scan [3] and Quicker ADC [4]. Faiss already provides RaBitQ FastScan [7], and randomized Hadamard transforms have a long history in nearest-neighbor research [8]. The contribution here is empirical: evaluate the particular sign/residual combination in HARE on commodity ARM hardware, including unsuccessful scalar and compiler-directed optimizations. No claim of algorithmic priority or a new general RaBitQ error theorem is made.

## 2. Nested representation and retrieval

For dimension $D=2^m$, let $R=H\,\mathrm{diag}(s)/\sqrt{D}$, where $H$ is the unnormalized Walsh-Hadamard matrix and $s$ is a seeded random sign vector. The transform costs $O(D\log D)$ operations and avoids a dense rotation matrix. The implementation uses FP32 butterflies and seed 20261223. Define $z=Rx$, $t=Rq$, $\sigma_i=\mathrm{sign}(z_i)$, $n=\|x\|_2^2$, $n_q=\|q\|_2^2$ and $L=\sum_i|z_i|$. The base coefficient is $a=n/L$ (zero for $L=0$). For $b$ residual bits and $M=2^{b-1}-1$, set

$$e_i=z_i-a\sigma_i,\qquad h=\max_i|e_i|/M,\qquad c_i=\mathrm{clip}(\mathrm{round}(e_i/h),-M,M).$$

When $h=0$, all $c_i=0$. Recalibrate $a'=(n-h\sum_i c_i z_i)/L$, or zero for $L=0$. This gives the refined self-dot identity up to floating-point rounding; it is not a general unbiasedness guarantee. Preserve the original coefficient $a$ separately so the coarse score is unaffected by residual calibration. The two estimated squared L2 distances are

$$\widehat d_0=n+n_q-2a\sum_i\sigma_i t_i,\qquad
\widehat d_1=n+n_q-2\left(a'\sum_i\sigma_i t_i+h\sum_i c_i t_i\right).$$

A full scan ranks coarse scores, retains $C$ candidates, then scores their residuals and returns the best $k$. At $D=1024$, $b=6$ (R6, seven total coordinate bits), the codec uses 144 B coarse plus 776 B residual per vector, including markers and scalar factors: 920 B versus 4,096 B FP32 (4.45x compression). The 100k corpus payload is 87.74 MiB; queries retain rotated FP32 coordinates. These are codec bytes, not measured process memory.

## 3. From scalar lookup to register lookup

Partition the sign sketch into four-coordinate groups. For each group $g$, precompute its 16 possible signed query sums $T_g(p)$, where $p\in\{0,\ldots,15\}$. Let $m_g=-\sum_{i\in g}|t_i|$ and $\delta=\max_g(2\sum_{i\in g}|t_i|)/255$. Store unsigned bytes $U_g(p)=\mathrm{clip}(\mathrm{round}((T_g(p)-m_g)/\delta),0,255)$, or zero when $\delta=0$. The reconstructed sign dot is

$$\widetilde S=\sum_g m_g+\delta\sum_g U_g(p_g).$$

The shared scale allows integer accumulation. If $E_g=\max_p|T_g(p)-(m_g+\delta U_g(p))|$, the additional coarse distance error relative to the unquantized sign estimator is bounded in real arithmetic by $2|a|\sum_g E_g$. Floating-point comparison requires a rounding allowance. This is a table-quantization bound, not a bound on exact-neighbor recall or on the residual estimator. At $D=1024$ the table is 4 KiB and the largest integer sum is $256\times255=65280$, which fits in an unsigned 16-bit lane.

The T16 execution view transposes sign bytes across blocks of 16 vectors; norm and coefficient arrays preserve original IDs. For each of 128 byte groups, one vector load supplies 16 sign bytes. Masking and shifting extract low and high nibbles. Two NEON `TBL` operations select entries from two 16-byte tables; four `UADDW`/`UADDW2` operations widen and accumulate into two eight-lane UINT16 vectors. Distance reconstruction retains the same table offset, scale and factors. The last incomplete block is scalar. Larger dimensions use wider scalar sums; other architectures use a portable fallback. The original codec is unchanged. The experimental T16 view adds 136 B/vector if retained alongside the original records; the laboratory also holds other diagnostic views.

**Negative results informed the design.** On the 100-query development prefix, compact scalar LUT8 helped modestly, but transposing scalar blocks and narrowing accumulator types did not improve the leading kernel; 32-vector blocks showed register spills. A matched OpenMP SIMD experiment changed mean complete-search latency by less than 0.16% for each of three loop forms. Apple Clang was configured with `-fopenmp-simd`, yet the inspected object showed no register-table lookup instructions. In contrast, the explicit NEON path emitted the expected `TBL`, `UADDW` and `UADDW2` sequence. A smaller lookup table alone was insufficient: changing the execution mechanism was decisive.

## 4. Experimental method

The workload consists of 100,000 passages and the first 1,000 development queries from a deterministically sampled, relevance-enriched subset of BEIR MS MARCO [5]. Positive passages of eligible development queries are retained, then distractors are sampled by seeded hash order. Official test queries are reserved. Embeddings are BGE-large-en-v1.5, exported via a Q8_0 GGUF model [6], D1024 and L2-normalized. The query prefix is `Represent this sentence for searching relevant passages:` followed by a space; passages use an empty prefix. The sampling seed is 20261225. This is not an official full-corpus MS MARCO evaluation.

The native C++20 laboratory runs on an M1 Pro, with no graph, no GPU scoring path and no OpenMP parallel region. All variants use R6, $C=200$, $k=10$. An exact oracle exhaustively compares normalized FP32 vectors using double accumulation, with ID tie-breaking. Recall@10 is the mean fraction of exact top-10 IDs returned; the ceiling is the fraction captured by the coarse shortlist. Shortlist and refined overlaps use the checked FP64 coarse control and its reranking as reference. These are numerical neighbor metrics, not human-judged relevance.

We use three warm, randomized case repetitions per query (3,000 timings per case, 1,000 distinct queries). Search timing includes query transform, lookup table construction/destruction, coarse scoring, selection and residual decoding/reranking; excludes model inference, input normalization, corpus encoding, packing, exact oracle and verification. Preflight poisons the score array, checks finite coverage and compares QU8 scores to the independent row-major scalar method. Every timed repetition must reproduce its preflight score hash and ordered candidate/final IDs. Separate scoring objects use `-O3 -fno-lto`: precise disables contraction; relaxed permits reassociation, contraction and relaxed signed-zero/trapping semantics, but not full fast-math. Driver, encoder and reranker remain precise.

## 5. Preliminary results

Table 1 reports the hardened 1,000-query development run. All configurations return 9,880 of 10,000 exact top-10 positions (98.8%). All QU8 cases have the same aggregate quality measures, independent of their execution strategy.

**Table 1.** Mean stage and total search latency (ms); pooled p95 of total. Identical R6, $N$, $D$, $C$ and $k$.

| Coarse kernel / policy | Prep | Scan | Mean total | p95 total |
|:-----------------------|-----:|-----:|-----------:|----------:|
| QU8 T16 NEON, relaxed | 0.012 | 0.994 | **1.405** | **1.479** |
| QU8 T16 NEON, precise | 0.012 | 1.079 | 1.490 | 1.574 |
| S8 LUT8 U8, relaxed | 0.074 | 2.854 | 3.340 | 3.510 |
| S16 LUT8 U4, relaxed | 0.075 | 2.908 | 3.390 | 3.573 |
| FP32 LUT8 U4, precise | 0.114 | 3.054 | 3.573 | 3.762 |
| FP64 LUT8 U4, checked | 0.115 | 4.120 | 4.641 | 4.868 |
| QU8 row-major, relaxed | 0.012 | 5.753 | 6.164 | 6.436 |
| QU8 T16 scalar, relaxed | 0.012 | 5.849 | 6.262 | 6.566 |
| QU8 T16 scalar, precise | 0.012 | 5.865 | 6.278 | 6.581 |
| QU8 row-major, precise | 0.012 | 5.889 | 6.300 | 6.615 |

The matched relaxed scalar-to-NEON T16 comparison gives a **5.89-fold scan speedup** and **4.46-fold complete-search speedup** without changing table quantization, layout or residual estimator. PQ Fast Scan previously reported 4–6-fold improvements for product quantization [3]; the present result is consistent with that precedent, on a different representation. Against the fastest portable LUT8 control, complete retrieval is 2.38 times faster (57.9% lower mean latency). Precise NEON is also below 1.5 ms mean, so the improvement does not depend on relaxed floating-point arithmetic. The prior 100-query NEON mean was 1.390 ms; the larger, hardened development result differs by 1.09%, but includes those earlier queries.

**Table 2.** Numerical quality as fractions. Identical QU8 aggregates do not prove cross-kernel ordered-rank or bitwise-score identity.

| Coarse family | Ceiling | Recall@10 | Coarse overlap | Final overlap |
|:--------------|--------:|----------:|------------------:|----------------:|
| QU8 (all six) | .9992 | .9880 | .995000 | .9999 |
| S8 LUT8 | .9993 | .9880 | .993880 | 1.0000 |
| S16 LUT8 | .9993 | .9880 | .999975 | 1.0000 |
| FP32 LUT8 | .9993 | .9880 | .999995 | 1.0000 |
| FP64 LUT8 | .9993 | .9880 | 1.000000 | 1.0000 |

QU8 captures 9,992 of 10,000 exact top-10 positions in its C200 shortlists, one fewer than LUT8. Its final top-10 sets differ by one reference position in 10,000 relative to checked FP64; recall is unchanged. The relaxed NEON mean includes approximately 0.152 ms selection and 0.245 ms residual reranking, so these steps now merit attention. The scan rate is 100.63 million coarse scores per second. The reciprocal of mean search latency is 712 serial searches/s, not a concurrent throughput measurement.

### 5.1. External reference: Faiss RaBitQ FastScan

Faiss is a strong contemporary baseline for graph-free compressed retrieval. Before the NEON work, we evaluated Faiss 1.16.1 on the same M1 Pro, 100,000 normalized D1024 corpus vectors and 1,000 development queries, with the same exact-neighbor reference. The strict CPU-only build was compiled from source with GPU and Metal support disabled; the harness checks build capabilities and limits CPU threading to one. Each configuration used three repetitions of single-query top-10 search. Table 3 gives the complete CPU-only development comparison, including the current HARE result.

**Table 3.** Same-data, same-hardware development comparison from separate runs. Recall is the minimum reported across repetitions for Faiss and the deterministic development result for HARE. Storage is serialized Faiss index size versus HARE codec payload; neither measures process memory.

| Configuration | Recall@10 (%) | Mean ms | Reported MiB |
|:--------------|--------------:|--------:|-------------:|
| Faiss Flat | 100.00 | 8.459 | 390.63 |
| Faiss SQ4 | 93.60 | 46.093 | 48.84 |
| Faiss SQ8 | 99.49 | 9.700 | 97.66 |
| Faiss HR,RaBitQ7 | 99.27 | 5.647 | 87.36 |
| Faiss HR,RaBitQfs6 | 98.85 | 2.881 | 75.15 |
| Faiss HR,RaBitQfs7 | 99.29 | 2.698 | 87.36 |
| Faiss HR,RaBitQfs8 | 99.50 | 2.658 | 99.57 |
| HARE R6 NEON, relaxed | 98.80 | **1.405** | 87.74 |

FastScan6 is the closest observed quality match: HARE's mean is 51.2% lower (2.05x ratio), with five fewer net exact top-10 positions out of 10,000. FastScan6 also has the smaller nominal code width (788 versus 920 B/vector). FastScan7 is the near-width reference (916 B/vector); it and FastScan8 attain higher recall, so the latency ratios are not matched-recall comparisons. HARE's reported payload excludes the additional 136 B/vector T16 execution view and other laboratory allocations. Faiss's serialized index size is not directly equivalent to HARE's codec payload.

This comparison is important to the research history. The earlier portable HARE tuning reference took 4.902 ms at 98.8% recall, substantially slower than all three FastScan configurations. On a previously frozen, separate 1,000-query acceptance partition, the old HARE kernel took 4.799 ms at 98.94% recall, versus FastScan6's 2.488 ms at 98.91%. Those acceptance results predate the NEON kernel and must not be treated as its acceptance test. The FastScan approach was therefore a useful external reference and motivation for the subsequent optimization.

The new measurements suggest a reversal in the development-set latency comparison, not a universal ranking of systems. Faiss uses trained centering, a different rotation, quantization and adaptive heap-based refinement; HARE uses a zero centroid and fixed C200 reranking. Faiss timing is through a Python binding around native search; HARE timing is native C++. Runs were not interleaved, and warmup and timing boundaries are not identical. Raw per-query timing files and full build manifests have not yet been independently reviewed. A new disjoint holdout, native-to-native interleaved timings, matched quality and memory accounting are needed for a definitive comparison. No claim is made that any one method is universally state of the art.

## 6. Validation, limitations and next steps

The native audit executed 2,736 calls, 72,720 exact synthetic score comparisons, 21,222,120 packed sign-byte checks, 72,720 factor checks and 5,472 output guards. These counts include native NEON and larger-dimension fallback paths. It covers every T16 remainder, empty inputs, multiple blocks, extreme LUT values and the integer-width transition. The full development E2E run checked 100 million coarse scores per QU8 case against a scalar method within the stated rounding tolerance before timing, with poisoned output coverage and repeat consistency. Native disassembly excerpts confirm register lookup and widening adds. Full native loop instruction counts and the separate scan-mode error-bound CSV have not yet been reviewed.

The central threats to validity are development-set selection, a single embedding model and hardware platform, warm cache conditions, and exclusion of packing/maintenance costs. The 100k enriched subset is not representative of the full MS MARCO corpus by construction. Three repeats of the same queries do not triple the number of independent quality observations. The new NEON kernel has not been evaluated on a fresh holdout or for top-100 retrieval. The same-data Faiss development comparison in Section 5.1 uses separate runs and different timing protocols, rather than a fully matched native-to-native benchmark. Formal guarantees for a structured Hadamard transform and the refined estimator require separate analysis.

We propose freezing the candidate, checking real-data partial-block sizes and larger corpora, recording compiler, binary and data hashes, and evaluating a new disjoint query partition with predeclared quality and latency gates. Matched CPU-only baselines, judged relevance, memory footprint, cold/warm conditions and heterogeneous hardware including AGX Orin should follow. The already inspected acceptance partition cannot serve as new independent evidence.

## 7. Conclusion

The preliminary result supports treating representation and execution as distinct research problems. HARE's sign sketch permits a cheap full scan while residuals supply greater precision only to selected candidates. The decisive improvement came not from a new quantization approximation but from expressing the existing four-bit table lookup as a register permutation. A sub-millisecond scan and approximately 1.4 ms complete retrieval at 98.8% numerical recall@10 are sufficient motivation for further independent evaluation, not a production-readiness claim.

## Reproducibility

The research code and chronological notebook are in [Schmate draft PR 15](https://github.com/re-Isearch/Schmate/pull/15). Evidence snapshot: [0241f1e](https://github.com/re-Isearch/Schmate/commit/0241f1e3cb49514bd131fcbfc2d895610de0f459). See the research notebook `docs/HARE-research.md`; the codec is in `include/hnswlib`, the scoring lab and audit in `tests`, and the dataset preparation and export scripts in `tools`. The earlier CPU-only Faiss benchmark uses `tools/hare_faiss.py` with the source-built v1.16.1 library, the GPU/Metal-disabled admission check and the original tuning ranks. Its full configuration, results and commands are recorded in the notebook under “Strict CPU-only FAISS comparison” and the subsequent tuning and acceptance sections. The reported results derive from operator console output; raw CSV and the complete reproducibility manifest must be archived before public release. With the prepared embeddings and configured energy-test build, run:

```sh
./hare_coarse_lab --audit-neon
./hare_coarse_lab --neon-e2e 100000 1000 10 200 3 \
  ../data/bench/msmarco-100k/base.fvecs \
  ../data/bench/msmarco-100k/queries.fvecs \
  bench/hare-neon-reproduction.csv
```

## References

[1] J. Gao and C. Long. RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search. *Proc. ACM Manag. Data*, 2(3), Article 167, 2024. [doi:10.1145/3654970](https://doi.org/10.1145/3654970).

[2] J. Gao, Y. Gou, Y. Xu, Y. Yang, C. Long and R. C.-W. Wong. Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search. *Proc. ACM Manag. Data*, 3(3), Article 202, 2025. [doi:10.1145/3725413](https://doi.org/10.1145/3725413).

[3] F. André, A.-M. Kermarrec and N. Le Scouarnec. Cache Locality Is Not Enough: High-Performance Nearest Neighbor Search with Product Quantization Fast Scan. *PVLDB*, 9(4), 2015. [Paper](https://www.vldb.org/pvldb/vol9/p288-andre.pdf).

[4] F. André, A.-M. Kermarrec and N. Le Scouarnec. Quicker ADC: Unlocking the Hidden Potential of Product Quantization with SIMD. *IEEE TPAMI*, 43(5), 1666-1677, 2021. [doi:10.1109/TPAMI.2019.2952606](https://doi.org/10.1109/TPAMI.2019.2952606).

[5] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava and I. Gurevych. BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. *NeurIPS Datasets and Benchmarks*, 2021. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663).

[6] BAAI. BGE-large-en-v1.5 model card. [Model documentation](https://huggingface.co/BAAI/bge-large-en-v1.5).

[7] Faiss contributors. The index factory (RaBitQfs) and fast accumulation of PQ and AQ codes. Version 1.16.1 used for the comparative experiment. [Index factory](https://github.com/facebookresearch/faiss/wiki/The-index-factory); [FastScan documentation](https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-%28FastScan%29).

[8] N. Ailon and B. Chazelle. The Fast Johnson–Lindenstrauss Transform and Approximate Nearest Neighbors. *SIAM J. Comput.*, 39(1), 302–322, 2009. [doi:10.1137/060673096](https://doi.org/10.1137/060673096).
