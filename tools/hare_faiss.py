#!/usr/bin/env python3
"""Optional external CPU FAISS comparison on the frozen MS MARCO embeddings.

Dependencies (only in a separate benchmark environment): numpy, faiss-cpu.
Timing: single-query top-10 search, including the Python binding and internal
query preprocessing; rank-100 quality is a separate, untimed search.
Tuning writes trained indices; acceptance loads explicitly chosen frozen
indices, never trains on acceptance queries or selects parameters.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import platform
import random
import sys
import time

from hare_run import digest, positive
from hare_query_stats import quantile
from hare_relevance import evaluate, read_ranks, read_ids, read_qrels, relevance, CONFIG

# Explicit external configurations, not aliases for Schmate's codecs.
FACTORIES = ("Flat", "SQ4", "SQ8", "HR,RaBitQ7", "HR,RaBitQfs6",
             "HR,RaBitQfs7", "HR,RaBitQfs8")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
FAISS_VERSION = "1.16.1"


def require_cpu_only(faiss):
    """Fail closed on known accelerator build markers or GPU class exports.

    A conservative benchmark admission check, not a hardware profiler.
    CPU SIMD (including ARM_NEON) and CPU BLAS remain permitted.
    """
    options = faiss.get_compile_options()
    accelerator_markers = ("METAL", "CUDA", "ROCM", "HIP", "CUVS", "GPU")
    markers = sorted({token for token in options.upper().split()
                      if any(marker in token for marker in accelerator_markers)})
    gpu_classes = [name for name in ("MetalIndex", "MetalIndexFlat",
                    "StandardMetalResources", "GpuIndex", "GpuIndexFlat",
                    "StandardGpuResources") if hasattr(faiss, name)]
    if not options.strip() or markers or gpu_classes:
        raise RuntimeError(
            "strict CPU-only study requires a GPU-free FAISS build "
            "(FAISS_ENABLE_METAL=OFF, FAISS_ENABLE_GPU=OFF); "
            f"compile options={options!r}, accelerator markers={markers}, "
            f"GPU exports={gpu_classes}. Use a separate CPU-only environment.")


def dependencies():
    # Must be set before importing NumPy or FAISS.
    for name in THREAD_ENV:
        os.environ[name] = "1"
    import numpy as np
    import faiss
    if faiss.__version__ != FAISS_VERSION:
        raise ValueError(f"expected faiss-cpu {FAISS_VERSION}, found {faiss.__version__}")
    require_cpu_only(faiss)
    faiss.omp_set_num_threads(1)
    if faiss.omp_get_max_threads() != 1:
        raise RuntimeError("could not set FAISS OpenMP thread limit to one")
    return np, faiss


def environment(np, faiss):
    return {"faiss_version": faiss.__version__, "numpy_version": np.__version__,
            "faiss_compile_options": faiss.get_compile_options(),
            "strict_cpu_build_gate_passed": True,
            "faiss_module": str(pathlib.Path(faiss.__file__).resolve()),
            "python": sys.version, "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "omp_max_threads": faiss.omp_get_max_threads(),
            "thread_environment": {key: os.environ[key] for key in THREAD_ENV}}


def normalize(np, x):
    # Match the C++ probe's dimension-order, double accumulation and
    # final cast to FP32. No FAISS-specific normalization or PCA.
    for i in range(0, len(x), 1024):
        chunk = x[i:i+1024]
        wide = chunk.astype(np.float64)
        if not np.isfinite(wide).all():
            raise ValueError("nonfinite FP32 input")
        squares = wide*wide
        np.cumsum(squares, axis=1, out=squares)
        norms = squares[:, -1]
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("zero or nonfinite vector norm")
        chunk[:] = (wide*(1.0/np.sqrt(norms))[:, None]).astype(np.float32)
    return x


def fvecs(np, path, count, dim):
    if path.stat().st_size != count*(4+4*dim):
        raise ValueError(f"unexpected fvecs size: {path}")
    raw = np.memmap(path, dtype="<i4", mode="r", shape=(count, dim+1))
    if not np.all(raw[:, 0] == dim):
        raise ValueError(f"inconsistent fvecs dimensions: {path}")
    x = np.array(raw[:, 1:].view("<f4"), dtype=np.float32, order="C", copy=True)
    del raw
    return normalize(np, x)


def array_hash(x):
    return hashlib.sha256(memoryview(x).cast("B")).hexdigest()


def index_name(factory):
    return factory.replace(",", "-")+".faiss"


def make_index(faiss, dim, factory):
    return faiss.index_factory(dim, factory, faiss.METRIC_L2)


def describe_index(faiss, index):
    inner = faiss.downcast_index(index.index) if isinstance(index, faiss.IndexPreTransform) else index
    result = {"index_class": type(index).__name__, "codec_class": type(inner).__name__}
    if hasattr(inner, "code_size"):
        result["reported_code_size_bytes"] = int(inner.code_size)
    # Record exposed native settings, never silently change codec defaults.
    for key in ("qb", "bbs", "implem", "nb_bits"):
        if hasattr(inner, key):
            result[key] = int(getattr(inner, key))
    if hasattr(inner, "rabitq") and hasattr(inner.rabitq, "nb_bits"):
        result["rabitq_nb_bits"] = int(inner.rabitq.nb_bits)
    if isinstance(index, faiss.IndexPreTransform):
        transforms = []
        for i in range(index.chain.size()):
            t = faiss.downcast_VectorTransform(index.chain.at(i))
            item = {"class": type(t).__name__, "d_in": int(t.d_in), "d_out": int(t.d_out)}
            if hasattr(t, "seed"):
                item["seed"] = int(t.seed)
            transforms.append(item)
        result["transforms"] = transforms
    return result


def checked_ids(np, ids, n, k):
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] != k:
        raise ValueError("unexpected FAISS result shape")
    if np.any((ids < 0) | (ids >= n)):
        raise ValueError("missing or out-of-range FAISS result ID")
    if k > 1 and np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError("duplicate FAISS result ID")
    return ids


def inspect(np, faiss, factories, dim):
    print(json.dumps(environment(np, faiss), indent=2))
    rng = np.random.default_rng(20261226)
    x = normalize(np, rng.standard_normal((256, dim), dtype=np.float32))
    failed = []
    for factory in factories:
        try:
            index = make_index(faiss, dim, factory)
            if not index.is_trained:
                index.train(x)
            index.add(x)
            _, ids = index.search(x[:1], 10)
            checked_ids(np, ids, len(x), 10)
            # Verify that this installed build can persist the index too.
            copy = faiss.deserialize_index(faiss.serialize_index(index))
            _, restored = copy.search(x[:1], 10)
            if not np.array_equal(ids, restored):
                raise RuntimeError("round-trip ranked IDs differ")
            print(factory, "OK", json.dumps(describe_index(faiss, index)), flush=True)
        except Exception as exc:
            failed.append(factory)
            print(factory, "UNAVAILABLE:", exc, flush=True)
    if failed:
        print("Unsupported/failed factories:", ", ".join(failed), file=sys.stderr)
        return 2
    return 0


def run_search(np, index, queries, k, order, timed):
    n = int(index.ntotal)
    result = np.empty((len(queries), k), dtype=np.int64)
    timings = []
    # Warm up on the same partition and k, outside measured intervals.
    for q in order[:min(32, len(order))]:
        index.search(queries[q:q+1], k)
    for q in order:
        row = queries[q:q+1]
        if timed:
            start = time.perf_counter_ns()
            distances, ids = index.search(row, k)
            elapsed = (time.perf_counter_ns()-start)/1e6
            timings.append(elapsed)
        else:
            distances, ids = index.search(row, k)
        if not np.isfinite(distances).all():
            raise ValueError("nonfinite FAISS distance")
        result[q] = ids[0]
    checked_ids(np, result, n, k)
    return result, timings


def scores(rank10, rank100, oracle, base_ids, query_ids, qrels):
    rows = []
    for i, q in enumerate(query_ids):
        ids10 = [base_ids[int(p)] for p in rank10[i]]
        ids100 = [base_ids[int(p)] for p in rank100[i]]
        rr, ndcg, _ = relevance(ids10, qrels[q])
        _, _, rel100 = relevance(ids100, qrels[q])
        rows.append((rr, ndcg, rel100,
                     len(set(rank10[i]).intersection(oracle[i][:10]))/10,
                     len(set(rank100[i]).intersection(oracle[i][:100]))/100))
    names = ("mrr_at_10", "ndcg_at_10", "relevance_recall_at_100",
             "numerical_recall_at_10", "numerical_recall_at_100")
    return {name: math.fsum(row[i] for row in rows)/len(rows) for i, name in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="small synthetic capability and serialization test")
    parser.add_argument("--dimension", type=positive, default=1024, help="inspection dimension")
    parser.add_argument("--embeddings", type=pathlib.Path)
    parser.add_argument("--reference-ranks", type=pathlib.Path,
                        help="existing HARE rank CSV with exact FP32 oracle")
    parser.add_argument("--rank-cwd", type=pathlib.Path, default=pathlib.Path.cwd())
    parser.add_argument("--partition", choices=("tuning", "acceptance"), default="tuning")
    parser.add_argument("--factory", nargs="+", choices=FACTORIES)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--study", type=pathlib.Path, help="completed tuning study; mandatory for acceptance")
    parser.add_argument("--train-size", type=positive, default=32768)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    factories = args.factory or list(FACTORIES)
    if len(set(factories)) != len(factories):
        parser.error("duplicate factory")
    if not args.inspect:
        if not all((args.embeddings, args.reference_ranks, args.out)):
            parser.error("--embeddings, --reference-ranks and --out are required")
        if args.partition == "acceptance" and (not args.study or not args.factory):
            parser.error("acceptance requires --study and explicit frozen --factory choices")
        if args.partition == "tuning" and args.study:
            parser.error("--study is only used for acceptance")
    np, faiss = dependencies()
    if args.inspect:
        return inspect(np, faiss, factories, args.dimension)
    emb = args.embeddings.resolve()
    ranks = args.reference_ranks.resolve()
    out = args.out.resolve()
    cwd = args.rank_cwd.resolve()
    env = environment(np, faiss)

    # Reuse the established strict provenance/partition validator, rather
    # than compute a new FAISS-dependent numerical ground truth.
    reference = evaluate(emb, ranks, args.partition, cwd)
    _, groups = read_ranks(ranks)
    oracle_key = next(key for key in groups if key[:2] == ("FP32", "exact"))
    oracle = groups[oracle_key]
    n, q, d = (reference[x] for x in ("N", "Q", "D"))
    offset = reference["query_offset"]
    em = json.loads((emb/"embedding-manifest.json").read_text())
    nt, na = em["tuning_queries"], em["acceptance_queries"]
    base_ids = read_ids(emb/"base.ids.tsv", "corpus-id", n)
    query_ids = read_ids(emb/"queries.ids.tsv", "query-id", nt+na, nt)[offset:offset+q]
    qrels = read_qrels(emb/f"{args.partition}.qrels.tsv", query_ids, base_ids)
    xq_all = fvecs(np, emb/"queries.fvecs", nt+na, d)
    queries = np.ascontiguousarray(xq_all[offset:offset+q])
    # Acceptance uses the exact serialized indices and does not need to
    # load the uncompressed base into memory.
    xb = fvecs(np, emb/"base.fvecs", n, d) if args.partition == "tuning" else None
    if xb is not None:
        base_normalized_hash = array_hash(xb)
        count = min(n, args.train_size)
        train_ids = sorted(random.Random(args.seed).sample(range(n), count))
        train = np.ascontiguousarray(xb[train_ids])
        training = {"count": count, "seed": args.seed,
                    "row_ids_sha256": array_hash(np.asarray(train_ids, dtype="<i8")),
                    "normalized_training_sha256": array_hash(train)}
    else:
        study_path = args.study.resolve()/"manifest.json"
        study_hash = digest(study_path)
        study = json.loads(study_path.read_text())
        if (study["schema_version"] != 1 or study["status"] != "complete"
                or study["partition"] != "tuning" or
                study["embedding_manifest_sha256"] != reference["embedding_manifest_sha256"]
                or (study["N"], study["D"]) != (n, d)):
            raise ValueError("acceptance requires a completed tuning study on the same corpus")
        for key in ("faiss_version", "numpy_version", "faiss_compile_options",
                    "strict_cpu_build_gate_passed", "machine", "omp_max_threads"):
            if study["environment"][key] != env[key]:
                raise ValueError(f"tuning environment differs: {key}")
        base_normalized_hash = study["normalized_base_sha256"]
        training = study["training"]
        frozen = {row["factory"]: row for row in study["results"]}
        for factory in factories:
            index_path = args.study.resolve()/index_name(factory)
            if factory not in frozen or digest(index_path) != frozen[factory]["index_sha256"]:
                raise ValueError(f"missing or changed frozen index: {factory}")
    out.mkdir(parents=True, exist_ok=False)
    mp = out/"manifest.json"
    manifest = {"schema_version": 1, "status": "running", "dataset": "BEIR/msmarco",
                "partition": args.partition, "N": n, "Q": q, "D": d, "k": 10,
                "metric": "normalized L2", "query_offset": offset,
                "embedding_manifest_sha256": reference["embedding_manifest_sha256"],
                "embedding_artifacts_sha256": reference["embedding_artifacts_sha256"],
                "reference_ranks_sha256": reference["ranks_sha256"],
                "reference_ranks": str(ranks), "reference_metrics": reference["results"],
                "normalized_base_sha256": base_normalized_hash,
                "normalized_query_sha256": array_hash(queries), "training": training,
                "environment": env, "factories": factories, "repeats": args.repeats,
                "seed": args.seed, "search_batch_size": 1, "warmup_queries_per_run": min(32,q),
                "timing_scope": "single-query top-10 FAISS Python search including internal preprocessing",
                "rank100_scope": "separate untimed single-query search",
                "index_load_scope": "both partitions search persisted and reloaded indices",
                "official_full_corpus_score": False, "process_rss_measured": False,
                "same_hardware_verified": False, "results": []}
    if args.partition == "acceptance":
        manifest.update(tuning_study=str(args.study.resolve()), tuning_manifest_sha256=study_hash)

    def record():
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        tmp.replace(mp)

    record()
    try:
        job_order = list(factories)
        random.Random(args.seed).shuffle(job_order)
        manifest["execution_order"] = job_order
        orders = []
        for repeat in range(args.repeats):
            order = list(range(q))
            random.Random(args.seed+repeat).shuffle(order)
            orders.append(order)
        for factory in job_order:
            print(f"FAISS {factory}: {args.partition}", flush=True)
            index_path = out/index_name(factory)
            if xb is not None:
                index = make_index(faiss, d, factory)
                start = time.perf_counter()
                if not index.is_trained:
                    index.train(train)
                train_s = time.perf_counter()-start
                start = time.perf_counter()
                index.add(xb)
                add_s = time.perf_counter()-start
                # Both partitions search a persisted, reloaded index, so
                # acceptance does not rely on an untested build/load change.
                faiss.write_index(index, str(index_path))
                del index
            else:
                index_path = args.study.resolve()/index_name(factory)
                train_s = add_s = None
            index_hash = digest(index_path)
            if args.partition == "acceptance" and index_hash != frozen[factory]["index_sha256"]:
                raise ValueError(f"frozen index changed before load: {factory}")
            index = faiss.read_index(str(index_path))
            if int(index.ntotal) != n or int(index.d) != d or index.metric_type != faiss.METRIC_L2:
                raise ValueError(f"wrong index identity: {factory}")
            run_rows = []
            rank10 = None
            for i, order in enumerate(orders):
                ids, times = run_search(np, index, queries, 10, order, timed=True)
                recall = math.fsum(len(set(row).intersection(ref[:10]))/10
                                   for row, ref in zip(ids, oracle))/q
                run_rows.append({"repeat": i+1, "recall_at_10": recall,
                                 "mean_ms": math.fsum(times)/q,
                                 "p95_ms": quantile(times, .95), "max_ms": max(times)})
                # The quality report refers to an actual top-10 timed
                # ranking. Do not silently average different rank lists.
                if rank10 is None:
                    rank10 = ids
                elif not np.array_equal(rank10, ids):
                    raise RuntimeError(f"nondeterministic repeated ranked IDs: {factory}")
                timing_path = out/(index_name(factory)+f".run{i+1}.csv")
                with timing_path.open("x", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["query_index", "search_ms"])
                    writer.writerows(zip(order, times))
                print(f"  run {i+1}/{args.repeats}: recall={recall:.5f} "
                      f"mean={run_rows[-1]['mean_ms']:.5f} ms "
                      f"p95={run_rows[-1]['p95_ms']:.5f} ms", flush=True)
            rank100, _ = run_search(np, index, queries, 100, orders[0], timed=False)
            quality = scores(rank10, rank100, oracle, base_ids, query_ids, qrels)
            rank_path = out/(index_name(factory)+".ranks.npz")
            np.savez(rank_path, top10=rank10, top100=rank100)
            if digest(index_path) != index_hash:
                raise ValueError(f"index changed during search: {factory}")
            info = describe_index(faiss, index)
            row = {"factory": factory, "index": info, "train_seconds": train_s,
                   "add_seconds": add_s, "index_path": str(index_path),
                   "serialized_bytes": index_path.stat().st_size, "index_sha256": index_hash,
                   "rank_file": rank_path.name, "rank_sha256": digest(rank_path),
                   "runs": run_rows, "min_recall_at_10": min(r["recall_at_10"] for r in run_rows),
                   "mean_search_ms": math.fsum(r["mean_ms"] for r in run_rows)/len(run_rows),
                   "worst_search_p95_ms": max(r["p95_ms"] for r in run_rows),
                   "top10_matches_top100_prefix_queries": int(np.count_nonzero(
                       np.all(rank10 == rank100[:, :10], axis=1))),
                   "quality": quality}
            manifest["results"].append(row)
            record()
            del index
        if digest(emb/"embedding-manifest.json") != reference["embedding_manifest_sha256"] or digest(ranks) != reference["ranks_sha256"]:
            raise ValueError("input manifest or oracle changed during comparison")
        for name, fingerprint in reference["embedding_artifacts_sha256"].items():
            if digest(emb/name) != fingerprint:
                raise ValueError(f"input artifact changed: {name}")
        if args.partition == "acceptance" and digest(study_path) != study_hash:
            raise ValueError("tuning manifest changed during acceptance")
        manifest["status"] = "complete"
        record()
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc) or type(exc).__name__)
        record()
        raise
    print("factory,min_R@10,mean_ms,worst_p95_ms,serialized_MiB,MRR@10,nDCG@10,judged_R@100,num_R@100")
    for row in manifest["results"]:
        quality = row["quality"]
        print(f"{row['factory']!r},{row['min_recall_at_10']:.5f},{row['mean_search_ms']:.5f},"
              f"{row['worst_search_p95_ms']:.5f},{row['serialized_bytes']/1048576:.5f},"
              f"{quality['mrr_at_10']:.5f},{quality['ndcg_at_10']:.5f},"
              f"{quality['relevance_recall_at_100']:.5f},{quality['numerical_recall_at_100']:.5f}")
    print(f"Manifest: {mp}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("hare_faiss: interrupted", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"hare_faiss: {exc}", file=sys.stderr)
        sys.exit(1)
