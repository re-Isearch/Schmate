#!/usr/bin/env python3
"""Evaluate MS MARCO subset relevance from rank-only probe CSVs.

No third-party packages. Validate the embedding manifest, row mappings and
query partition; calculate relevance separately from FP32-neighbor overlap.
Run from the same directory as the probe (or set --rank-cwd).
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import pathlib
import random
import sys
import struct
import tempfile

from hare_run import digest
from hare_query_stats import quantile

HEADER = ("dataset base_file query_file N Q D metric normalized k depth mode search "
          "layout kernel precision native_storage candidates query_index rank base_index").split()
IDENTITY = HEADER[:10]
CONFIG = HEADER[10:17]
METRICS = ("mrr_at_10", "ndcg_at_10", "relevance_recall_at_100",
           "numerical_recall_at_10", "numerical_recall_at_100")


def read_ids(path, key, count, ntune=None):
    ids = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        expected = ["row_index", key] + (["partition"] if ntune is not None else [])
        if reader.fieldnames != expected:
            raise ValueError(f"invalid mapping header: {path}")
        for i, row in enumerate(reader):
            if int(row["row_index"]) != i or not row[key]:
                raise ValueError(f"invalid mapping row: {path}:{i}")
            if ntune is not None and row["partition"] != ("tuning" if i < ntune else "acceptance"):
                raise ValueError(f"invalid partition: {path}:{i}")
            ids.append(row[key])
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"invalid mapping count or duplicate ID: {path}")
    return ids


def read_qrels(path, query_ids, base_ids):
    result = {q: {} for q in query_ids}
    corpus = set(base_ids)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError("invalid qrels header")
        for row in reader:
            q, p, score = row["query-id"], row["corpus-id"], int(row["score"])
            if q not in result or p not in corpus or score < 0 or p in result[q]:
                raise ValueError(f"invalid or duplicate qrel: {q}/{p}")
            result[q][p] = score
    if any(not any(score > 0 for score in rel.values()) for rel in result.values()):
        raise ValueError("query without a positively judged passage")
    return result


def relevance(ranked, qrels):
    # TREC-style linear graded gains; unjudged is treated as nonrelevant.
    positives = {p for p, score in qrels.items() if score > 0}
    if not positives:
        raise ValueError("no positive judgments")
    rr = next((1.0/(i+1) for i, p in enumerate(ranked[:10]) if p in positives), 0.0)
    dcg = math.fsum(qrels.get(p, 0)/math.log2(i+2) for i, p in enumerate(ranked[:10]))
    ideal = math.fsum(score/math.log2(i+2)
                      for i, score in enumerate(sorted(qrels.values(), reverse=True)[:10]))
    return rr, dcg/ideal, len(positives.intersection(ranked[:100]))/len(positives)


def add_rank(ranking, rank, pid, depth, n):
    if not 0 <= pid < n or rank != len(ranking)+1 or rank > depth:
        raise ValueError("invalid rank, duplicate rank or corpus index")
    ranking.append(pid)


def read_ranks(path):
    identity = None
    groups = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HEADER:
            raise ValueError("unexpected rank CSV schema")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("malformed rank CSV row")
            current = tuple(row[k] for k in IDENTITY)
            if identity is None:
                identity = current
                n, q, d, k, depth = (int(row[x]) for x in ("N", "Q", "D", "k", "depth"))
                if not (n >= depth >= 100 and q > 0 and d > 0 and k == 10):
                    raise ValueError("require oracle k=10 and export depth >=100")
                if row["dataset"] != "fvecs" or row["metric"] != "L2" or row["normalized"] != "true":
                    raise ValueError("expected normalized L2 fvecs ranks")
            elif identity != current:
                raise ValueError("mixed dataset or rank depth")
            key = tuple(row[x] for x in CONFIG)
            c = int(row["candidates"])
            if not depth <= c <= n or row["search"] not in ("exact", "exhaustive", "two-stage"):
                raise ValueError("invalid search metadata")
            if row["search"] != "two-stage" and c != n:
                raise ValueError("invalid exhaustive candidate count")
            qi = int(row["query_index"])
            if not 0 <= qi < q:
                raise ValueError("query index out of range")
            if key not in groups:
                groups[key] = [[] for _ in range(q)]
            add_rank(groups[key][qi], int(row["rank"]), int(row["base_index"]), depth, n)
    if identity is None:
        raise ValueError("empty rank CSV")
    for rankings in groups.values():
        for ranking in rankings:
            if len(ranking) != depth or len(set(ranking)) != depth:
                raise ValueError("missing or duplicate ranked corpus ID")
    return dict(zip(IDENTITY, identity)), groups


def slice_hash(path, offset, count, dim):
    width = 4+4*dim
    remaining = count*width
    h = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(offset*width)
        while remaining:
            chunk = stream.read(min(remaining, 1024*1024))
            if not chunk:
                raise ValueError("truncated query slice")
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def paired_relevance_bootstrap(per_query, oracle_key, draws, seed):
    """Pointwise percentile intervals for paired macro-relevance differences.

    Resample entire queries, using one common set of resampling weights per
    draw for all contrasts and metrics. Keep only nonzero differences when
    accumulating a draw; most queries have identical sparse-judgment scores.
    """
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    n = len(per_query[oracle_key])
    if not n or any(len(rows) != n for rows in per_query.values()):
        raise ValueError("incomplete paired query observations")
    keys = sorted(per_query)
    pairs = [(key, oracle_key) for key in keys if key != oracle_key]
    for key in keys:
        if key[1] != "two-stage":
            continue
        for ref in keys:
            if ((ref[0:2] == ("SchmateQ8", "exhaustive")) or
                    (ref[0:2] == (key[0], "exhaustive") and
                     ref[2] == key[2] and ref[5] == key[5])):
                pairs.append((key, ref))
    comparisons = []
    work = []
    for key, ref in pairs:
        metrics = {}
        for metric in METRICS[:3]:
            delta = [a[metric]-b[metric] for a, b in zip(per_query[key], per_query[ref])]
            nonzero = [(i, v) for i, v in enumerate(delta) if v != 0.0]
            entry = {"mean_delta": math.fsum(delta)/n,
                     "improved_queries": sum(v > 0 for v in delta),
                     "unchanged_queries": n-len(nonzero),
                     "worsened_queries": sum(v < 0 for v in delta)}
            metrics[metric] = entry
            if nonzero:
                work.append((nonzero, [], entry))
            else:
                entry["delta_ci95"] = [0.0, 0.0]
        comparisons.append({"candidate": dict(zip(CONFIG, key)),
                            "reference": dict(zip(CONFIG, ref)),
                            "paired_queries": n, "metrics": metrics})
    rng = random.Random(seed)
    if work:
        for _ in range(draws):
            counts = collections.Counter(rng.randrange(n) for _ in range(n))
            for nonzero, samples, _ in work:
                samples.append(math.fsum(v*counts.get(i, 0) for i, v in nonzero)/n)
        for _, samples, entry in work:
            entry["delta_ci95"] = [quantile(samples, .025), quantile(samples, .975)]
    return {"draws": draws, "seed": seed, "confidence_level": 0.95,
            "method": "paired query-level percentile bootstrap; shared query draws",
            "difference_direction": "candidate minus reference; higher is better",
            "pointwise_intervals": True, "multiplicity_adjusted": False,
            "equivalence_or_noninferiority_test": False,
            "limitations": ("Conditional on the enriched corpus, sampled queries and observed judgments. "
                            "Assumes exchangeable query observations; no clustering or selection correction. "
                            "Zero-width intervals for identical observed scores do not prove equivalence."),
            "comparisons": comparisons}


def evaluate(emb, ranks, partition, cwd, bootstrap_draws=0, bootstrap_seed=20261226):
    manifest_path = emb/"embedding-manifest.json"
    manifest_hash = digest(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["schema_version"] != 1 or manifest["status"] != "complete"
            or manifest["dataset"] != "BEIR/msmarco"):
        raise ValueError("expected completed MS MARCO embedding export")
    n, d, nt, na = (manifest[x] for x in ("N", "D", "tuning_queries", "acceptance_queries"))
    if any(type(x) is not int or x <= 0 for x in (n, d, nt, na)):
        raise ValueError("invalid embedding manifest counts")
    expected = manifest["outputs_sha256"]
    verified = {}
    for name in ("base.fvecs", "queries.fvecs", "base.ids.tsv", "queries.ids.tsv",
                 f"{partition}.qrels.tsv", "preparation.json"):
        verified[name] = digest(emb/name)
        if verified[name] != expected[name]:
            raise ValueError(f"embedding artifact fingerprint mismatch: {name}")
    prep = json.loads((emb/"preparation.json").read_text(encoding="utf-8"))
    if (prep["status"] != "complete" or prep["dataset"] != "BEIR/msmarco"
            or (prep["N"], prep["tuning_queries"], prep["acceptance_queries"]) != (n, nt, na)):
        raise ValueError("preparation and embedding manifest disagree")
    for name in ("base.ids.tsv", "queries.ids.tsv", f"{partition}.qrels.tsv"):
        if verified[name] != prep["outputs_sha256"][name]:
            raise ValueError(f"preparation mapping fingerprint mismatch: {name}")
    rank_hash = digest(ranks)
    identity, groups = read_ranks(ranks)
    q = nt if partition == "tuning" else na
    offset = 0 if partition == "tuning" else nt
    if tuple(int(identity[x]) for x in ("N", "Q", "D")) != (n, q, d):
        raise ValueError("rank study must cover the entire selected partition")
    base_file = (cwd/identity["base_file"]).resolve()
    query_file = (cwd/identity["query_file"]).resolve()
    if base_file == (emb/"base.fvecs").resolve():
        base_hash = verified["base.fvecs"]
    else:
        base_hash = digest(base_file)
    if base_hash != verified["base.fvecs"]:
        raise ValueError("rank corpus differs from embedding export")
    query_hash = verified["queries.fvecs"] if query_file == (emb/"queries.fvecs").resolve() else digest(query_file)
    if partition == "tuning" and query_hash == verified["queries.fvecs"]:
        pass  # probe reads the first Q records
    elif (query_file.stat().st_size != q*(4+4*d)
          or query_hash != slice_hash(emb/"queries.fvecs", offset, q, d)):
        raise ValueError("rank queries do not match the selected partition byte-for-byte")
    base_ids = read_ids(emb/"base.ids.tsv", "corpus-id", n)
    all_queries = read_ids(emb/"queries.ids.tsv", "query-id", nt+na, nt)
    queries = all_queries[offset:offset+q]
    qrels = read_qrels(emb/f"{partition}.qrels.tsv", queries, base_ids)
    oracle_keys = [key for key in groups if key[0:2] == ("FP32", "exact")]
    if len(oracle_keys) != 1 or any(key[1] == "exact" and key != oracle_keys[0] for key in groups):
        raise ValueError("expected exactly one exact FP32 ranking")
    oracle = groups[oracle_keys[0]]
    results = []
    per_query = {}
    for key, rankings in groups.items():
        rows = []
        for i, ranking in enumerate(rankings):
            rel = relevance([base_ids[p] for p in ranking], qrels[queries[i]])
            numerical = tuple(len(set(ranking[:k]).intersection(oracle[i][:k]))/k for k in (10, 100))
            rows.append(dict(zip(METRICS, rel+numerical)))
        per_query[key] = rows
    exact = per_query[oracle_keys[0]]
    for key, rows in per_query.items():
        means = {metric: math.fsum(row[metric] for row in rows)/q for metric in METRICS}
        deltas = {metric: math.fsum(row[metric]-ref[metric] for row, ref in zip(rows, exact))/q
                  for metric in METRICS[:3]}
        results.append({"configuration": dict(zip(CONFIG, key)), "metrics": means,
                        "paired_mean_delta_vs_fp32": deltas})
    if digest(ranks) != rank_hash or digest(manifest_path) != manifest_hash:
        raise ValueError("rank or manifest changed while evaluating")
    report = {"schema_version": 1, "dataset": "BEIR/msmarco", "partition": partition,
            "query_offset": offset, "N": n, "Q": q, "D": d, "depth": int(identity["depth"]),
            "official_full_corpus_score": False, "relevance_enriched_subset": True,
            "relevance_rule": "score>0; unjudged treated as nonrelevant; linear graded nDCG gains",
            "numerical_recall_rule": "set overlap with exact FP32 top-k divided by k",
            "embedding_manifest_sha256": manifest_hash, "embedding_artifacts_sha256": verified,
            "ranks": str(ranks.resolve()), "ranks_sha256": rank_hash,
            "rank_base_sha256": base_hash, "rank_query_sha256": query_hash,
            "rank_source_identity": identity, "results": results,
            "rank_inputs_verified_at_evaluation": True,
            "rank_producer_binary_verified": False,
            "timing_comparable": False}
    if bootstrap_draws:
        report["paired_relevance_bootstrap"] = paired_relevance_bootstrap(
            per_query, oracle_keys[0], bootstrap_draws, bootstrap_seed)
    return report


def self_test():
    actual = relevance(["x", "a", "b"], {"a": 2, "b": 1, "c": 1, "x": 0})
    expected = (0.5, (2/math.log2(3)+1/math.log2(4))/(2+1/math.log2(3)+1/math.log2(4)), 2/3)
    if any(not math.isclose(a, b) for a, b in zip(actual, expected)):
        raise RuntimeError("graded metric self-test failed")
    if relevance(["a"], {"b": 1}) != (0.0, 0.0, 0.0):
        raise RuntimeError("zero-hit metric self-test failed")
    if relevance(["a"], {"a": 1}) != (1.0, 1.0, 1.0):
        raise RuntimeError("perfect metric self-test failed")
    ranking = []
    add_rank(ranking, 1, 0, 2, 3)
    for rank, pid in ((1, 1), (2, 3), (3, 1)):
        try:
            add_rank(ranking, rank, pid, 2, 3)
        except ValueError:
            continue
        raise RuntimeError("invalid rank self-test failed")
    # Exercise complete rank ingestion, manifest checks and both query mappings
    # without requiring the actual dataset or native executable.
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        def put(name, value):
            (root/name).write_text(value, encoding="utf-8")
        n, d = 100, 2
        (root/"base.fvecs").write_bytes(struct.pack("<iff", d, 1., 0.)*n)
        first = struct.pack("<iff", d, 1., 0.)
        second = struct.pack("<iff", d, 0., 1.)
        (root/"queries.fvecs").write_bytes(first+second)
        (root/"heldout.fvecs").write_bytes(second)
        put("base.ids.tsv", "row_index\tcorpus-id\n"+"".join(f"{i}\tp{i}\n" for i in range(n)))
        put("queries.ids.tsv", "row_index\tquery-id\tpartition\n0\tq0\ttuning\n1\tq1\tacceptance\n")
        put("tuning.qrels.tsv", "query-id\tcorpus-id\tscore\nq0\tp0\t1\n")
        put("acceptance.qrels.tsv", "query-id\tcorpus-id\tscore\nq1\tp1\t1\n")
        prep = {"status": "complete", "dataset": "BEIR/msmarco", "N": n,
                "tuning_queries": 1, "acceptance_queries": 1}
        prep["outputs_sha256"] = {name: digest(root/name) for name in
            ("base.ids.tsv", "queries.ids.tsv", "tuning.qrels.tsv", "acceptance.qrels.tsv")}
        put("preparation.json", json.dumps(prep))
        manifest = {"schema_version": 1, "status": "complete", "dataset": "BEIR/msmarco",
                    "N": n, "D": d, "tuning_queries": 1, "acceptance_queries": 1,
                    "outputs_sha256": {name: digest(root/name) for name in
                        ("base.fvecs", "queries.fvecs", "preparation.json", *prep["outputs_sha256"])}}
        put("embedding-manifest.json", json.dumps(manifest))
        rank_path = root/"rank.csv"
        def make_ranks(query_file, duplicate=False):
            with rank_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(HEADER)
                identity = ["fvecs", "base.fvecs", query_file, n, 1, d, "L2", "true", 10, 100]
                for mode, search, ids in (
                    ("FP32", "exact", list(range(n))),
                    ("SchmateQ8", "exhaustive", [1, 0]+list(range(2, n)))):
                    for i, p in enumerate(ids):
                        if duplicate and i == n-1:
                            p = ids[0]
                        writer.writerow(identity+[mode, search, "none", "full-distance",
                            "FP64", "false", n, 0, i+1, p])
        make_ranks("queries.fvecs")
        tune = evaluate(root, rank_path, "tuning", root)
        if [r["metrics"]["mrr_at_10"] for r in tune["results"]] != [1.0, 0.5]:
            raise RuntimeError("tuning mapping self-test failed")
        def must_reject(partition):
            try:
                evaluate(root, rank_path, partition, root)
            except ValueError:
                return
            raise RuntimeError("invalid input accepted by relevance evaluator")
        must_reject("acceptance")
        make_ranks("heldout.fvecs")
        accept = evaluate(root, rank_path, "acceptance", root)
        if [r["metrics"]["mrr_at_10"] for r in accept["results"]] != [0.5, 1.0]:
            raise RuntimeError("acceptance mapping self-test failed")
        make_ranks("heldout.fvecs", duplicate=True)
        must_reject("acceptance")
        make_ranks("heldout.fvecs")
        (root/"heldout.fvecs").write_bytes(first)
        must_reject("acceptance")
        (root/"heldout.fvecs").write_bytes(second)
        put("acceptance.qrels.tsv", "tampered\n")
        must_reject("acceptance")
    # Synthetic paired score changes, including ties and exact-zero contrasts.
    oracle = ("FP32", "exact", "none", "full-distance", "FP64", "false", "100")
    candidate = ("RaBitQHd6", "two-stage", "split", "lut8-u4", "FP64", "true", "200")
    q8 = ("SchmateQ8", "exhaustive", "interleaved", "full-distance", "none", "false", "100")
    def scores(a):
        return [{metric: v for metric in METRICS[:3]} for v in a]
    rows = {oracle: scores([.5, .5, .5, .5]),
            q8: scores([.5, .5, .5, .5]),
            candidate: scores([1., .25, .5, .5])}
    stats = paired_relevance_bootstrap(rows, oracle, 1000, 7)
    if stats != paired_relevance_bootstrap(rows, oracle, 1000, 7):
        raise RuntimeError("paired bootstrap determinism self-test failed")
    by_mode = {(c["candidate"]["mode"], c["reference"]["mode"]): c["metrics"]["mrr_at_10"]
               for c in stats["comparisons"]}
    paired = by_mode[("RaBitQHd6", "FP32")]
    if (paired["mean_delta"] != .0625 or
            (paired["improved_queries"], paired["unchanged_queries"], paired["worsened_queries"]) != (1, 2, 1)
            or not paired["delta_ci95"][0] <= .0625 <= paired["delta_ci95"][1]
            or paired != by_mode[("RaBitQHd6", "SchmateQ8")]
            or by_mode[("SchmateQ8", "FP32")]["delta_ci95"] != [0., 0.]):
        raise RuntimeError("paired bootstrap calculation self-test failed")
    print("MS MARCO relevance metric, partition and paired bootstrap self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=pathlib.Path)
    parser.add_argument("--ranks", type=pathlib.Path)
    parser.add_argument("--partition", choices=("tuning", "acceptance"), default="tuning")
    parser.add_argument("--rank-cwd", type=pathlib.Path, default=pathlib.Path.cwd())
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--bootstrap-draws", type=int, default=0,
                        help="paired query bootstrap replicates; 0 disables")
    parser.add_argument("--bootstrap-seed", type=int, default=20261226)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.bootstrap_draws < 0:
        parser.error("--bootstrap-draws must be nonnegative")
    if not all((args.embeddings, args.ranks, args.out)):
        parser.error("--embeddings, --ranks and --out are required")
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("choose a new report path")
    report = evaluate(args.embeddings.resolve(), args.ranks.resolve(), args.partition,
                      args.rank_cwd.resolve(), args.bootstrap_draws, args.bootstrap_seed)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"MS MARCO {args.partition}: N={report['N']} Q={report['Q']} (relevance-enriched subset)")
    print("mode,search,kernel,C,MRR@10,nDCG@10,RelRecall@100,OracleRecall@10,OracleRecall@100")
    for result in report["results"]:
        cfg = result["configuration"]
        print(",".join([cfg[x] for x in ("mode","search","kernel","candidates")]
                       + [f"{result['metrics'][m]:.5f}" for m in METRICS]))
    if "paired_relevance_bootstrap" in report:
        def label(cfg):
            return "/".join(cfg[k] for k in ("mode", "search", "kernel", "candidates"))
        print("Paired relevance differences (candidate minus reference; pointwise CI95):")
        print("candidate,reference,metric,mean_delta,ci95_low,ci95_high,improved,unchanged,worsened")
        for comparison in report["paired_relevance_bootstrap"]["comparisons"]:
            for name, metric in comparison["metrics"].items():
                lo, hi = metric["delta_ci95"]
                print(",".join([label(comparison["candidate"]), label(comparison["reference"]), name,
                                f"{metric['mean_delta']:+.7f}", f"{lo:+.7f}", f"{hi:+.7f}",
                                str(metric["improved_queries"]), str(metric["unchanged_queries"]),
                                str(metric["worsened_queries"])]))
    print(f"Report: {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"hare_relevance: {exc}", file=sys.stderr)
        sys.exit(1)
