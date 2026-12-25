#!/usr/bin/env python3
"""Analyze single-run query outcomes; resample queries, not neighbor slots."""
import argparse
import collections
import csv
import json
import math
import pathlib
import random
import statistics
import sys

IDENTITY = ("dataset", "base_file", "query_file", "N", "Q", "D", "metric", "normalized", "k")
CONFIG = ("mode", "search", "layout", "kernel", "precision", "native_storage", "candidates")


def quantile(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered)*p)-1)]


def interval(values, draws, seed):
    rng = random.Random(seed)
    n = len(values)
    samples = [sum(values[rng.randrange(n)] for _ in range(n))/n
               for _ in range(draws)]
    return [quantile(samples, .025), quantile(samples, .975)]


def load(path):
    identity = None
    groups = collections.defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            current = tuple(row[key] for key in IDENTITY)
            if identity is None:
                identity = current
            if identity != current:
                raise ValueError(f"mixed study identities: {path}")
            n, q, d, k = (int(row[key]) for key in ("N", "Q", "D", "k"))
            if not (0 < k <= n and q > 0 and d > 0):
                raise ValueError("invalid study dimensions")
            key = tuple(row[field] for field in CONFIG)
            c, i, matches = (int(row[field]) for field in ("candidates", "query_id", "matches"))
            coarse = int(row["coarse_matches"]) if row["coarse_matches"] else None
            if not k <= c <= n or not 0 <= i < q or not 0 <= matches <= k:
                raise ValueError("invalid query counts")
            if row["search"] == "two-stage":
                if coarse is None or not matches <= coarse <= k:
                    raise ValueError("invalid coarse matches")
            elif row["search"] != "exhaustive" or coarse is not None or c != n:
                raise ValueError("invalid exhaustive row")
            times = [float(row[field]) for field in ("scan_ms", "select_ms", "fine_ms", "total_ms")]
            if any(not math.isfinite(t) or t < 0 for t in times):
                raise ValueError("invalid timings")
            if not math.isclose(sum(times[:3]), times[3], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("stage timings do not sum to total")
            if i in groups[key]:
                raise ValueError("duplicate configuration/query pair")
            groups[key][i] = (matches, coarse, times[3])
    if identity is None:
        raise ValueError("empty query stats")
    q = int(identity[4])
    for key, rows in groups.items():
        if set(rows) != set(range(q)):
            raise ValueError(f"incomplete query group: {key}")
    return identity, groups


def summarize(key, rows, k, draws, seed):
    ordered = [rows[i] for i in range(len(rows))]
    hits = [r[0] for r in ordered]
    recall = [h/k for h in hits]
    times = [r[2] for r in ordered]
    result = dict(zip(CONFIG, key))
    result.update(queries=len(rows), recall=statistics.mean(recall),
                  recall_ci95=interval(recall, draws, seed),
                  perfect_queries=hits.count(k), worst_matches=min(hits),
                  match_histogram={str(i): hits.count(i) for i in range(k+1)},
                  mean_search_ms=statistics.mean(times), p50_search_ms=quantile(times,.5),
                  p95_search_ms=quantile(times,.95))
    if ordered[0][1] is not None:
        result.update(coarse_recall=statistics.mean(r[1]/k for r in ordered),
                      coarse_misses=sum(k-r[1] for r in ordered),
                      rerank_misses=sum(r[1]-r[0] for r in ordered))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--compare-c", type=int, nargs=2, metavar=("A", "B"), default=[100, 200])
    args = parser.parse_args()
    if args.draws < 100 or args.compare_c[0] == args.compare_c[1]:
        parser.error("require at least 100 draws and distinct candidate counts")
    identity, groups = load(args.input)
    k = int(identity[-1])
    results = [summarize(key, rows, k, args.draws, args.seed)
               for key, rows in sorted(groups.items())]
    comparisons = []
    a, b = map(str, args.compare_c)
    for key, rows in sorted(groups.items()):
        other = key[:-1]+(b,)
        if key[1] != "two-stage" or key[-1] != a or other not in groups:
            continue
        deltas = [(groups[other][i][0]-rows[i][0])/k for i in range(len(rows))]
        comparisons.append({"configuration": dict(zip(CONFIG[:-1], key[:-1])),
                            "candidates_a": int(a), "candidates_b": int(b),
                            "recall_delta_b_minus_a": statistics.mean(deltas),
                            "paired_recall_delta_ci95": interval(deltas,args.draws,args.seed),
                            "improved_queries": sum(d>0 for d in deltas),
                            "unchanged_queries": sum(d==0 for d in deltas),
                            "worsened_queries": sum(d<0 for d in deltas)})
    report = {"schema_version": 1, "input": str(args.input),
              "study": dict(zip(IDENTITY, identity)),
              "bootstrap": {"unit": "query", "method": "percentile", "draws": args.draws,
                            "seed": args.seed, "confidence_level": .95},
              "limitations": "Single-run descriptive analysis; assumes representative exchangeable queries. Does not establish independent acceptance, hardware repeatability or simultaneous coverage.",
              "operating_points": results, "paired_comparisons": comparisons}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for r in results:
        print(f"{r['mode']} {r['search']} {r['kernel']} C={r['candidates']}: "
              f"recall={r['recall']:.5f} CI95=[{r['recall_ci95'][0]:.5f},"
              f"{r['recall_ci95'][1]:.5f}] perfect={r['perfect_queries']}/{r['queries']} "
              f"p95={r['p95_search_ms']:.5f} ms")
    for c in comparisons:
        print(f"Paired C{a}->C{b}: delta={c['recall_delta_b_minus_a']:.5f} "
              f"CI95={c['paired_recall_delta_ci95']} improved/unchanged/worsened="
              f"{c['improved_queries']}/{c['unchanged_queries']}/{c['worsened_queries']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"hare_query_stats: {exc}", file=sys.stderr)
        sys.exit(1)
