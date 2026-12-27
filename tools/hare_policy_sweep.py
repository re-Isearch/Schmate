#!/usr/bin/env python3
"""Replay measured HARE CSVs over a deterministic grid of utility policies.

No benchmark runs, no duplicate implementation of the scoring function.
Each cell invokes the C++ selector and preserves its full JSON report.
"""
import argparse
import collections
import csv
import itertools
import json
import math
import pathlib
import subprocess
import sys

from hare_run import digest, fraction


def finite_nonnegative(text):
    v = float(text)
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError("expected finite nonnegative number")
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=pathlib.Path, default=pathlib.Path("./hare_tune"))
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--min-recall", type=fraction, default=.98)
    parser.add_argument("--recall-margin", type=fraction, default=0)
    parser.add_argument("--preferred-mean-ms", type=finite_nonnegative, nargs="+", default=[3, 3.5, 4, 4.5, 5])
    parser.add_argument("--latency-overage-weight", type=finite_nonnegative, nargs="+", default=[.25, .5, 1, 2])
    parser.add_argument("--recall-bonus", type=finite_nonnegative, nargs="+", default=[.025, .05, .1])
    parser.add_argument("--recall-saturation", type=finite_nonnegative, default=.005)
    parser.add_argument("--preferred-payload-mib", type=finite_nonnegative, default=80)
    parser.add_argument("--preferred-p95-ms", type=finite_nonnegative, default=0)
    for name in ("max-mean-ms", "max-p95-ms", "max-payload-mib"):
        parser.add_argument("--"+name, type=finite_nonnegative)
    parser.add_argument("inputs", type=pathlib.Path, nargs="+")
    args = parser.parse_args()
    if args.min_recall+args.recall_margin > 1 or args.recall_saturation == 0:
        parser.error("invalid recall policy")
    axes = [sorted(set(v)) for v in (args.preferred_mean_ms, args.latency_overage_weight, args.recall_bonus)]
    cells = math.prod(map(len, axes))
    if cells > 10000:
        parser.error("grid exceeds 10000 cells")
    if not all(v or args.preferred_payload_mib or args.preferred_p95_ms for v in axes[0]):
        parser.error("every cell requires a positive preferred budget")
    files = sorted(p.resolve() for p in args.inputs)
    if len(set(files)) != len(files):
        parser.error("duplicate input file")
    selector = args.selector.resolve()
    fingerprints = {str(p): digest(p) for p in [selector, *files]}
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema_version": 1, "status": "running", "cells": cells,
        "inputs_sha256": fingerprints,
        "axes": dict(zip(("preferred_mean_ms", "latency_overage_weight", "recall_bonus"), axes)),
        "fixed_policy": {"recall_saturation": args.recall_saturation,
                         "preferred_payload_mib": args.preferred_payload_mib,
                         "preferred_p95_ms": args.preferred_p95_ms},
        "constraints": {"min_recall": args.min_recall, "recall_margin": args.recall_margin,
                        "max_mean_ms": args.max_mean_ms, "max_p95_ms": args.max_p95_ms,
                        "max_payload_mib": args.max_payload_mib},
        "held_out_validated": False, "completed": 0,
    }
    manifest = args.out/"manifest.json"

    def record():
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2)+"\n")
        tmp.replace(manifest)

    record()
    counts = collections.Counter()
    common = [str(selector), "--objective", "utility", "--min-recall", str(args.min_recall),
              "--recall-margin", str(args.recall_margin), "--recall-saturation", str(args.recall_saturation),
              "--preferred-payload-mib", str(args.preferred_payload_mib),
              "--preferred-p95-ms", str(args.preferred_p95_ms)]
    for name in ("max-mean-ms", "max-p95-ms", "max-payload-mib"):
        value = getattr(args, name.replace("-", "_"))
        if value is not None:
            common.extend(["--"+name, str(value)])
    fields = ("cell", "preferred_mean_ms", "latency_overage_weight", "recall_bonus",
              "status", "configuration", "candidates", "min_recall", "mean_ms",
              "worst_search_p95_ms", "payload_mib", "recall_reward", "mean_penalty",
              "payload_penalty", "p95_penalty", "total")
    try:
        with (args.out/"sweep.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for i, (budget, weight, bonus) in enumerate(itertools.product(*axes), 1):
                prefix = args.out/f"cell-{i:04d}"
                report_path = prefix.with_suffix(".json")
                command = [*common, "--preferred-mean-ms", str(budget),
                           "--latency-overage-weight", str(weight), "--recall-bonus", str(bonus),
                           "--json", str(report_path), *map(str, files)]
                with prefix.with_suffix(".log").open("x") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode not in (0, 2):
                    raise RuntimeError(f"selector failed at cell {i}; see {prefix}.log")
                report = json.loads(report_path.read_text())
                expected = "selected" if result.returncode == 0 else "infeasible"
                if report["status"] != expected or report["objective"] != "utility":
                    raise RuntimeError(f"unexpected selector report at cell {i}")
                row = dict(cell=i, preferred_mean_ms=budget, latency_overage_weight=weight,
                           recall_bonus=bonus, status=expected)
                if expected == "selected":
                    s = report["selection"]
                    m = s["measurements"]
                    name = f"HARE{s['residual_bits']}/{s['kernel']}/{s['layout']}/{s['precision']}"
                    row.update(configuration=name, candidates=s["candidates"],
                               min_recall=m["min_recall"], mean_ms=m["mean_ms_including_query_encoding"],
                               worst_search_p95_ms=m["worst_search_p95_ms"], payload_mib=m["payload_mib"])
                    row.update(report["utility_score"])
                    counts[(name, s["candidates"])] += 1
                else:
                    counts[("infeasible", 0)] += 1
                writer.writerow(row)
                stream.flush()
                metadata["completed"] = i
                record()
        if any(digest(pathlib.Path(p)) != h for p, h in fingerprints.items()):
            raise RuntimeError("selector or input CSV changed during sweep")
        metadata["status"] = "complete"
        metadata["selection_counts"] = [
            {"configuration": name, "candidates": c, "cells": count}
            for (name, c), count in sorted(counts.items())]
        record()
        print(f"Policy grid: {cells} cells (no new benchmarks)")
        for item in metadata["selection_counts"]:
            print(f"{item['configuration']} C={item['candidates']}: {item['cells']}/{cells}")
        print("Grid frequencies describe only these chosen policy samples, not probabilities.")
        print(f"Results: {args.out/'sweep.csv'}")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        metadata["status"] = "failed"
        metadata["error"] = str(exc)
        record()
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"hare_policy_sweep: {exc}", file=sys.stderr)
        sys.exit(1)
