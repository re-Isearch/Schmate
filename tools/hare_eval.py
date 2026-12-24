#!/usr/bin/env python3
"""Evaluate exactly the frozen HARE recommendation on unseen fvecs queries.

No selector invocation, no held-out parameter search, no third-party packages.
The probe still emits its diagnostic sweep; only the frozen C is evaluated.
"""
import argparse
import csv
import json
import math
import pathlib
import struct
import subprocess
import sys
import hashlib

from hare_run import digest, positive, probe_args


def vectors(path, limit=None):
    """Read fvecs records; fingerprint numeric contents including signed-zero normalization."""
    dim = None
    with path.open("rb") as f:
        count = 0
        while limit is None or count < limit:
            header = f.read(4)
            if not header:
                break
            if len(header) != 4:
                raise ValueError(f"truncated fvecs header: {path}")
            d, = struct.unpack("<i", header)
            if not 0 < d <= 1048576 or (dim is not None and d != dim):
                raise ValueError(f"invalid fvecs dimension: {path}")
            dim = d
            data = f.read(4*d)
            if len(data) != 4*d:
                raise ValueError(f"truncated vector: {path}")
            vals = struct.unpack(f"<{d}f", data)
            if not all(map(math.isfinite, vals)):
                raise ValueError(f"nonfinite vector: {path}")
            # Exact duplicate test after unit normalization, using double
            # precision and canonical positive zero. Not a near-duplicate test.
            norm = math.sqrt(math.fsum(v*v for v in vals))
            normalized = tuple(v/norm if norm and v else 0.0 for v in vals)
            key = hashlib.sha256(struct.pack(f"<{d}d", *normalized)).digest()
            yield header+data, key, d
            count += 1
        if limit is not None and count != limit:
            raise ValueError(f"not enough records in {path}")


def read_config(path):
    cfg = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or key in cfg:
            raise ValueError("invalid or duplicate KV setting")
        cfg[key] = value
    expected = {"hare_residual_bits", "hare_layout", "hare_kernel",
                "hare_precision", "hare_search", "hare_candidates", "hare_seed"}
    if cfg.keys() != expected:
        raise ValueError("expected exactly seven HARE settings")
    if (cfg["hare_precision"] != "FP64" or cfg["hare_search"] != "two-stage"
            or cfg["hare_seed"] != "20261223"):
        raise ValueError("unsupported frozen precision, search or rotation seed")
    layout = {("split", "lut8-u4"): "u4",
              ("transpose4", "lut8-b4"): "t4"}.get(
                  (cfg["hare_layout"], cfg["hare_kernel"]))
    bits = int(cfg["hare_residual_bits"])
    c = int(cfg["hare_candidates"])
    if layout is None or bits not in range(2, 7) or c < 1:
        raise ValueError("unsupported frozen configuration")
    return cfg, bits, layout, c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=pathlib.Path, required=True,
                        help="completed hare_run experiment directory")
    parser.add_argument("--out", type=pathlib.Path, required=True,
                        help="new held-out evaluation directory")
    parser.add_argument("--query", type=pathlib.Path,
                        help="independent fvecs query file; default: unused tail of tuning source")
    parser.add_argument("--queries", type=positive, default=50)
    parser.add_argument("--repeats", type=positive, default=3)
    args = parser.parse_args()
    manifest = json.loads((args.study/"manifest.json").read_text())
    report = json.loads((args.study/"report.json").read_text())
    if (manifest["status"] != "selected" or report["status"] != "selected"
            or manifest["schema_version"] != 1 or report["schema_version"] != 1
            or not manifest["jobs"] or any(j["status"] != "complete" for j in manifest["jobs"])):
        raise ValueError("expected a completed selected tuning study")
    study = report["study"]
    n, tq, d, k = (study[x] for x in ("N", "Q", "D", "k"))
    if study["metric"] != "L2" or study["normalized"] is not True:
        raise ValueError("unsupported tuning metric")
    inputs = manifest["inputs_sha256"]
    base, source, probe = (pathlib.Path(inputs[x]["path"]) for x in ("base", "query", "probe"))
    for name, path in (("base", base), ("query", source), ("probe", probe)):
        if digest(path) != inputs[name]["sha256"]:
            raise ValueError(f"tuning {name} fingerprint changed")
    cfg_path = args.study/"selected.conf"
    cfg, bits, layout, c = read_config(cfg_path)
    selected = report["selection"]
    for key, value in (("residual_bits", bits), ("layout", cfg["hare_layout"]),
                       ("kernel", cfg["hare_kernel"]), ("precision", "FP64"),
                       ("search", "two-stage"), ("rotation_seed", 20261223),
                       ("candidates", c), ("native_storage", True)):
        if selected[key] != value:
            raise ValueError(f"KV/report disagreement: {key}")
    if not k <= c <= n:
        raise ValueError("invalid frozen candidate count")
    tuning = set()
    for _, key, dim in vectors(source, tq):
        if dim != d:
            raise ValueError("tuning dimension mismatch")
        tuning.add(key)
    eval_source = args.query.resolve() if args.query else source
    # By default take the next consecutive records after the tuning prefix.
    # Do not silently skip duplicates or cherry-pick queries.
    skip = tq if eval_source.resolve() == source.resolve() else 0
    evaluation = []
    seen = set()
    for i, (record, key, dim) in enumerate(vectors(eval_source, skip+args.queries)):
        if i < skip:
            continue
        if dim != d or key in tuning or key in seen:
            raise ValueError("held-out dimension mismatch or duplicate normalized query")
        seen.add(key)
        evaluation.append(record)
    args.out.mkdir(parents=True, exist_ok=False)
    held = args.out/"heldout.fvecs"
    held.write_bytes(b"".join(evaluation))
    (args.out/"frozen.conf").write_bytes(cfg_path.read_bytes())
    flags, suffix = probe_args(layout)
    rows = []
    commands = []
    for rep in range(1, args.repeats+1):
        prefix = args.out/f"eval-{rep:03d}.csv"
        command = [str(probe), str(n), str(args.queries), str(k), str(c),
                   str(base), str(held), "--hare-only", "--hare-bits", str(bits),
                   "--native-split", "--coarse-lut", "8", *flags, "--csv", str(prefix)]
        commands.append(command)
        print(f"Held-out repetition {rep}/{args.repeats}: frozen C={c}", flush=True)
        with pathlib.Path(str(prefix)+".log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        with pathlib.Path(str(prefix)+suffix).open(newline="") as stream:
            matches = [r for r in csv.DictReader(stream) if int(r["candidates"]) == c]
        if len(matches) != 1:
            raise ValueError("expected exactly one frozen operating point")
        r = matches[0]
        if (r["mode"] != f"RaBitQHd{bits}" or
                tuple(int(r[x]) for x in ("N","Q","D","k")) != (n,args.queries,d,k)
                or r["base_file"] != str(base) or r["query_file"] != str(held)
                or r["metric"] != "L2" or r["normalized"] != "true"):
            raise ValueError("held-out measurement identity mismatch")
        rows.append(r)
    metrics = {
        "min_recall": min(float(r["two_stage_recall"]) for r in rows),
        "mean_ms_including_query_encoding": math.fsum(
            float(r["total_ms"])+float(r["query_encode_us"])/1000 for r in rows)/len(rows),
        "worst_search_p95_ms": max(float(r["total_p95_ms"]) for r in rows),
        "payload_mib": n*int(rows[0]["data_bytes"])/1048576,
    }
    constraints = report["constraints"]
    passed = metrics["min_recall"] >= constraints["min_recall"] and all(
        constraints[key] is None or metrics[metric] <= constraints[key]
        for key, metric in (("max_mean_ms","mean_ms_including_query_encoding"),
                            ("max_search_p95_ms","worst_search_p95_ms"),
                            ("max_payload_mib","payload_mib")))
    result = {"schema_version": 1, "status": "passed" if passed else "failed_constraints",
              "frozen_config": cfg, "tuning_study": str(args.study.resolve()),
              "tuning_report_sha256": digest(args.study/"report.json"),
              "held_out_source": str(eval_source), "held_out_source_sha256": digest(eval_source),
              "held_out_offset": skip, "held_out_sha256": digest(held),
              "N": n, "Q": args.queries, "D": d, "k": k, "runs": len(rows),
              "constraints": constraints, "tuning_measurements": selected["measurements"],
              "held_out_measurements": metrics, "commands": commands,
              "exact_normalized_query_overlap": 0, "near_duplicate_check": False,
              "tuning_hardware_equivalence_verified": False}
    (args.out/"evaluation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(metrics, indent=2))
    print("Held-out constraints:", result["status"])
    return 0 if passed else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"hare_eval: {exc}", file=sys.stderr)
        sys.exit(1)
